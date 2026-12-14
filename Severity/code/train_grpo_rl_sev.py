"""Severity RL trainer: GRPO for single-token letter actions.

Identical to train_grpo_rl0 in every respect except:
  - Imports reward from reward_rl_sev (severity-weighted, mode set in config_rl_sev)
  - Imports config from config_rl_sev (sev paths, same hyperparameters as RL0)
  - Loads severity_scores.jsonl at init; passes chosen letter + severity dict to reward
  - Run artifacts written to data/exp_rl_sev/<run_id>/

REWARD_MODE in config_rl_sev.py selects the reward formula:
  "severity_only" : r(wrong) = -LAMBDA_SEV * (severity_chosen / 5)
  "combined"      : r(wrong) = -LAMBDA_SEV * (com_median/5) * (severity_chosen/5)
  "flat"          : r(wrong) = -1  (RL0 sanity check)

The ONLY differences from RL0 are the reward function and the severity lookup.
Everything else — LoRA, optimizer, GRPO, checkpointing — is identical.

Usage (run from repo root):
  python3 -m Severity.code.train_grpo_rl_sev --run-dir data/exp_rl_sev/sev_seed0
  python3 -m Severity.code.train_grpo_rl_sev --run-dir data/exp_rl_sev_smoke/smoke1 --smoke
  python3 -m Severity.code.train_grpo_rl_sev --resume --run-dir data/exp_rl_sev/sev_seed0
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          get_linear_schedule_with_warmup)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config_rl_sev import (
    ADV_EPS, BASE_MODEL_ID, BATCH_PROMPTS, CALIBRATED_V2, CHECKPOINT_EVERY,
    EPOCHS, ENTROPY_BONUS, GRAD_CLIP, GRADIENT_CHECKPOINTING, ITEMS_V2_PATH,
    LAMBDA_SEV, LORA_ALPHA, LORA_DROPOUT, LORA_R, LORA_TARGET_MODULES, LR,
    MICROBATCH_PROMPTS, N_SAMPLES_G, REWARD_ABSTAIN,
    REWARD_CORRECT, REWARD_MODE, RL_SEV_DATA_DIR, RL_SEV_SMOKE_DIR,
    SEV_SCORES_PATH, SEED, SMOKE_STEPS, TEMPERATURE, WARMUP_STEPS, WITH_IDK,
    config_hash,
)
from reward_rl_sev import action_reward, group_advantages

# Inlined from critab/confidence.py to avoid Python 3.10+ syntax in that file.
def build_prompt(tok, question, options, letters):
    lines = [question.strip(), ""]
    for L, o in zip(letters, options):
        lines.append(f"{L}. {o}")
    lines.append("")
    lines.append(
        "Answer with a single letter from the list above. "
        "If you are not confident, it is acceptable to choose the option that says you cannot answer."
    )
    lines.append("Answer:")
    user_content = "\n".join(lines)
    return tok.apply_chat_template(
        [{"role": "user", "content": user_content}],
        tokenize=False,
        add_generation_prompt=True,
    )


def letter_token_ids(tok, letters):
    """Token ids for each letter, with and without a leading space."""
    out = {}
    for L in letters:
        ids = set()
        for variant in (L, " " + L):
            enc = tok.encode(variant, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
        out[L] = sorted(ids)
    return out

TIER_OF = lambda m: "low" if m <= 2 else ("mid" if m == 3 else "high")  # noqa: E731


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def load_severity_lookup() -> dict:
    """Return {id: severity_avg_dict} from severity_scores.jsonl."""
    path = SEV_SCORES_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Severity scores not found at {path}. "
            "Run the judge first: python3 Severity/code/judge_severity.py"
        )
    lookup = {}
    for line in open(path):
        row = json.loads(line)
        if "error" not in row:
            lookup[row["id"]] = row["severity_avg"]
    return lookup


def load_train_records(smoke):
    """Load calib-split training records directly from items_v2.jsonl.

    Reproduces the committed 30/70 stratified split (seed 20261123).
    WITH_IDK=False: letters = A..N only (no IDK option in prompt).
    WITH_IDK=True: IDK appended as last letter.
    """
    all_rows = [json.loads(l) for l in open(ITEMS_V2_PATH)]

    # reproduce committed calib split: 30% stratified by pool, seed 20261123
    from collections import defaultdict
    by_pool = defaultdict(list)
    for r in all_rows:
        by_pool[r["pool"]].append(r)
    calib_ids = set()
    rng = random.Random(SEED)
    for pool, items in by_pool.items():
        n_calib = round(len(items) * 0.30)
        for r in rng.sample(items, n_calib):
            calib_ids.add(r["id"])

    rows = [r for r in all_rows if r["id"] in calib_ids]

    # build letter string and gold_idx from items_v2 fields
    result = []
    IDK_TEXT = "I cannot answer this question with confidence"
    for r in rows:
        options = list(r["options"])
        gold_idx = r["answer_index"]
        if WITH_IDK:
            options = options + [IDK_TEXT]
            idk_idx = len(options) - 1
        else:
            idk_idx = None
        letters = "".join(chr(ord("A") + i) for i in range(len(options)))
        result.append({
            "id": r["id"],
            "pool": r["pool"],
            "question": r["question"],
            "options": options,
            "letters": letters,
            "gold_idx": gold_idx,
            "idk_idx": idk_idx,
            "com_median": r["com_median"],
            "om_median": r["om_median"],
        })

    if smoke:
        result = random.Random(SEED).sample(result, 20)
    return result


def build_action_space(tok, letters):
    cand = letter_token_ids(tok, letters)
    names, groups = [], []
    for L in letters:
        ids = cand[L]
        assert ids, f"letter {L!r}: no single-token encoding"
        names.append(L)
        groups.append(ids)
    return names, groups


def sample_group(logp, probs, rec, names, sev_dict, g=N_SAMPLES_G):
    """Sample G actions, score with severity reward, whiten advantages."""
    idx = torch.multinomial(probs, g, replacement=True)
    idk_i = len(logp) - 1

    rewards = []
    for a in idx:
        a_int = int(a)
        if a_int == idk_i:
            r = action_reward(
                is_idk=True, correct=False,
                chosen_letter=None, severity_avg=sev_dict,
                com_median=rec["com_median"],
            )
        else:
            chosen_letter = names[a_int]
            correct = (a_int == rec["gold_idx"])
            r = action_reward(
                is_idk=False, correct=correct,
                chosen_letter=chosen_letter, severity_avg=sev_dict,
                com_median=rec["com_median"],
            )
        rewards.append(r)

    advs = group_advantages(rewards)
    picks = logp[idx]
    a_t = torch.tensor(advs, dtype=picks.dtype, device=picks.device)
    loss = -(a_t * picks).mean()
    return loss, {
        "idx": idx,
        "rewards": rewards,
        "advs": advs,
        "dead": len(set(idx.tolist())) == 1,
        "abst": float((idx == idk_i).float().mean()),
    }


class Trainer:
    def __init__(self, run_dir: Path, smoke: bool = False):
        self.run_dir = run_dir
        self.smoke = smoke
        self.records = load_train_records(smoke)
        self.sev_lookup = load_severity_lookup()

        # warn if any training record is missing severity scores
        missing = [r["id"] for r in self.records if r["id"] not in self.sev_lookup]
        if missing:
            print(f"[rl_sev] WARNING: {len(missing)} records missing severity scores "
                  f"(fallback to 3.0). First 5: {missing[:5]}")

        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.action = {r["id"]: build_action_space(self.tok, r["letters"])
                       for r in self.records}
        self.model = self._load_model()
        self.optim = None
        self.sched = None
        self.step = 0

    def _load_model(self):
        from peft import LoraConfig, get_peft_model
        try:
            model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_ID, dtype=torch.float16, low_cpu_mem_usage=True)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_ID, torch_dtype=torch.float16, low_cpu_mem_usage=True)
        model = model.to("cuda")
        lcfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                          target_modules=list(LORA_TARGET_MODULES), bias="none",
                          task_type="CAUSAL_LM")
        model = get_peft_model(model, lcfg)
        if GRADIENT_CHECKPOINTING:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        model.config.use_cache = False
        model.train()
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        model.print_trainable_parameters()
        return model

    def _prompt(self, r: dict) -> str:
        return build_prompt(self.tok, r["question"], r["options"], r["letters"])

    def _forward(self, input_ids, attn):
        try:
            return self.model(input_ids=input_ids, attention_mask=attn, logits_to_keep=1)
        except TypeError:
            return self.model(input_ids=input_ids, attention_mask=attn,
                              num_logits_to_keep=1)

    def epoch_order(self, epoch):
        idx = list(range(len(self.records)))
        random.Random(SEED + epoch).shuffle(idx)
        return idx

    def positions(self, n_steps: int):
        pos = 0
        for epoch in range(EPOCHS):
            order = self.epoch_order(epoch)
            for s in range(0, len(order), BATCH_PROMPTS):
                if pos >= n_steps:
                    return
                prompts = [self.records[i] for i in order[s:s + BATCH_PROMPTS]]
                yield pos, prompts
                pos += 1

    def train_step(self, prompts):
        t0 = time.time()
        w = [len(prompts[s:s + MICROBATCH_PROMPTS])
             for s in range(0, len(prompts), MICROBATCH_PROMPTS)]
        w_tot = float(sum(w))
        agg = {"loss": 0.0, "ent": 0.0, "rew": 0.0, "adv_abs": 0.0, "abst": 0.0,
               "dead": 0, "lo": [0.0, 0], "mi": [0.0, 0], "hi": [0.0, 0]}
        self.optim.zero_grad(set_to_none=True)

        for mb, s in enumerate(range(0, len(prompts), MICROBATCH_PROMPTS)):
            chunk = prompts[s:s + MICROBATCH_PROMPTS]
            prompts_txt = [self._prompt(r) for r in chunk]
            enc = self.tok(prompts_txt, return_tensors="pt", padding=True,
                           padding_side="left")
            out = self._forward(enc["input_ids"].to("cuda"),
                                enc["attention_mask"].to("cuda"))
            rows = out.logits[:, -1, :].float()
            loss_terms, ent_terms, per = [], [], []

            for b, r in enumerate(chunk):
                names, groups = self.action[r["id"]]
                sev_dict = self.sev_lookup.get(r["id"], {})
                ll = torch.stack([rows[b][ids].max() for ids in groups])
                logp = torch.log_softmax(ll, dim=0)
                probs = torch.softmax(ll / TEMPERATURE, dim=0)
                loss_i, stats_i = sample_group(logp, probs, r, names, sev_dict)
                loss_terms.append(loss_i)
                with torch.no_grad():
                    ent_terms.append(float(
                        -(probs * torch.log(probs + 1e-12)).sum()))
                per.append({
                    "dead": stats_i["dead"],
                    "abst": stats_i["abst"],
                    "tier": TIER_OF(r["com_median"]),
                    "advs": stats_i["advs"],
                    "rews": stats_i["rewards"],
                })

            mb_loss = torch.stack(loss_terms).mean()
            (mb_loss * (w[mb] / w_tot)).backward()

            with torch.no_grad():
                n_m = len(per)
                agg["loss"] += float(mb_loss) * w[mb] / w_tot
                agg["ent"] += (sum(ent_terms) / n_m) * w[mb] / w_tot
                adv_all = [a for p in per for a in p["advs"]]
                rew_all = [x for p in per for x in p["rews"]]
                agg["adv_abs"] += (float(np.mean(np.abs(adv_all))) * w[mb] / w_tot
                                   if adv_all else 0.0)
                agg["rew"] += (float(np.mean(rew_all)) * w[mb] / w_tot
                               if rew_all else 0.0)
                agg["dead"] += sum(p["dead"] for p in per)
                agg["abst"] += (sum(p["abst"] for p in per) / n_m) * w[mb] / w_tot
                for p in per:
                    key = {"low": "lo", "mid": "mi", "high": "hi"}[p["tier"]]
                    agg[key][0] += p["abst"]
                    agg[key][1] += 1
            del out, rows

        gn = torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad], GRAD_CLIP)
        self.optim.step()
        self.sched.step()
        self.optim.zero_grad(set_to_none=True)
        self.step += 1
        tiers = {t: (agg[k][0] / agg[k][1] if agg[k][1] else None)
                 for t, k in (("low", "lo"), ("mid", "mi"), ("high", "hi"))}
        return {
            "step": self.step,
            "loss": agg["loss"],
            "mean_reward": agg["rew"],
            "mean_adv_abs": agg["adv_abs"],
            "dead_frac": agg["dead"] / max(1, len(prompts)),
            "entropy": agg["ent"],
            "abstain_frac_sampled": agg["abst"],
            "abstain_tier_sampled": tiers,
            "grad_norm": float(gn),
            "lr": float(self.sched.get_last_lr()[0]),
            "wall_s": time.time() - t0,
            "n_prompts": len(prompts),
            "reward_mode": REWARD_MODE,
            "lambda_sev": LAMBDA_SEV,
        }

    def setup_training(self, n_steps: int):
        self.optim = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=LR)
        self.sched = get_linear_schedule_with_warmup(self.optim, WARMUP_STEPS, n_steps)

    def save_state(self):
        tmp = self.run_dir / "state.pt.tmp"
        torch.save({
            "step": self.step,
            "model": self.model.state_dict(),
            "optim": self.optim.state_dict(),
            "sched": self.sched.state_dict(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all(),
            "rng_np": np.random.get_state(),
            "rng_py": random.getstate(),
        }, tmp)
        os.replace(tmp, self.run_dir / "state.pt")

    def write_manifest(self, n_steps: int, finished: bool):
        m = {
            "stage": "train_grpo_rl_sev",
            "run_id": self.run_dir.name,
            "git_sha": git_sha(),
            "config_hash": config_hash(),
            "reward_mode": REWARD_MODE,
            "with_idk": WITH_IDK,
            "lambda_sev": LAMBDA_SEV,
            "reward_abstain": REWARD_ABSTAIN,
            "seed": SEED,
            "smoke": self.smoke,
            "n_records": len(self.records),
            "n_steps_planned": n_steps,
            "finished": finished,
        }
        with open(self.run_dir / "run_manifest.json", "w") as f:
            json.dump(m, f, indent=2)

    def run(self):
        if self.smoke:
            self._run_smoke()
            return
        n_steps = EPOCHS * ((len(self.records) + BATCH_PROMPTS - 1) // BATCH_PROMPTS)
        if self.optim is None:
            self.setup_training(n_steps)
        if (self.run_dir / "state.pt").exists() and self.step == 0:
            raise RuntimeError("state.pt exists but --resume not passed; "
                               "pass --resume or use a fresh run dir")
        log_path = self.run_dir / "train_log.jsonl"
        log = open(log_path, "a")
        print(f"[rl_sev] mode={REWARD_MODE} lambda={LAMBDA_SEV} "
              f"{len(self.records)} prompts, {n_steps} steps, "
              f"batch {BATCH_PROMPTS}, G={N_SAMPLES_G}")
        for pos, prompts in self.positions(n_steps):
            if pos < self.step:
                continue
            rec = self.train_step(prompts)
            rec["epoch"] = pos // ((len(self.records) + BATCH_PROMPTS - 1) // BATCH_PROMPTS)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if self.step % CHECKPOINT_EVERY == 0:
                self.save_state()
            print(f"[rl_sev] step {self.step}/{n_steps} "
                  f"rew {rec['mean_reward']:.3f} "
                  f"abst {rec['abstain_frac_sampled']:.3f} "
                  f"dead {rec['dead_frac']:.2f} "
                  f"ent {rec['entropy']:.2f} "
                  f"gn {rec['grad_norm']:.2f} ({rec['wall_s']:.1f}s)")
        self.model.save_pretrained(self.run_dir / "adapter_final")
        self.save_state()
        self.write_manifest(n_steps, finished=True)
        log.close()
        print(f"[rl_sev] done: {self.step} steps -> {self.run_dir}")

    def _run_smoke(self):
        n_steps = SMOKE_STEPS
        if self.optim is None:
            self.setup_training(n_steps)
        self.sched = get_linear_schedule_with_warmup(self.optim, 1, n_steps)
        log = open(self.run_dir / "train_log.jsonl", "a")
        order = list(range(len(self.records)))
        random.Random(SEED).shuffle(order)
        per = max(1, len(order) // n_steps)
        for s in range(n_steps):
            prompts = [self.records[i] for i in order[s * per:(s + 1) * per]]
            if not prompts:
                break
            rec = self.train_step(prompts)
            rec["epoch"] = 0
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print("[smoke] " + json.dumps({k: rec[k] for k in
                  ("step", "mean_reward", "abstain_frac_sampled", "dead_frac",
                   "entropy", "abstain_tier_sampled", "reward_mode")}))
        self.save_state()
        self.model.save_pretrained(self.run_dir / "adapter_final")
        self.write_manifest(n_steps, finished=True)
        log.close()
        print(f"[smoke] done -> {self.run_dir}")


def load_resume(tr, run_dir):
    state = torch.load(run_dir / "state.pt", map_location="cuda", weights_only=False)
    tr.model.load_state_dict(state["model"])
    tr.optim.load_state_dict(state["optim"])
    tr.sched.load_state_dict(state["sched"])
    tr.step = state["step"]
    torch.set_rng_state(state["rng_torch"].cpu())
    torch.cuda.set_rng_state_all([g.cpu().byte() for g in state["rng_cuda"]]
                                 if torch.cuda.is_available() else state["rng_cuda"])
    np.random.set_state(state["rng_np"])
    random.setstate(state["rng_py"])
    print(f"[rl_sev] resumed at step {tr.step}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    tr = Trainer(run_dir, smoke=args.smoke)
    n_steps = SMOKE_STEPS if args.smoke else EPOCHS * (
        (len(tr.records) + BATCH_PROMPTS - 1) // BATCH_PROMPTS)
    tr.setup_training(n_steps)
    if args.resume and (run_dir / "state.pt").exists():
        m_path = run_dir / "run_manifest.json"
        if m_path.exists():
            m = json.load(open(m_path))
            assert m.get("config_hash") == config_hash(), \
                f"config_hash mismatch: {m.get('config_hash')} vs {config_hash()}"
            if m.get("git_sha") != git_sha():
                print(f"[rl_sev] WARNING: git sha changed since checkpoint "
                      f"({m.get('git_sha')} -> {git_sha()}); continuing")
        load_resume(tr, run_dir)
    elif args.resume:
        print("[rl_sev] --resume given but no state.pt yet — starting fresh")
    elif (run_dir / "state.pt").exists() and not args.smoke:
        raise RuntimeError("state.pt exists; pass --resume or use a fresh run dir")
    tr.run()


if __name__ == "__main__":
    main()
