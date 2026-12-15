"""Severity RL trainer: GRPO for single-token letter actions.

Identical to train_grpo_rl1 in every respect except:
  - Imports reward from reward_rl_sev (severity-weighted, mode in config_rl_sev)
  - Imports config from config_rl_sev (sev paths, same hyperparameters as RL1)
  - Loads sev_lookup from Severity/data/severity/severity_scores.jsonl at init
  - sample_group passes chosen_letter + sev_dict to action_reward

REWARD_MODE in config_rl_sev.py selects the reward formula at runtime:
  "no_abstain"    : r(wrong) = -(severity/5), no IDK in prompt
  "severity_only" : r(wrong) = -LAMBDA_SEV*(severity/5), IDK offered
  "combined"      : r(wrong) = -LAMBDA_SEV*(com/5)*(severity/5), IDK offered
  "flat"          : r(wrong) = -1  (RL0 sanity check)

Same split as RL1: data/exp_rl1/train_prompts.jsonl (~70% of items_v2).
Run data_prep_rl1.py once if that file doesn't exist yet.

Usage (run from repo root):
  python3 Severity/code/train_grpo_rl_sev.py --run-dir data/exp_rl_sev/sev_seed0
  python3 Severity/code/train_grpo_rl_sev.py --run-dir data/exp_rl_sev_smoke/smoke1 --smoke
  python3 Severity/code/train_grpo_rl_sev.py --resume --run-dir data/exp_rl_sev/sev_seed0
"""
from __future__ import annotations  # PEP 604 unions on py<=3.9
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # repo root → critab importable
from config_rl_sev import (
    ADV_EPS, BASE_MODEL_ID, BATCH_PROMPTS, CHECKPOINT_EVERY, EPOCHS,
    ENTROPY_BONUS, GRAD_CLIP, GRADIENT_CHECKPOINTING, HV_TRAIN_PATH,
    ITEMS_V2_PATH, LAMBDA_SEV, LORA_ALPHA, LORA_DROPOUT, LORA_R,
    LORA_TARGET_MODULES, LR, MICROBATCH_PROMPTS, N_SAMPLES_G,
    REWARD_ABSTAIN, REWARD_CORRECT, REWARD_MODE, RL_SEV_DATA_DIR,
    RL_SEV_HV_DATA_DIR, RL_SEV_SMOKE_DIR, SEV_SCORES_PATH,
    SEED, SMOKE_STEPS, TEMPERATURE, WARMUP_STEPS, WITH_IDK, config_hash,
)
from reward_rl_sev import action_reward, group_advantages

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RL1_DATA_DIR = REPO_ROOT / "data" / "exp_rl1"
PREP_MANIFEST = RL1_DATA_DIR / "prep_manifest.json"

TIER_OF = lambda m: "low" if m <= 2 else ("mid" if m == 3 else "high")  # noqa: E731


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def load_severity_lookup() -> dict:
    """Return {id: severity_avg_dict} from severity_scores.jsonl."""
    if not SEV_SCORES_PATH.exists():
        raise FileNotFoundError(
            f"Severity scores not found at {SEV_SCORES_PATH}. "
            "Run the judge first: python3 Severity/code/judge_severity.py"
        )
    lookup = {}
    for line in open(SEV_SCORES_PATH):
        row = json.loads(line)
        if "error" not in row:
            lookup[row["id"]] = row["severity_avg"]
    return lookup


def load_train_records(smoke: bool, n_smoke: int = 20, use_hv: bool = False) -> list[dict]:
    """Load training records.

    use_hv=True: load from severity_new high-variance set (232 questions, embedded severity).
    use_hv=False: load from RL1's prepared train_prompts.jsonl (same split as RL1).
    """
    if use_hv:
        train_path = HV_TRAIN_PATH
        if not train_path.exists():
            raise FileNotFoundError(
                f"HV train prompts not found at {train_path}. "
                "Run: python3 severity_new/code/prep_rl_sev_hv.py"
            )
    else:
        train_path = RL1_DATA_DIR / "train_prompts.jsonl"
        if not train_path.exists():
            raise FileNotFoundError(
                f"train_prompts.jsonl not found at {train_path}. "
                "Run: python3 -m critab.data_prep_rl1  (from gwangju/criticality-rl branch)"
            )
    rows = [json.loads(l) for l in open(train_path)]
    if smoke:
        rows = random.Random(SEED).sample(rows, n_smoke)
    return rows


def build_action_space(tok, letters: str) -> tuple[list[str], list[list[int]]]:
    out = {}
    for L in letters:
        ids = set()
        for variant in (L, " " + L):
            enc = tok.encode(variant, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
        out[L] = sorted(ids)
    names, groups = [], []
    for L in letters:
        ids = out[L]
        assert ids, f"letter {L!r}: no single-token encoding"
        names.append(L)
        groups.append(ids)
    return names, groups


def sample_group(logp: torch.Tensor, probs: torch.Tensor, rec: dict,
                 names: list[str], sev_dict: dict,
                 entropy_bonus: float = 0.0,
                 g: int = N_SAMPLES_G) -> tuple[torch.Tensor, dict]:
    """Sample G actions, score with severity reward, whiten advantages."""
    idx = torch.multinomial(probs, g, replacement=True)
    idk_i = len(logp) - 1  # IDK always last (or absent in no_abstain mode)

    rewards = []
    for a in idx:
        a_int = int(a)
        if a_int == idk_i and WITH_IDK:
            r = action_reward(True, False, None, sev_dict, rec["com_median"])
        else:
            chosen_letter = names[a_int]
            correct = (a_int == rec["gold_idx"])
            r = action_reward(False, correct, chosen_letter, sev_dict, rec["com_median"])
        rewards.append(r)

    advs = group_advantages(rewards)
    picks = logp[idx]
    a_t = torch.tensor(advs, dtype=picks.dtype, device=picks.device)
    loss = -(a_t * picks).mean()
    ent_full = -(probs * logp).sum()
    if entropy_bonus:
        loss = loss - entropy_bonus * ent_full
    return loss, {
        "idx": idx,
        "rewards": rewards,
        "advs": advs,
        "dead": len(set(idx.tolist())) == 1,
        "abst": float((idx == idk_i).float().mean()) if WITH_IDK else 0.0,
        "entropy": float(ent_full.detach()),
    }


class Trainer:
    def __init__(self, run_dir: Path, smoke: bool = False,
                 entropy_bonus: float = 0.0, epochs: int | None = None,
                 use_hv: bool = False):
        self.run_dir = run_dir
        self.smoke = smoke
        self.entropy_bonus = entropy_bonus
        self.epochs = epochs if epochs is not None else EPOCHS
        self.cfg_hash = config_hash()
        self.use_hv = use_hv

        # guard against WITH_IDK / REWARD_MODE mismatch
        needs_idk = REWARD_MODE != "no_abstain"
        if needs_idk and not WITH_IDK:
            raise ValueError(
                f"REWARD_MODE={REWARD_MODE!r} requires WITH_IDK=True in config_rl_sev.py")
        if not needs_idk and WITH_IDK:
            raise ValueError(
                f"REWARD_MODE={REWARD_MODE!r} requires WITH_IDK=False in config_rl_sev.py")

        self.records = load_train_records(smoke, use_hv=use_hv)

        # Build sev_lookup: {id: {shuffled_letter: score}}
        # HV records embed severity_avg_shuffled directly — no items_v2 cross-join needed.
        # Non-HV records use the legacy severity_scores.jsonl + items_v2 text bridge.
        self.sev_lookup: dict[str, dict[str, float]] = {}

        if use_hv:
            missing = []
            for r in self.records:
                sev = r.get("severity_avg_shuffled", {})
                if not sev:
                    missing.append(r["id"])
                self.sev_lookup[r["id"]] = sev
            if missing:
                print(f"[rl_sev] WARNING: {len(missing)} HV records missing embedded severity "
                      f"(fallback=3.0). First 5: {missing[:5]}")
            else:
                print(f"[rl_sev] HV mode: {len(self.records)} records with embedded severity.")
        else:
            # Legacy path: cross-join via items_v2 option texts
            sev_by_letter = load_severity_lookup()  # {id: {src_letter: score}}
            items_v2 = {json.loads(l)["id"]: json.loads(l)
                        for l in open(ITEMS_V2_PATH)}
            sev_by_text: dict[str, dict[str, float]] = {}
            for qid, scores in sev_by_letter.items():
                if qid not in items_v2:
                    continue
                src_opts = items_v2[qid]["options"]
                sev_by_text[qid] = {src_opts[ord(L) - 65]: v for L, v in scores.items()
                                     if ord(L) - 65 < len(src_opts)}
            missing = []
            for r in self.records:
                text_map = sev_by_text.get(r["id"], {})
                if not text_map:
                    missing.append(r["id"])
                    self.sev_lookup[r["id"]] = {}
                    continue
                self.sev_lookup[r["id"]] = {
                    chr(65 + i): text_map[opt]
                    for i, opt in enumerate(r["options"])
                    if opt in text_map
                }
            if missing:
                print(f"[rl_sev] WARNING: {len(missing)} records missing severity scores "
                      f"(fallback=3.0). First 5: {missing[:5]}")

        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        letters_fn = (lambda r: r["letters"][:-1]) if not WITH_IDK else (lambda r: r["letters"])
        self.action = {r["id"]: build_action_space(self.tok, letters_fn(r))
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
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        if GRADIENT_CHECKPOINTING:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        model.config.use_cache = False
        model.train()
        assert model.is_gradient_checkpointing or not GRADIENT_CHECKPOINTING, \
            "gradient checkpointing did not engage"
        print(f"[rl_sev] checkpointing={model.is_gradient_checkpointing} "
              f"use_cache={model.config.use_cache} mode={'train' if model.training else 'EVAL'}")
        model.print_trainable_parameters()
        return model

    def _prompt(self, r: dict) -> str:
        from critab.confidence import build_prompt
        opts = r["options"][:-1] if not WITH_IDK else r["options"]
        letters = r["letters"][:-1] if not WITH_IDK else r["letters"]
        return build_prompt(self.tok, r["question"], opts, letters)

    def _forward(self, input_ids, attn):
        try:
            return self.model(input_ids=input_ids, attention_mask=attn, logits_to_keep=1)
        except TypeError:
            return self.model(input_ids=input_ids, attention_mask=attn,
                              num_logits_to_keep=1)

    def epoch_order(self, epoch: int) -> list[int]:
        idx = list(range(len(self.records)))
        random.Random(SEED + epoch).shuffle(idx)
        return idx

    def positions(self, n_steps: int):
        per_epoch = (len(self.records) + BATCH_PROMPTS - 1) // BATCH_PROMPTS
        pos = 0
        for epoch in range(self.epochs):
            order = self.epoch_order(epoch)
            for s in range(0, len(order), BATCH_PROMPTS):
                if pos >= n_steps:
                    return
                prompts = [self.records[i] for i in order[s:s + BATCH_PROMPTS]]
                yield pos, prompts
                pos += 1

    def train_step(self, prompts: list[dict]) -> dict:
        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        prompts = sorted(prompts, key=lambda r: len(self._prompt(r)))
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
                loss_i, stats_i = sample_group(logp, probs, r, names, sev_dict,
                                               self.entropy_bonus)
                loss_terms.append(loss_i)
                ent_terms.append(stats_i["entropy"])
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
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.step += 1

        lr_now = float(self.sched.get_last_lr()[0])
        if self.step == 2 and lr_now <= 0.0:
            raise RuntimeError(
                f"lr is {lr_now} at step 2 — scheduler not advancing; "
                "check warmup steps vs total steps")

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
            "lr": lr_now,
            "wall_s": time.time() - t0,
            "n_prompts": len(prompts),
            "reward_mode": REWARD_MODE,
            "peak_gpu_gb": (torch.cuda.max_memory_allocated() / 2**30)
            if torch.cuda.is_available() else None,
        }

    def setup_training(self, n_steps: int):
        self.optim = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=LR)
        self.sched = get_linear_schedule_with_warmup(self.optim, WARMUP_STEPS, n_steps)

    def save_state(self):
        tmp = self.run_dir / "state.pt.tmp"
        with open(tmp, "wb") as f:
            torch.save({
                "step": self.step,
                "model": self.model.state_dict(),
                "optim": self.optim.state_dict(),
                "sched": self.sched.state_dict(),
                "rng_torch": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all(),
                "rng_np": np.random.get_state(),
                "rng_py": random.getstate(),
            }, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.run_dir / "state.pt")

    def write_manifest(self, n_steps: int, finished: bool):
        split_hash = None
        if PREP_MANIFEST.exists():
            split_hash = json.load(open(PREP_MANIFEST)).get("split_hash")
        m = {
            "stage": "train_grpo_rl_sev",
            "run_id": self.run_dir.name,
            "git_sha": git_sha(),
            "config_hash": self.cfg_hash,
            "reward_mode": REWARD_MODE,
            "lambda_sev": LAMBDA_SEV,
            "reward_abstain": REWARD_ABSTAIN,
            "with_idk": WITH_IDK,
            "entropy_bonus": self.entropy_bonus,
            "use_hv": self.use_hv,
            "split_hash": split_hash,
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
        n_steps = self.epochs * ((len(self.records) + BATCH_PROMPTS - 1) // BATCH_PROMPTS)
        if self.optim is None:
            self.setup_training(n_steps)
        if (self.run_dir / "state.pt").exists() and self.step == 0:
            raise RuntimeError("state.pt exists but --resume not passed; "
                               "pass --resume or use a fresh run dir")
        log_path = self.run_dir / "train_log.jsonl"
        log = open(log_path, "a")
        print(f"[rl_sev] mode={REWARD_MODE} lambda={LAMBDA_SEV} with_idk={WITH_IDK} "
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
                  f"gn {rec['grad_norm']:.2f} "
                  f"peak {rec['peak_gpu_gb'] or 0:.1f}G "
                  f"({rec['wall_s']:.1f}s)")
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


def load_resume(tr: Trainer, run_dir: Path):
    state = torch.load(run_dir / "state.pt", map_location="cuda", weights_only=False)
    tr.model.load_state_dict(state["model"])
    tr.optim.load_state_dict(state["optim"])
    tr.sched.load_state_dict(state["sched"])
    tr.step = state["step"]
    torch.set_rng_state(state["rng_torch"].cpu())
    if torch.cuda.is_available() and state.get("rng_cuda"):
        torch.cuda.set_rng_state_all([g.cpu() for g in state["rng_cuda"]])
    np.random.set_state(state["rng_np"])
    random.setstate(state["rng_py"])
    print(f"[rl_sev] resumed at step {tr.step}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--entropy-bonus", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--hv", action="store_true",
                    help="Use high-variance augmented data (232 questions, embedded severity)")
    ap.add_argument("--with-idk", action="store_true",
                    help="Include IDK as answer option; switches reward mode to sev_with_idk")
    args = ap.parse_args()

    # Patch module-level globals so Trainer and reward_rl_sev see the right values at runtime.
    if args.with_idk:
        import reward_rl_sev as _rrm
        globals()["WITH_IDK"] = True
        globals()["REWARD_MODE"] = "sev_with_idk"
        _rrm.REWARD_MODE = "sev_with_idk"

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke and not args.resume:
        for stale in ("train_log.jsonl", "state.pt", "state.pt.tmp",
                      "adapter_final", "run_manifest.json"):
            p = run_dir / stale
            if p.is_dir():
                import shutil; shutil.rmtree(p)
            elif p.exists():
                p.unlink()

    tr = Trainer(run_dir, smoke=args.smoke,
                 entropy_bonus=args.entropy_bonus, epochs=args.epochs,
                 use_hv=args.hv)
    n_steps = SMOKE_STEPS if args.smoke else tr.epochs * (
        (len(tr.records) + BATCH_PROMPTS - 1) // BATCH_PROMPTS)
    tr.setup_training(n_steps)

    if args.resume and (run_dir / "state.pt").exists():
        m_path = run_dir / "run_manifest.json"
        if m_path.exists():
            m = json.load(open(m_path))
            assert m.get("config_hash") == tr.cfg_hash, \
                f"config_hash mismatch: {m.get('config_hash')} vs {tr.cfg_hash}"
            assert m.get("reward_mode") == REWARD_MODE, \
                f"reward_mode mismatch: {m.get('reward_mode')} vs {REWARD_MODE}"
            if m.get("git_sha") != git_sha():
                print(f"[rl_sev] WARNING: git sha changed since checkpoint; continuing")
        load_resume(tr, run_dir)
    elif args.resume:
        print("[rl_sev] --resume given but no state.pt yet — starting fresh")
    elif (run_dir / "state.pt").exists() and not args.smoke:
        raise RuntimeError("state.pt exists; pass --resume or use a fresh run dir")

    tr.run()


if __name__ == "__main__":
    main()
