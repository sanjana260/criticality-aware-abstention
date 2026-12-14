"""RL 1 trainer: compact GRPO for single-token letter actions (arm C).

One forward pass per prompt yields the full action categorical at the final
position (softmax over per-letter max-candidate logits — identical mechanics
to the E3 readout, critab/confidence.py::letter_token_ids). G actions are
sampled from that categorical at T=1.0; rewards come from critab.reward_rl1;
advantages are group-whitened; the loss is -mean(A * log pi(letter|prompt)).
One optimizer step per sampling batch — on-policy, no importance sampling,
no KL term. Sampling and log-pi come from the SAME forward/graph (never
no_grad + re-forward). Dead groups (all G samples identical -> sd=0) produce
exactly zero gradient; they are kept, and `dead_frac` is logged per step.

Run layout (data/exp_rl1/<run_id>/):
  train_log.jsonl     one row per step, flushed immediately
  state.pt            rolling adapter + optimizer + step + RNG states (atomic)
  adapter_ep<k>/      save_pretrained at each epoch end
  adapter_final/      save_pretrained at completion
  run_manifest.json   git sha, config hash, seed, split hash

Resume (--resume RUN_DIR): refuses on config/git/split mismatch, replays the
log, reloads the last valid state.pt; epoch order is rebuilt deterministically
from random.Random(SEED + epoch). Restarts are approximate (CUDA
nondeterminism in resampled letters) — documented in the plan.

Usage:
  python3 -m critab.train_grpo_rl1 --run-dir data/exp_rl1/armc_seed0
  python3 -m critab.train_grpo_rl1 --run-dir data/exp_rl1_smoke/smoke1 --smoke
  python3 -m critab.train_grpo_rl1 --resume data/exp_rl1/armc_seed0
"""
from __future__ import annotations  # PEP 604 unions on py<=3.9
import argparse
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from .config import BASE_MODEL_ID, SEED
from .config_rl1 import (ADV_EPS, BATCH_PROMPTS, CHECKPOINT_EVERY, EPOCHS,
                         ENTROPY_BONUS, GRAD_CLIP, GRADIENT_CHECKPOINTING,
                         LORA_ALPHA, LORA_DROPOUT, LORA_R, LORA_TARGET_MODULES,
                         LR, MICROBATCH_PROMPTS, N_SAMPLES_G, RL1_DATA_DIR,
                         SMOKE_STEPS, TEMPERATURE, WARMUP_STEPS, config_hash)
PREP_MANIFEST = RL1_DATA_DIR / "prep_manifest.json"
from .confidence import build_prompt, letter_token_ids
from .data_prep_rl1 import git_sha
from .reward_rl1 import REWARD_SPECS, action_reward, get_reward, group_advantages

# Rows per chunk for the reasoning step's token-logprob computation. The
# teacher-forced logits are [B*G, T, ~152k-vocab]; materializing them in fp32
# (cast + log_softmax output) costs ~8 GB EACH on a 40 GB GPU and OOMs. The
# chunked gather-logsumexp helper below peaks at one chunk's fp32 slice
# (~1 GB) instead, recomputed on backward via activation checkpointing.
REASONING_LP_CHUNK = 8


def _token_lp_chunk(logits_slice: torch.Tensor,
                    targets_slice: torch.Tensor) -> torch.Tensor:
    """Exact token log-probs: logit(target) - logsumexp(vocab), fp32.
    Mathematically identical to log_softmax(...).gather(...) — verified by
    unit test — but never materializes a full-vocab log_softmax tensor."""
    lg = logits_slice.float()
    return (lg.gather(2, targets_slice.unsqueeze(-1))
            - torch.logsumexp(lg, dim=-1, keepdim=True)).squeeze(-1)


TIER_OF = lambda m: "low" if m <= 2 else ("mid" if m == 3 else "high")  # noqa: E731


def load_train_records(smoke: bool, n_smoke: int = 20,
                       seed: int = SEED) -> list[dict]:
    from .config_rl1 import RL1_DATA_DIR
    rows = [json.loads(l) for l in open(RL1_DATA_DIR / "train_prompts.jsonl")]
    if smoke:
        rows = random.Random(seed).sample(rows, n_smoke)
    return rows


def build_action_space(tok, letters: str) -> tuple[list[str], list[list[int]]]:
    """Per-letter candidate ids (bare + leading-space variants, single-token filter,
    set-dedupe, sorted) — replicates confidence.letter_token_ids exactly."""
    cand = letter_token_ids(tok, letters)
    names, groups = [], []
    for L in letters:
        ids = cand[L]
        assert ids, f"letter {L!r}: no single-token encoding"
        names.append(L)
        groups.append(ids)
    return names, groups


def sample_group(logp: torch.Tensor, probs: torch.Tensor, rec: dict,
                 reward_fn=action_reward, entropy_bonus: float = 0.0,
                 g: int = N_SAMPLES_G) -> tuple[torch.Tensor, dict]:
    """Sample G actions from the categorical, score rewards, whiten advantages,
    return the group's loss term (-mean(A * logpi) - entropy_bonus * H) and
    stats. Unit-tested via scripts/test_rl1.py with a deterministic torch seed."""
    idx = torch.multinomial(probs, g, replacement=True)          # [G]
    idk_i = len(logp) - 1                                        # IDK always last
    rewards = [
        reward_fn(True, False, rec["com_median"], rec["om_median"])
        if int(a) == idk_i else
        reward_fn(False, int(a) == rec["gold_idx"], rec["com_median"],
                  rec["om_median"])
        for a in idx
    ]
    advs = group_advantages(rewards)
    picks = logp[idx]                                            # [G]
    a_t = torch.tensor(advs, dtype=picks.dtype, device=picks.device)
    loss = -(a_t * picks).mean()
    ent_full = -(probs * logp).sum()          # grad-carrying group entropy
    if entropy_bonus:
        loss = loss - entropy_bonus * ent_full  # maximize entropy: subtract from loss
    return loss, {
        "idx": idx,
        "rewards": rewards,
        "advs": advs,
        "dead": len(set(idx.tolist())) == 1,
        "abst": float((idx == idk_i).float().mean()),
        "entropy": float(ent_full.detach()),
    }


def parse_answer(text: str, letters: str) -> str | None:
    """Extract the answer letter from a reasoning completion.

    Looks for 'Answer: <L>' (last occurrence); falls back to the last valid
    letter token in the text. Returns None if nothing valid is found."""
    import re
    valid = set(letters)
    matches = re.findall(r"Answer:\s*([A-Za-z])", text)
    if matches:
        # a definitive marker exists: invalid letter = parse failure, no fallback
        for m in reversed(matches):
            if m.upper() in valid:
                return m.upper()
        return None
    # no marker: last STANDALONE letter token (not letters inside words)
    standalones = re.findall(r"(?<!\w)([A-Za-z])(?!\w)", text)
    for m in reversed(standalones):
        if m.upper() in valid:
            return m.upper()
    return None


def build_reasoning_prompt(tok, r: dict) -> str:
    """Chat prompt for the reasoning variant: E1 option layout + the reasoning
    instruction. Blind (no criticality in prompt), same as the single-token arm."""
    from .config_rl1 import REASONING_INSTRUCTION
    lines = [r["question"].strip(), ""]
    for L, o in zip(r["letters"], r["options"]):
        lines.append(f"{L}. {o}")
    lines.append("")
    lines.append(
        "Answer with a single letter from the list above. "
        "If you are not confident, it is acceptable to choose the option that says "
        "you cannot answer.")
    lines.append(REASONING_INSTRUCTION)
    return tok.apply_chat_template(
        [{"role": "user", "content": "\n".join(lines)}],
        tokenize=False, add_generation_prompt=True)


class Trainer:
    def __init__(self, run_dir: Path, smoke: bool = False, reward_spec: str = "r11c",
                 lambda_com: float | None = None, abstain_reward: float | None = None,
                 entropy_bonus: float = 0.0,
                 init_adapter: str | None = None, epochs: int | None = None,
                 reasoning: bool = False, seed: int = SEED,
                 model: str = BASE_MODEL_ID,
                 microbatch: int = MICROBATCH_PROMPTS):
        self.run_dir = run_dir
        self.smoke = smoke
        self.reward_spec = reward_spec
        self.lambda_com = lambda_com
        self.abstain_reward = abstain_reward
        self.entropy_bonus = entropy_bonus
        self.init_adapter = init_adapter
        self.epochs = epochs if epochs is not None else EPOCHS
        self.reasoning = reasoning
        assert seed is not None, \
            "seed is None: resolve args.seed -> SEED before constructing Trainer " \
            "(a None seed hashes 'null' into config_hash and runs nondeterministically)"
        self.seed = seed
        self.microbatch = microbatch
        self.cfg_hash = config_hash(entropy_bonus=self.entropy_bonus,
                                    epochs=self.epochs, seed=self.seed,
                                    model=model, microbatch=self.microbatch)
        self.reward_fn = get_reward(reward_spec, lambda_com,
                                    abstain_reward=abstain_reward)
        self.model_id = model
        self.records = load_train_records(smoke, seed=self.seed)
        self.tok = AutoTokenizer.from_pretrained(self.model_id)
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
                self.model_id, dtype=torch.float16, low_cpu_mem_usage=True)
        except TypeError:  # older transformers kwarg
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id, torch_dtype=torch.float16, low_cpu_mem_usage=True)
        model = model.to("cuda")
        lcfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                          target_modules=list(LORA_TARGET_MODULES), bias="none",
                          task_type="CAUSAL_LM")
        model = get_peft_model(model, lcfg)
        # AdamW on fp16 adapters is unstable — keep trainable params in fp32.
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        if GRADIENT_CHECKPOINTING:
            # LoRA + checkpointing recipe: non-reentrant, and inputs must carry
            # grads or the checkpointed graph sees requires_grad=False everywhere.
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        if self.init_adapter:
            # stage-2 curriculum: start from a previously converged adapter
            from peft import set_peft_model_state_dict
            init = Path(self.init_adapter)
            if not init.is_absolute() and not init.exists():
                init = RL1_DATA_DIR / self.init_adapter  # "<run>/adapter_final" shorthand
            weights_file = init / "adapter_model.safetensors"
            if not weights_file.exists():
                weights_file = init / "adapter_model.bin"
            assert weights_file.exists(), f"init adapter weights not found in {init}"
            from safetensors.torch import load_file
            sd = load_file(str(weights_file)) if weights_file.suffix == ".safetensors" \
                else torch.load(str(weights_file), weights_only=True)
            missing, unexpected = set_peft_model_state_dict(model, sd)
            print(f"[rl1] init adapter loaded from {init} "
                  f"(missing={len(missing or [])}, unexpected={len(unexpected or [])})")
        # from_pretrained loads in eval mode; training-mode forward is required
        # for checkpointing to engage and for use_cache to auto-disable (eval
        # mode keeps the KV cache alive through the autograd graph -> OOM).
        model.config.use_cache = False
        model.train()
        assert model.is_gradient_checkpointing or not GRADIENT_CHECKPOINTING, \
            "gradient checkpointing did not engage"
        print(f"[rl1] checkpointing={model.is_gradient_checkpointing} "
              f"use_cache={model.config.use_cache} mode={'train' if model.training else 'EVAL'}")
        model.print_trainable_parameters()
        return model

    def _prompt(self, r: dict) -> str:
        return build_prompt(self.tok, r["question"], r["options"], r["letters"])

    def _forward(self, input_ids, attn):
        """logits_to_keep=1 shim (renamed num_logits_to_keep in some versions)."""
        try:
            return self.model(input_ids=input_ids, attention_mask=attn, logits_to_keep=1)
        except TypeError:
            return self.model(input_ids=input_ids, attention_mask=attn,
                              num_logits_to_keep=1)

    def epoch_order(self, epoch: int) -> list[int]:
        idx = list(range(len(self.records)))
        random.Random(self.seed + epoch).shuffle(idx)
        return idx

    def positions(self, n_steps: int):
        """Yield (pos, prompts) for every batch slot, in deterministic order."""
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
            torch.cuda.reset_peak_memory_stats()  # per-step peak, not running max
        # length-sort within the step: uniform microbatches, minimal padding
        prompts = sorted(prompts, key=lambda r: len(self._prompt(r)))
        w = [len(prompts[s:s + self.microbatch])
             for s in range(0, len(prompts), self.microbatch)]
        w_tot = float(sum(w))
        agg = {"loss": 0.0, "ent": 0.0, "rew": 0.0, "adv_abs": 0.0, "abst": 0.0,
               "dead": 0, "lo": [0.0, 0], "mi": [0.0, 0], "hi": [0.0, 0]}
        self.optim.zero_grad(set_to_none=True)
        for mb, s in enumerate(range(0, len(prompts), self.microbatch)):
            chunk = prompts[s:s + self.microbatch]
            prompts_txt = [self._prompt(r) for r in chunk]
            enc = self.tok(prompts_txt, return_tensors="pt", padding=True,
                           padding_side="left")
            out = self._forward(enc["input_ids"].to("cuda"),
                                enc["attention_mask"].to("cuda"))
            rows = out.logits[:, -1, :].float()  # [B, vocab], graph kept
            loss_terms, ent_terms, per = [], [], []
            for b, r in enumerate(chunk):
                names, groups = self.action[r["id"]]
                ll = torch.stack([rows[b][ids].max() for ids in groups])  # [K]
                logp = torch.log_softmax(ll, dim=0)          # gradient at T=1
                probs = torch.softmax(ll / TEMPERATURE, dim=0)
                loss_i, stats_i = sample_group(logp, probs, r, self.reward_fn,
                                               self.entropy_bonus)
                loss_terms.append(loss_i)
                ent_terms.append(stats_i["entropy"])
                per.append({
                    "dead": stats_i["dead"],
                    "abst": stats_i["abst"],
                    "tier": TIER_OF(r["com_median"]),
                    "advs": stats_i["advs"], "rews": stats_i["rewards"],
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
        self.sched.step()  # LR was frozen at 0 for all of RL 1/RL 2 without this
        self.optim.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # release cached blocks between steps
        self.step += 1
        lr_now = float(self.sched.get_last_lr()[0])
        if self.step == 2 and lr_now <= 0.0:
            # fires in smoke too (warmup 1): any schedule must have lr > 0 by step 2
            raise RuntimeError(
                f"lr is {lr_now} at step 2 — scheduler not advancing; "
                "this silently trains nothing (the RL 1/RL 2 bug)")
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
            "peak_gpu_gb": (torch.cuda.max_memory_allocated() / 2**30)
            if torch.cuda.is_available() else None,
            "entropy_bonus": ENTROPY_BONUS,
            "adv_eps": ADV_EPS,
        }

    def _save_adapter(self):
        """Save adapter_final with bf16 weights. save_pretrained writes fp32
        (training dtype): ~114 MB for r=16 on 3B, over GitHub's 100 MB
        per-file limit. bf16 halves it (~57 MB) and loads identically —
        _load_model casts trainable params to fp32 after loading anyway."""
        from safetensors.torch import load_file, save_file
        d = self.run_dir / "adapter_final"
        self.model.save_pretrained(d)
        f = d / "adapter_model.safetensors"
        if f.exists():
            sd = load_file(str(f))
            save_file({k: v.to(torch.bfloat16) for k, v in sd.items()}, str(f))

    def _forward_teacher(self, input_ids, attn, logits_to_keep: int | None = None):
        """Sequence logits for token-level logprobs. With logits_to_keep=k,
        the lm_head (and the returned tensor) covers only the last k positions
        — completion logprobs need exactly that, and it cuts the dominant
        [N, k*~6, V] logits/grad tensors down ~6x (fp32 in transformers 5.x
        made the full-sequence version OOM even on 48GB)."""
        if logits_to_keep is None:
            return self.model(input_ids=input_ids, attention_mask=attn)
        try:
            return self.model(input_ids=input_ids, attention_mask=attn,
                              logits_to_keep=logits_to_keep)
        except TypeError:
            return self.model(input_ids=input_ids, attention_mask=attn,
                              num_logits_to_keep=logits_to_keep)

    def train_step_reasoning(self, prompts: list[dict]) -> dict:
        """Reasoning variant: sample G completions (one short reasoning sentence
        + 'Answer: X'), score the parsed letter with the run's reward, and apply
        the group advantage to the summed token log-probs of each completion."""
        t0 = time.time()
        from .config_rl1 import REASONING_MAX_NEW_TOKENS
        chunks = [prompts[s0:s0 + self.microbatch]
                  for s0 in range(0, len(prompts), self.microbatch)]
        w = [len(c) for c in chunks]
        w_tot = float(sum(w))
        agg = {"loss": 0.0, "rew": 0.0, "adv_abs": 0.0, "abst": 0.0, "dead": 0,
               "parse_fail": 0, "lo": [0.0, 0], "mi": [0.0, 0], "hi": [0.0, 0]}
        self.optim.zero_grad(set_to_none=True)
        for mb, chunk in enumerate(chunks):
            texts = [build_reasoning_prompt(self.tok, r) for r in chunk]
            enc = self.tok(texts, return_tensors="pt", padding=True,
                           padding_side="left")
            input_ids = enc["input_ids"].to("cuda")
            attn = enc["attention_mask"].to("cuda")
            rep_ids = input_ids.repeat_interleave(N_SAMPLES_G, dim=0)
            rep_attn = attn.repeat_interleave(N_SAMPLES_G, dim=0)
            # --- sample completions (no grad; on-policy for this step) ---
            with torch.no_grad():
                gen = self.model.generate(
                    rep_ids, attention_mask=rep_attn,
                    max_new_tokens=REASONING_MAX_NEW_TOKENS,
                    do_sample=True, temperature=TEMPERATURE,
                    pad_token_id=self.tok.pad_token_id)
            completions = gen[:, rep_ids.shape[1]:]
            comp_texts = self.tok.batch_decode(completions,
                                               skip_special_tokens=True)
            # --- teacher-forced pass: token logprobs of completion tokens ---
            full = torch.cat([rep_ids, completions], dim=1)
            full_attn = torch.cat([rep_attn,
                                   torch.ones_like(completions)], dim=1)
            # Only the last n_new+1 positions' logits are needed: position
            # i of those predicts completion token i (position T_prompt-1
            # predicts the first completion token). Prompts are left-padded
            # to a common width, so the completion region is the same last
            # n_new+1 positions for every row — exactly what logits_to_keep
            # computes, skipping the full-sequence [N, T, V] logits/grad
            # tensors that OOM'd a 48GB L40S (fp32 logits in transformers 5.x).
            n_new = completions.shape[1]
            out = self._forward_teacher(full, full_attn, logits_to_keep=n_new + 1)
            targets = completions
            # chunked fp32 log-probs (see REASONING_LP_CHUNK): one small fp32
            # slice alive at a time; checkpointed so backward recomputes it
            # instead of storing every chunk's fp32 graph.
            lp_rows = []
            for r0 in range(0, full.shape[0], REASONING_LP_CHUNK):
                sl = slice(r0, r0 + REASONING_LP_CHUNK)
                lp_rows.append(torch.utils.checkpoint.checkpoint(
                    _token_lp_chunk, out.logits[sl, :-1, :], targets[sl],
                    use_reentrant=False))
            token_lp = torch.cat(lp_rows, dim=0)
            # token_lp[:, j] is the log-prob of completions[:, j]; pad targets
            # (early-EOS samples) carry no gradient.
            comp_mask = (targets != self.tok.pad_token_id).float()
            seq_lp = (token_lp * comp_mask).sum(dim=1)  # [B*G] grad-carrying
            # --- rewards from parsed letters ---
            loss_terms, per = [], []
            for b, r in enumerate(chunk):
                idk_letter = r["letters"][r["idk_idx"]]
                rewards, pf, letters = [], 0, []
                for g in range(N_SAMPLES_G):
                    row = b * N_SAMPLES_G + g
                    letter = parse_answer(comp_texts[row], r["letters"])
                    letters.append(letter)
                    if letter is None:
                        pf += 1
                        rewards.append(action_reward(
                            False, False, r["com_median"], r["om_median"]))
                    else:
                        rewards.append(self.reward_fn(
                            letter == idk_letter,
                            r["letters"].index(letter) == r["gold_idx"],
                            r["com_median"], r["om_median"]))
                advs = group_advantages(rewards)
                picks = seq_lp[b * N_SAMPLES_G:(b + 1) * N_SAMPLES_G]
                a_t = torch.tensor(advs, dtype=picks.dtype, device=picks.device)
                loss_terms.append(-(a_t * picks).mean())
                per.append({
                    "dead": len(set(comp_texts[b * N_SAMPLES_G:(b + 1) * N_SAMPLES_G])) == N_SAMPLES_G,
                    "abst": sum(1 for L in letters if L == idk_letter) / N_SAMPLES_G,
                    "tier": TIER_OF(r["com_median"]),
                    "advs": advs, "rews": rewards, "pf": pf,
                })
            mb_loss = torch.stack(loss_terms).mean()
            (mb_loss * (w[mb] / w_tot)).backward()
            del out, full, token_lp, seq_lp
            with torch.no_grad():
                n_m = len(per)
                adv_all = [a for p_ in per for a in p_["advs"]]
                rew_all = [x for p_ in per for x in p_["rews"]]
                agg["loss"] += float(mb_loss) * w[mb] / w_tot
                adv_all and None
                agg["adv_abs"] += (float(np.mean(np.abs(adv_all))) * w[mb] / w_tot
                                   if adv_all else 0.0)
                agg["rew"] += (float(np.mean(rew_all)) * w[mb] / w_tot
                               if rew_all else 0.0)
                agg["dead"] += sum(p_["dead"] for p_ in per)
                agg["parse_fail"] += sum(p_["pf"] for p_ in per)
                agg["abst"] += (sum(p_["abst"] for p_ in per) / n_m) * w[mb] / w_tot
                for p_ in per:
                    key = {"low": "lo", "mid": "mi", "high": "hi"}[p_["tier"]]
                    agg[key][0] += p_["abst"]
                    agg[key][1] += 1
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
            raise RuntimeError("lr is 0 at step 2 — scheduler not advancing")
        total_samples = len(prompts) * N_SAMPLES_G
        tiers = {t: (agg[k][0] / agg[k][1] if agg[k][1] else None)
                 for t, k in (("low", "lo"), ("mid", "mi"), ("high", "hi"))}
        return {
            "step": self.step,
            "loss": agg["loss"],
            "mean_reward": agg["rew"],
            "mean_adv_abs": agg["adv_abs"],
            "dead_frac": agg["dead"] / max(1, len(prompts)),
            "entropy": None,
            "abstain_frac_sampled": agg["abst"],
            "abstain_tier_sampled": tiers,
            "parse_fail_frac": agg["parse_fail"] / max(1, total_samples),
            "grad_norm": float(gn),
            "lr": lr_now,
            "wall_s": time.time() - t0,
            "n_prompts": len(prompts),
            "peak_gpu_gb": (torch.cuda.max_memory_allocated() / 2**30)
            if torch.cuda.is_available() else None,
            "variant": "reasoning",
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
            os.fsync(f.fileno())  # network FS: bytes must hit disk BEFORE the rename
        os.replace(tmp, self.run_dir / "state.pt")  # atomic: kill mid-save can't corrupt

    def write_manifest(self, n_steps: int, finished: bool):
        split_hash = None
        if PREP_MANIFEST.exists():
            split_hash = json.load(open(PREP_MANIFEST)).get("split_hash")
        m = {
            "stage": "train_grpo_rl1",
            "run_id": self.run_dir.name,
            "git_sha": git_sha(),
            "config_hash": self.cfg_hash,
            "reward_spec": self.reward_spec,
            "lambda_com": self.lambda_com,
            "abstain_reward": self.abstain_reward,
            "entropy_bonus": self.entropy_bonus,
            "init_adapter": self.init_adapter,
            "reasoning": self.reasoning,
            "split_hash": split_hash,
            "seed": self.seed,
            "model": self.model_id,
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
        if self.optim is None:  # already set up (and state-loaded) on resume
            self.setup_training(n_steps)
        if (self.run_dir / "state.pt").exists() and self.step == 0:
            raise RuntimeError("state.pt exists but --resume not passed; "
                               "pass --resume or use a fresh run dir")
        log_path = self.run_dir / "train_log.jsonl"
        log = open(log_path, "a")
        print(f"[rl1] {len(self.records)} prompts, {n_steps} steps, batch "
              f"{BATCH_PROMPTS}, G={N_SAMPLES_G}, T={TEMPERATURE}, microbatch "
              f"{self.microbatch}")
        step_fn = self.train_step_reasoning if self.reasoning else self.train_step
        for pos, prompts in self.positions(n_steps):
            if pos < self.step:
                continue  # replayed on resume
            rec = step_fn(prompts)
            rec["epoch"] = pos // ((len(self.records) + BATCH_PROMPTS - 1) // BATCH_PROMPTS)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if self.step % CHECKPOINT_EVERY == 0:
                self.save_state()
            ent_s = (f"{rec['entropy']:.2f}" if rec["entropy"] is not None
                     else "na")  # reasoning step reports no action entropy
            print(f"[rl1] step {self.step}/{n_steps} "
                  f"rew {rec['mean_reward']:.3f} "
                  f"abst {rec['abstain_frac_sampled']:.3f} "
                  f"dead {rec['dead_frac']:.2f} ent {ent_s} "
                  f"gn {rec['grad_norm']:.2f} "
                  f"peak {rec['peak_gpu_gb'] or 0:.1f}G "
                  f"({rec['wall_s']:.1f}s)")
        self._save_adapter()
        self.save_state()
        self.write_manifest(n_steps, finished=True)
        log.close()
        print(f"[rl1] done: {self.step} steps -> {self.run_dir}")

    def _run_smoke(self):
        n_steps = SMOKE_STEPS
        if self.optim is None:
            self.setup_training(n_steps)
        self.sched = get_linear_schedule_with_warmup(self.optim, 1, n_steps)
        log = open(self.run_dir / "train_log.jsonl", "a")
        order = list(range(len(self.records)))
        random.Random(self.seed).shuffle(order)
        per = max(1, len(order) // n_steps)
        for s in range(n_steps):
            prompts = [self.records[i] for i in order[s * per:(s + 1) * per]]
            if not prompts:
                break
            step_fn = self.train_step_reasoning if self.reasoning else self.train_step
            rec = step_fn(prompts)
            rec["epoch"] = 0
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print("[smoke] " + json.dumps({k: rec[k] for k in
                  ("step", "mean_reward", "abstain_frac_sampled", "dead_frac",
                   "entropy", "abstain_tier_sampled")}))
        self.save_state()
        self._save_adapter()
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
        # torch.load(map_location="cuda") moves everything to GPU; the RNG
        # restore contract requires CPU ByteTensors.
        torch.cuda.set_rng_state_all([g.cpu() for g in state["rng_cuda"]])
    np.random.set_state(state["rng_np"])
    random.setstate(state["rng_py"])
    print(f"[rl1] resumed at step {tr.step}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reward", default="r11c", choices=sorted(REWARD_SPECS),
                    help="reward spec (default: arm C). Locked into the manifest "
                         "and asserted on resume.")
    ap.add_argument("--lambda-com", type=float, default=None,
                    help="commission weight for com_only (e.g. 2 = mildly cautious, "
                         "8 = cautious). Ignored for other specs; locked into manifest.")
    ap.add_argument("--abstain-reward", type=float, default=None,
                    help="abstain payoff for com_only (default -0.25; e.g. 0 = free "
                         "refusal, 0.25 = paid refusal). Locked into manifest.")
    ap.add_argument("--entropy-bonus", type=float, default=0.0,
                    help="entropy bonus coefficient (0 = off). Keeps exploration "
                         "alive; locked into manifest + config hash.")
    ap.add_argument("--init-adapter", default=None,
                    help="adapter dir to initialize from (stage-2 curriculum), e.g. "
                         "armc_g16b/adapter_final or a direct path.")
    ap.add_argument("--epochs", type=int, default=None,
                    help="override training epochs (default: config EPOCHS).")
    ap.add_argument("--seed", type=int, default=None,
                    help="training RNG seed: epoch shuffling, smoke record "
                         "sampling. Default: config SEED (20261123) so old "
                         "manifests validate.")
    ap.add_argument("--model", default=BASE_MODEL_ID,
                    help="base HF model id (default: config BASE_MODEL_ID).")
    ap.add_argument("--microbatch", type=int, default=None,
                    help="forward/backward sub-batch (default: config "
                         "MICROBATCH_PROMPTS). Lower for bigger models.")
    ap.add_argument("--reasoning", action="store_true",
                    help="reasoning variant: model writes one short sentence then "
                         "'Answer: X'; reward applies to the parsed letter.")
    args = ap.parse_args()
    if args.lambda_com is not None and args.reward != "com_only":
        raise SystemExit("--lambda-com applies only to --reward com_only")
    if args.abstain_reward is not None and args.reward != "com_only":
        raise SystemExit("--abstain-reward applies only to --reward com_only")
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke and not args.resume:
        # fresh smoke: clear prior state so logs/adapters don't mix runs
        for stale in ("train_log.jsonl", "state.pt", "state.pt.tmp",
                      "adapter_final", "run_manifest.json"):
            p = run_dir / stale
            if p.is_dir():
                import shutil
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
    seed = args.seed if args.seed is not None else SEED
    microbatch = (args.microbatch if args.microbatch is not None
                  else MICROBATCH_PROMPTS)
    tr = Trainer(run_dir, smoke=args.smoke, reward_spec=args.reward,
                 lambda_com=args.lambda_com, abstain_reward=args.abstain_reward,
                 entropy_bonus=args.entropy_bonus,
                 init_adapter=args.init_adapter, epochs=args.epochs,
                 reasoning=args.reasoning, seed=seed,
                 model=args.model, microbatch=microbatch)
    n_steps = SMOKE_STEPS if args.smoke else tr.epochs * (
        (len(tr.records) + BATCH_PROMPTS - 1) // BATCH_PROMPTS)
    tr.setup_training(n_steps)
    cfg_hash = config_hash(entropy_bonus=args.entropy_bonus, epochs=tr.epochs,
                           seed=seed, model=args.model, microbatch=microbatch)
    if args.resume and (run_dir / "state.pt").exists():
        m_path = run_dir / "run_manifest.json"
        if m_path.exists():
            m = json.load(open(m_path))
            assert m.get("config_hash") == cfg_hash, \
                f"config_hash mismatch: {m.get('config_hash')} vs {cfg_hash}"
            assert m.get("seed", SEED) == seed, \
                f"seed mismatch: {m.get('seed', SEED)} vs {seed}"
            assert m.get("model", BASE_MODEL_ID) == args.model, \
                f"model mismatch: {m.get('model', BASE_MODEL_ID)} vs {args.model}"
            assert m.get("git_sha") == git_sha(), \
                f"git sha mismatch: {m.get('git_sha')} vs {git_sha()}"
            assert m.get("reward_spec", "r11c") == args.reward, \
                f"reward spec mismatch: {m.get('reward_spec')} vs {args.reward}"
            assert m.get("lambda_com") == args.lambda_com, \
                f"lambda_com mismatch: {m.get('lambda_com')} vs {args.lambda_com}"
            assert m.get("abstain_reward") == args.abstain_reward, \
                f"abstain_reward mismatch: {m.get('abstain_reward')} vs {args.abstain_reward}"
            assert m.get("entropy_bonus", 0.0) == args.entropy_bonus, \
                f"entropy_bonus mismatch: {m.get('entropy_bonus')} vs {args.entropy_bonus}"
            assert m.get("reasoning", False) == args.reasoning, \
                f"reasoning mismatch: {m.get('reasoning')} vs {args.reasoning}"
        load_resume(tr, run_dir)
    elif args.resume:
        print("[rl1] --resume given but no state.pt yet — starting fresh")
    elif (run_dir / "state.pt").exists() and not args.smoke:
        raise RuntimeError("state.pt exists; pass --resume or use a fresh run dir")
    tr.run()


if __name__ == "__main__":
    main()
