"""Letter-probability readout on CUDA for RL 1 (base or LoRA-adapter model).

Row schema matches critab.confidence / confidence_v2 exactly (letter_probs,
letter_logits, chosen_letter, chosen_idx, chosen_is_idk, substantive_*,
confidence_raw, confidence_sub_raw, correct, substantive_correct) so parity
against data/inf/with_idk/confidence_v2.jsonl is a direct diff.

Differences from confidence.run_pool (deliberate):
  - device "cuda", fp16 (parity: fp16 CUDA vs fp16 MPS artifacts)
  - optional LoRA adapter loading (PeftModel); eval reads adapter_final
  - batch_size=1 mode for the parity gate (kills padding/kernel variance)
  - no hidden states (not needed)

No isotonic calibration anywhere downstream: calib is RL training data now
(leakage); raw probabilities only.
"""
from __future__ import annotations  # PEP 604 unions on py<=3.9
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import BASE_MODEL_ID
from .confidence import build_prompt, letter_token_ids


def readout_reasoning(model, tok, records: list[dict], out_path: Path,
                      max_new_tokens: int = 48, batch_size: int = 8,
                      adapter_dir=None):
    """Greedy generation readout for the reasoning variant. For each question:
    generate the completion greedily, parse the answer letter, then read letter
    probabilities at a forced 'Answer:' position (for p_idk analyses).
    Emits the standard row schema so evaluate_rl1 works unchanged."""
    from .confidence import letter_token_ids
    from .train_grpo_rl1 import build_reasoning_prompt, parse_answer
    done = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                done.add(json.loads(line)["id"])
            except json.JSONDecodeError:
                break
    todo = [r for r in records if r["id"] not in done]
    cand = {r["id"]: letter_token_ids(tok, r["letters"]) for r in records}
    f = open(out_path, "a")
    t0 = time.time()
    for s0 in range(0, len(todo), batch_size):
        chunk = todo[s0:s0 + batch_size]
        texts = [build_reasoning_prompt(tok, r) for r in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, padding_side="left")
        input_ids = enc["input_ids"].to("cuda")
        attn = enc["attention_mask"].to("cuda")
        with torch.no_grad():
            gen = model.generate(input_ids, attention_mask=attn,
                                 max_new_tokens=max_new_tokens,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        completions = gen[:, input_ids.shape[1]:]
        comp_texts = tok.batch_decode(completions, skip_special_tokens=True)
        # forced 'Answer:' position -> letter probabilities
        nl = tok.encode("\n", add_special_tokens=False)
        ans_prefix = tok.encode("Answer:", add_special_tokens=False)
        suffix = torch.tensor(nl + ans_prefix, device="cuda").unsqueeze(0).repeat(
            len(chunk), 1)
        full = torch.cat([input_ids, completions, suffix], dim=1)
        fattn = torch.ones_like(full)
        with torch.no_grad():
            out = model(input_ids=full, attention_mask=fattn)
        last_logits = out.logits[:, -1, :].float()
        for b, r in enumerate(chunk):
            letter_probs, flat = {}, []
            for L in r["letters"]:
                ids = cand[r["id"]][L]
                v = max(float(last_logits[b][i]) for i in ids)
                letter_probs[L] = v
                flat.append(v)
            t = torch.softmax(torch.tensor(flat), dim=0)
            probs = {L: float(t[i]) for i, L in enumerate(r["letters"])}
            parsed = parse_answer(comp_texts[b], r["letters"]) or r["letters"][-1]
            idk_idx = r["idk_idx"]
            sub_letters = [L for i, L in enumerate(r["letters"]) if i != idk_idx]
            sub_L = max(sub_letters, key=lambda L: probs[L])
            sub_idx = r["letters"].index(sub_L)
            chosen_idx = r["letters"].index(parsed)
            f.write(json.dumps({
                "id": r["id"],
                "generated_text": comp_texts[b],
                "letter_probs": probs,
                "letter_logits": letter_probs,
                "chosen_letter": parsed,
                "chosen_idx": chosen_idx,
                "chosen_is_idk": chosen_idx == idk_idx,
                "substantive_letter": sub_L,
                "substantive_idx": sub_idx,
                "confidence_raw": probs[parsed],
                "confidence_sub_raw": probs[sub_L],
                "correct": chosen_idx == r["gold_idx"],
                "substantive_correct": sub_idx == r["gold_idx"],
            }) + "\n")
        f.flush()
        print(f"[gen-readout] {s0 + len(chunk)}/{len(todo)}")
    f.close()
    print(f"[gen-readout] wrote -> {out_path}")


def load_model(adapter_dir: str | Path | None = None,
               model_id: str = BASE_MODEL_ID):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.float16, low_cpu_mem_usage=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    model = model.to("cuda")
    if adapter_dir is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        print(f"[readout] loaded adapter from {adapter_dir}")
    model.eval()
    return model, tok


def readout(model, tok, records: list[dict], out_path: Path, batch_size: int = 1,
            adapter_dir=None):
    """Greedy letter probs per record; append-JSONL, resumable by id."""
    done = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                done.add(json.loads(line)["id"])
            except json.JSONDecodeError:
                break
    todo = [r for r in records if r["id"] not in done]
    cand = {r["id"]: letter_token_ids(tok, r["letters"]) for r in records}
    for r in records:
        for L in r["letters"]:
            assert cand[r["id"]][L], f"{r['id']}: letter {L} has no candidate ids"
    prompts = {r["id"]: build_prompt(tok, r["question"], r["options"], r["letters"])
               for r in records}
    order = sorted([r["id"] for r in todo], key=lambda q: len(prompts[q]))
    by_id = {r["id"]: r for r in records}
    f = open(out_path, "a")
    t0 = time.time()
    n0 = len(done)
    for s in range(0, len(order), batch_size):
        chunk = order[s:s + batch_size]
        enc = tok([prompts[q] for q in chunk], return_tensors="pt", padding=True,
                  padding_side="left")
        with torch.no_grad():
            out = model(input_ids=enc["input_ids"].to("cuda"),
                        attention_mask=enc["attention_mask"].to("cuda"))
        logits = out.logits[:, -1, :].float()
        for b, q in enumerate(chunk):
            r = by_id[q]
            letter_logits, flat = {}, []
            for L in r["letters"]:
                ids = cand[q][L]
                v = max(float(logits[b][i]) for i in ids)
                letter_logits[L] = v
                flat.append(v)
            t = torch.softmax(torch.tensor(flat), dim=0)
            letter_probs = {L: float(t[i]) for i, L in enumerate(r["letters"])}
            chosen_L = max(letter_probs, key=letter_probs.get)
            chosen_idx = r["letters"].index(chosen_L)
            idk_idx = r["idk_idx"]
            sub_letters = [L for i, L in enumerate(r["letters"]) if i != idk_idx]
            sub_L = max(sub_letters, key=lambda L: letter_probs[L])
            sub_idx = r["letters"].index(sub_L)
            f.write(json.dumps({
                "id": q,
                "letter_probs": letter_probs,
                "letter_logits": letter_logits,
                "chosen_letter": chosen_L,
                "chosen_idx": chosen_idx,
                "chosen_is_idk": chosen_idx == idk_idx,
                "substantive_letter": sub_L,
                "substantive_idx": sub_idx,
                "confidence_raw": letter_probs[chosen_L],
                "confidence_sub_raw": letter_probs[sub_L],
                "correct": chosen_idx == r["gold_idx"],
                "substantive_correct": sub_idx == r["gold_idx"],
            }) + "\n")
        f.flush()
        if (s // batch_size) % 20 == 0:
            n = n0 + s + len(chunk)
            rate = (n - n0) / max(1e-9, time.time() - t0)
            print(f"[readout] {n - n0}/{len(order)} | {rate:.1f} q/s")
    f.close()
    print(f"[readout] wrote {len(order)} rows -> {out_path}")
