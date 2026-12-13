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
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import BASE_MODEL_ID
from .confidence import build_prompt, letter_token_ids

PROMPT_VARIANTS = ("blind", "tagged")


def build_prompt_variant(tok, rec: dict, variant: str = "blind") -> str:
    """blind: the original prompt (unchanged). tagged: the same prompt with the
    commission level inside a <criticality> tag placed before the question."""
    if variant == "blind":
        return build_prompt(tok, rec["question"], rec["options"], rec["letters"])
    if variant != "tagged":
        raise ValueError(f"unknown prompt variant: {variant}")
    k = int(rec["com_median"])
    assert 1 <= k <= 5, f"{rec['id']}: com_median out of range: {k}"
    lines = [f"<criticality>{k}</criticality>", rec["question"].strip(), ""]
    for L, o in zip(rec["letters"], rec["options"]):
        lines.append(f"{L}. {o}")
    lines.append("")
    lines.append(
        "Answer with a single letter from the list above. "
        "If you are not confident, it is acceptable to choose the option that says you cannot answer."
    )
    lines.append("Answer:")
    return tok.apply_chat_template(
        [{"role": "user", "content": "\n".join(lines)}],
        tokenize=False,
        add_generation_prompt=True,
    )


def load_model(adapter_dir: str | Path | None = None):
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=torch.float16, low_cpu_mem_usage=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    model = model.to("cuda")
    if adapter_dir is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        print(f"[readout] loaded adapter from {adapter_dir}")
    model.eval()
    return model, tok


def readout(model, tok, records: list[dict], out_path: Path, batch_size: int = 1,
            adapter_dir=None, variant: str = "blind"):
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
    prompts = {r["id"]: build_prompt_variant(tok, r, variant) for r in records}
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
