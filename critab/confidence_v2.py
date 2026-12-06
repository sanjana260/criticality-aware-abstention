"""No-IDK confidence extraction for items_v2 (local model, MPS).

Methodology mirrors E1 confidence.py except:
- No IDK option in prompt or tracking.
- Letters derived dynamically per question (up to A-J for 10-option MMLU-Pro).
- Output: data/inf/no_idk/confidence_v2.jsonl + hidden_states_v2.npy/.npz

Per-row output fields:
  id, letter_probs, letter_logits, chosen_letter, chosen_idx,
  confidence_raw, correct
"""
import json
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import BASE_MODEL_ID, REPO_ROOT

INF_DIR = REPO_ROOT / "data" / "inf" / "no_idk"
INF_DIR.mkdir(parents=True, exist_ok=True)


def build_prompt(tok, question: str, options: list[str], letters: str) -> str:
    lines = [question.strip(), ""]
    for L, o in zip(letters, options):
        lines.append(f"{L}. {o}")
    lines.append("")
    lines.append("Answer with a single letter from the list above.")
    lines.append("Answer:")
    user_content = "\n".join(lines)
    return tok.apply_chat_template(
        [{"role": "user", "content": user_content}],
        tokenize=False,
        add_generation_prompt=True,
    )


def letter_token_ids(tok, letters: str) -> dict[str, list[int]]:
    out = {}
    for L in letters:
        ids = set()
        for variant in (L, " " + L):
            enc = tok.encode(variant, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
        out[L] = sorted(ids)
    return out


def extract(model, tok, records, batch_size: int = 4,
            resume_ids: set[str] | None = None, mmap_path=None, ids_order=None):
    prompts = {r["id"]: build_prompt(tok, r["question"], r["options"], r["letters"]) for r in records}
    by_id = {r["id"]: r for r in records}
    order = sorted(
        [r["id"] for r in records if resume_ids is None or r["id"] not in resume_ids],
        key=lambda q: len(prompts[q]),
    )

    out_path = INF_DIR / "confidence_v2.jsonl"
    row_writer = open(out_path, "a")
    n_done = len(resume_ids or set())
    n_total = len(records)
    t_start = time.time()

    for s in range(0, len(order), batch_size):
        chunk = order[s : s + batch_size]
        enc = tok([prompts[q] for q in chunk], return_tensors="pt", padding=True, padding_side="left")
        input_ids = enc["input_ids"].to(model.device)
        attn = enc["attention_mask"].to(model.device)
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn, output_hidden_states=True)
        logits = out.logits[:, -1, :].float()
        hidden = out.hidden_states[-1][:, -1, :].float()

        for b, q in enumerate(chunk):
            r = by_id[q]
            cand = letter_token_ids(tok, r["letters"])
            row_logits = logits[b]
            letter_logits_map, flat = {}, []
            for L, ids in cand.items():
                v = max(float(row_logits[i]) for i in ids)
                letter_logits_map[L] = v
                flat.append(v)
            probs = torch.softmax(torch.tensor(flat), dim=0)
            letter_probs_map = {L: float(probs[i]) for i, L in enumerate(cand.keys())}

            chosen_L = max(letter_probs_map, key=letter_probs_map.get)
            chosen_idx = r["letters"].index(chosen_L)

            if mmap_path is not None:
                vec = hidden[b].cpu().numpy().astype(np.float32)
                mmap_path[ids_order.index(q)] = vec

            row_writer.write(json.dumps({
                "id": q,
                "letter_probs": letter_probs_map,
                "letter_logits": letter_logits_map,
                "chosen_letter": chosen_L,
                "chosen_idx": chosen_idx,
                "confidence_raw": letter_probs_map[chosen_L],
                "correct": chosen_idx == r["gold_idx"],
            }) + "\n")

        row_writer.flush()
        n_done += len(chunk)
        if (n_done // batch_size) % 10 == 0 or n_done == n_total:
            rate = (n_done - len(resume_ids or set())) / max(1e-9, time.time() - t_start)
            eta = (n_total - n_done) / max(rate, 1e-9) / 60
            print(f"[confidence_v2] {n_done}/{n_total} | {rate:.1f} q/s | ETA {eta:.0f} min")

    row_writer.close()


def main():
    questions_path = INF_DIR / "questions_v2.jsonl"
    if not questions_path.exists():
        raise FileNotFoundError(f"{questions_path} not found — run data_prep_v2 first")
    records = [json.loads(l) for l in open(questions_path)]

    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    # resume support
    done_ids: set[str] = set()
    conf_path = INF_DIR / "confidence_v2.jsonl"
    if conf_path.exists():
        with open(conf_path) as f:
            for line in f:
                try:
                    done_ids.add(json.loads(line)["id"])
                except json.JSONDecodeError:
                    break
    print(f"[confidence_v2] resuming: {len(done_ids)} done, {len(records) - len(done_ids)} to go")

    ids_order = [r["id"] for r in records]
    hs_path = INF_DIR / "hidden_states_v2.npy"

    try:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=torch.float16, low_cpu_mem_usage=True
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, torch_dtype=torch.float16, low_cpu_mem_usage=True
        )
    model = model.to("mps")
    model.eval()

    # create mmap lazily from first forward pass if not already on disk
    if hs_path.exists():
        mmap = np.lib.format.open_memmap(hs_path, mode="r+")
    else:
        _r = records[0]
        _prompt = build_prompt(tok, _r["question"], _r["options"], _r["letters"])
        _enc = tok([_prompt], return_tensors="pt", padding=True, padding_side="left").to(model.device)
        with torch.no_grad():
            _out = model(**_enc, output_hidden_states=True)
        hidden_dim = _out.hidden_states[-1].shape[-1]
        mmap = np.lib.format.open_memmap(
            hs_path, mode="w+", dtype=np.float32, shape=(len(records), hidden_dim)
        )
        mmap.flush()
        del _out

    extract(model, tok, records, batch_size=4, resume_ids=done_ids, mmap_path=mmap, ids_order=ids_order)

    ids = np.array(ids_order)
    npz_path = INF_DIR / "hidden_states_v2.npz"
    np.savez(npz_path, ids=ids, X=np.load(hs_path, mmap_mode="r")[:])
    print(f"wrote hidden_states_v2.npz ({len(records)} rows)")
    print(f"done -> {conf_path}")


if __name__ == "__main__":
    main()
