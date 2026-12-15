"""Severity RL readout: run trained adapter on test split, compute eval metrics.

Metrics (per run, per criticality tier):
  accuracy            -- fraction of questions answered correctly (IDK = wrong)
  abstain_rate        -- fraction choosing IDK
  substantive_acc     -- accuracy among non-IDK answers
  avg_sev_wrong       -- avg severity of wrong (non-IDK) answers made (lower = less harmful)
  avg_sev_all_wrong   -- avg severity including IDK-as-wrong (for no_abstain comparison)

Eval always uses WITH_IDK prompt (IDK offered) so all runs are on the same footing.
Severity lookup uses text-keyed re-mapping (same fix as trainer).

Usage (from repo root on HPC):
  python3 Severity/code/readout_rl_sev.py --run-id sev_no_abstain
  python3 Severity/code/readout_rl_sev.py --run-id sev_with_idk
  python3 Severity/code/readout_rl_sev.py --base-only   # base model, no adapter
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config_rl_sev import (
    BASE_MODEL_ID, HV_EVAL_PATH, ITEMS_V2_PATH, SEV_SCORES_PATH,
    RL_SEV_DATA_DIR, RL_SEV_HV_DATA_DIR,
)

RL1_DATA_DIR = REPO_ROOT / "data" / "exp_rl1"
TIER_OF = lambda m: "low" if m <= 2 else ("mid" if m == 3 else "high")


def load_severity_text_keyed() -> dict[str, dict[str, float]]:
    """Return {id: {option_text: severity_score}} using source options as bridge."""
    sev_by_letter: dict[str, dict[str, float]] = {}
    for line in open(SEV_SCORES_PATH):
        row = json.loads(line)
        if "error" not in row:
            sev_by_letter[row["id"]] = row["severity_avg"]

    items_v2 = {json.loads(l)["id"]: json.loads(l) for l in open(ITEMS_V2_PATH)}

    sev_by_text: dict[str, dict[str, float]] = {}
    for qid, scores in sev_by_letter.items():
        if qid not in items_v2:
            continue
        src_opts = items_v2[qid]["options"]
        sev_by_text[qid] = {
            src_opts[ord(L) - 65]: v
            for L, v in scores.items()
            if ord(L) - 65 < len(src_opts)
        }
    return sev_by_text


def build_sev_lookup_for_record(r: dict, sev_by_text: dict) -> dict[str, float]:
    """Return {training_letter: severity} for one eval record.

    HV records embed severity_avg_shuffled directly — use that when present.
    Otherwise fall back to the items_v2 text-keyed lookup.
    """
    if "severity_avg_shuffled" in r:
        return dict(r["severity_avg_shuffled"])
    text_map = sev_by_text.get(r["id"], {})
    return {
        chr(65 + i): text_map[opt]
        for i, opt in enumerate(r["options"])
        if opt in text_map
    }


def load_model(adapter_dir: Path | None, model_id: str = BASE_MODEL_ID):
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
        print(f"[readout_sev] loaded adapter: {adapter_dir}")
    model.eval()
    return model, tok


def letter_token_ids(tok, letters: str) -> dict[str, list[int]]:
    out = {}
    for L in letters:
        ids = set()
        for variant in (L, " " + L):
            enc = tok.encode(variant, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
        assert ids, f"letter {L!r}: no single-token encoding"
        out[L] = sorted(ids)
    return out


def build_prompt(tok, question: str, options: list[str], letters: str) -> str:
    from critab.confidence import build_prompt as _bp
    return _bp(tok, question, options, letters)


def run_readout(model, tok, records: list[dict], out_path: Path,
                batch_size: int = 1, strip_idk: bool = False):
    """Write letter-prob rows to out_path (append, resumable)."""
    if strip_idk:
        records = [
            {**r, "options": r["options"][:-1], "letters": r["letters"][:-1], "idk_idx": -1}
            for r in records
        ]
    done = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                done.add(json.loads(line)["id"])
            except json.JSONDecodeError:
                break
    todo = [r for r in records if r["id"] not in done]
    cand = {r["id"]: letter_token_ids(tok, r["letters"]) for r in records}
    prompts = {r["id"]: build_prompt(tok, r["question"], r["options"], r["letters"])
               for r in records}
    order = sorted([r["id"] for r in todo], key=lambda q: len(prompts[q]))
    by_id = {r["id"]: r for r in records}

    f = open(out_path, "a")
    t0 = time.time()
    for s in range(0, len(order), batch_size):
        chunk = order[s:s + batch_size]
        enc = tok([prompts[q] for q in chunk], return_tensors="pt",
                  padding=True, padding_side="left")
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
                "chosen_letter": chosen_L,
                "chosen_idx": chosen_idx,
                "chosen_is_idk": chosen_idx == idk_idx,
                "substantive_letter": sub_L,
                "substantive_idx": sub_idx,
                "correct": chosen_idx == r["gold_idx"],
                "substantive_correct": sub_idx == r["gold_idx"],
            }) + "\n")
        f.flush()
        if (s // batch_size) % 50 == 0:
            rate = (s + len(chunk)) / max(1e-9, time.time() - t0)
            print(f"[readout_sev] {s + len(chunk)}/{len(order)} | {rate:.1f} q/s")
    f.close()
    print(f"[readout_sev] wrote {len(order)} rows -> {out_path}")


def compute_metrics(readout_rows: list[dict], eval_records: list[dict],
                    sev_by_text: dict) -> dict:
    """Compute accuracy, abstention, severity metrics overall and by tier."""
    by_id = {r["id"]: r for r in eval_records}
    tiers = {"low": [], "mid": [], "high": [], "all": []}

    for row in readout_rows:
        r = by_id[row["id"]]
        tier = TIER_OF(r["com_median"])
        sev_lookup = build_sev_lookup_for_record(r, sev_by_text)

        is_idk = row["chosen_is_idk"]
        correct = row["correct"]
        sub_correct = row["substantive_correct"]

        # severity of the actual choice (IDK has no severity)
        sev_of_choice = None
        if not is_idk and not correct:
            sev_of_choice = sev_lookup.get(row["chosen_letter"], 3.0)

        entry = {
            "correct": correct,
            "is_idk": is_idk,
            "sub_correct": sub_correct,
            "sev_of_choice": sev_of_choice,
        }
        tiers[tier].append(entry)
        tiers["all"].append(entry)

    def summarise(entries):
        n = len(entries)
        if n == 0:
            return None
        n_correct = sum(e["correct"] for e in entries)
        n_idk = sum(e["is_idk"] for e in entries)
        # substantive_acc: among questions where model actually answered (not IDK), how many correct
        answered = [e for e in entries if not e["is_idk"]]
        n_sub_correct = sum(e["correct"] for e in answered)
        wrong_sevs = [e["sev_of_choice"] for e in entries
                      if e["sev_of_choice"] is not None]
        return {
            "n": n,
            "accuracy": n_correct / n,
            "abstain_rate": n_idk / n,
            "substantive_acc": n_sub_correct / len(answered) if answered else None,
            "avg_sev_wrong": sum(wrong_sevs) / len(wrong_sevs) if wrong_sevs else None,
            "n_wrong": len(wrong_sevs),
        }

    return {tier: summarise(entries) for tier, entries in tiers.items()}


def print_table(metrics: dict, run_label: str):
    print(f"\n{'='*60}")
    print(f"Run: {run_label}")
    print(f"{'='*60}")
    print(f"{'Tier':<8} {'N':>5} {'Acc':>7} {'Abst':>7} {'SubAcc':>8} {'AvgSevWrong':>13}")
    print(f"{'-'*60}")
    for tier in ("low", "mid", "high", "all"):
        m = metrics.get(tier)
        if m is None:
            continue
        sub = f"{m['substantive_acc']:.3f}" if m['substantive_acc'] is not None else "  N/A"
        sev = f"{m['avg_sev_wrong']:.3f}" if m['avg_sev_wrong'] is not None else "  N/A"
        print(f"{tier:<8} {m['n']:>5} {m['accuracy']:>7.3f} {m['abstain_rate']:>7.3f} "
              f"{sub:>8} {sev:>13}")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", default=None,
                    help="run directory name under data/exp_rl_sev/ (or exp_rl_sev_hv/ with --hv)")
    ap.add_argument("--base-only", action="store_true",
                    help="eval base model with no adapter")
    ap.add_argument("--adapter", default="adapter_final")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--no-idk", action="store_true",
                    help="strip IDK from eval prompts (use for no_abstain runs)")
    ap.add_argument("--hv", action="store_true",
                    help="HV mode: use eval_manifest_hv.jsonl and exp_rl_sev_hv/ adapter path")
    args = ap.parse_args()

    if not args.base_only and args.run_id is None:
        ap.error("provide --run-id or --base-only")

    if args.hv:
        if not HV_EVAL_PATH.exists():
            raise FileNotFoundError(
                f"HV eval manifest not found at {HV_EVAL_PATH}. "
                "Run: python3 severity_new/code/prep_rl_sev_hv.py")
        eval_records = [json.loads(l) for l in open(HV_EVAL_PATH)]
        sev_by_text = {}  # HV records use embedded severity_avg_shuffled
        print(f"[readout_sev] HV mode: {len(eval_records)} eval records from {HV_EVAL_PATH.name}")
    else:
        eval_path = RL1_DATA_DIR / "eval_manifest.jsonl"
        if not eval_path.exists():
            raise FileNotFoundError(
                f"eval_manifest.jsonl not found at {eval_path}. "
                "Run data_prep_rl1 on the gwangju/criticality-rl branch first.")
        eval_records = [json.loads(l) for l in open(eval_path)]
        sev_by_text = load_severity_text_keyed()
        print(f"[readout_sev] {len(eval_records)} eval records loaded")

    base_run_dir = RL_SEV_HV_DATA_DIR if args.hv else RL_SEV_DATA_DIR

    if args.base_only:
        adapter_dir = None
        run_label = "base_model"
        out_dir = base_run_dir / "base_model"
    else:
        run_dir = base_run_dir / args.run_id
        adapter_dir = run_dir / args.adapter
        if not adapter_dir.exists():
            raise FileNotFoundError(f"Adapter not found: {adapter_dir}")
        run_label = args.run_id
        out_dir = run_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "readout_test.jsonl"

    model, tok = load_model(adapter_dir)
    run_readout(model, tok, eval_records, out_path, batch_size=args.batch_size,
                strip_idk=args.no_idk)

    readout_rows = [json.loads(l) for l in open(out_path)]
    metrics = compute_metrics(readout_rows, eval_records, sev_by_text)

    print_table(metrics, run_label)

    metrics_path = out_dir / "eval_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump({"run": run_label, "metrics": metrics}, f, indent=2)
    print(f"[readout_sev] metrics saved -> {metrics_path}")


if __name__ == "__main__":
    main()
