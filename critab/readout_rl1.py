"""Post-training readout driver: adapter_final -> readout_test.jsonl (+ calib).

Loads the trained LoRA adapter for a run and writes letter-probability rows
(same schema as confidence_v2) for the eval manifest (test-1,371) and, with
--with-calib, the training split (586) for trajectory diagnostics.

Usage (cluster, after training):
  python3 -m critab.readout_rl1 --run-id armc_seed0 [--adapter adapter_ep4]
"""
import argparse
import json

from .config_rl1 import RL1_DATA_DIR
from .confidence_rl1 import load_model, readout
from .config import BASE_MODEL_ID


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--adapter", default="adapter_final",
                    help="subdirectory of the run dir holding the adapter")
    ap.add_argument("--with-calib", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--model", default=BASE_MODEL_ID,
                    help="base HF model id (default: config BASE_MODEL_ID).")
    ap.add_argument("--reasoning", action="store_true",
                    help="generation-based readout (reasoning variant)")
    args = ap.parse_args()
    run_dir = RL1_DATA_DIR / args.run_id
    adapter = run_dir / args.adapter

    model, tok = load_model(adapter_dir=adapter, model_id=args.model)
    test = [json.loads(l) for l in open(RL1_DATA_DIR / "eval_manifest.jsonl")]
    if args.reasoning:
        from .confidence_rl1 import readout_reasoning
        readout_reasoning(model, tok, test, run_dir / "readout_test.jsonl",
                          batch_size=args.batch_size)
        if args.with_calib:
            train = [json.loads(l) for l in open(RL1_DATA_DIR / "train_prompts.jsonl")]
            readout_reasoning(model, tok, train, run_dir / "readout_calib.jsonl",
                              batch_size=args.batch_size)
        _stamp_model([run_dir / "readout_test.jsonl"]
                     + ([run_dir / "readout_calib.jsonl"] if args.with_calib else []),
                     args.model)
        return
    readout(model, tok, test, run_dir / "readout_test.jsonl",
            batch_size=args.batch_size)
    if args.with_calib:
        train = [json.loads(l) for l in open(RL1_DATA_DIR / "train_prompts.jsonl")]
        readout(model, tok, train, run_dir / "readout_calib.jsonl",
                batch_size=args.batch_size)
    outs = [run_dir / "readout_test.jsonl"]
    if args.with_calib:
        outs.append(run_dir / "readout_calib.jsonl")
    _stamp_model(outs, args.model)


def _stamp_model(paths, model_id: str):
    """Record the base model id in each readout row (files are small)."""
    for p in paths:
        if not p.exists():
            continue
        rows = [json.loads(l) for l in open(p)]
        for r in rows:
            r.setdefault("model", model_id)
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
