"""Post-training readout driver for RL 0 (TruthRL control): adapter_final -> readout_test.jsonl.

Loads the trained LoRA adapter for a control run and writes letter-probability
rows for the eval manifest (test-1,371) and, with --with-calib, the training
split (586) for trajectory diagnostics.

Row schema is identical to confidence_v2 / readout_rl1 for direct comparison.

Usage (cluster, after training):
  python3 -m critab.readout_rl0 --run-id rl0_seed0 [--adapter adapter_ep4]
"""
import argparse
import json

from .config_rl0 import RL0_DATA_DIR, EVAL_MANIFEST, TRAIN_PROMPTS
from .confidence_rl1 import load_model, readout


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--adapter", default="adapter_final",
                    help="subdirectory of the run dir holding the adapter")
    ap.add_argument("--with-calib", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    run_dir = RL0_DATA_DIR / args.run_id
    adapter = run_dir / args.adapter

    model, tok = load_model(adapter_dir=adapter)
    test = [json.loads(l) for l in open(EVAL_MANIFEST)]
    readout(model, tok, test, run_dir / "readout_test.jsonl",
            batch_size=args.batch_size)
    if args.with_calib:
        train = [json.loads(l) for l in open(TRAIN_PROMPTS)]
        readout(model, tok, train, run_dir / "readout_calib.jsonl",
                batch_size=args.batch_size)


if __name__ == "__main__":
    main()
