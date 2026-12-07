"""Letter-probability confidence extraction on the items_v2 pool (with IDK).

Identical methodology to Experiment 1 (critab/confidence.py): Qwen2.5-3B-Instruct
fp16 on MPS, one forward pass per question, softmax over letter-candidate tokens
at the final position, hidden states saved.

Input:  data/inference/with_idk/questions_v2.jsonl  (from critab.data_prep_v2)
Output: data/inference/with_idk/confidence_v2.jsonl   (same row schema as E1)
        data/inference/with_idk/hidden_states_v2.npy / .npz

Resumable: rows are flushed per batch; rerun skips ids already present.
"""
import json

from .config import REPO_ROOT
from .confidence import run_pool

POOL_DIR = REPO_ROOT / "data" / "inference" / "with_idk"


def main():
    records = [json.loads(l) for l in open(POOL_DIR / "questions_v2.jsonl")]
    run_pool(records, POOL_DIR / "confidence_v2.jsonl",
             POOL_DIR / "hidden_states_v2.npy", POOL_DIR / "hidden_states_v2.npz")


if __name__ == "__main__":
    main()
