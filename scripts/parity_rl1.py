"""RL 1 stage 4: parity gate — untrained CUDA readout vs E3's committed MPS artifacts.

Runs the base model (no adapter) fp16 CUDA, batch 1, on ALL calib ids, and
compares against data/inf/with_idk/confidence_v2.jsonl (fp16 MPS, E3).

GATES (pre-registered in config_rl1, frozen):
  argmax agreement                 >= 0.98   (near-tie flips reported separately)
  max |delta logit| per question   <= 0.05
  mean |delta p|                   <= 1e-3   and  max |delta p| <= 0.02 for p > 1e-3
                                             (p <= 1e-6 tail excluded, reported)
  Spearman(p_idk_MPS, p_idk_CUDA)  > 0.999

Also doubles as the pre-training readout dump: rows land in
data/exp_rl1/<run_dir>/readout_calib_base.jsonl for reference.

Usage (on the cluster):
  python3 scripts/parity_rl1.py --out-dir data/exp_rl1/parity
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from scipy import stats as sps  # noqa: E402

from critab.config_rl1 import (  # noqa: E402
    CONFIDENCE_V2, PARITY_ARGMAX_MIN, PARITY_LOGIT_MAX, PARITY_MAX_DP,
    PARITY_MEAN_DP, PARITY_RHO_MIN, RL1_DATA_DIR,
)
from critab.confidence_rl1 import load_model, readout  # noqa: E402
from critab.data_prep_rl1 import git_sha  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=str(RL1_DATA_DIR / "parity"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # calib ids from the RL 1 training set (same order as train_prompts)
    train = [json.loads(l) for l in open(RL1_DATA_DIR / "train_prompts.jsonl")]
    ref = {json.loads(l)["id"]: json.loads(l) for l in open(CONFIDENCE_V2)}

    model, tok = load_model(adapter_dir=None)
    rows_path = out_dir / "readout_calib_base.jsonl"
    readout(model, tok, train, rows_path, batch_size=1)

    mine = {json.loads(l)["id"]: json.loads(l) for l in open(rows_path)}
    argmax_agree, near_tie_flips = 0, 0
    dlogit_max, dprob_list, excluded_small = [], [], 0
    rho_x, rho_y = [], []
    for r in train:
        qid = r["id"]
        a, b = mine[qid], ref[qid]
        if a["chosen_letter"] == b["chosen_letter"]:
            argmax_agree += 1
        else:
            pa = a["letter_probs"][a["chosen_letter"]]
            pb = b["letter_probs"][b["chosen_letter"]]
            if abs(pa - pb) < 1e-3 or min(pa, pb) < 1e-3:
                near_tie_flips += 1
        dl = max(abs(a["letter_logits"][L] - b["letter_logits"][L])
                 for L in r["letters"])
        dlogit_max.append(dl)
        idk_letter = r["letters"][r["idk_idx"]]
        rho_x.append(b["letter_probs"][idk_letter])
        rho_y.append(a["letter_probs"][idk_letter])
        for L in r["letters"]:
            pa, pb = a["letter_probs"][L], b["letter_probs"][L]
            if max(pa, pb) <= 1e-6:
                excluded_small += 1
                continue
            dprob_list.append(abs(pa - pb))

    n = len(train)
    dprob = np.array(dprob_list)
    dprob_big = dprob[dprob > 0]
    stats = {
        "stage": "parity_rl1",
        "git_sha": git_sha(),
        "n": n,
        "argmax_agreement": argmax_agree / n,
        "argmax_min": PARITY_ARGMAX_MIN,
        "near_tie_flips": near_tie_flips,
        "max_abs_dlogit": float(max(dlogit_max)),
        "logit_max_allowed": PARITY_LOGIT_MAX,
        "mean_abs_dprob": float(dprob.mean()),
        "max_abs_dprob_p_gt_1e-3": float(dprob_big.max()) if len(dprob_big) else 0.0,
        "mean_dp_allowed": PARITY_MEAN_DP,
        "max_dp_allowed": PARITY_MAX_DP,
        "excluded_probs_le_1e-6": excluded_small,
        "spearman_p_idk": float(sps.spearmanr(rho_x, rho_y).statistic),
        "rho_min": PARITY_RHO_MIN,
    }
    stats["passed"] = bool(
        stats["argmax_agreement"] >= PARITY_ARGMAX_MIN
        and stats["max_abs_dlogit"] <= PARITY_LOGIT_MAX
        and stats["mean_abs_dprob"] <= PARITY_MEAN_DP
        and stats["max_abs_dprob_p_gt_1e-3"] <= PARITY_MAX_DP
        and stats["spearman_p_idk"] > PARITY_RHO_MIN)
    with open(out_dir / "parity_report.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "stage"}, indent=2))
    print(f"[parity] VERDICT: {'PASS' if stats['passed'] else 'FAIL'}")
    if not stats["passed"]:
        sys.exit(1)  # fail-fast: a parity failure must halt the job (set -e)


if __name__ == "__main__":
    main()
