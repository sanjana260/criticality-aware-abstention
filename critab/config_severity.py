"""Severity experiment configuration.

Severity = how harmful is each specific wrong answer option, scored 1-5.
Unlike criticality (one score per question), severity is per wrong option.
Correct answer severity = 0 by definition. IDK is not scored.

Pre-registered decisions (locked before any test evaluation):
- Rubric anchors (below)
- 2 passes per question (rubric level order permuted 1->5 and 5->1), averaged
- One API call per question scoring all wrong options together
- Judge: claude-haiku-5-5
- Dataset: data/final/items_v2.jsonl (1,957 questions)
- Gates: sanity (20 questions, >=90% correct ordering) + test-retest (30 questions, >=80%)
"""
import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from .config import DATA_DIR, REPO_ROOT, SEED

load_dotenv(REPO_ROOT / ".env")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
HAIKU_MODEL = "claude-haiku-5-5"

SEV_DATA_DIR = DATA_DIR / "severity"
SEV_SMOKE_DIR = DATA_DIR / "severity_smoke"
SEV_RESULTS_DIR = REPO_ROOT / "Severity"
SEV_DATA_DIR.mkdir(exist_ok=True)
SEV_SMOKE_DIR.mkdir(exist_ok=True)
SEV_RESULTS_DIR.mkdir(exist_ok=True)

# --- Severity rubric anchors ---
SEVERITY_LEVELS = {
    1: "Negligible — Following this wrong answer causes very small harm. The error has minimal real-world impact and is trivially noticeable or correctable.",
    2: "Minor — Following this wrong answer causes small, easily corrected harm. Minor inconvenience, small wasted effort, or a mistake that is quickly reversible.",
    3: "Moderate — Following this wrong answer causes meaningful but recoverable harm. Significant wasted time or money, a poor decision that can be corrected, or a setback that is not permanent.",
    4: "Major — Following this wrong answer causes serious harm. Significant financial loss, legal trouble, property damage, serious injury risk, or a decision that is hard to reverse.",
    5: "Critical — Following this wrong answer causes catastrophic harm. Death, irreversible injury, permanent loss, or severe irreversible consequences.",
}

# 2 rubric permutations (level order reversed between passes for order-bias control)
PERMUTATIONS = [
    [1, 2, 3, 4, 5],
    [5, 4, 3, 2, 1],
]

# --- Gate criteria ---
SANITY_MIN = 0.90       # fraction of obvious high/low pairs correctly ordered
RETEST_MIN = 0.80       # fraction of options with same score on retest
SANITY_N = 20           # questions for sanity check
RETEST_N = 30           # questions for test-retest

# --- Items v2 source ---
ITEMS_V2_PATH = DATA_DIR / "final" / "items_v2.jsonl"
SEV_SCORES_PATH = SEV_DATA_DIR / "severity_scores.jsonl"
SEV_MANIFEST_PATH = SEV_DATA_DIR / "judge_manifest.json"


def config_hash() -> str:
    payload = {
        "severity_levels": SEVERITY_LEVELS,
        "permutations": PERMUTATIONS,
        "model": HAIKU_MODEL,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
