"""Letter-probability confidence extraction on the items_v2 pool — both variants.

Usage:
    python3 -m critab.confidence_v2 --variant with_idk   # E1 IDK treatment
    python3 -m critab.confidence_v2 --variant no_idk     # IDK ablation arm

Shared methodology, identical to Experiment 1 (critab/confidence.py) via the
run_pool driver: Qwen2.5-3B-Instruct fp16 on MPS, one forward pass per question,
softmax over letter-candidate tokens at the final position, hidden states saved.

Variant difference is the prompt only:
  - with_idk: options include the IDK option (last) and the E1 abstention
    sentence ("If you are not confident, it is acceptable to choose the option
    that says you cannot answer."); rows carry chosen_is_idk and the
    substantive_* fields.
  - no_idk: options are substantive-only, prompt without the abstention
    sentence; rows have chosen_is_idk always False and substantive_* == chosen_*.

Input:  <variant dir>/questions_v2.jsonl   (from critab.data_prep_v2 --variant)
Output: <variant dir>/confidence_v2.jsonl, hidden_states_v2.npy / .npz
        with_idk -> data/inference/with_idk/, no_idk -> data/inf/no_idk/

Resumable: rows are flushed per batch; rerun skips ids already present.
Note: the committed no_idk artifacts (PR #5) predate the unified schema and
carry only {id, letter_probs, letter_logits, chosen_letter, chosen_idx,
confidence_raw, correct}; any rerun with this module writes the full schema.
"""
import argparse
import json

from .config import REPO_ROOT
from .confidence import build_prompt, run_pool
from .data_prep_v2 import VARIANT_DIRS

ABSTENTION_SENTENCE = (" If you are not confident, it is acceptable to choose "
                       "the option that says you cannot answer.")


def make_prompt_fn(with_idk: bool):
    """Prompt builder for a variant. The with_idk wording is byte-identical to
    E1's build_prompt (critab/confidence.py)."""
    def prompt_fn(tok, question: str, options: list[str], letters: str) -> str:
        lines = [question.strip(), ""]
        for L, o in zip(letters, options):
            lines.append(f"{L}. {o}")
        lines.append("")
        instruction = "Answer with a single letter from the list above."
        if with_idk:
            instruction += ABSTENTION_SENTENCE
        lines.append(instruction)
        lines.append("Answer:")
        user_content = "\n".join(lines)
        return tok.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt_fn


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", choices=sorted(VARIANT_DIRS), required=True)
    args = ap.parse_args()
    variant = args.variant
    with_idk = variant == "with_idk"

    pool_dir = VARIANT_DIRS[variant]
    records = [json.loads(l) for l in open(pool_dir / "questions_v2.jsonl")]

    prompt_fn = make_prompt_fn(with_idk)
    if with_idk:
        prompt_fn = build_prompt  # use E1's builder verbatim (identical output)

    run_pool(records, pool_dir / "confidence_v2.jsonl",
             pool_dir / "hidden_states_v2.npy", pool_dir / "hidden_states_v2.npz",
             prompt_fn=prompt_fn)


if __name__ == "__main__":
    main()
