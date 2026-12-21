"""Measure the local GPQA-Diamond CoT chat prompts without printing dataset content."""
import argparse
import csv
import json
from pathlib import Path


PROMPT = """Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{question}

A) {A}
B) {B}
C) {C}
D) {D}"""

# Must stay byte-for-byte equivalent to gpqa_gen_0_shot_str.GPQA_PROMPT.
COMPLETION_PROMPT = ('What is the correct answer to this question: {question}\nChoices:\n'
                     '(A){A}\n(B){B}\n(C){C}\n(D){D}\n'
                     'Format your response as follows: "The correct answer is (insert answer here)"')


def measure(path, tokenizer, api_mode="chat"):
    if api_mode not in {"chat", "completion"}:
        raise ValueError("Unsupported GPQA prompt API mode")
    lengths = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        names = ["Question", "Correct Answer", *(f"Incorrect Answer {n}" for n in range(1, 4))]
        if not set(names).issubset(reader.fieldnames or []):
            raise ValueError("Unexpected GPQA-Diamond CSV header")
        for number, row in enumerate(reader, 1):
            if any(not row[name] for name in names):
                raise ValueError(f"Incomplete GPQA row {number}")
            # AISBench GPQADataset rotates the four choices starting at BCDA.
            choices = [row[name] for name in names[1:]]
            rotated = {letter: choices[(i + number) % 4] for i, letter in enumerate("ABCD")}
            if api_mode == "completion":
                rendered = COMPLETION_PROMPT.format(question=row["Question"], **rotated)
            else:
                content = PROMPT.format(question=row["Question"], **rotated)
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
                )
            lengths.append(len(tokenizer.encode(rendered, add_special_tokens=False)))
    if len(lengths) != 198 or not min(lengths):
        raise ValueError("Expected 198 nonempty GPQA-Diamond prompts")
    return {"rows": len(lengths), "max_tokens": max(lengths), "min_tokens": min(lengths)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpqa-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--api-mode", choices=("chat", "completion"), default="chat",
                        help="chat measures the CoT chat prompt; completion measures gpqa_gen_0_shot_str")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="allow a custom tokenizer implementation such as ChatGLM4Tokenizer")
    args = parser.parse_args()
    try:
        from transformers import AutoTokenizer

        if not args.tokenizer_path.is_dir():
            raise ValueError("Local tokenizer directory required")
        tokenizer = AutoTokenizer.from_pretrained(
            str(args.tokenizer_path), local_files_only=True,
            trust_remote_code=bool(args.trust_remote_code)
        )
        stats = measure(args.gpqa_dir / "gpqa_diamond.csv", tokenizer, args.api_mode)
    except Exception as exc:
        # A tokenizer error may include prompt text. Emit only its category.
        print(json.dumps({"status": "unavailable", "api_mode": args.api_mode,
                          "error": type(exc).__name__}))
        return 2
    print(json.dumps({**stats, "api_mode": args.api_mode,
                      "tokenizer_path": str(args.tokenizer_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
