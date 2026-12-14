"""SPEC 16, Q2: GSM8K scoring and the FP8-against-BF16 verdict.

    python3 -m llm.gsm8k compare results/nemotron/q2-nemotron-bf16.json \
        results/nemotron/q2-nemotron-fp8.json --out results/nemotron/q2-verdict.json
    python3 -m llm.gsm8k compare A.json B.json --repeat --out results/nemotron/q2-repeat.json

Pure functions (TESTING T14.1, T14.2) and that command. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

LIMIT_ITEMS = 26  # SPEC 16: 2.0 % of 1319 items, rounded down
SYSTEM = "/no_think"  # the model card's switch for answers without a reasoning trace
INSTRUCTION = (
    "Solve the following math problem. Make sure to put the answer (and only answer) inside "
    "\\boxed{}."
)
# An optional minus sign, digits with optional thousands commas, an optional decimal part.
NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
BOXED = "\\boxed{"


def reference_answer(answer: str) -> str:
    """The text after the last `####` of a GSM8K answer, commas removed."""
    if "####" not in answer:
        raise ValueError(f"no #### in the answer: {answer[-80:]!r}")
    return answer.rsplit("####", 1)[1].strip().replace(",", "")


def last_boxed(text: str) -> str | None:
    """The content of the last `\\boxed{...}` whose braces close, or None."""
    start = text.rfind(BOXED)
    while start >= 0:
        depth, i = 1, start + len(BOXED)
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            return text[start + len(BOXED) : i - 1]
        start = text.rfind(BOXED, 0, start)  # unclosed: try an earlier box
    return None


def extract_prediction(text: str) -> str | None:
    """SPEC 16: the last number inside the last box, or in the whole response if it has none."""
    boxed = last_boxed(text)
    numbers = NUMBER.findall(text if boxed is None else boxed)
    return numbers[-1].replace(",", "") if numbers else None


def is_correct(prediction: str | None, reference: str) -> bool:
    """Equal as decimal numbers: 18.00 equals 18."""
    if prediction is None:
        return False
    try:
        return Decimal(prediction) == Decimal(reference)
    except InvalidOperation:
        return False


def score(reference: str, response: str) -> dict:
    prediction = extract_prediction(response)
    return {"prediction": prediction, "correct": is_correct(prediction, reference)}


def messages(question: str) -> list[dict]:
    """The chat messages of SPEC 16 for one item."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{INSTRUCTION}\n\n{question}"},
    ]


def load_items(text: str) -> list[dict]:
    """The items of a GSM8K JSONL file, in file order, with their references."""
    items = []
    for line in text.splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        reference = reference_answer(record["answer"])
        items.append({"index": len(items), "question": record["question"], "reference": reference})
    return items


def summarize(rows: list[dict]) -> dict:
    items = len(rows)
    correct = sum(1 for row in rows if row["correct"])
    return {
        "items": items,
        "correct": correct,
        "accuracy_pct": 100.0 * correct / items if items else 0.0,
        "finish_length": sum(1 for row in rows if row.get("finish_reason") == "length"),
        "no_prediction": sum(1 for row in rows if row.get("prediction") is None),
    }


def _pairs(a: list[dict], b: list[dict]) -> list[tuple[dict, dict]]:
    """The two runs' rows item by item; an error unless they are the same items in order."""
    if len(a) != len(b):
        raise ValueError(f"{len(a)} rows against {len(b)}")
    for x, y in zip(a, b, strict=True):
        if (x["index"], x["reference"]) != (y["index"], y["reference"]):
            raise ValueError(f"rows do not pair: {x['index']}, {y['index']}")
    return list(zip(a, b, strict=True))


def _paired_counts(pairs: list[tuple[dict, dict]]) -> tuple[int, int, int, int]:
    both = sum(1 for x, y in pairs if x["correct"] and y["correct"])
    a_only = sum(1 for x, y in pairs if x["correct"] and not y["correct"])
    b_only = sum(1 for x, y in pairs if not x["correct"] and y["correct"])
    return both, a_only, b_only, len(pairs) - both - a_only - b_only


def compare(bf16: list[dict], fp8: list[dict], limit: int = LIMIT_ITEMS) -> dict:
    """SPEC 16's verdict: FP8 passes if it answers at most `limit` fewer items right than BF16.

    The 95 % interval of the drop (in points) is d +- 1.96 * sqrt(b + c - (b - c)^2 / n) / n with
    b, c the discordant counts; it is reported and does not decide."""
    pairs = _pairs(bf16, fp8)
    n = len(pairs)
    both, b, c, neither = _paired_counts(pairs)
    drop = b - c
    half = 1.96 * math.sqrt(max(b + c - (b - c) ** 2 / n, 0.0)) / n if n else 0.0
    d = drop / n if n else 0.0
    return {
        "items": n,
        "bf16_correct": both + b,
        "fp8_correct": both + c,
        "both": both,
        "bf16_only": b,
        "fp8_only": c,
        "neither": neither,
        "drop_items": drop,
        "drop_pct": 100.0 * d,
        "limit_items": limit,
        "ci95_pct": [100.0 * (d - half), 100.0 * (d + half)],
        "passed": drop <= limit,
    }


def compare_repeat(first: list[dict], second: list[dict]) -> dict:
    """Two runs of the same checkpoint: how many items changed verdict, how many answers match."""
    pairs = _pairs(first, second)
    both, a_only, b_only, neither = _paired_counts(pairs)
    return {
        "items": len(pairs),
        "a_correct": both + a_only,
        "b_correct": both + b_only,
        "both": both,
        "a_only": a_only,
        "b_only": b_only,
        "neither": neither,
        "verdict_changed": a_only + b_only,
        "same_response": sum(1 for x, y in pairs if x["response"] == y["response"]),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmp = sub.add_parser("compare", help="Q2's verdict (or, with --repeat, two runs of one model)")
    cmp.add_argument("first", type=Path, help="the BF16 run")
    cmp.add_argument("second", type=Path, help="the FP8 run, or the repeat")
    cmp.add_argument("--repeat", action="store_true")
    cmp.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    a, b = (json.loads(path.read_text()) for path in (args.first, args.second))
    result = compare_repeat(a["rows"], b["rows"]) if args.repeat else compare(a["rows"], b["rows"])
    result["files"] = [args.first.name, args.second.name]
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "files"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
