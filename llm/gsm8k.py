"""SPEC 16, Q2: GSM8K scoring and the FP8-against-BF16 verdict (stub: tests first)."""

from __future__ import annotations

LIMIT_ITEMS = 26  # SPEC 16: 2.0 % of 1319 items, rounded down


def reference_answer(answer: str) -> str:
    raise NotImplementedError


def last_boxed(text: str) -> str | None:
    raise NotImplementedError


def extract_prediction(text: str) -> str | None:
    raise NotImplementedError


def is_correct(prediction: str | None, reference: str) -> bool:
    raise NotImplementedError


def score(reference: str, response: str) -> dict:
    raise NotImplementedError


def messages(question: str) -> list[dict]:
    raise NotImplementedError


def load_items(text: str) -> list[dict]:
    raise NotImplementedError


def summarize(rows: list[dict]) -> dict:
    raise NotImplementedError


def compare(bf16: list[dict], fp8: list[dict], limit: int = LIMIT_ITEMS) -> dict:
    raise NotImplementedError


def compare_repeat(first: list[dict], second: list[dict]) -> dict:
    raise NotImplementedError


def main(argv: list[str] | None = None) -> int:
    raise NotImplementedError
