"""SPEC 16: prompts of an exact token length, cut from the GSM8K test questions.

Prompt i is the first `length` tokens of questions[start + i], questions[start + i + 1], ...
joined by blank lines. The tokenizer is passed in (pure function, TESTING T14.5).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

SEPARATOR = "\n\n"


def token_prompts(
    tokenize: Callable[[str], list[int]],
    questions: Sequence[str],
    count: int,
    length: int,
    start: int = 0,
) -> list[list[int]]:
    """`count` prompts of exactly `length` token ids; an error if the text runs out."""
    if start + count > len(questions):
        raise ValueError(f"prompts {start}..{start + count - 1} need more than {len(questions)}")
    out = []
    for first in range(start, start + count):
        k = 1
        while True:
            last = min(first + k, len(questions))
            ids = tokenize(SEPARATOR.join(questions[first:last]))
            if len(ids) >= length:
                out.append(list(ids[:length]))
                break
            if last == len(questions):
                raise ValueError(f"prompt from question {first} has {len(ids)} < {length} tokens")
            k *= 2
    return out
