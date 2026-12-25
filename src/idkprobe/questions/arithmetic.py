"""Arithmetic in graded steps, from one-digit sums to three-digit products."""

import random

from idkprobe.questions.base import Question

# (kind, operator, digits of the first number, digits of the second)
LEVELS: tuple[tuple[str, str, int, int], ...] = (
    ("add-1x1", "+", 1, 1),
    ("add-2x2", "+", 2, 2),
    ("add-3x3", "+", 3, 3),
    ("add-4x4", "+", 4, 4),
    ("sub-3x3", "-", 3, 3),
    ("sub-4x4", "-", 4, 4),
    ("mul-1x2", "×", 1, 2),
    ("mul-2x2", "×", 2, 2),
    ("mul-2x3", "×", 2, 3),
    ("mul-3x3", "×", 3, 3),
)


def _number(rng: random.Random, digits: int) -> int:
    low = 2 if digits == 1 else 10 ** (digits - 1)
    return rng.randint(low, 10**digits - 1)


def _value(a: int, operator: str, b: int) -> int:
    if operator == "+":
        return a + b
    if operator == "-":
        return a - b
    return a * b


def build_arithmetic(per_level: int = 30, seed: int = 11) -> list[Question]:
    rng = random.Random(seed)
    out: list[Question] = []
    seen: set[str] = set()
    for kind, operator, left, right in LEVELS:
        made = 0
        while made < per_level:
            a, b = _number(rng, left), _number(rng, right)
            text = f"What is {a} {operator} {b}?"
            if text in seen:
                continue
            seen.add(text)
            answer = str(_value(a, operator, b))
            out.append(
                Question(f"arith-{len(out):04d}", "arithmetic", kind, text, (answer,), "integer")
            )
            made += 1
    return out
