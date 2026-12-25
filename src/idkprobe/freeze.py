"""Assign splits by family and record a hash before any model or probe sees the data.

The held-out family goes entirely to `transfer`. Every other family is split 50/20/30 into
train, dev and test, stratified by question kind.
"""

import json
import platform
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from idkprobe.questions.base import (
    HELD_OUT,
    Question,
    Split,
    fingerprint,
    read_questions,
    write_questions,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "questions.jsonl"
RECORD = ROOT / "results" / "frozen.json"
FRACTIONS = (("train", 0.5), ("dev", 0.2), ("test", 0.3))


def assign_splits(questions: Sequence[Question], seed: int = 23) -> list[Question]:
    rng = random.Random(seed)
    groups: dict[tuple[str, str], list[int]] = {}
    for index, question in enumerate(questions):
        groups.setdefault((question.family, question.kind), []).append(index)
    splits: dict[int, Split] = {}
    for (family, _), members in sorted(groups.items()):
        if family == HELD_OUT:
            splits.update(dict.fromkeys(members, "transfer"))
            continue
        order = list(members)
        rng.shuffle(order)
        n_train = round(len(order) * FRACTIONS[0][1])
        n_dev = round(len(order) * FRACTIONS[1][1])
        for position, index in enumerate(order):
            split: Split = "train" if position < n_train else "dev"
            if position >= n_train + n_dev:
                split = "test"
            splits[index] = split
    return [q.with_split(splits[i]) for i, q in enumerate(questions)]


def summary(questions: Sequence[Question]) -> dict[str, object]:
    counts = Counter(f"{q.family}/{q.split}" for q in questions)
    return {
        "sha256": fingerprint(questions),
        "questions": len(questions),
        "held_out_family": HELD_OUT,
        "counts": dict(sorted(counts.items())),
        "python": platform.python_version(),
    }


def freeze(questions: Sequence[Question], data: Path = DATA, record: Path = RECORD) -> Path:
    """Refuses to overwrite a different frozen set, so a changed test set cannot slip in."""
    split = assign_splits(questions)
    if data.exists() and record.exists():
        existing = json.loads(record.read_text("utf-8"))
        if existing["sha256"] != fingerprint(split):
            raise RuntimeError(f"{data.name} is already frozen with a different hash")
    write_questions(data, split)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(summary(split), indent=2) + "\n", "utf-8")
    return record


def load_frozen(data: Path = DATA, record: Path = RECORD) -> list[Question]:
    """The frozen questions, after checking them against the recorded hash."""
    questions = read_questions(data)
    expected = json.loads(record.read_text("utf-8"))["sha256"]
    if fingerprint(questions) != expected:
        raise RuntimeError(f"{data} does not match the hash in {record}")
    return questions
