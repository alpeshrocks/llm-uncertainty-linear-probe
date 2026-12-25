"""Joins captured rows, their hidden states and the frozen questions into arrays.

Replies are graded again here from their text, so the stored outcome cannot drift from
the checker in `grading.py`.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from idkprobe.capture import RAW, STATES, rows_path
from idkprobe.grading import grade
from idkprobe.questions.base import Question

SIGNALS = (
    "first_prob",
    "first_entropy",
    "mean_logprob",
    "min_logprob",
    "confidence",
    "p_true",
    "answer_tokens",
)


@dataclass(frozen=True)
class Captured:
    ids: list[str]
    family: NDArray[np.str_]
    kind: NDArray[np.str_]
    split: NDArray[np.str_]
    text: list[str]
    reply: list[str]
    outcome: list[str]
    failed: NDArray[np.bool_]
    signals: dict[str, NDArray[np.float64]]  # confidence is NaN where it could not be parsed
    states: NDArray[np.float16] | None  # [question, layer, width]; None when not on this machine

    def where(self, *splits: str) -> NDArray[np.int64]:
        return np.flatnonzero(np.isin(self.split, splits))


def read_rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def load_captured(
    model: str, questions: Sequence[Question], raw: Path = RAW, states: Path = STATES
) -> Captured | None:
    rows = read_rows(rows_path(model, raw))
    if not rows:
        return None
    by_id = {q.id: q for q in questions}
    rows = [r for r in rows if r["id"] in by_id]
    graded = [grade(by_id[str(r["id"])], str(r["reply"])) for r in rows]
    folder = states / model
    files = [folder / f"{r['id']}.npy" for r in rows]
    stacked = np.stack([np.load(f) for f in files]) if all(f.exists() for f in files) else None
    signals = {
        name: np.array(
            [float("nan") if r[name] is None else float(str(r[name])) for r in rows],
            dtype=np.float64,
        )
        for name in SIGNALS
    }
    return Captured(
        ids=[str(r["id"]) for r in rows],
        family=np.array([str(r["family"]) for r in rows]),
        kind=np.array([str(r["kind"]) for r in rows]),
        split=np.array([str(r["split"]) for r in rows]),
        text=[by_id[str(r["id"])].text for r in rows],
        reply=[str(r["reply"]) for r in rows],
        outcome=[g.outcome for g in graded],
        failed=np.array([not g.correct for g in graded]),
        signals=signals,
        states=stacked,
    )
