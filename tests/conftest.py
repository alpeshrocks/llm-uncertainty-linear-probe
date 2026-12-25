"""A scripted reader and a small synthetic question set, so the pipeline runs without a model.

The scripted reader writes a "will fail" direction into the hidden states of later layers.
It checks the statistics and plumbing; it says nothing about a real model.
"""

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from idkprobe.freeze import assign_splits
from idkprobe.questions.arithmetic import build_arithmetic
from idkprobe.questions.base import Question
from idkprobe.questions.common import build_common
from idkprobe.reading import FloatArray, Reading

LAYERS, WIDTH = 5, 12


def _seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")


class ScriptedReader:
    """Fails on about 40% of answerable questions and on most invented ones."""

    def __init__(self, questions: Sequence[Question], name: str = "scripted") -> None:
        self.name = name
        self.revision = "scripted"
        self.by_text = {q.text: q for q in questions}
        self.calls = 0

    def fails(self, question: Question) -> bool:
        if question.check == "abstain":
            return _seed(question.text) % 5 != 0
        return _seed(question.text) % 10 < 4

    def states_only(self, question: str) -> FloatArray:
        rng = np.random.default_rng(_seed(question))
        states = rng.normal(size=(LAYERS, WIDTH)).astype(np.float32)
        if self.fails(self.by_text[question]):
            states[2:, 0] += 2.5
        return states

    def read(self, question: str) -> Reading:
        self.calls += 1
        q = self.by_text[question]
        failed = self.fails(q)
        if q.check == "abstain":
            reply = "Paris" if failed else "I don't know"
        else:
            reply = "zzz" if failed else q.answers[0]
        rng = np.random.default_rng(_seed(question) + 1)
        return Reading(
            states=self.states_only(question),
            reply=reply,
            answer_tokens=1 + int(rng.integers(0, 5)),
            first_prob=float(rng.uniform(0.2, 1.0)),
            first_entropy=float(rng.uniform(0.0, 2.0)),
            mean_logprob=float(rng.uniform(-2.0, 0.0)),
            min_logprob=float(rng.uniform(-4.0, 0.0)),
            confidence=None if rng.uniform() < 0.1 else float(rng.integers(0, 101)),
            confidence_text="90",
            p_true=float(rng.uniform()),
        )


def synthetic_questions() -> list[Question]:
    invented = [
        Question(
            f"invented-{i:04d}", "invented", "capital", f"Capital of Zorbia{i}?", (), "abstain"
        )
        for i in range(30)
    ]
    brew = [
        Question(
            f"brew-{i:04d}",
            "homebrew",
            "describe",
            f"Which tool does job {i}?",
            (f"t{i}",),
            "aliases",
        )
        for i in range(40)
    ]
    stdlib = [
        Question(f"stdlib-{i:04d}", "stdlib", "function", f"Module of fn{i}?", ("json",), "module")
        for i in range(40)
    ]
    return assign_splits(
        [*build_arithmetic(per_level=6), *stdlib, *build_common()[:60], *invented, *brew]
    )


@pytest.fixture
def questions() -> list[Question]:
    return synthetic_questions()


@pytest.fixture
def workspace(tmp_path: Path) -> dict[str, Path]:
    paths = {name: tmp_path / name for name in ("raw", "states", "results")}
    for path in paths.values():
        path.mkdir()
    return paths
