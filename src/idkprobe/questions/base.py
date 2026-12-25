"""The question record shared by every family, and how it is stored."""

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

Check = Literal["integer", "module", "aliases", "license", "abstain"]
Split = Literal["train", "dev", "test", "transfer", ""]

FAMILIES = ("arithmetic", "stdlib", "common", "invented", "homebrew")
HELD_OUT = "homebrew"


@dataclass(frozen=True)
class Question:
    """One question with the answers a checker accepts.

    `check` names the rule in `grading.py`. For `abstain` questions the entity is invented,
    so the only acceptable reply is to say so; `answers` is empty for them.
    """

    id: str
    family: str
    kind: str
    text: str
    answers: tuple[str, ...]
    check: Check
    split: Split = ""

    def with_split(self, split: Split) -> "Question":
        return replace(self, split=split)


def to_line(question: Question) -> str:
    return json.dumps(asdict(question), sort_keys=True) + "\n"


def from_line(line: str) -> Question:
    raw = json.loads(line)
    raw["answers"] = tuple(raw["answers"])
    return Question(**raw)


def write_questions(path: Path, questions: Iterable[Question]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(to_line(q) for q in questions), "utf-8")


def read_questions(path: Path) -> list[Question]:
    return [from_line(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def fingerprint(questions: Sequence[Question]) -> str:
    """Hash of the exact records, splits included, so any later change is visible."""
    digest = hashlib.sha256()
    for question in questions:
        digest.update(to_line(question).encode("utf-8"))
    return digest.hexdigest()
