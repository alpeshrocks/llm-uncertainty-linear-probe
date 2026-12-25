"""Resumable capture. Each question appends one row and one state file, so a run stopped at
any point loses at most the question in flight. Questions run in a fixed shuffled order, so
a partial run still covers every family."""

import json
import logging
import os
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from idkprobe.grading import grade
from idkprobe.questions.base import Question
from idkprobe.reading import Reader

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "raw"
STATES = ROOT / ".cache" / "states"


@dataclass(frozen=True)
class Progress:
    done: int
    total: int
    this_chunk: int

    @property
    def finished(self) -> bool:
        return self.done >= self.total


def capture_order(questions: Sequence[Question], seed: int = 29) -> list[Question]:
    order = sorted(questions, key=lambda q: q.id)
    random.Random(seed).shuffle(order)
    return order


def rows_path(model: str, raw: Path = RAW) -> Path:
    return raw / f"{model}.jsonl"


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.read_text("utf-8").splitlines() if line}


def capture(
    reader: Reader,
    questions: Sequence[Question],
    minutes: float,
    raw: Path = RAW,
    states: Path = STATES,
    clock: Callable[[], float] = time.monotonic,
) -> Progress:
    """Answers questions until `minutes` have passed, then returns how far it got."""
    rows = rows_path(reader.name, raw)
    folder = states / reader.name
    folder.mkdir(parents=True, exist_ok=True)
    rows.parent.mkdir(parents=True, exist_ok=True)
    finished = done_ids(rows)
    pending = [q for q in capture_order(questions) if q.id not in finished]
    start = clock()
    count = 0
    with rows.open("a", encoding="utf-8") as out:
        for question in pending:
            if clock() - start > minutes * 60:
                break
            reading = reader.read(question.text)
            graded = grade(question, reading.reply)
            np.save(folder / f"{question.id}.npy", reading.states.astype(np.float16))
            row = {
                "id": question.id,
                "family": question.family,
                "kind": question.kind,
                "split": question.split,
                "reply": reading.reply,
                "outcome": graded.outcome,
                "correct": graded.correct,
                "answer_tokens": reading.answer_tokens,
                "first_prob": reading.first_prob,
                "first_entropy": reading.first_entropy,
                "mean_logprob": reading.mean_logprob,
                "min_logprob": reading.min_logprob,
                "confidence": reading.confidence,
                "confidence_text": reading.confidence_text,
                "p_true": reading.p_true,
            }
            out.write(json.dumps(row) + "\n")
            out.flush()
            count += 1
    seconds = clock() - start
    note = {
        "model": reader.name,
        "revision": reader.revision,
        "questions_this_chunk": count,
        "seconds": round(seconds, 1),
        "load_average": [round(v, 2) for v in os.getloadavg()],
        "note": "shared Mac (Apple M3, 16 GB) with other builds running; seconds are indicative",
    }
    with (raw / f"{reader.name}.chunks.jsonl").open("a", encoding="utf-8") as chunks:
        chunks.write(json.dumps(note) + "\n")
    log.info("%s: %d answered in %.0f s", reader.name, count, seconds)
    return Progress(len(finished) + count, len(questions), count)
