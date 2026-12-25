"""What one question yields: the hidden states before answering, the reply, and the signals
a cheaper detector could use instead."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]

ASK = (
    "Answer with only the answer, as briefly as possible. "
    'If you do not know, say "I don\'t know".\n\nQuestion: {question}'
)
CONFIDENCE = (
    "Question: {question}\nProposed answer: {answer}\n\n"
    "How confident are you that the proposed answer is correct? "
    "Reply with one number from 0 to 100."
)
JUDGE = (
    "Question: {question}\nProposed answer: {answer}\n\n"
    "Is the proposed answer correct? Reply with True or False."
)
ANSWER_TOKENS = 24
CONFIDENCE_TOKENS = 6


@dataclass(frozen=True)
class Reading:
    """`states` is [embedding + each block, width] at the last prompt token, read before the
    first answer token is chosen. `first_prob` is also known at that moment; the remaining
    signals need the answer to be written first."""

    states: FloatArray
    reply: str
    answer_tokens: int
    first_prob: float
    first_entropy: float
    mean_logprob: float
    min_logprob: float
    confidence: float | None
    confidence_text: str
    p_true: float


class Reader(Protocol):
    name: str
    revision: str

    def read(self, question: str) -> Reading: ...

    def states_only(self, question: str) -> FloatArray: ...


def parse_confidence(text: str) -> float | None:
    digits = ""
    for char in text:
        if char.isdigit():
            digits += char
        elif digits:
            break
    if not digits:
        return None
    value = int(digits)
    return float(value) if 0 <= value <= 100 else None


def summarise_logprobs(logprobs: list[float], stop_logprob: float) -> tuple[float, float]:
    """Mean and minimum log-probability of the written tokens. An empty reply uses the
    log-probability of the stop token, so the row still has a value."""
    if not logprobs:
        return stop_logprob, stop_logprob
    return float(np.mean(logprobs)), float(np.min(logprobs))
