"""AUROC and bootstrap intervals. Adapted from llm-tool-call-activation-probe (same author, MIT).

Questions here are drawn independently, so rows are resampled one by one. Every method is
scored on the same resampled rows, which makes differences between methods paired.
"""

import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata

Array = NDArray[np.float64]
Bools = NDArray[np.bool_]
Indices = NDArray[np.int64]
Interval = tuple[float, float]

REPEATS = 1000


def wilson(hits: int, total: int, z: float = 1.96) -> Interval:
    if total == 0:
        return (float("nan"), float("nan"))
    p = hits / total
    centre = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return (max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale))


def auroc(risk: Array, failed: Bools) -> float:
    """Chance that a failed answer has a higher risk than a correct one. Ties count half."""
    failures = int(failed.sum())
    rights = len(failed) - failures
    if failures == 0 or rights == 0:
        return float("nan")
    ranks = rankdata(risk)
    return float((ranks[failed].sum() - failures * (failures + 1) / 2) / (failures * rights))


def resamples(n: int, repeats: int = REPEATS, seed: int = 0) -> list[Indices]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, n) for _ in range(repeats)]


def interval(values: Sequence[float]) -> Interval:
    """95% percentile interval. Draws where the statistic is undefined are left out."""
    finite = np.array([v for v in values if math.isfinite(v)])
    if len(finite) == 0:
        return (float("nan"), float("nan"))
    low, high = np.percentile(finite, [2.5, 97.5])
    return (float(low), float(high))


def bootstrap(statistic: Callable[[Indices], float], samples: Sequence[Indices]) -> Interval:
    return interval([statistic(sample) for sample in samples])
