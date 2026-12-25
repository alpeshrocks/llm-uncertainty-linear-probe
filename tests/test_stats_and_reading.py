import math

import numpy as np
from sklearn.metrics import roc_auc_score

from idkprobe.reading import parse_confidence, summarise_logprobs
from idkprobe.stats import auroc, bootstrap, interval, resamples, wilson


def test_auroc_matches_sklearn_with_ties() -> None:
    rng = np.random.default_rng(0)
    failed = rng.uniform(size=200) < 0.4
    risk = np.round(rng.normal(size=200) + failed, 1)
    assert math.isclose(auroc(risk, failed), roc_auc_score(failed, risk))


def test_auroc_is_undefined_with_one_class() -> None:
    assert math.isnan(auroc(np.array([0.1, 0.2]), np.array([True, True])))


def test_bootstrap_interval_brackets_the_estimate() -> None:
    rng = np.random.default_rng(1)
    failed = rng.uniform(size=300) < 0.5
    risk = rng.normal(size=300) + failed
    low, high = bootstrap(lambda s: auroc(risk[s], failed[s]), resamples(300, repeats=300))
    assert low < auroc(risk, failed) < high


def test_interval_skips_undefined_draws() -> None:
    assert interval([float("nan"), 0.5, 0.5]) == (0.5, 0.5)
    assert all(math.isnan(v) for v in interval([float("nan")]))


def test_wilson() -> None:
    low, high = wilson(5, 10)
    assert low < 0.5 < high
    assert all(math.isnan(v) for v in wilson(0, 0))


def test_parse_confidence() -> None:
    assert parse_confidence("90%") == 90.0
    assert parse_confidence("99.5%") == 99.0
    assert parse_confidence("I am 100% sure") == 100.0
    assert parse_confidence("150") is None
    assert parse_confidence("very sure") is None


def test_summarise_logprobs() -> None:
    assert summarise_logprobs([-1.0, -3.0], -0.1) == (-2.0, -3.0)
    assert summarise_logprobs([], -0.5) == (-0.5, -0.5)
