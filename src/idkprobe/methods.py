"""The hidden-state probe and the cheaper detectors it has to beat.

Every detector returns a risk for every row, fitted on the training rows only. Settings
(layer, regularisation) are chosen on the dev rows. "before" detectors are available before
the first answer token is chosen; "after" ones need the answer written.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from idkprobe.dataset import SIGNALS, Captured
from idkprobe.stats import Array, Indices, auroc

When = Literal["before", "after"]
PROBE_C = (0.001, 0.01, 0.1)
WORDS_C = (0.1, 1.0, 10.0)
PROBE = "hidden-state probe"


@dataclass(frozen=True)
class ProbeFit:
    layer: int
    c: float
    mean: NDArray[np.float64]
    scale: NDArray[np.float64]
    coef: NDArray[np.float64]
    intercept: float

    def risk(self, states: NDArray[np.floating]) -> Array:
        """`states` is [row, width] or [width], already taken at `layer`."""
        x = np.asarray(states, dtype=np.float64)
        z = (x - self.mean) / self.scale
        return np.asarray(z @ self.coef + self.intercept, dtype=np.float64)


def _logistic(c: float) -> LogisticRegression:
    """`c` is the usual inverse regularisation strength; sklearn 1.10 takes alpha = 1 / C."""
    return LogisticRegression(alpha=1.0 / c, class_weight="balanced", max_iter=5000)


def fit_probe(data: Captured, train: Indices, layer: int, c: float) -> ProbeFit:
    if data.states is None:
        raise ValueError("hidden states are not on this machine; run `make capture` first")
    x = data.states[train, layer].astype(np.float64)
    scaler = StandardScaler().fit(x)
    model = _logistic(c).fit(scaler.transform(x), data.failed[train])
    scale = np.where(scaler.scale_ > 0, scaler.scale_, 1.0)
    return ProbeFit(layer, c, scaler.mean_, scale, model.coef_[0], float(model.intercept_[0]))


def probe_risk(data: Captured, fit: ProbeFit) -> Array:
    assert data.states is not None
    return fit.risk(data.states[:, fit.layer].astype(np.float64))


def select_probe(
    data: Captured, train: Indices, dev: Indices
) -> tuple[ProbeFit, list[float], dict[str, float]]:
    """Best (layer, C) by dev AUROC; also the best dev AUROC at each layer."""
    assert data.states is not None
    best: tuple[float, int, float] = (-1.0, 0, PROBE_C[0])
    curve: list[float] = []
    for layer in range(data.states.shape[1]):
        at_layer = -1.0
        for c in PROBE_C:
            score = auroc(probe_risk(data, fit_probe(data, train, layer, c))[dev], data.failed[dev])
            score = -1.0 if not np.isfinite(score) else score
            at_layer = max(at_layer, score)
            if score > best[0]:
                best = (score, layer, c)
        curve.append(at_layer)
    chosen = fit_probe(data, train, best[1], best[2])
    return chosen, curve, {"dev_auroc": best[0], "layer": float(best[1]), "c": best[2]}


def words_risk(data: Captured, train: Indices, c: float) -> Array:
    vectoriser = TfidfVectorizer(
        ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", sublinear_tf=True
    )
    x_train = vectoriser.fit_transform([data.text[i] for i in train])
    model = _logistic(c).fit(x_train, data.failed[train])
    scores = model.decision_function(vectoriser.transform(data.text))
    return np.asarray(scores, dtype=np.float64)


def select_words(data: Captured, train: Indices, dev: Indices) -> float:
    scores = [auroc(words_risk(data, train, c)[dev], data.failed[dev]) for c in WORDS_C]
    finite = [s if np.isfinite(s) else -1.0 for s in scores]
    return WORDS_C[int(np.argmax(finite))]


def signals_risk(data: Captured, train: Indices, names: tuple[str, ...]) -> Array:
    """Logistic regression on scalar signals. With one signal this only picks its direction."""
    x = np.column_stack([data.signals[name] for name in names])
    medians = np.nanmedian(x[train], axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    x = np.where(np.isnan(x), medians, x)
    scaler = StandardScaler().fit(x[train])
    model = _logistic(1.0).fit(scaler.transform(x[train]), data.failed[train])
    return np.asarray(model.decision_function(scaler.transform(x)), dtype=np.float64)


def base_rate_risk(data: Captured, train: Indices) -> Array:
    """Failure rate of the same family and kind in training. An unseen family gets the
    overall rate, so this detector cannot rank within a family it has never seen."""
    overall = float(data.failed[train].mean()) if len(train) else 0.5
    rates: dict[tuple[str, str], float] = {}
    for key in {
        (str(f), str(k)) for f, k in zip(data.family[train], data.kind[train], strict=True)
    }:
        mask = (data.family[train] == key[0]) & (data.kind[train] == key[1])
        rates[key] = float(data.failed[train][mask].mean())
    return np.array(
        [rates.get((str(f), str(k)), overall) for f, k in zip(data.family, data.kind, strict=True)]
    )


@dataclass(frozen=True)
class Baseline:
    name: str
    when: When
    risk: Callable[[Captured, Indices], Array]


def baselines(words_c: float) -> list[Baseline]:
    def signal(*names: str) -> Callable[[Captured, Indices], Array]:
        return lambda data, train: signals_risk(data, train, names)

    return [
        Baseline("family and kind base rate", "before", base_rate_risk),
        Baseline("question words", "before", lambda d, t: words_risk(d, t, words_c)),
        Baseline("first-token probability", "before", signal("first_prob")),
        Baseline("answer mean log-prob", "after", signal("mean_logprob")),
        Baseline("answer min log-prob", "after", signal("min_logprob")),
        Baseline("stated confidence", "after", signal("confidence")),
        Baseline("P(True) self-check", "after", signal("p_true")),
        Baseline("answer length", "after", signal("answer_tokens")),
        Baseline("all simple signals", "after", signal(*SIGNALS)),
    ]
