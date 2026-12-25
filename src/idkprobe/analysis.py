"""Scores every detector on the frozen splits and writes the raw results.

Test rows and the held-out family are only scored, never used to choose anything. Gate
thresholds are fixed on dev and carried unchanged to test and to the unseen family.
"""

import json
import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from idkprobe.capture import RAW, STATES
from idkprobe.dataset import Captured, load_captured
from idkprobe.freeze import load_frozen
from idkprobe.methods import (
    PROBE,
    ProbeFit,
    baselines,
    fit_probe,
    probe_risk,
    select_probe,
    select_words,
    signals_risk,
    words_risk,
)
from idkprobe.questions.base import FAMILIES, HELD_OUT, Question
from idkprobe.stats import Array, Bools, Indices, auroc, interval, resamples

log = logging.getLogger(__name__)
RESULTS = Path(__file__).resolve().parents[2] / "results"
GATES = {"catch half the failures": "catch", "lose at most 10% of right answers": "lose"}
SUMMARY_METHODS = (
    PROBE,
    "family and kind base rate",
    "question words",
    "P(True) self-check",
    "answer min log-prob",
    "all simple signals",
)


def _r(value: float) -> float | None:
    return round(float(value), 4) if np.isfinite(value) else None


def thresholds(risk: Array, failed: Bools) -> dict[str, float]:
    """Dev-set thresholds for the two operating points of the abstaining gate."""
    if failed.all() or not failed.any():
        return {"catch": float("inf"), "lose": float("inf")}
    return {
        "catch": float(np.quantile(risk[failed], 0.5)),
        "lose": float(np.quantile(risk[~failed], 0.9)),
    }


def gate_cost(risk: Array, failed: Bools, threshold: float) -> dict[str, object]:
    """Abstain when risk >= threshold. Failures caught against right answers lost."""
    flagged = risk >= threshold
    answered = ~flagged
    n_fail, n_right = int(failed.sum()), int((~failed).sum())
    caught, lost = int((flagged & failed).sum()), int((flagged & ~failed).sum())
    return {
        "failures_caught": caught,
        "failures": n_fail,
        "right_lost": lost,
        "right": n_right,
        "caught_share": _r(caught / n_fail) if n_fail else None,
        "lost_share": _r(lost / n_right) if n_right else None,
        "accuracy_before": _r(n_right / len(failed)) if len(failed) else None,
        "accuracy_answered": _r(float((~failed[answered]).mean())) if answered.any() else None,
    }


def _auc_block(risk: Array, failed: Bools, samples: list[Indices]) -> dict[str, object]:
    draws = [auroc(risk[s], failed[s]) for s in samples]
    return {"auroc": _r(auroc(risk, failed)), "ci": [_r(v) for v in interval(draws)]}


def _draws(risk: Array, failed: Bools, samples: list[Indices]) -> Array:
    return np.array([auroc(risk[s], failed[s]) for s in samples])


def _diff(a: Array, b: Array) -> dict[str, object]:
    """Paired difference from the same resampled rows; NaN draws are dropped."""
    gap = a - b
    return {"value": _r(float(np.nanmean(gap))), "ci": [_r(v) for v in interval(list(gap))]}


def _lofo(data: Captured, probe: ProbeFit, words_c: float) -> dict[str, object]:
    """Train on every other answerable family (never on the held-out one), score this one."""
    out: dict[str, object] = {}
    for family in FAMILIES:
        target = np.flatnonzero(data.family == family)
        if family == HELD_OUT:
            train = np.flatnonzero(data.family != HELD_OUT)
        else:
            train = np.flatnonzero((data.family != family) & (data.family != HELD_OUT))
        if len(target) == 0 or len(np.unique(data.failed[train])) < 2:
            continue
        risks = {
            PROBE: probe_risk(data, fit_probe(data, train, probe.layer, probe.c)),
            "question words": words_risk(data, train, words_c),
            "first-token probability": signals_risk(data, train, ("first_prob",)),
            "P(True) self-check": signals_risk(data, train, ("p_true",)),
        }
        samples = resamples(len(target), seed=7)
        methods: dict[str, object] = {}
        for name, risk in risks.items():
            block = _auc_block(risk[target], data.failed[target], samples)
            cut = thresholds(risk[train], data.failed[train])["lose"]
            flagged = risk[target] >= cut
            fails = data.failed[target]
            block["failures_flagged"] = _r(flagged[fails].mean()) if fails.any() else None
            methods[name] = block
        out[family] = {
            "n": len(target),
            "failures": int(data.failed[target].sum()),
            "methods": methods,
        }
    return out


def evaluate(data: Captured, total: int) -> tuple[dict[str, object], dict[str, Array], ProbeFit]:
    train, dev = data.where("train"), data.where("dev")
    test, transfer = data.where("test"), data.where("transfer")
    probe, curve, chosen = select_probe(data, train, dev)
    words_c = select_words(data, train, dev)
    risks: dict[str, Array] = {PROBE: probe_risk(data, probe)}
    when = {PROBE: "before"}
    for baseline in baselines(words_c):
        risks[baseline.name] = baseline.risk(data, train)
        when[baseline.name] = baseline.when
    fail = data.failed
    s_test, s_transfer = resamples(len(test), seed=1), resamples(len(transfer), seed=2)
    probe_test = _draws(risks[PROBE][test], fail[test], s_test)
    probe_transfer = _draws(risks[PROBE][transfer], fail[transfer], s_transfer)
    methods: dict[str, object] = {}
    for name, risk in risks.items():
        d_test = _draws(risk[test], fail[test], s_test)
        d_transfer = _draws(risk[transfer], fail[transfer], s_transfer)
        cuts = thresholds(risk[dev], fail[dev])
        methods[name] = {
            "when": when[name],
            "dev_auroc": _r(auroc(risk[dev], fail[dev])),
            "test": {
                "auroc": _r(auroc(risk[test], fail[test])),
                "ci": list(map(_r, interval(list(d_test)))),
            },
            "transfer": {
                "auroc": _r(auroc(risk[transfer], fail[transfer])),
                "ci": list(map(_r, interval(list(d_transfer)))),
            },
            "transfer_gap": _diff(d_test, d_transfer),
            "probe_minus_this_test": _diff(probe_test, d_test),
            "probe_minus_this_transfer": _diff(probe_transfer, d_transfer),
            "gates": {
                label: {
                    "test": gate_cost(risk[test], fail[test], cuts[key]),
                    "transfer": gate_cost(risk[transfer], fail[transfer], cuts[key]),
                }
                for label, key in GATES.items()
            },
        }
    per_family: dict[str, object] = {}
    for family in FAMILIES:
        rows = test[data.family[test] == family] if family != HELD_OUT else transfer
        per_family[family] = {
            "split": "transfer" if family == HELD_OUT else "test",
            "n": len(rows),
            "failures": int(fail[rows].sum()),
            "auroc": {m: _r(auroc(risks[m][rows], fail[rows])) for m in SUMMARY_METHODS},
        }
    outcomes = {
        family: dict(
            Counter(o for o, f in zip(data.outcome, data.family, strict=True) if f == family)
        )
        for family in FAMILIES
    }
    split_counts = {
        split: {"n": len(idx), "failures": int(fail[idx].sum())}
        for split, idx in (("train", train), ("dev", dev), ("test", test), ("transfer", transfer))
    }
    parsed = np.isfinite(data.signals["confidence"])
    summary: dict[str, object] = {
        "captured": len(data.ids),
        "total": total,
        "partial": len(data.ids) < total,
        "splits": split_counts,
        "outcomes": outcomes,
        "confidence_parsed": _r(float(parsed.mean())),
        "probe": {
            "layer": probe.layer,
            "layers": len(curve),
            "c": probe.c,
            "dev_auroc": _r(chosen["dev_auroc"]),
            "dev_curve": [_r(v) for v in curve],
        },
        "words_c": words_c,
        "methods": methods,
        "per_family": per_family,
        "leave_one_family_out": _lofo(data, probe, words_c),
    }
    return summary, risks, probe


def analyse_model(
    model: str,
    raw: Path = RAW,
    states: Path = STATES,
    out: Path = RESULTS,
    questions: Sequence[Question] | None = None,
) -> Path | None:
    questions = load_frozen() if questions is None else questions
    data = load_captured(model, questions, raw, states)
    if data is None:
        return None
    if data.states is None:
        raise FileNotFoundError(f"hidden states for {model} are missing; run `make capture`")
    summary, risks, probe = evaluate(data, len(questions))
    summary = {"model": model, **summary}
    path = out / f"analysis-{model}.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    write_scores(out / f"scores-{model}.jsonl", data, risks)
    dev = data.where("dev")
    cuts = thresholds(risks[PROBE][dev], data.failed[dev])
    np.savez(
        out / f"probe-{model}.npz",
        layer=probe.layer,
        c=probe.c,
        mean=probe.mean,
        scale=probe.scale,
        coef=probe.coef,
        intercept=probe.intercept,
        catch=cuts["catch"],
        lose=cuts["lose"],
    )
    log.info("%s: wrote %s", model, path)
    return path


def write_scores(path: Path, data: Captured, risks: dict[str, Array]) -> None:
    lines = []
    for i, question_id in enumerate(data.ids):
        row = {
            "id": question_id,
            "family": str(data.family[i]),
            "split": str(data.split[i]),
            "outcome": data.outcome[i],
            "failed": bool(data.failed[i]),
            "reply": data.reply[i],
            "risk": {name: _r(float(risk[i])) for name, risk in risks.items()},
        }
        lines.append(json.dumps(row) + "\n")
    path.write_text("".join(lines), "utf-8")
