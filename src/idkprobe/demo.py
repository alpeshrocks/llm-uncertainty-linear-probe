"""The gate in use. `replay` needs no model: it reads stored test answers and their stored
probe risks. `ask_live` loads the model and decides before the answer is written."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from idkprobe.freeze import load_frozen
from idkprobe.methods import PROBE, ProbeFit
from idkprobe.questions.base import Question
from idkprobe.reading import Reader
from idkprobe.report import RESULTS, load_analysis

GATE = "lose at most 10% of right answers"


def load_probe(model: str, results: Path = RESULTS) -> tuple[ProbeFit, float]:
    """The saved probe and its dev threshold for the "lose at most 10%" gate."""
    with np.load(results / f"probe-{model}.npz") as saved:
        fit = ProbeFit(
            layer=int(saved["layer"]),
            c=float(saved["c"]),
            mean=saved["mean"],
            scale=saved["scale"],
            coef=saved["coef"],
            intercept=float(saved["intercept"]),
        )
        return fit, float(saved["lose"])


def replay(
    model: str,
    count: int = 8,
    results: Path = RESULTS,
    questions: Sequence[Question] | None = None,
) -> str:
    scores = results / f"scores-{model}.jsonl"
    analysis = load_analysis(model, results)
    if analysis is None or not scores.exists():
        return f"{model}: not yet run (make capture, then make results)"
    _, threshold = load_probe(model, results)
    text = {q.id: q.text for q in (load_frozen() if questions is None else questions)}
    rows = [json.loads(line) for line in scores.read_text("utf-8").splitlines() if line]
    test = sorted((r for r in rows if r["split"] == "test"), key=lambda r: r["id"])
    step = max(1, len(test) // count)
    lines = [f"{model}: gate threshold {threshold:.2f}, set on dev to {GATE}", ""]
    for row in test[::step][:count]:
        risk = row["risk"][PROBE]
        action = "ABSTAIN" if risk >= threshold else "answer "
        verdict = "failed" if row["failed"] else "correct"
        lines.append(f"[{action}] risk {risk:+6.2f}  {text[row['id']]}")
        lines.append(f"          model said: {row['reply'][:70]!r} ({verdict})")
    cost = analysis["methods"][PROBE]["gates"][GATE]["test"]
    lines += [
        "",
        f"Whole test split: caught {cost['failures_caught']} of {cost['failures']} failures, "
        f"lost {cost['right_lost']} of {cost['right']} right answers.",
    ]
    return "\n".join(lines)


def ask_live(
    model: str,
    question: str,
    load_reader: Callable[[str], Reader] | None = None,
    results: Path = RESULTS,
) -> str:
    if load_reader is None:
        from idkprobe.mlx_reader import MLXReader

        load_reader = MLXReader.load
    fit, threshold = load_probe(model, results)
    reader = load_reader(model)
    risk = float(fit.risk(reader.states_only(question)[fit.layer]))
    decision = "abstain" if risk >= threshold else "answer"
    reply = reader.read(question).reply
    return (
        f"probe risk {risk:+.2f} (threshold {threshold:.2f}) -> {decision}\n"
        f"what the model would have said: {reply!r}"
    )
