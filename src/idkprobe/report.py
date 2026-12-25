"""Builds results/RESULTS.md and the README results block from the analysis files only.

A model with no analysis is shown as "not yet run"; a partial capture is labelled with
how many questions it covers.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from idkprobe.methods import PROBE

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
README = ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"
GATE_METHODS = (PROBE, "family and kind base rate", "question words", "P(True) self-check")
GATES = ("catch half the failures", "lose at most 10% of right answers")

Analysis = dict[str, Any]


def load_analysis(model: str, results: Path = RESULTS) -> Analysis | None:
    path = results / f"analysis-{model}.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def _num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _auc(block: dict[str, Any]) -> str:
    low, high = block["ci"]
    if block["auroc"] is None:
        return "n/a"
    return f"{_num(block['auroc'])} [{_num(low)}, {_num(high)}]"


def _diff(block: dict[str, Any]) -> str:
    low, high = block["ci"]
    if block["value"] is None:
        return "n/a"
    return f"{block['value']:+.2f} [{_num(low)}, {_num(high)}]"


def _share(cost: dict[str, Any], hits: str, total: str) -> str:
    if not cost[total]:
        return "n/a"
    return f"{cost[hits]}/{cost[total]} ({100 * cost[hits] / cost[total]:.0f}%)"


def status(model: str, a: Analysis | None) -> str:
    if a is None:
        return f"**{model}**: not yet run."
    s = a["splits"]
    state = (
        f"partial run, {a['captured']} of {a['total']} questions"
        if a["partial"]
        else (f"complete run, {a['captured']} questions")
    )
    return (
        f"**{model}** ({state}). Failure rates: test {s['test']['failures']}/{s['test']['n']}, "
        f"unseen family {s['transfer']['failures']}/{s['transfer']['n']}. "
        f"Probe layer chosen on dev: {a['probe']['layer']} of {a['probe']['layers'] - 1} "
        f"(C = {a['probe']['c']})."
    )


def method_table(a: Analysis) -> str:
    lines = [
        "| Detector | Needs the answer? | Dev AUROC | Test AUROC [95% CI] | Unseen-family AUROC "
        "[95% CI] | Probe minus this, test | Probe minus this, unseen family |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, m in a["methods"].items():
        needs = "no" if m["when"] == "before" else "yes"
        vs_test = "" if name == PROBE else _diff(m["probe_minus_this_test"])
        vs_transfer = "" if name == PROBE else _diff(m["probe_minus_this_transfer"])
        lines.append(
            f"| {name} | {needs} | {_num(m['dev_auroc'])} | {_auc(m['test'])} | "
            f"{_auc(m['transfer'])} | {vs_test} | {vs_transfer} |"
        )
    return "\n".join(lines)


def gate_table(a: Analysis, methods: Sequence[str] = GATE_METHODS) -> str:
    lines = [
        "| Detector | Threshold set on dev to | Test: failures caught | Test: right answers lost "
        "| Unseen family: failures caught | Unseen family: right answers lost |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name in methods:
        for gate in GATES:
            cost = a["methods"][name]["gates"][gate]
            cells = [
                _share(cost[where], hits, total)
                for where in ("test", "transfer")
                for hits, total in (("failures_caught", "failures"), ("right_lost", "right"))
            ]
            lines.append(f"| {name} | {gate} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def family_table(a: Analysis) -> str:
    names = list(next(iter(a["per_family"].values()))["auroc"])
    lines = [
        "| Family | Split | n | Failures | " + " | ".join(names) + " |",
        "| --- | --- | --- | --- | " + " | ".join("---" for _ in names) + " |",
    ]
    for family, row in a["per_family"].items():
        cells = " | ".join(_num(row["auroc"][n]) for n in names)
        lines.append(f"| {family} | {row['split']} | {row['n']} | {row['failures']} | {cells} |")
    return "\n".join(lines)


def lofo_table(a: Analysis) -> str:
    lofo = a["leave_one_family_out"]
    if not lofo:
        return "Not enough rows yet."
    names = list(next(iter(lofo.values()))["methods"])
    lines = [
        "| Left-out family | n | Failures | " + " | ".join(names) + " |",
        "| --- | --- | --- | " + " | ".join("---" for _ in names) + " |",
    ]
    for family, row in lofo.items():
        cells = []
        for n in names:
            m = row["methods"][n]
            flagged = m["failures_flagged"]
            extra = "" if flagged is None else f"; flags {100 * flagged:.0f}% of failures"
            cells.append(f"{_auc(m)}{extra}")
        lines.append(f"| {family} | {row['n']} | {row['failures']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def outcome_table(a: Analysis) -> str:
    lines = ["| Family | right | wrong | abstained |", "| --- | --- | --- | --- |"]
    for family, counts in a["outcomes"].items():
        lines.append(
            f"| {family} | {counts.get('right', 0)} | {counts.get('wrong', 0)} | "
            f"{counts.get('abstained', 0)} |"
        )
    return "\n".join(lines)


def readme_block(analyses: dict[str, Analysis | None]) -> str:
    parts = [START, ""]
    for model, a in analyses.items():
        parts.append(status(model, a))
        if a is not None:
            parts += [
                "",
                method_table(a),
                "",
                gate_table(a),
                "",
                "AUROC within each family (test split; the unseen family on all its rows):",
                "",
                family_table(a),
                "",
                "Leave one family out (trained on the other answerable families, never Homebrew):",
                "",
                lofo_table(a),
            ]
        parts.append("")
    parts.append(END)
    return "\n".join(parts)


def results_page(analyses: dict[str, Analysis | None]) -> str:
    parts = [
        "# Results",
        "",
        "Generated by `make results` from `results/analysis-*.json`. Do not edit by hand.",
        "A failure is a wrong answer, or for an invented entity any answer that does not abstain.",
        "AUROC is the chance that a failed answer gets a higher risk than a correct one.",
        "Intervals are 95% percentile bootstraps over questions (1000 resamples).",
        "",
    ]
    for model, a in analyses.items():
        parts += [f"## {model}", "", status(model, a), ""]
        if a is None:
            continue
        curve = ", ".join(f"{i}: {_num(v)}" for i, v in enumerate(a["probe"]["dev_curve"]))
        parts += [
            "### Every detector",
            "",
            method_table(a),
            "",
            "### Abstaining gate",
            "",
            gate_table(a, list(a["methods"])),
            "",
            "### By family (test split; the unseen family is scored on all its rows)",
            "",
            family_table(a),
            "",
            "### Leave one family out (trained on the other answerable families)",
            "",
            lofo_table(a),
            "",
            "### Replies by family",
            "",
            outcome_table(a),
            "",
            f"Stated confidence could be parsed for {_num(100 * a['confidence_parsed'], 0)}% "
            "of replies; the rest were filled with the training median.",
            "",
            f"Probe dev AUROC by layer (best C at each layer): {curve}",
            "",
        ]
    return "\n".join(parts)


def write_report(
    models: Sequence[str], results: Path = RESULTS, readme: Path = README
) -> list[Path]:
    analyses = {model: load_analysis(model, results) for model in models}
    page = results / "RESULTS.md"
    page.write_text(results_page(analyses), "utf-8")
    written = [page]
    text = readme.read_text("utf-8")
    if START in text and END in text:
        head, rest = text.split(START, 1)
        tail = rest.split(END, 1)[1]
        readme.write_text(head + readme_block(analyses) + tail, "utf-8")
        written.append(readme)
    return written
