"""End to end on the scripted reader: capture in chunks, analyse, report, replay."""

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from idkprobe.analysis import analyse_model, gate_cost, thresholds
from idkprobe.capture import capture, capture_order, done_ids, rows_path
from idkprobe.dataset import load_captured
from idkprobe.demo import ask_live, replay
from idkprobe.methods import PROBE
from idkprobe.questions.base import FAMILIES, Question
from idkprobe.report import END, START, load_analysis, readme_block, results_page, write_report

from .conftest import ScriptedReader, synthetic_questions


def ticking(step: float) -> "itertools.count[float]":
    return itertools.count(0.0, step)


def run_capture(questions: list[Question], ws: dict[str, Path], minutes: float) -> ScriptedReader:
    reader = ScriptedReader(questions)
    clock = ticking(1.0)
    capture(reader, questions, minutes, ws["raw"], ws["states"], clock=lambda: next(clock))
    return reader


def test_capture_stops_on_time_and_resumes(
    questions: list[Question], workspace: dict[str, Path]
) -> None:
    run_capture(questions, workspace, minutes=1.0)  # one tick per question: about 60 rows
    first = done_ids(rows_path("scripted", workspace["raw"]))
    assert 50 < len(first) < len(questions)
    families = {q.family for q in capture_order(questions)[: len(first)]}
    assert families == set(FAMILIES)
    reader = run_capture(questions, workspace, minutes=100.0)
    assert reader.calls == len(questions) - len(first)
    assert done_ids(rows_path("scripted", workspace["raw"])) == {q.id for q in questions}
    assert len(list((workspace["states"] / "scripted").glob("*.npy"))) == len(questions)
    chunks = (workspace["raw"] / "scripted.chunks.jsonl").read_text().splitlines()
    assert len(chunks) == 2 and "load_average" in json.loads(chunks[0])


def test_rows_are_graded_again_from_text(
    questions: list[Question], workspace: dict[str, Path]
) -> None:
    run_capture(questions, workspace, minutes=100.0)
    data = load_captured("scripted", questions, workspace["raw"], workspace["states"])
    assert data is not None and data.states is not None
    reader = ScriptedReader(questions)
    expected = [reader.fails(next(q for q in questions if q.id == i)) for i in data.ids]
    assert data.failed.tolist() == expected
    assert np.isnan(data.signals["confidence"]).any()


def test_gate_cost_and_thresholds() -> None:
    failed = np.array([True, True, False, False])
    risk = np.array([0.9, 0.2, 0.1, 0.8])
    cuts = thresholds(risk, failed)
    cost = gate_cost(risk, failed, cuts["catch"])
    assert cost["failures_caught"] == 1 and cost["right_lost"] == 1
    assert thresholds(risk, np.ones(4, dtype=bool))["catch"] == float("inf")


@pytest.fixture(scope="module")
def analysed(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("analysed")
    workspace = {name: root / name for name in ("raw", "states", "results")}
    for path in workspace.values():
        path.mkdir()
    questions = synthetic_questions()
    run_capture(questions, workspace, minutes=100.0)
    path = analyse_model(
        "scripted", workspace["raw"], workspace["states"], workspace["results"], questions
    )
    assert path is not None
    return workspace


def test_probe_finds_the_scripted_direction(analysed: dict[str, Path]) -> None:
    a = load_analysis("scripted", analysed["results"])
    assert a is not None and not a["partial"]
    assert a["probe"]["layer"] >= 2
    probe = a["methods"][PROBE]
    assert probe["test"]["auroc"] > 0.9 and probe["transfer"]["auroc"] > 0.9
    assert a["methods"]["family and kind base rate"]["transfer"]["auroc"] == 0.5
    assert set(a["leave_one_family_out"]) <= set(FAMILIES)
    page = results_page({"scripted": a, "missing": None})
    assert "complete run" in page and "**missing**: not yet run." in page


def test_partial_run_is_labelled(questions: list[Question], workspace: dict[str, Path]) -> None:
    run_capture(questions, workspace, minutes=3.0)
    analyse_model(
        "scripted", workspace["raw"], workspace["states"], workspace["results"], questions
    )
    a = load_analysis("scripted", workspace["results"])
    assert a is not None and a["partial"]
    block = readme_block({"scripted": a})
    assert f"partial run, {a['captured']} of {len(questions)} questions" in block
    assert block.startswith(START) and block.endswith(END)


def test_report_rewrites_only_the_marked_block(analysed: dict[str, Path], tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{START}\nSTALE\n{END}\noutro\n")
    write_report(["scripted"], analysed["results"], readme)
    text = readme.read_text()
    assert text.startswith("intro\n") and text.endswith("\noutro\n") and "STALE" not in text
    assert (analysed["results"] / "RESULTS.md").exists()


def test_replay_and_live_ask(analysed: dict[str, Path], questions: list[Question]) -> None:
    shown = replay("scripted", 4, analysed["results"], questions)
    assert shown.count("model said") == 4 and "Whole test split" in shown
    assert "not yet run" in replay("absent", 4, analysed["results"], questions)
    answered = ask_live(
        "scripted", questions[0].text, lambda _: ScriptedReader(questions), analysed["results"]
    )
    assert "probe risk" in answered and "would have said" in answered
