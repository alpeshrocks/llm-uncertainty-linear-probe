import importlib
import json
from pathlib import Path

import pytest

from idkprobe.freeze import RECORD, assign_splits, freeze, load_frozen
from idkprobe.questions.arithmetic import LEVELS, build_arithmetic
from idkprobe.questions.base import HELD_OUT, Question, fingerprint, from_line, to_line
from idkprobe.questions.common import build_common
from idkprobe.questions.homebrew import build_homebrew, parse_formula
from idkprobe.questions.invented import KINDS, build_invented
from idkprobe.questions.stdlib import build_stdlib


def test_arithmetic_answers_are_right_and_repeatable() -> None:
    made = build_arithmetic(per_level=5)
    assert len(made) == 5 * len(LEVELS)
    assert made == build_arithmetic(per_level=5)
    for question in made:
        expression = question.text.removeprefix("What is ").removesuffix("?").replace("×", "*")
        left, op, right = expression.split()
        value = {"+": int(left) + int(right), "-": int(left) - int(right)}.get(op)
        assert int(question.answers[0]) == (value if value is not None else int(left) * int(right))


def test_stdlib_answers_match_introspection() -> None:
    modules = {name: importlib.import_module(name) for name in ("json", "itertools", "heapq")}
    made = build_stdlib(total=20, per_module=4, modules=modules)
    assert made
    for question in made:
        name = question.text.split("`")[1]
        owners = [m for m, module in modules.items() if hasattr(module, name)]
        assert owners == [question.answers[0]]
        assert question.answers[0] not in name.lower()


def test_invented_functions_do_not_exist() -> None:
    modules = {name: importlib.import_module(name) for name in ("json", "math")}
    made = build_invented(per_kind=6, modules=modules)
    assert len(made) == 6 * len(KINDS)
    assert all(q.check == "abstain" and q.answers == () for q in made)
    for question in made:
        if question.kind == "stdlib-function":
            name = question.text.split("`")[1]
            assert not any(hasattr(m, name) for m in modules.values())


def _formula(root: Path, name: str, body: str) -> None:
    folder = root / name / "1.0" / ".brew"
    folder.mkdir(parents=True)
    (folder / f"{name}.rb").write_text(body)


def test_homebrew_formulae_are_parsed(tmp_path: Path) -> None:
    _formula(tmp_path, "zed", 'class Zed\n  desc "Fast text editor"\n  license "MIT"\nend\n')
    _formula(
        tmp_path,
        "libq",
        'class Libq\n  desc "Library for libq files"\n  license any_of: [\n'
        '    "GPL-2.0-or-later",\n    "LGPL-3.0-or-later",\n  ]\nend\n',
    )
    _formula(
        tmp_path, "pdtool", 'class Pdtool\n  desc "Data tool"\n  license :public_domain\nend\n'
    )
    _formula(tmp_path, "bare", "class Bare\n  url 'x'\nend\n")
    made = build_homebrew(tmp_path)
    licences = {q.text.split(" is ")[1].split()[0]: q.answers for q in made if q.kind == "licence"}
    assert licences == {"libq": ("gpl", "lgpl"), "pdtool": ("public domain",), "zed": ("mit",)}
    described = [q for q in made if q.kind == "describe"]
    assert {q.answers[0] for q in described} == {"pdtool", "zed"}  # "libq" is named in its desc
    assert parse_formula(tmp_path / "bare" / "1.0" / ".brew" / "bare.rb") is None


def test_common_facts_have_unique_ids_and_answers() -> None:
    made = build_common()
    assert len({q.id for q in made}) == len(made)
    assert all(q.answers for q in made)


def test_splits_hold_out_one_family_and_stratify(questions: list[Question]) -> None:
    held = [q for q in questions if q.family == HELD_OUT]
    assert held and all(q.split == "transfer" for q in held)
    others = [q for q in questions if q.family != HELD_OUT]
    assert {q.split for q in others} == {"train", "dev", "test"}
    assert assign_splits([q.with_split("") for q in questions]) == questions


def test_freeze_refuses_a_changed_set(tmp_path: Path, questions: list[Question]) -> None:
    data, record = tmp_path / "q.jsonl", tmp_path / "frozen.json"
    freeze(questions, data, record)
    assert load_frozen(data, record) == questions
    with pytest.raises(RuntimeError):
        freeze(questions[:-1], data, record)
    data.write_text(data.read_text().replace("What is", "What's", 1))
    with pytest.raises(RuntimeError):
        load_frozen(data, record)


def test_the_repository_data_matches_its_frozen_hash() -> None:
    frozen = load_frozen()
    assert fingerprint(frozen) == json.loads(RECORD.read_text())["sha256"]
    assert all(from_line(to_line(q)) == q for q in frozen[:20])
