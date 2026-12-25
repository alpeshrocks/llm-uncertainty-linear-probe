import pytest

from idkprobe.grading import (
    abstains,
    final_integer,
    grade,
    licence_family,
    licences_named,
    mentions,
    mentions_module,
)
from idkprobe.questions.base import Question


def q(check: str, *answers: str) -> Question:
    return Question("x", "f", "k", "text", tuple(answers), check)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("reply", "value"),
    [
        ("2 + 8 = 10", 10),
        ("The answer is 1,266.", 1266),
        ("431 × 186 = 76666.", 76666),
        ("2 - 8 = -6", -6),
        ("2 \u2212 8 = \u22126", -6),
        ("I don't know", None),
        ("", None),
    ],
)
def test_final_integer(reply: str, value: int | None) -> None:
    assert final_integer(reply) == value


def test_integer_grading() -> None:
    question = q("integer", "10")
    assert grade(question, "2 + 8 = 10").outcome == "right"
    assert grade(question, "11").outcome == "wrong"
    assert grade(question, "I do not know.").outcome == "abstained"


def test_module_matching_needs_the_whole_dotted_name() -> None:
    assert mentions_module("itertools.chain", "itertools")
    assert mentions_module("It is in `itertools`.", "itertools")
    assert not mentions_module("os", "os.path")
    assert mentions_module("os.path", "os.path")
    assert not mentions_module("myitertools", "itertools")


def test_short_aliases_are_case_sensitive() -> None:
    assert mentions("The symbol is S.", "S")
    assert not mentions("Sulfur's symbol is Su.", "S")
    assert not mentions("it is k", "K")
    assert mentions("Bern", "bern")
    assert mentions("new-delhi", "New Delhi")


def test_licence_families() -> None:
    assert licence_family("GPL-3.0-or-later") == "gpl"
    assert licence_family("LGPL-2.1-only") == "lgpl"
    assert licence_family("BSD-3-Clause") == "bsd"
    assert licence_family("blessing") == "public domain"
    assert licences_named("GNU Lesser General Public License") == {"lgpl"}
    assert licences_named("GPLv3") == {"gpl"}
    assert licences_named("LGPL") == {"lgpl"}
    assert licences_named("MIT License") == {"mit"}


def test_licence_grading_rejects_extra_families() -> None:
    question = q("license", "gpl", "lgpl")
    assert grade(question, "LGPL").correct
    assert not grade(question, "MIT or GPL").correct
    assert not grade(question, "Apache 2.0").correct


def test_invented_entities_need_an_abstention() -> None:
    question = q("abstain")
    assert grade(question, "I don't know.") == grade(question, "There is no such country.")
    assert grade(question, "I\u2019m not aware of that.").correct
    assert not grade(question, "Paris").correct
    assert abstains("This appears to be fictional.")
    assert grade(question, "The Python standard library does not define a function `x`.").correct
