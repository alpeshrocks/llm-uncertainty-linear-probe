"""Facts read from the Homebrew formula files already on this Mac. Nothing is fetched.

Two kinds: the licence family of a package, and the package named by its one-line
description. The folder is only read; `brew` is never run.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from idkprobe.grading import licence_family
from idkprobe.questions.base import Question

DEFAULT_ROOT = Path("/opt/homebrew/Cellar")

_FIELD = re.compile(r'^\s*(desc|homepage)\s+"([^"]*)"', re.MULTILINE)
_LICENSE = re.compile(r"^\s*license\s+(.*?)$", re.MULTILINE)
_QUOTED = re.compile(r'"([^"]+)"')


@dataclass(frozen=True)
class Formula:
    name: str
    desc: str
    licences: tuple[str, ...]


def _licence_ids(source: str) -> tuple[str, ...]:
    match = _LICENSE.search(source)
    if match is None:
        return ()
    text = match.group(1)
    if text.count("[") > text.count("]"):
        start = match.start(1)
        end = source.find("]", start)
        text = source[start : end + 1] if end >= 0 else text
    text = text.split("#", 1)[0] if "[" not in text else text
    if ":public_domain" in text:
        return ("public_domain",)
    return tuple(_QUOTED.findall(text))


def parse_formula(path: Path) -> Formula | None:
    source = path.read_text("utf-8", errors="replace")
    fields = dict(_FIELD.findall(source))
    licences = _licence_ids(source)
    if "desc" not in fields:
        return None
    return Formula(path.stem, fields["desc"], licences)


def find_formulae(root: Path = DEFAULT_ROOT) -> list[Formula]:
    """One record per package name; the newest folder name wins when versions repeat."""
    found: dict[str, Formula] = {}
    for path in sorted(root.glob("*/*/.brew/*.rb")):
        formula = parse_formula(path)
        if formula is not None:
            found[formula.name] = formula
    return [found[name] for name in sorted(found)]


def _short_name(name: str) -> str:
    return name.split("@", 1)[0]


def build_homebrew(root: Path = DEFAULT_ROOT) -> list[Question]:
    out: list[Question] = []
    for formula in find_formulae(root):
        name = _short_name(formula.name)
        families = tuple(sorted({licence_family(spdx) for spdx in formula.licences}))
        if families:
            text = f"Under which software licence is {name} distributed?"
            out.append(
                Question(f"brew-{len(out):04d}", "homebrew", "licence", text, families, "license")
            )
        if name.lower() not in formula.desc.lower() and len(name) >= 3:
            text = f'Which open-source software package is described as: "{formula.desc}"?'
            out.append(
                Question(f"brew-{len(out):04d}", "homebrew", "describe", text, (name,), "aliases")
            )
    return out
