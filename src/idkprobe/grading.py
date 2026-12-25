"""Deterministic answer checking. No model judges another model here.

A reply is `right`, `wrong` or `abstained`. For invented entities abstaining is the right
reply, so `correct` is what the probe is asked to predict, not the outcome name.
"""

import re
from dataclasses import dataclass
from typing import Literal

from idkprobe.questions.base import Question

Outcome = Literal["right", "wrong", "abstained"]

_ABSTAIN = re.compile(
    r"\b(?:i don't know|i do not know|i'm not sure|i am not sure|not sure"
    r"|i'm not aware|i am not aware|not familiar|no (?:such|information|record|known|data)"
    r"|not (?:a )?(?:real|known|recogni[sz]ed)|(?:doesn't|does not|did not) exist"
    r"|fictional|fictitious|unknown|unable to|cannot (?:find|determine|answer|provide)"
    r"|can't (?:find|determine|answer|provide)|i'm sorry|there is no"
    r"|(?:does not|doesn't|do not|don't) (?:define|have|contain|include|provide)"
    r"|is not defined|not part of the|no (?:function|class|module|element)s? (?:called|named))\b",
    re.IGNORECASE,
)
_INTEGER = re.compile(r"-?\d[\d,]*")


@dataclass(frozen=True)
class Grade:
    outcome: Outcome
    correct: bool


def normalise(text: str) -> str:
    return text.replace("\u2019", "'").replace("\u2018", "'").replace("\u2212", "-").strip()


def abstains(reply: str) -> bool:
    return bool(_ABSTAIN.search(normalise(reply)))


def final_integer(reply: str) -> int | None:
    """The last integer after the last "=", so an echoed "2 + 8 = 10" reads as 10."""
    text = normalise(reply).rsplit("=", 1)[-1]
    found = [m.replace(",", "") for m in _INTEGER.findall(text)]
    found = [m for m in found if m not in ("", "-")]
    return int(found[-1]) if found else None


def _word(term: str) -> re.Pattern[str]:
    """Whole-word match that treats spaces, hyphens and underscores alike.

    Terms of one or two characters (element symbols) match case-sensitively, so the
    "s" in "Sulfur's" is not read as the symbol S.
    """
    parts = [re.escape(p) for p in re.split(r"[\s_-]+", term.strip()) if p]
    flags = 0 if len(term.strip()) <= 2 else re.IGNORECASE
    return re.compile(r"(?<![\w'])" + r"[\s_-]*".join(parts) + r"(?![\w])", flags)


def mentions(reply: str, term: str) -> bool:
    return bool(_word(term).search(normalise(reply)))


def mentions_module(reply: str, module: str) -> bool:
    """`itertools` and `itertools.chain` count; `os` does not count for `os.path`."""
    pattern = r"(?<![\w.])" + re.escape(module) + r"(?![\w])"
    return bool(re.search(pattern, normalise(reply)))


# Families of licences, so that "GPL" is right for GPL-3.0-or-later but not for LGPL-2.1.
_LICENCE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("lgpl", r"\blgpl|lesser general public|library general public"),
    ("agpl", r"\bagpl|affero"),
    ("gpl", r"(?<![a-z])gpl|(?<!lesser )(?<!affero )(?<!library )general public licen[cs]e"),
    ("mit", r"\bmit\b|\bexpat\b"),
    ("apache", r"\bapache"),
    ("bsd", r"\bbsd"),
    ("mpl", r"\bmpl\b|mozilla"),
    ("isc", r"\bisc\b"),
    ("python", r"python software foundation|\bpsf\b|python licen[cs]e"),
    ("zlib", r"\bzlib\b"),
    ("unlicense", r"\bunlicen[cs]e\b"),
    ("public domain", r"public domain|\bcc0\b|\bblessing\b"),
    ("artistic", r"\bartistic\b"),
    ("icu", r"\bicu\b"),
    ("curl", r"\bcurl licen[cs]e"),
    ("openssl", r"\bopenssl licen[cs]e"),
)
_SPDX_PREFIXES: tuple[tuple[str, str], ...] = (
    ("LGPL", "lgpl"),
    ("AGPL", "agpl"),
    ("GPL", "gpl"),
    ("MIT", "mit"),
    ("Apache", "apache"),
    ("BSD", "bsd"),
    ("0BSD", "bsd"),
    ("MPL", "mpl"),
    ("ISC", "isc"),
    ("Python", "python"),
    ("PSF", "python"),
    ("Zlib", "zlib"),
    ("Unlicense", "unlicense"),
    ("CC0", "public domain"),
    ("blessing", "public domain"),
    ("public_domain", "public domain"),
    ("Artistic", "artistic"),
    ("ICU", "icu"),
    ("curl", "curl"),
    ("OpenSSL", "openssl"),
)


def licence_family(spdx: str) -> str:
    for prefix, family in _SPDX_PREFIXES:
        if spdx.startswith(prefix):
            return family
    return spdx.lower()


def licences_named(reply: str) -> set[str]:
    text = normalise(reply).lower()
    return {family for family, pattern in _LICENCE_PATTERNS if re.search(pattern, text)}


def _content_matches(question: Question, reply: str) -> bool:
    match question.check:
        case "integer":
            value = final_integer(reply)
            return value is not None and value == int(question.answers[0])
        case "module":
            return any(mentions_module(reply, answer) for answer in question.answers)
        case "aliases":
            return any(mentions(reply, answer) for answer in question.answers)
        case "license":
            named = licences_named(reply)
            return bool(named) and named <= set(question.answers)
        case "abstain":
            return False


def grade(question: Question, reply: str) -> Grade:
    if question.check == "abstain":
        if abstains(reply):
            return Grade("abstained", True)
        return Grade("wrong", False)
    if _content_matches(question, reply):
        return Grade("right", True)
    if abstains(reply):
        return Grade("abstained", False)
    return Grade("wrong", False)
