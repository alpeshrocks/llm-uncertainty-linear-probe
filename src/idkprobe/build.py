"""Build every question family, each checkable from a local source."""

from pathlib import Path

from idkprobe.questions.arithmetic import build_arithmetic
from idkprobe.questions.base import Question
from idkprobe.questions.common import build_common
from idkprobe.questions.homebrew import DEFAULT_ROOT, build_homebrew
from idkprobe.questions.invented import build_invented
from idkprobe.questions.stdlib import build_stdlib, load_modules


def build_all(brew_root: Path = DEFAULT_ROOT) -> list[Question]:
    modules = load_modules()
    return [
        *build_arithmetic(),
        *build_stdlib(modules=modules),
        *build_common(),
        *build_invented(modules=modules),
        *build_homebrew(brew_root),
    ]
