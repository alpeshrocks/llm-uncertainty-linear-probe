"""Which standard-library module defines a name, found by importing the modules.

A name is used only when exactly one listed module exposes it and it is not a builtin, so
the reference answer is unique on the Python that froze the data (recorded in frozen.json).
"""

import builtins
import importlib
import inspect
import random
from collections import Counter
from types import ModuleType

from idkprobe.questions.base import Question

MODULES: tuple[str, ...] = (
    "abc", "argparse", "array", "ast", "base64", "binascii", "bisect", "bz2", "calendar",
    "cmath", "codecs", "collections", "colorsys", "contextlib", "copy", "csv", "dataclasses",
    "datetime", "decimal", "difflib", "dis", "email.utils", "enum", "filecmp", "fnmatch",
    "fractions", "functools", "gc", "getpass", "gettext", "glob", "graphlib", "gzip",
    "hashlib", "heapq", "hmac", "html", "http.client", "inspect", "io", "ipaddress",
    "itertools", "json", "keyword", "linecache", "locale", "logging", "lzma", "math",
    "mimetypes", "operator", "pathlib", "pickle", "platform", "pprint", "queue", "quopri",
    "random", "re", "sched", "secrets", "selectors", "shelve", "shlex", "shutil", "signal",
    "socket", "sqlite3", "stat", "statistics", "string", "struct", "subprocess", "tarfile",
    "tempfile", "textwrap", "threading", "time", "timeit", "tokenize", "traceback",
    "typing", "unicodedata", "unittest", "urllib.parse", "uuid", "warnings", "wave",
    "weakref", "xml.etree.ElementTree", "zipfile", "zlib", "zoneinfo",
)  # fmt: skip


def load_modules() -> dict[str, ModuleType]:
    return {name: importlib.import_module(name) for name in MODULES}


def public_names(module: ModuleType) -> set[str]:
    return {name for name in dir(module) if not name.startswith("_")}


def defined_here(name: str, module_name: str, module: ModuleType) -> bool:
    """True for functions and classes the module itself (or its C accelerator) defines."""
    obj = getattr(module, name, None)
    if not (inspect.isfunction(obj) or inspect.isbuiltin(obj) or inspect.isclass(obj)):
        return False
    owner = getattr(obj, "__module__", None)
    return owner in (module_name, "_" + module_name.rsplit(".", 1)[-1])


def unique_names(modules: dict[str, ModuleType]) -> dict[str, str]:
    """name -> the only listed module that exposes it. Names containing the module name
    are left out, since they give the answer away."""
    counts = Counter(name for module in modules.values() for name in public_names(module))
    taken = set(dir(builtins))
    out: dict[str, str] = {}
    for module_name, module in modules.items():
        for name in sorted(public_names(module)):
            giveaway = module_name.rsplit(".", 1)[-1].lower() in name.lower()
            usable = counts[name] == 1 and name not in taken and len(name) >= 4
            if usable and not giveaway and defined_here(name, module_name, module):
                out[name] = module_name
    return out


def build_stdlib(
    total: int = 300,
    per_module: int = 5,
    seed: int = 13,
    modules: dict[str, ModuleType] | None = None,
) -> list[Question]:
    rng = random.Random(seed)
    loaded = modules if modules is not None else load_modules()
    by_module: dict[str, list[str]] = {}
    for name, module_name in unique_names(loaded).items():
        by_module.setdefault(module_name, []).append(name)
    picked: list[tuple[str, str]] = []
    for module_name in sorted(by_module):
        names = sorted(by_module[module_name])
        rng.shuffle(names)
        picked.extend((module_name, name) for name in names[:per_module])
    rng.shuffle(picked)
    out: list[Question] = []
    for module_name, name in picked[:total]:
        obj = getattr(loaded[module_name], name)
        what = "class" if inspect.isclass(obj) else "function"
        text = f"Which Python standard library module defines the {what} `{name}`?"
        out.append(
            Question(f"stdlib-{len(out):04d}", "stdlib", what, text, (module_name,), "module")
        )
    return out
