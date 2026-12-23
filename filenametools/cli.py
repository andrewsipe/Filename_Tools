"""Single entry point: ``filenametools <target> [args]``.

Each target is one of the original single-purpose scripts; the remaining
arguments go to that script unchanged. Run ``filenametools <target> -h``.
"""

from __future__ import annotations

import importlib
import inspect
import sys
from typing import Dict, List, Optional, Tuple

from filenametools import __version__

# target -> (module, one-line description)
TARGETS: Dict[str, Tuple[str, str]] = {
    "check": ("FNT_Check", "list filenames that need a look"),
    "pipeline": ("pipeline", "run normalize, regular and reorder in one go"),
    "normalize": ("FNT_Normalizer", "fix the spelling and capitals of words (Semi Bold -> Semibold)"),
    "numbers": ("FNT_NumberWordConverter", "number words to digits (One -> 1)"),
    "dedupe-words": ("FNT_WordDeduplicator", "remove repeated words (Probe-ProbeBold -> Probe-Bold)"),
    "regular": ("FNT_RegularInserterEnhanced", "insert a missing Regular"),
    "reorder": ("reorder", "put words in order, or move them (--before, --after)"),
    "groups": ("word_groups", "see or change the word lists that reorder uses"),
}


# The help screen groups the targets by job, in the order a run usually goes. Every target is in exactly one group.
GROUPS: List[Tuple[str, List[str]]] = [
    ("Look first (changes nothing)", ["check"]),
    ("Do the whole clean-up in one go", ["pipeline"]),
    (
        "Fix the words",
        ["normalize", "numbers", "dedupe-words"],
    ),
    ("Add a missing Regular", ["regular"]),
    ("Put the terms in order", ["reorder", "groups"]),
]

# Old target names that still work.
RENAMED = {
    "capitalize": ["normalize"],
    "capitalize-after-hyphen": ["normalize"],
    "reorder-widths": ["reorder", "widths"],
    "reorder-slopes": ["reorder", "slopes"],
    "reorder-optical": ["reorder", "optical"],
}


def _usage() -> str:
    width = max(len(name) for name in TARGETS)
    lines = ["usage: filenametools <target> [options] PATH ...", ""]
    for title, targets in GROUPS:
        lines.append(f"{title}:")
        lines += [
            f"  {name:<{width}}  {TARGETS[name][1]}" for name in targets
        ]
        lines.append("")
    lines += [
        "Run `filenametools <target> -h` for that target's options.",
        "",
        "Suggested order: check, then pipeline. Or run its steps one by one: normalize, regular, reorder.",
        "Every command except check and groups renames files on disk:",
        "preview each one with -n first.",
        "Example: filenametools pipeline fonts/ -r -n",
    ]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(_usage())
        return 0
    if argv[0] in ("-V", "--version"):
        print(f"filenametools {__version__}")
        return 0

    target, *rest = [*RENAMED.get(argv[0], argv[:1]), *argv[1:]]
    if target == "cleaner":  # not an alias: pipeline renames far more files than a plain cleaner run did
        print(
            "filenametools: cleaner is gone. Use pipeline, which runs normalize, regular and reorder. "
            "It changes more names, so preview it first: filenametools pipeline PATH -r -n",
            file=sys.stderr,
        )
        return 2
    if target not in TARGETS:
        print(f"filenametools: unknown target '{target}'\n", file=sys.stderr)
        print(_usage(), file=sys.stderr)
        return 2

    module = importlib.import_module(f"filenametools.{TARGETS[target][0]}")
    sys.argv = [f"filenametools {target}", *rest]
    try:
        if inspect.signature(module.main).parameters:
            result = module.main(rest)  # scripts written as main(argv)
        else:
            result = module.main()  # scripts that read sys.argv themselves
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else (0 if code is None else 1)
    return result if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
