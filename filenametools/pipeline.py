"""Run normalize, regular and reorder in one go: `filenametools pipeline`."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Collection, List, Sequence, Tuple

import FontCore.core_console_styles as cs

from filenametools.FNT_Normalizer import normalize_filename
from filenametools.FNT_RegularInserterEnhanced import build_new_filename as add_regular
from filenametools.renaming import add_options, iter_target_files, rename_all
from filenametools.reorder import arrange, families_with_widths
from filenametools.variable_names import is_variable_filename
from filenametools.word_groups import Groups, groups_in_use

STEPS = ("normalize", "regular", "reorder")


def run_steps(name: str, groups: Groups, known: Collection[str] = ()) -> Tuple[str, List[str], str]:
    """The new filename, the steps that changed it, and why reorder left it alone if it did."""
    if is_variable_filename(name):  # set by fontrenamer from the font's tables
        return name, [], ""
    ran: List[str] = []
    for _ in range(5):  # one step can make work for another: ProbeCondensed needs Regular, and then its width can move
        before, path = name, Path(name)
        for step in STEPS:
            old = name
            if step == "normalize":
                name = normalize_filename(name)[0]
            elif step == "regular":
                name = add_regular(name)[0]
            else:
                stem, why = arrange(Path(name).stem, groups, known=known)
                name = stem + path.suffix
            if name != old and step not in ran:
                ran.append(step)
        if name == before:
            break
    return name, ran, why


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Clean up font filenames by running three commands in a row:\n\n"
            "  1. normalize   fix the spelling and capitals of words\n"
            "  2. regular     add a missing Regular\n"
            "  3. reorder     put the words in the standard order\n\n"
            "Each file is renamed once. To do only one step, run that command."
        ),
        epilog="example:\n  filenametools pipeline fonts/ -r -n    preview the whole clean-up",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("paths", nargs="+", metavar="PATH", help="fonts or folders")
    add_options(parser)
    args = parser.parse_args(argv)
    for path in args.paths:
        if not Path(path).exists():
            parser.error(f"'{path}' isn't a file or folder. Nothing was renamed")

    cs.StatusIndicator("info").add_message(f"Pipeline: {', '.join(STEPS)}").emit()
    groups = groups_in_use()
    files = [path for root in args.paths for path in iter_target_files(Path(root), args.recursive)]
    # the family names as they are once the first two steps have run
    tidied = (Path(add_regular(normalize_filename(path.name)[0])[0]).stem for path in files if not is_variable_filename(path.name))
    known = families_with_widths(tidied, groups)
    plan, left, changed = [], [], Counter()
    for path in files:
        new, ran, why = run_steps(path.name, groups, known)
        changed.update(ran)
        if new != path.name:
            plan.append((path, path.with_name(new)))
        if why:
            left.append((path, why))
    verb = "would change" if args.dry_run else "changed"
    notes = [f"{step} {verb} {changed[step]}" for step in STEPS] if plan else []
    return rename_all(args, plan, len(files), left, notes, "not reordered")
