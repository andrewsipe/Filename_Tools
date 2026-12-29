"""What every renaming command shares: which files it touches and when a new name is taken."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterator, Sequence, Tuple

import FontCore.core_console_styles as cs
from FontCore.core_file_collector import iter_font_files


def iter_target_files(root: Path, recursive: bool) -> Iterator[Path]:
    """The font files at root (a file or a folder), never other files and never hidden ones."""
    for path in iter_font_files([root], recursive):
        yield Path(path)


_COPY_MARK = re.compile(r"(?<=[^-\s])(?:\s*\(\d+\)|\s*~\d+|(?:\s+[Cc]|C)opy\s?\d*)\s*$")


def split_copy_mark(stem: str) -> Tuple[str, str]:
    """The name and the mark of a copied file at its end, if any: " copy 2", " (1)" or "~001"."""
    mark = _COPY_MARK.search(stem)
    return (stem[: mark.start()], mark[0]) if mark else (stem, "")


def taken(destination: Path, source: Path) -> bool:
    """True when another file has the new name. A Mac disk sees Probe-bold and Probe-Bold as one name."""
    return destination.exists() and not destination.samefile(source)


def unique_destination(destination: Path) -> Path:
    """The first free 'Name (n).ext' next to destination."""
    counter = 1
    candidate = destination
    while candidate.exists():
        candidate = destination.with_name(f"{destination.stem} ({counter}){destination.suffix}")
        counter += 1
    return candidate


def add_options(parser: argparse.ArgumentParser) -> None:
    """The options that rename_all reads, plus -r."""
    parser.add_argument("-r", "--recursive", action="store_true", help="include subfolders")
    parser.add_argument("-n", "--dry-run", action="store_true", help="preview only; change nothing")
    parser.add_argument("--no-preview", action="store_true", help="skip the preview and start right away")
    parser.add_argument(
        "--conflict", choices=("skip", "unique"), default="unique",
        help="when the new name is already taken: skip the file or add a number (unique) (default: unique)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="also list the names that were left alone, and why")


def rename_all(
    args: argparse.Namespace,
    plan: Sequence[Tuple[Path, Path]],
    total: int,
    left: Sequence[Tuple[Path, str]],
    notes: Sequence[str] = (),
    left_label: str = "left alone",
) -> int:
    """Preview the planned (old, new) paths, ask, rename and sum up. `left` holds the files left alone, and why."""
    preview = args.dry_run or not args.no_preview
    if preview:
        for path, new in plan:
            cs.StatusIndicator("updated", dry_run=True).add_values(old_value=path.name, new_value=new.name).emit()
    if plan and not args.dry_run and not args.no_preview:
        count = "1 font" if len(plan) == 1 else f"{len(plan)} fonts"
        if not cs.prompt_confirm("", action_prompt=f"Rename {count}?", default=True):
            cs.StatusIndicator("info").add_message("Nothing was renamed").emit()
            return 0

    renamed, problems = 0, 0
    for path, new in plan:
        if args.dry_run:
            renamed += 1
            continue
        if taken(new, path):
            if args.conflict == "skip":
                cs.StatusIndicator("warning").add_file(path.name).with_explanation(f"{new.name} exists, so it's skipped").emit()
                continue
            new = unique_destination(new)
        try:
            path.rename(new)
        except OSError as exc:
            problems += 1
            cs.StatusIndicator("error").add_file(path.name).with_explanation(f"couldn't be renamed: {exc}").emit()
            continue
        renamed += 1
        if not preview:
            cs.StatusIndicator("updated").add_values(old_value=path.name, new_value=new.name).emit()

    if args.verbose:
        for path, why in left:
            cs.StatusIndicator("unchanged").add_message(f"{path.name}: {why}").emit()
    notes = [*notes, *(f"{sum(w == why for _, w in left)} {left_label}: {why}" for why in dict.fromkeys(w for _, w in left))]
    cs.fmt_processing_summary(
        dry_run=args.dry_run, updated=renamed, unchanged=total - renamed - problems, errors=problems, additional_info=notes,
    )
    return 1 if problems else 0
