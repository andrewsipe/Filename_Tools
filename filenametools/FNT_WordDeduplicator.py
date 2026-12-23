#!/usr/bin/env python3
"""
Remove repeated words from filenames, for batches of downloaded fonts that repeat long pieces.

Examples:
  Widget-Süd-Wide-Süd-Wide-SemiBold.ttf             -> Widget-Süd-Wide-SemiBold.ttf
  ProbeCondensed-ProbeCondensedRegularItalic.ttf    -> ProbeCondensed-RegularItalic.ttf
  Probe-Variable-Variable.ttf                       -> Probe-Variable.ttf
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path
from typing import Iterable, Tuple

# ruff: noqa: E402

import FontCore.core_console_styles as cs
from filenametools.renaming import iter_target_files, taken, unique_destination


# --- Helpers ------------------------------------------------------------------------------------


def split_stem_and_suffixes(filename: str) -> Tuple[str, str]:
    path = Path(filename)
    suffixes = "".join(path.suffixes)
    if not suffixes:
        return filename, ""
    stem = path.name[: -len(suffixes)]
    return stem, suffixes


def normalize_for_compare(token: str) -> str:
    """Normalize token for comparison: NFC + casefold."""
    try:
        return unicodedata.normalize("NFC", token).casefold()
    except Exception:
        return token.lower()


def _strip_repeated_start(stem: str) -> str:
    """Drop everything before a separator when it is repeated right after it: AB-ABBold becomes AB-Bold."""
    for sep in re.finditer(r"[-_ ]", stem):
        left, right = stem[: sep.start()], stem[sep.end() :]
        rest = right[len(left) :]
        same = normalize_for_compare(right[: len(left)]) == normalize_for_compare(left)
        if left and same and rest.strip("-_ ") and not rest[0].islower():
            return f"{left}{sep.group()}{rest.lstrip('-_ ')}"
    return stem


def deduplicate_words(stem: str) -> str:
    """Keep the first of each repeated word, with its spelling and separator."""
    new = re.sub(r"(?<=[^-_ ])[-_ ]?Variable([-_ ])(?=Variable)", r"\1", stem)
    new = _strip_repeated_start(new)
    seen: set[str] = set()
    kept = carried = ""
    for sep, word in re.findall(r"([-_ ]*)([^-_ ]*)", new):
        key = normalize_for_compare(word)
        if key in seen and any(ch.isalpha() for ch in key):
            carried = carried or sep
            continue
        seen.add(key)
        kept += (carried or sep if word else sep) + word  # AB_Probe-AB_Black keeps its hyphen
        carried = ""
    if "-" in stem and "-" not in kept:
        return stem  # Probe-Probe: the style would be gone
    return kept


def build_new_filename(original_name: str) -> Tuple[str, bool]:
    stem, suffixes = split_stem_and_suffixes(original_name)
    new_name = f"{deduplicate_words(stem)}{suffixes}"
    return new_name, new_name != original_name


def perform_rename(
    file_path: Path,
    *,
    dry_run: bool,
    conflict: str,
    verbose: bool,
) -> Tuple[bool, str | None]:
    old_name = file_path.name
    new_name, changed = build_new_filename(old_name)

    if not changed:
        if verbose:
            cs.StatusIndicator("unchanged").add_file(str(file_path)).emit()
        return False, None

    destination = file_path.with_name(new_name)
    if taken(destination, file_path):
        if conflict == "skip":
            if verbose:
                cs.StatusIndicator("warning").add_file(new_name).with_explanation(
                    "exists, skipping"
                ).emit()
            return False, None
        if conflict == "unique":
            destination = unique_destination(destination)

    # Use same StatusIndicator for both dry-run and normal mode
    # DRY prefix will be added automatically when dry_run=True
    cs.StatusIndicator("updated", dry_run=dry_run).add_message(
        f"rename in {cs.fmt_file(str(file_path.parent))}"
    ).add_values(old_value=old_name, new_value=destination.name).emit()

    if dry_run:
        return True, None

    try:
        file_path.rename(destination)
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, f"rename failed for {file_path}: {exc}"


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Remove duplicate/repeated words in filenames, preserving delimiters."
        )
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="File(s) and/or director(y/ies) to process",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="include subfolders",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="preview only; change nothing",
    )
    parser.add_argument(
        "--conflict",
        choices=("skip", "unique"),
        default="unique",
        help="when the new name is already taken: skip the file or add a number (unique) (default: unique)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="also list files that did not change, with more detail",
    )
    return parser.parse_args(argv)


def main(argv: Iterable[str]) -> int:
    args = parse_args(argv)
    total_files = 0
    changed = 0
    errors = 0

    for raw_path in args.paths:
        path = Path(raw_path)
        if not path.exists():
            cs.StatusIndicator("warning").add_file(raw_path).with_explanation(
                "path not found"
            ).emit()
            continue

        for file_path in iter_target_files(path, args.recursive):
            total_files += 1
            did_change, error_message = perform_rename(
                file_path,
                dry_run=args.dry_run,
                conflict=args.conflict,
                verbose=args.verbose,
            )
            if did_change:
                changed += 1
            if error_message is not None:
                errors += 1
                cs.StatusIndicator("error").with_explanation(error_message).emit()


    cs.fmt_processing_summary(
        dry_run=args.dry_run,
        updated=changed,
        unchanged=max(total_files - changed - errors, 0),
        errors=errors,
    )
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
