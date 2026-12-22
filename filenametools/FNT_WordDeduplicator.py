#!/usr/bin/env python3
"""
Remove duplicate/repeated words in filenames while preserving delimiters.

Example:
  Widget-Süd-Wide-Süd-Wide-SemiBold.ttf -> Widget-Süd-Wide-SemiBold.ttf

Rules:
- Deduplicate case-insensitively using Unicode NFC + casefold for comparison.
- Preserve original casing and delimiters of the first occurrence.
- Remove the immediate preceding hyphen/underscore/space when a duplicate token
  is removed to avoid stray separators.
- Only alphabetic segments are considered "words"; other parts are preserved.

Safety & CLI:
- Conflicts handled via --conflict (skip|unique), default unique.
- Dry-run supported.
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path
from typing import Iterable, List, Tuple

# ruff: noqa: E402

import FontCore.core_console_styles as cs
from filenametools.renaming import iter_target_files, taken, unique_destination
from filenametools.variable_names import is_variable_filename


# --- Helpers ------------------------------------------------------------------------------------


def split_stem_and_suffixes(filename: str) -> Tuple[str, str]:
    path = Path(filename)
    suffixes = "".join(path.suffixes)
    if not suffixes:
        return filename, ""
    stem = path.name[: -len(suffixes)]
    return stem, suffixes


def tokenize_segments(basename: str) -> List[str]:
    """Split basename into word vs delimiter segments, preserving delimiters.

    Word segments include letters and their Unicode combining marks (Mn/Mc/Me),
    so sequences like "Su\u0308d" stay intact and don't leak marks when removed.
    """
    if not basename:
        return []

    def _is_mark(ch: str) -> bool:
        try:
            return unicodedata.category(ch).startswith("M")
        except Exception:
            return False

    def _is_word_char(ch: str) -> bool:
        return ch.isalpha() or _is_mark(ch)

    parts: List[str] = []
    buf: List[str] = []
    is_word_prev = _is_word_char(basename[0])
    for ch in basename:
        is_word = _is_word_char(ch)
        if is_word == is_word_prev:
            buf.append(ch)
        else:
            parts.append("".join(buf))
            buf = [ch]
            is_word_prev = is_word
    if buf:
        parts.append("".join(buf))
    return parts


def _is_alpha_part(text: str) -> bool:
    if not text:
        return False
    # Consider a part a word if it contains at least one letter. Combining marks
    # alone (rare at string start) are not treated as a separate word.
    return any(ch.isalpha() for ch in text)


def normalize_for_compare(token: str) -> str:
    """Normalize token for comparison: NFC + casefold."""
    try:
        return unicodedata.normalize("NFC", token).casefold()
    except Exception:
        return token.lower()


def deduplicate_words_in_basename(basename: str) -> Tuple[str, List[str]]:
    """Remove repeated alphabetic tokens, preserving first occurrence and delimiters.

    Returns (new_basename, removed_tokens_keys) where removed_tokens_keys are the
    normalized keys of tokens removed (for potential diagnostics).
    """
    parts = tokenize_segments(basename)
    if not parts:
        return basename, []

    seen: set[str] = set()
    removed: List[str] = []
    out_parts: List[str] = []

    for part in parts:
        if not _is_alpha_part(part):
            out_parts.append(part)
            continue

        key = normalize_for_compare(part)
        if key in seen:
            # Remove a simple preceding separator like '-', '_', or space if present
            if (
                out_parts
                and not _is_alpha_part(out_parts[-1])
                and all(ch in "-_ " for ch in out_parts[-1])
            ):
                out_parts.pop()
            removed.append(key)
            continue

        seen.add(key)
        out_parts.append(part)

    new_text = "".join(out_parts)
    # Collapse leftover multiple hyphens
    new_text = re.sub(r"-{2,}", "-", new_text)
    return new_text, removed


def build_new_filename(original_name: str) -> Tuple[str, bool]:
    stem, suffixes = split_stem_and_suffixes(original_name)
    new_stem, removed = deduplicate_words_in_basename(stem)
    return f"{new_stem}{suffixes}", bool(removed) and (
        f"{new_stem}{suffixes}" != original_name
    )




def perform_rename(
    file_path: Path,
    *,
    dry_run: bool,
    conflict: str,
    verbose: bool,
) -> Tuple[bool, str | None]:
    if is_variable_filename(file_path.name):  # set by fontrenamer from the font's tables
        return False, None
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
