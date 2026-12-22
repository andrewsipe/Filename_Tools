#!/usr/bin/env python3
"""
Capitalize the first letter and the first letter after each hyphen/underscore/space in filenames.
Underscores and spaces are then removed; hyphens are preserved.

Optional post-passes on the basename stem:

  -t, --title-case
      Convert fully-uppercase alphabetic words (2+ letters) to Title Case before
      any other transform, e.g. ALLCAPS -> Allcaps. Mixed-case words are left
      untouched. Words listed via -F/--find are skipped, so you can protect
      specific acronyms (e.g. -F RGB -t leaves RGB alone).

  -w, --widths
      After FontCore width tokens (Condensed, ExtraWide, ...), uppercase only the
      next character when it is lowercase (e.g. Condensedbold); existing capitals
      are left as-is.

  -F, --find LIST
      Comma-separated substrings; each match (case-insensitive) is left as-is.
      Only a following lowercase letter is uppercased (Cutb -> CutB); existing
      capitals are not changed. Example: -F 'Cut,Rough,Print'

Examples:
  my-file.ttf          -> My-File.ttf
  my_file_name.otf     -> MyFileName.otf
  my file-name.ttf     -> MyFile-Name.ttf
  ALLCAPS-NAME.ttf (-t) -> Allcaps-Name.ttf

By default only the basename (without extension) is transformed. Use
--include-extension to also transform the extension portion.

Safety:
- By default, on conflicts a unique name like "name (1).ext" is generated, then
  cleaned up to remove the " (n)" suffix when possible.
- Use --conflict=skip to skip conflicting files.

Usage:
  python FNT_CapitalizeAfterHyphen.py PATH [PATH ...]
  python FNT_CapitalizeAfterHyphen.py DIR -r -w -F Cut,Rough
  python FNT_CapitalizeAfterHyphen.py DIR -t -F RGB
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, Sequence, Tuple

# ruff: noqa: E402

import FontCore.core_console_styles as cs
from filenametools.renaming import iter_target_files, taken, unique_destination
from filenametools.variable_names import is_variable_filename
from FontCore.core_font_style_dictionaries import ALL_WIDTH_TERMS


def titlecase_allcaps_words(text: str, exclude: Sequence[str] | None = None) -> str:
    """Convert fully-uppercase alphabetic runs (2+ letters) to Title Case.

    Examples:
      "ALLCAPS"        -> "Allcaps"
      "ALLCAPS-NAME"   -> "Allcaps-Name"
      "AllCaps"        -> "AllCaps"   (already mixed case, left alone)
      "RGB" with exclude=["rgb"] -> "RGB" (protected)

    Only alphabetic characters are considered part of a "word"; digits,
    hyphens, underscores, and spaces act as boundaries and are passed through
    unchanged. Words that case-insensitively match an entry in `exclude`
    (e.g. names passed via -F/--find) are left untouched.
    """
    if not text:
        return text

    exclude_lower = {e.strip().lower() for e in (exclude or []) if e.strip()}

    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isalpha():
            j = i
            while j < n and text[j].isalpha():
                j += 1
            word = text[i:j]
            if len(word) > 1 and word.isupper() and word.lower() not in exclude_lower:
                out.append(word[0].upper() + word[1:].lower())
            else:
                out.append(word)
            i = j
        else:
            out.append(ch)
            i += 1

    return "".join(out)


def transform_segment_capitalize_after_hyphen(text: str) -> str:
    """Return text capitalizing the first alphabetical character and those following
    '-', '_' or space. Remove '_' and space; preserve '-'.

    Examples:
      "my_file name" -> "MyFileName"
      "my-file name" -> "My-FileName"
    """
    if not text:
        return text

    out: list[str] = []
    capitalize_next = True  # Capitalize the first alphabetical character

    for ch in text:
        if ch == "-":
            out.append(ch)
            capitalize_next = True
            continue
        if ch == "_" or ch == " ":
            # Remove these delimiters but capitalize the next letter
            capitalize_next = True
            continue

        if capitalize_next and ch.isalpha():
            out.append(ch.upper())
            capitalize_next = False
        else:
            out.append(ch)

    return "".join(out)


def _sorted_width_terms_by_length(width_terms: Iterable[str]) -> list[str]:
    """Longest-first so e.g. ExtraCondensed matches before Condensed."""
    return sorted(set(width_terms), key=len, reverse=True)


def capitalize_after_width_terms(text: str, width_terms: Iterable[str]) -> str:
    """After each case-insensitive width token, uppercase the following char only when it is a
    lowercase letter; uppercase (or non-letter) is left unchanged."""
    terms = _sorted_width_terms_by_length(width_terms)
    if not terms or not text:
        return text

    out: list[str] = []
    i = 0
    while i < len(text):
        matched_len = 0
        for term in terms:
            tl = len(term)
            if i + tl <= len(text) and text[i : i + tl].lower() == term.lower():
                matched_len = tl
                break
        if matched_len:
            end = i + matched_len
            out.append(text[i:end])
            if end < len(text):
                nxt = text[end]
                if nxt.isalpha() and nxt.islower():
                    out.append(nxt.upper())
                    i = end + 1
                    continue
            i = end
        else:
            out.append(text[i])
            i += 1

    return "".join(out)


def capitalize_after_needles(text: str, needles: Sequence[str]) -> str:
    """Make each needle a word of its own: uppercase its first letter and the letter right after it,
    only where they are lowercase (non-overlapping, left to right)."""
    s = text
    for raw in needles:
        needle = raw.strip()
        if not needle:
            continue
        nl = needle.lower()
        nlen = len(needle)
        parts: list[str] = []
        i = 0
        while i < len(s):
            if i + nlen <= len(s) and s[i : i + nlen].lower() == nl:
                end = i + nlen
                parts.append(s[i].upper() + s[i + 1 : end])
                if end < len(s):
                    c = s[end]
                    if c.isalpha() and c.islower():
                        parts.append(c.upper())
                        i = end + 1
                        continue
                i = end
            else:
                parts.append(s[i])
                i += 1
        s = "".join(parts)
    return s


def build_new_filename(
    original_name: str,
    include_extension: bool,
    *,
    widths: bool = False,
    find_needles: Sequence[str] | None = None,
    title_case: bool = False,
) -> str:
    """Construct a new filename by transforming characters after '-'.

    If include_extension is False, transforms only the stem, preserving
    the full extension (including multi-part extensions like .tar.gz).
    """
    original_path = Path(original_name)
    if "-" not in original_path.stem:
        return original_name  # no hyphen: the spaces are the only family/style break left, so `check` flags it instead
    if include_extension:
        transformed = original_path.name
        if title_case:
            transformed = titlecase_allcaps_words(transformed, find_needles)
        transformed = transform_segment_capitalize_after_hyphen(transformed)
        if widths:
            transformed = capitalize_after_width_terms(transformed, ALL_WIDTH_TERMS)
        if find_needles:
            transformed = capitalize_after_needles(transformed, find_needles)
        return transformed

    stem = original_path.stem
    suffix = "".join(original_path.suffixes)
    if title_case:
        stem = titlecase_allcaps_words(stem, find_needles)
    new_stem = transform_segment_capitalize_after_hyphen(stem)
    if widths:
        new_stem = capitalize_after_width_terms(new_stem, ALL_WIDTH_TERMS)
    if find_needles:
        new_stem = capitalize_after_needles(new_stem, find_needles)
    return f"{new_stem}{suffix}"


def compute_rename(
    file_path: Path,
    include_extension: bool,
    *,
    widths: bool = False,
    find_needles: Sequence[str] | None = None,
    title_case: bool = False,
) -> Tuple[str, str]:
    """Compute old->new name mapping (basename only), without touching disk."""
    old_name = file_path.name
    new_name = build_new_filename(
        old_name,
        include_extension,
        widths=widths,
        find_needles=find_needles,
        title_case=title_case,
    )
    return old_name, new_name


def perform_rename(
    file_path: Path,
    include_extension: bool,
    dry_run: bool,
    conflict_strategy: str,
    verbose: bool,
    *,
    widths: bool = False,
    find_needles: Sequence[str] | None = None,
    title_case: bool = False,
) -> None:
    if is_variable_filename(file_path.name):  # set by fontrenamer from the font's tables
        return 
    old_name, new_name = compute_rename(
        file_path,
        include_extension,
        widths=widths,
        find_needles=find_needles,
        title_case=title_case,
    )

    if new_name == old_name:
        if verbose:
            cs.StatusIndicator("unchanged").add_file(str(file_path)).with_explanation(
                "skip (no change)"
            ).emit()
        return

    destination = file_path.with_name(new_name)
    if taken(destination, file_path):
        if conflict_strategy == "skip":
            cs.StatusIndicator("warning").add_file(file_path.name).with_explanation(
                f"skip (exists): {file_path.name} -> {new_name}"
            ).emit()
            return
        elif conflict_strategy == "unique":
            destination = unique_destination(destination)

    # Use same StatusIndicator for both dry-run and normal mode
    # DRY prefix will be added automatically when dry_run=True
    cs.StatusIndicator("updated", dry_run=dry_run).add_message("renamed").add_values(
        old_value=file_path.name, new_value=destination.name
    ).emit()

    if dry_run:
        return

    try:
        file_path.rename(destination)
    except Exception as exc:  # noqa: BLE001
        cs.StatusIndicator("error").add_file(str(file_path)).with_explanation(
            f"Error: failed to rename {file_path} -> {destination.name}: {exc}"
        ).emit()


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Capitalize the first letter and after each hyphen/underscore/space; remove '_' and spaces."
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
        "-e",
        "--include-extension",
        action="store_true",
        help="Also transform the extension portion",
    )
    parser.add_argument(
        "-t",
        "--title-case",
        action="store_true",
        help=(
            "Convert fully-uppercase words (2+ letters) to Title Case before other "
            "transforms, e.g. ALLCAPS -> Allcaps. Words matched by -F/--find are "
            "skipped, so you can protect specific acronyms (e.g. -F RGB -t)."
        ),
    )
    parser.add_argument(
        "-w",
        "--widths",
        action="store_true",
        help=(
            "After FontCore width terms, uppercase only the following character when "
            "it is a lowercase letter; already-uppercase is unchanged "
            "(e.g. condensedbold -> CondensedBold)."
        ),
    )
    parser.add_argument(
        "-F",
        "--find",
        metavar="WORDS",
        help=(
            "words to set apart, comma-separated: capitalize each one and the letter after it "
            "(boldcondensed -> BoldCondensed with -F Condensed). Existing capitals stay. "
            "Matching ignores case and also finds the word inside longer words. "
            "Also protects exact-word matches from --title-case"
        ),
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
    any_target = False
    find_needles: list[str] = []
    if args.find:
        find_needles = [p.strip() for p in args.find.split(",") if p.strip()]

    # Main renaming pass
    for raw_path in args.paths:
        path = Path(raw_path)
        if not path.exists():
            cs.StatusIndicator("warning").add_file(raw_path).with_explanation(
                "Warning: path not found"
            ).emit()
            continue

        for file_path in iter_target_files(path, args.recursive):
            any_target = True
            perform_rename(
                file_path=file_path,
                include_extension=args.include_extension,
                dry_run=args.dry_run,
                conflict_strategy=args.conflict,
                verbose=args.verbose,
                widths=args.widths,
                find_needles=find_needles or None,
                title_case=args.title_case,
            )


    if not any_target:
        cs.StatusIndicator("info").add_message("nothing to do").emit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
