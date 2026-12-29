#!/usr/bin/env python3
"""
Fix the spelling and capitals of the words in font filenames.

Logic:
1. Remove spaces and start each word with a capital (only in a name with a hyphen).
2. Apply the case-sensitive and case-insensitive replacements below.
3. For Semi/Extra/Demi/Super/Ultra anchored after start or '-', strip the hyphen before the tail
   (de-hyphen), then apply COMPOUND_NORMALIZATIONS casing only when the merged token matches a
   dict key — otherwise preserve the tail's original casing (e.g. Ultra-Condensed → UltraCondensed).
4. Remaining hyphen keys from the dict (Small-Caps, Round-ed, …) merge when (^|-)(left)-(right).

The (^|-) guard leaves FontSemi-Bold unchanged: no hyphen between the family and Semi.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

# ruff: noqa: E402

import FontCore.core_console_styles as cs
from filenametools.renaming import split_copy_mark, taken
from filenametools.variable_names import is_variable_filename
import FontCore.core_file_collector as collector
from FontCore.core_font_style_dictionaries import COMPOUND_NORMALIZATIONS


# --- Normalization Dictionary ---------------------------------------------------------------------

# Case-insensitive term normalization
NORMALIZATION_DICT: dict[str, str] = {
    "smallcaps": "Smallcaps",
    "typeface": "",
}

# SemiBold is one word, Semibold. SemiCondensed and ExtraTall are not weights and stay as they are.
_SPLIT_WEIGHT = re.compile(r"(Semi|Demi|Extra|Ultra)(Bold|Black|Light|Thin|Hairline|Heavy)(?![a-z])")

# Case-sensitive term normalization (with delimiters)
CASE_SENSITIVE_DICT: dict[str, str] = {
    "It.": "Italic.",
    "Ita.": "Italic.",
    "Ital.": "Italic.",
    "Itali.": "Italic.",
    "Obl.": "Oblique.",
    "Obliq.": "Oblique.",
    "SC.": "Smallcaps.",
    "ItalicAlt.": "AltItalic.",
    "ItalicSmallCaps": "SmallcapsItalic",
    "ItalicSmallcaps": "SmallcapsItalic",
}


# --- Helpers ------------------------------------------------------------------------------------


def split_stem_and_suffixes(filename: str) -> Tuple[str, str]:
    """Split filename into stem and file extensions."""
    path = Path(filename)
    suffix = path.suffix
    if not suffix:
        return filename, ""
    return path.stem, suffix


def is_variable_font(filename: str) -> bool:
    """Check if filename indicates a variable font (case-insensitive)."""
    stem, _ = split_stem_and_suffixes(filename)
    stem_lower = stem.lower()
    # Use word boundaries to avoid false matches (e.g., "Nova" containing "var")
    patterns = [r"\bvariable\b", r"\bvar\b", r"\bvf\b"]
    return any(re.search(pattern, stem_lower) for pattern in patterns)


def capitalize_words(stem: str) -> str:
    """Start each word with a capital and remove the spaces.

    A name with no hyphen keeps its spaces: they are the only family/style break left, so `check` flags it instead.
    A family with capitals of its own (probeSans) keeps them, and so does a word after a digit (18ptBold).
    """
    family, hyphen, style = stem.partition("-")
    if not hyphen:
        return stem
    if family == family.lower():
        family = re.sub(r"(^|_)([^\W\d_])", lambda m: m[1] + m[2].upper(), family)
    stem = re.sub(
        r"([- ]+)([^\W\d_])", lambda m: ("-" if "-" in m[1] else "") + m[2].upper(), f"{family}-{style}"
    )
    return stem.replace(" ", "")


def set_words_apart(text: str, words: Sequence[str]) -> str:
    """Capitalize each named word and the letter after it: boldcondensed with Condensed is boldCondensed."""
    for word in words:
        text = re.sub(
            f"({re.escape(word)})(.?)", lambda m: m[1][0].upper() + m[1][1:] + m[2].upper(), text, flags=re.IGNORECASE
        )
    return text


def titlecase_allcaps(text: str, spare: Sequence[str]) -> str:
    """ALLCAPS becomes Allcaps, except the words to spare."""
    kept = {w.lower() for w in spare}
    return re.sub(
        r"[^\W\d_]{2,}", lambda m: m[0].capitalize() if m[0].isupper() and m[0].lower() not in kept else m[0], text
    )


def normalize_hyphens(text: str) -> str:
    """
    Collapse multiple hyphens into a single hyphen and strip leading/trailing hyphens.
    """
    collapsed = re.sub(r"-{2,}", "-", text)
    return collapsed.strip("-")


# CamelCase COMPOUND keys excluded from ci camel map (handled via literals or other paths).
_COMPOUND_HYPHEN_SKIP_CAMEL = frozenset({
    "SmallCaps",
    "ItalicSmallCaps",
    "ObliqueSmallCaps",
})

# Modifiers: (^|-)(Mod)-(tail) → de-hyphen, then COMPOUND camel lookup for casing only.
_MODIFIER_HYPHEN_WORDS = ("Ultra", "Super", "Extra", "Demi", "Semi")
_MODIFIER_REGEX_PART = "|".join(
    re.escape(w) for w in sorted(_MODIFIER_HYPHEN_WORDS, key=len, reverse=True)
)
_MODIFIER_CANONICAL: dict[str, str] = {
    m.lower(): m for m in _MODIFIER_HYPHEN_WORDS
}

_ci_compound_camel_lookup: dict[str, str] | None = None
_literal_hyphen_merge_cache: List[Tuple[str, str, str]] | None = None


def _ci_compound_camel_value_map() -> dict[str, str]:
    """Lowercased CamelCase COMPOUND keys (no hyphen/space) → canonical replacement."""

    global _ci_compound_camel_lookup
    if _ci_compound_camel_lookup is not None:
        return _ci_compound_camel_lookup
    lookup: dict[str, str] = {}
    for key, value in COMPOUND_NORMALIZATIONS.items():
        if key.startswith("Variable") or " " in key or key == "--":
            continue
        if "-" in key:
            continue
        if key in _COMPOUND_HYPHEN_SKIP_CAMEL:
            continue
        lookup[key.lower()] = value
    _ci_compound_camel_lookup = lookup
    return _ci_compound_camel_lookup


def literal_hyphen_merge_specs() -> List[Tuple[str, str, str]]:
    """Single-hyphen dict entries whose left segment is not Semi/Extra/Demi/Super/Ultra."""

    global _literal_hyphen_merge_cache
    if _literal_hyphen_merge_cache is not None:
        return _literal_hyphen_merge_cache

    mod_roots = frozenset(_MODIFIER_HYPHEN_WORDS)
    specs: dict[tuple[str, str], str] = {}
    for key, canonical in COMPOUND_NORMALIZATIONS.items():
        if "--" == key or key.startswith("Variable") or " " in key:
            continue
        if "-" not in key:
            continue
        parts = key.split("-", 1)
        if len(parts) != 2:
            continue
        left, right = parts[0], parts[1]
        if not left or not right:
            continue
        if left in mod_roots:
            continue
        specs[left, right] = canonical
    out = [(a, b, specs[a, b]) for a, b in specs]
    out.sort(key=lambda t: len(t[0]) + len(t[1]), reverse=True)
    _literal_hyphen_merge_cache = out
    return out


def sanitize_modifier_hyphens(stem: str) -> str:
    """
    Strip the hyphen between (Semi|Extra|Demi|Super|Ultra) and the tail when anchored after ^ or '-'.

    De-hyphens to Mod + tail preserving tail casing. If that merged token equals a CamelCase
    COMPOUND_NORMALIZATIONS key (case-insensitive), substitutes the dict value; otherwise leaves
    Mod canonical + tail as-is (no automatic lowercasing of the tail).
    """
    pat = re.compile(
        rf"(^|-)({_MODIFIER_REGEX_PART})-([A-Za-z0-9]+)",
        re.IGNORECASE,
    )
    ci = _ci_compound_camel_value_map()

    def repl(m: re.Match[str]) -> str:
        prefix, mod_raw, tail = m.group(1), m.group(2), m.group(3)
        mod = _MODIFIER_CANONICAL[mod_raw.lower()]
        merged_key = (mod + tail).lower()
        if merged_key in ci:
            return prefix + ci[merged_key]
        return prefix + mod + tail

    return pat.sub(repl, stem)


def merge_literal_hyphen_compounds(stem: str) -> str:
    """Apply (^|-)left-right for remaining dict hyphen keys (e.g. Small-Caps → Smallcaps)."""
    result = stem
    for left, right, canonical in literal_hyphen_merge_specs():
        pat = re.compile(
            r"(^|-)" + re.escape(left) + r"-" + re.escape(right),
            re.IGNORECASE,
        )
        result = pat.sub(lambda m, canon=canonical: m.group(1) + canon, result)
    return result


def remove_counter_suffix(filename: str) -> Tuple[str, bool]:
    """
    Remove ~### duplicate counter suffix from filename.

    Pattern: ~### where ### is 3 digits (e.g., ~001, ~002)
    Returns: (filename_without_counter, had_counter)

    Example:
        FontName-Bold~001.otf -> FontName-Bold.otf
    """
    # Match pattern like: FontName-Bold~001.otf
    # Pattern matches ~ followed by 3 digits before the file extension
    pattern = r"~(\d{3})(\.[^.]+)$"
    match = re.search(pattern, filename)

    if match:
        # Remove the ~### part, keep the extension
        base_name = filename[: match.start()]
        extension = match.group(2)
        return f"{base_name}{extension}", True

    return filename, False


# --- Normalization Logic ------------------------------------------------------------------------


def normalize_filename(
    filename: str, find: Sequence[str] = (), title_case: bool = False
) -> Tuple[str, List[str]]:
    """
    Fix the capitals, then the spelling of known terms, in a filename.

    Returns (normalized_filename, list_of_terms_replaced).
    Terms are replaced in dictionary order, first occurrence only.
    """
    # Skip variable fonts
    if is_variable_font(filename) or is_variable_filename(filename):
        return filename, []

    stem, suffixes = split_stem_and_suffixes(filename)
    if not stem:
        return filename, []
    stem, copy = split_copy_mark(stem)

    capitals = titlecase_allcaps(stem, find) if title_case else stem
    capitals = set_words_apart(capitalize_words(capitals), find)

    replaced_terms = []
    # For case-sensitive terms (which may include periods before extensions),
    # search in the full filename to catch terms like "It." before ".otf"
    result = f"{capitals}{suffixes}"

    # Process case-sensitive terms first (sorted by length, longest first)
    sorted_case_sensitive = sorted(
        CASE_SENSITIVE_DICT.items(), key=lambda x: len(x[0]), reverse=True
    )

    for find_term, replace_term in sorted_case_sensitive:
        # Case-sensitive search for the term in full filename
        pattern = re.compile(re.escape(find_term))
        match = pattern.search(result)

        if match:
            matched_text = match.group(0)
            # Skip if matched text already equals replacement (redundant)
            if matched_text == replace_term:
                continue

            # Replace the matched occurrence with normalized form
            start, end = match.span()
            # If find_term ends with period but replace_term doesn't, and we're
            # replacing before an extension, preserve the period separator
            if find_term.endswith(".") and not replace_term.endswith("."):
                # Check if next char after match is start of extension (letter after period)
                if end < len(result) and result[end : end + 1].isalnum():
                    # This looks like it might be an extension - preserve period
                    result = result[:start] + replace_term + "." + result[end:]
                else:
                    result = result[:start] + replace_term + result[end:]
            else:
                result = result[:start] + replace_term + result[end:]
            replaced_terms.append(find_term)

    # After case-sensitive processing, split again to get updated stem
    # (in case the replacement changed the extension boundary)
    updated_path = Path(result)
    result = updated_path.stem
    suffixes = updated_path.suffix

    replaced_terms += [m[0] for m in _SPLIT_WEIGHT.finditer(result)]
    result = _SPLIT_WEIGHT.sub(lambda m: m[1] + m[2].lower(), result)

    # Process case-insensitive terms (sorted by length, longest first)
    sorted_terms = sorted(
        NORMALIZATION_DICT.items(), key=lambda x: len(x[0]), reverse=True
    )

    for find_term, replace_term in sorted_terms:
        # Case-insensitive search for the whole term: TypeFaces is not Typeface
        pattern = re.compile(f"(?i:{re.escape(find_term)})(?![a-z])")
        match = pattern.search(result)

        if match:
            matched_text = match.group(0)
            # Skip if matched text already equals replacement (redundant)
            if matched_text == replace_term:
                continue

            # Replace the matched occurrence with normalized form
            start, end = match.span()
            result = result[:start] + replace_term + result[end:]
            replaced_terms.append(find_term)

    # Collapse hyphen-doubling first so Semi--Bold can become Semibold in one compound pass.
    result = normalize_hyphens(result)
    if result.count("-") > 1:  # Extra-Black is a family named Extra, and that hyphen is its only one
        result = sanitize_modifier_hyphens(result)
        result = merge_literal_hyphen_compounds(result)

    # If nothing changed at all, return the original filename
    if not replaced_terms and result == stem:
        return filename, []

    # Reconstruct full filename
    normalized_name = f"{result}{copy}{suffixes}"
    return normalized_name, replaced_terms


# --- Analysis & Preview -------------------------------------------------------------------------


def analyze_files(
    paths: List[Path],
    recursive: bool,
    remove_counter: bool = False,
    find: Sequence[str] = (),
    title_case: bool = False,
) -> dict:
    """
    Analyze files to determine what terms will be normalized and/or counters removed.
    Returns dict with analysis data.
    """
    terms_found = set()
    files_with_changes = []
    counters_removed = 0

    # Collect all font files using the file collector
    font_files = collector.collect_font_files(
        paths=[str(p) for p in paths],
        recursive=recursive,
        allowed_extensions=collector.SUPPORTED_EXTENSIONS,
    )

    # Analyze each file
    for file_path_str in font_files:
        file_path = Path(file_path_str)
        old_name = file_path.name

        # Use compute_rename to get the final name (handles both normalization and counter removal)
        decision = compute_rename(file_path, remove_counter, find, title_case)
        new_name = decision.new_name
        replaced_terms = decision.replaced_terms

        # Check if counter was removed
        had_counter = False
        if remove_counter:
            _, had_counter = remove_counter_suffix(old_name)
            if had_counter:
                counters_removed += 1

        # Include files where the name actually changes (normalization or counter removal)
        if new_name != old_name:
            files_with_changes.append(
                (file_path, old_name, new_name, replaced_terms, had_counter)
            )
            terms_found.update(replaced_terms)

    # Sort files_with_changes alphabetically by filename
    files_with_changes.sort(key=lambda x: x[0].name.lower())

    return {
        "total_files": len(font_files),
        "files_with_changes": files_with_changes,
        "terms_found": sorted(terms_found),
        "counters_removed": counters_removed,
    }


def show_preflight_preview(analysis: dict) -> None:
    """Display a preview of what will be changed."""
    cs.emit("")
    cs.StatusIndicator("info").add_message("Term Normalization Preview").emit()

    # Show statistics
    cs.emit(
        f"{cs.indent(1)}Total files scanned: {cs.fmt_count(analysis['total_files'])}"
    )
    cs.emit(
        f"{cs.indent(1)}Files requiring changes: {cs.fmt_count(len(analysis['files_with_changes']))}"
    )

    # Show terms that will be normalized
    if analysis["terms_found"]:
        cs.emit(
            f"{cs.indent(1)}Terms to normalize: {', '.join(analysis['terms_found'])}"
        )

    # Show counter removal statistics
    if analysis.get("counters_removed", 0) > 0:
        cs.emit(
            f"{cs.indent(1)}Counters to remove: {cs.fmt_count(analysis['counters_removed'])}"
        )

    cs.emit("")

    # Show ALL changes with highlighted terms
    if analysis["files_with_changes"]:
        cs.StatusIndicator("info").add_message("All changes:").emit()

        if cs.RICH_AVAILABLE:
            table = cs.create_table(show_header=True)
            if table:
                table.add_column("Original", style="lighttext", no_wrap=False)
                table.add_column("Normalized", style="lighttext", no_wrap=False)
                table.add_column("Terms", style="cyan", min_width=12)

                for file_entry in analysis["files_with_changes"]:
                    # Handle both old format (4 elements) and new format (5 elements)
                    if len(file_entry) == 5:
                        file_path, old_name, new_name, replaced_terms, had_counter = (
                            file_entry
                        )
                    else:
                        file_path, old_name, new_name, replaced_terms = file_entry
                        had_counter = False

                    # Build highlighted before/after strings
                    before_highlighted = highlight_terms_in_filename(
                        old_name, replaced_terms, style="before"
                    )
                    after_highlighted = highlight_terms_in_filename(
                        new_name, replaced_terms, style="after"
                    )

                    # Build terms info string
                    action_parts = []
                    if replaced_terms:
                        action_parts.append(", ".join(replaced_terms))
                    if had_counter:
                        action_parts.append("counter removed")
                    terms_info = ", ".join(action_parts) if action_parts else ""

                    table.add_row(before_highlighted, after_highlighted, terms_info)

                console = cs.get_console()
                console.print(table)
        else:
            # Fallback for non-Rich environments
            for file_entry in analysis["files_with_changes"]:
                # Handle both old format (4 elements) and new format (5 elements)
                if len(file_entry) == 5:
                    file_path, old_name, new_name, replaced_terms, had_counter = (
                        file_entry
                    )
                else:
                    file_path, old_name, new_name, replaced_terms = file_entry
                    had_counter = False

                action_parts = []
                if replaced_terms:
                    action_parts.append(f"normalized: {', '.join(replaced_terms)}")
                if had_counter:
                    action_parts.append("counter removed")
                terms_info = f" ({', '.join(action_parts)})" if action_parts else ""
                cs.emit(f"{cs.indent(1)}{old_name} -> {new_name}{terms_info}")

    cs.emit("")


def highlight_terms_in_filename(
    filename: str,
    terms: List[str],
    style: str = "before",
) -> str:
    """
    Highlight terms in a filename with the specified style.

    Args:
        filename: The filename to process
        terms: List of terms to highlight
        style: "before" (turquoise) or "after" (magenta)
    """
    if not cs.RICH_AVAILABLE or not terms:
        return filename

    result = filename

    # Highlight each term (case-insensitive, first occurrence only)
    for term in terms:
        pattern = re.compile(re.escape(term), re.IGNORECASE)
        match = pattern.search(result)

        if match:
            matched_text = match.group(0)
            if style == "before":
                # Highlight in the "before" filename
                result = result.replace(
                    matched_text, f"[value.before]{matched_text}[/value.before]", 1
                )
            else:  # after
                # Highlight in the "after" filename
                result = result.replace(
                    matched_text, f"[value.after]{matched_text}[/value.after]", 1
                )

    return result


# --- Main Processing Logic ----------------------------------------------------------------------


@dataclass
class RenameDecision:
    old_name: str
    new_name: str
    replaced_terms: List[str]
    destination: Path


def compute_rename(
    file_path: Path, remove_counter: bool = False, find: Sequence[str] = (), title_case: bool = False
) -> RenameDecision:
    """Compute the rename decision for a file."""
    old_name = file_path.name
    new_name, replaced_terms = normalize_filename(old_name, find, title_case)

    # Apply counter removal if requested (after normalization)
    if remove_counter:
        new_name, _ = remove_counter_suffix(new_name)

    return RenameDecision(
        old_name=old_name,
        new_name=new_name,
        replaced_terms=replaced_terms,
        destination=file_path.with_name(new_name),
    )


def perform_rename(
    file_path: Path,
    *,
    dry_run: bool,
    verbose: bool,
    remove_counter: bool = False,
    find: Sequence[str] = (),
    title_case: bool = False,
) -> Tuple[bool, str | None]:
    """Perform the actual file rename operation."""
    if is_variable_filename(file_path.name):  # set by fontrenamer from the font's tables
        return False, None
    decision = compute_rename(file_path, remove_counter, find, title_case)
    if decision.new_name == decision.old_name:
        if verbose:
            cs.StatusIndicator("unchanged").add_file(str(file_path)).emit()
        return False, None

    destination = decision.destination

    # Check if counter was removed (for messaging and conflict detection)
    _, had_counter = (
        remove_counter_suffix(file_path.name)
        if remove_counter
        else (file_path.name, False)
    )

    if taken(destination, file_path):
        # Special message for counter removal conflicts
        if remove_counter and had_counter:
            cs.StatusIndicator("warning").add_file(decision.new_name).with_explanation(
                "would create duplicate, skipping (OS will handle if needed)"
            ).emit()
        else:
            cs.StatusIndicator("warning").add_file(decision.new_name).with_explanation(
                "exists, skipping"
            ).emit()
        return False, None

    # Build info string for replaced terms and counter removal
    action_parts = []
    if decision.replaced_terms:
        action_parts.append(f"normalized: {', '.join(decision.replaced_terms)}")
    if remove_counter and had_counter:
        action_parts.append("counter removed")
    terms_info = f" ({', '.join(action_parts)})" if action_parts else ""

    # Use same StatusIndicator for both dry-run and normal mode
    # DRY prefix will be added automatically when dry_run=True
    line = cs.StatusIndicator("updated", dry_run=dry_run)
    if terms_info:
        line.add_message(terms_info.strip(" ()"))
    line.add_values(old_value=decision.old_name, new_value=destination.name).emit()

    if dry_run:
        return True, None

    try:
        file_path.rename(destination)
        return True, None
    except Exception as exc:
        return False, f"rename failed for {file_path}: {exc}"


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Fix the spelling and capitals of the words in font filenames. Spaces are removed, except in a name with "
            "no hyphen. When the new name is already taken, the file is skipped."
        )
    )
    parser.add_argument(
        "paths", nargs="+", help="fonts or folders"
    )
    parser.add_argument(
        "-r", "--recursive", action="store_true", help="include subfolders"
    )
    parser.add_argument(
        "-n", "--dry-run", action="store_true", help="preview only; change nothing"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="also list files that did not change"
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="skip the preview and start right away",
    )
    parser.add_argument(
        "-F",
        "--find",
        metavar="WORDS",
        type=lambda text: [w.strip() for w in text.split(",") if w.strip()],
        default=[],
        help="words to set apart, comma-separated: capitalize each one and the letter after it "
        "(boldcondensed with -F Condensed becomes BoldCondensed)",
    )
    parser.add_argument(
        "-t",
        "--title-case",
        action="store_true",
        help="also turn words in all capitals into title case (ALLCAPS becomes Allcaps), except the words in -F",
    )
    parser.add_argument(
        "--counter-remover",
        action="store_true",
        help="remove copy numbers such as ~001 (can't be used with --recursive)",
    )
    args = parser.parse_args(argv)

    # Validate that --counter-remover is not used with --recursive
    if args.counter_remover and args.recursive:
        parser.error("--counter-remover cannot be used with --recursive")

    return args


def main(argv: Sequence[str]) -> int:
    """Main entry point."""
    args = parse_args(argv)

    # Convert paths to Path objects
    path_objects = []
    for raw_path in args.paths:
        path = Path(raw_path)
        if path.exists():
            path_objects.append(path)
        else:
            cs.StatusIndicator("warning").add_file(raw_path).with_explanation(
                "path not found"
            ).emit()

    if not path_objects:
        cs.StatusIndicator("error").with_explanation("No valid paths to process").emit()
        return 1

    # Analyze files and show preview unless --no-preview
    if not args.no_preview:
        analysis = analyze_files(
            path_objects,
            args.recursive,
            remove_counter=args.counter_remover,
            find=args.find,
            title_case=args.title_case,
        )

        if analysis["files_with_changes"]:
            show_preflight_preview(analysis)

            # Ask for confirmation unless dry-run
            if not args.dry_run:
                action_description = "normalize terms in filenames"
                if args.counter_remover:
                    action_description = (
                        "normalize terms and remove counters in filenames"
                    )
                if not cs.prompt_confirm(
                    f"Ready to {action_description}",
                    action_prompt="Proceed with renaming?",
                    default=True,
                ):
                    cs.StatusIndicator("info").add_message("Operation cancelled").emit()
                    return 0
        else:
            cs.StatusIndicator("info").add_message(
                "No files require term normalization"
            ).emit()
            return 0

    # Process files - use same file collection as analysis
    font_files = collector.collect_font_files(
        paths=[str(p) for p in path_objects], recursive=args.recursive
    )

    total_files, changed, errors = 0, 0, 0
    for file_path_str in font_files:
        file_path = Path(file_path_str)
        total_files += 1
        did_change, error_message = perform_rename(
            file_path,
            dry_run=args.dry_run,
            verbose=args.verbose,
            remove_counter=args.counter_remover,
            find=args.find,
            title_case=args.title_case,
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
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
