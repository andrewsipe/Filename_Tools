"""Put the words of a style in the standard order, or move words before or after others: `filenametools reorder`."""

from __future__ import annotations

import argparse
import re
from functools import lru_cache
from pathlib import Path
from typing import Collection, List, NamedTuple, Sequence, Tuple

import FontCore.core_console_styles as cs

from filenametools.renaming import iter_target_files, taken, unique_destination
from filenametools.variable_names import is_variable_filename
from filenametools.word_groups import MODIFIER, Groups, builtin, edits, group_pattern, load

STANDARD = ("widths", "slopes", "optical")  # the groups with a place of their own
_ENDING = re.compile(r"(\.[^-]*|~\d+| copy| ?\(\d+\)| \d+|#\d+)$", re.IGNORECASE)  # copy marks and .v2 stay last
_CODE = re.compile(r"(No)?\d+(pt)?|[A-Z]{1,3}")  # 57Condensed, LNarrow: a code in front of the width stays in front
_NOT_ONE_HYPHEN = "no hyphen, or more than one"
_NO_STYLE = "nothing would be left after the hyphen"


class Found(NamedTuple):
    start: int
    end: int
    kind: str  # the group, or the word itself when it was named


class Side(NamedTuple):
    words: List[str]
    groups: List[str]


def parse_side(text: str) -> Side:
    """`weights:Slim,Fett` (or with a comma): lowercase group names, and words to look for."""
    parts = [p.strip() for p in re.split("[:,]", text) if p.strip()]
    known = {*builtin(), "hyphen"}
    return Side([p for p in parts if p.lower() not in known], [p.lower() for p in parts if p.lower() in known])


@lru_cache(maxsize=None)
def _word_pattern(word: str, known: bool) -> re.Pattern:
    before = "" if known else f"{MODIFIER}?"  # XSmall is one word, but Bold is not part of ExtraBold
    after = r"(?!\d)" if word[-1].isdigit() else r"(?![a-z])\d*"  # Alt4 keeps its number
    return re.compile(f"{before}{re.escape(word)}{after}")


def find(text: str, groups: Groups, words: Sequence[str] = ()) -> List[Found]:
    """The known words in text. The longest match wins, so UltraCondensed is a width and never the weight Ultra."""
    known = set().union(*groups.values())
    patterns = [(w, _word_pattern(w, w in known)) for w in words]
    patterns += [(g, group_pattern(tuple(sorted(listed)))) for g, listed in groups.items() if listed]
    found, at = [], 0
    while at < len(text):
        hits = [(m.end(), kind) for kind, p in patterns if (m := p.match(text, at))]
        if hits:
            end, kind = max(hits, key=lambda h: h[0])  # a tie goes to the word that was named
            found.append(Found(at, end, kind))
            at = end
        else:
            at += 1
    return found


def _split(stem: str) -> Tuple[str, str, str]:
    """(family, style, ending), or empty strings when the name doesn't have exactly one hyphen with text on both sides."""
    m = _ENDING.search(stem) if "-" in stem else None
    ending = m.group(0) if m else ""
    family, _, style = stem[: len(stem) - len(ending)].partition("-")
    return (family, style, ending) if family and style and "-" not in style else ("", "", "")


def _without(text: str, taken_out: Sequence[Found]) -> str:
    for f in sorted(taken_out, reverse=True):
        text = text[: f.start] + text[f.end :]
    return text


def _tidy(text: str) -> str:
    return re.sub(" {2,}", " ", text).strip()  # close the gap a moved word leaves


def _front(style: str, found: Sequence[Found]) -> int:
    """Where a width goes: the start of the style, or after a code that stands there."""
    code = style[: found[0].start] if found else ""
    return len(code) if _CODE.fullmatch(code) else 0


def arrange(stem: str, groups: Groups, parts: Collection[str] = STANDARD) -> Tuple[str, str]:
    """The stem as Family[Optical]-[Width][the rest][Slope], and why it was left alone if it was."""
    family, style, ending = _split(stem)
    if not style:
        return stem, _NOT_ONE_HYPHEN
    found, why = find(style, groups), ""
    pick = lambda kind: [f for f in found if f.kind == kind and kind in parts]  # noqa: E731
    text = lambda some: "".join(style[f.start : f.end] for f in some)  # noqa: E731
    widths, slopes, optical = pick("widths"), pick("slopes"), pick("optical")
    if optical and not _tidy(_without(style, optical)):
        optical, why = [], _NO_STYLE
    width = text(widths)
    if "widths" in parts and not width:
        last = find(family, groups)[-1:]
        if last and last[0].kind == "widths" and last[0].start and last[0].end == len(family):
            family, width = family[: last[0].start], family[last[0].start :]
    code = style[: _front(style, found)] if width else ""
    rest = _without(style, widths + slopes + optical)[len(code) :]
    return f"{_tidy(family + text(optical))}-{_tidy(code + width + rest.lstrip() + text(slopes))}{ending}", why


def move(stem: str, what: str, place: str, where: str, groups: Groups) -> Tuple[str, str]:
    """The stem with WHAT moved "before" or "after" WHERE, and why it was left alone if it was.

    A word that was named goes right beside WHERE. A whole group moves only when it is on the wrong side of it.
    """
    family, style, ending = _split(stem)
    if not style:
        return stem, _NOT_ONE_HYPHEN
    moving, target = parse_side(what), parse_side(where)
    words = [*moving.words, *(w for w in target.words if w not in moving.words)]
    # a named word belongs to the side that names it, even when a group on the other side has it too
    kinds = {*moving.words, *moving.groups}
    found = find(style, groups, words)
    mine = [f for f in found if f.kind in kinds]
    listed = lambda f: (words.index(f.kind) if f.kind in words else -1, f.start)  # named words go in the order given  # noqa: E731
    joined = lambda text, some: "".join(text[f.start : f.end] for f in sorted(some, key=listed))  # noqa: E731
    rest = _without(style, mine)

    if target.groups == ["hyphen"]:
        if place == "before":
            if not mine or not _tidy(rest):
                return stem, _NO_STYLE if mine else ""
            return f"{_tidy(family + joined(style, mine))}-{_tidy(rest)}{ending}", ""
        ours = [f for f in find(family, groups, words) if f.kind in kinds and (f.kind in moving.words or f.end == len(family))]
        if _tidy(_without(family, ours)):
            return f"{_tidy(_without(family, ours))}-{_tidy(joined(family, ours) + joined(style, mine) + rest)}{ending}", ""
        return stem, ""

    beside = [f for f in found if f.kind not in kinds and f.kind in (*target.words, *target.groups)]
    if not mine:
        return stem, ""
    if beside:
        at = beside[0].start if place == "before" else beside[-1].end
        if moving.groups and all(f.end <= at if place == "before" else f.start >= at for f in mine):
            return stem, ""
        at -= sum(f.end - f.start for f in mine if f.start < at)
    elif moving.groups or target.groups not in (["widths"], ["slopes"]):
        return stem, ""
    else:  # no width or slope in this name: use its standard place, so uprights and italics match
        at = _front(rest, find(rest, groups, words)) if target.groups == ["widths"] else len(rest)
    return f"{family}-{_tidy(rest[:at] + joined(style, mine) + rest[at:])}{ending}", ""


def parse_args(argv: Sequence[str]) -> Tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(
        usage="%(prog)s [widths|slopes|optical] PATH ... [options]\n"
        "       %(prog)s WHAT (--before | --after) WHERE PATH ... [options]",
        description=(
            "Put the words of a filename in order: Family[Optical]-[Width][the rest][Slope].\n"
            "Name one group to do only that part. With --before or --after, only WHAT moves."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
WHAT and WHERE:
  weights, widths, slopes, optical   a group (see or change them: filenametools groups)
  Alt,Outline                        your own words, exactly as written in the filename
  weights:Slim,Fett                  a group and your own words
  hyphen                             the hyphen, only as WHERE

A word you name goes right beside WHERE. A whole group moves only when it's on the wrong side.
A word with a space needs quotes: "weights:Super black"

examples:
  filenametools reorder fonts/ -r -n                         the standard order, preview only
  filenametools reorder widths fonts/                        only the widths
  filenametools reorder Alt --after weights fonts/           Probe-AltBold -> Probe-BoldAlt
  filenametools reorder "Minus,Plus" --before slopes fonts/  Probe-MinusBoldItalic -> Probe-BoldMinusItalic
  filenametools reorder Large --before hyphen fonts/         Probe-LargeBold -> ProbeLarge-Bold""",
    )
    parser.add_argument("paths", nargs="+", metavar="PATH", help="fonts or folders")
    side = parser.add_mutually_exclusive_group()
    side.add_argument("--before", metavar="WHERE", help="move WHAT to just before WHERE")
    side.add_argument("--after", metavar="WHERE", help="move WHAT to just after WHERE")
    parser.add_argument("-r", "--recursive", action="store_true", help="include subfolders")
    parser.add_argument("-n", "--dry-run", action="store_true", help="preview only; change nothing")
    parser.add_argument("--no-preview", action="store_true", help="skip the preview and start right away")
    parser.add_argument(
        "--conflict", choices=("skip", "unique"), default="unique",
        help="when the new name is already taken: skip the file or add a number (unique) (default: unique)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="also list the names that were left alone, and why")
    return parser, parser.parse_intermixed_args(argv)


def main(argv: Sequence[str]) -> int:
    parser, args = parse_args(argv)
    where, place = args.before or args.after, "before" if args.before else "after"
    what, paths = "", args.paths
    first = parse_side(paths[0])
    if where or (first.groups and not first.words):
        what, paths = paths[0], paths[1:]
    if not where and not set(first.groups if what else ()) <= set(STANDARD):
        parser.error(f"{what} has no place of its own. Say where it goes with --before or --after")
    if where and "hyphen" in first.groups:
        parser.error("the hyphen can't be moved. It can only be the WHERE, as in --before hyphen")
    if where and "hyphen" in parse_side(where).groups and parse_side(where) != Side([], ["hyphen"]):
        parser.error("use hyphen on its own, without other words or groups")
    if not paths:
        parser.error("add the fonts or folders to rename")
    for path in paths:  # a mistyped command must not rename half of what was meant
        if not Path(path).exists():
            hint = "" if where else "To move a word, add --before or --after. "
            parser.error(f"'{path}' isn't a file or folder. Nothing was renamed. {hint}A word with a space needs quotes around it")

    changes = edits()
    groups = load(changes)
    for group in groups:
        if any(g == group for g, _, _ in changes):
            cs.StatusIndicator("info").add_message(f"Using your {group} list (see: filenametools groups {group})").emit()

    plan, left, total = [], [], 0
    for root in paths:
        for path in iter_target_files(Path(root), args.recursive):
            total += 1
            if is_variable_filename(path.name):  # set by fontrenamer from the font's tables
                continue
            new, why = move(path.stem, what, place, where, groups) if where else arrange(path.stem, groups, first.groups if what else STANDARD)
            if new != path.stem:
                plan.append((path, path.with_name(new + path.suffix)))
            if why:
                left.append((path, why))

    preview = args.dry_run or not args.no_preview
    if preview:
        for path, new in plan:
            cs.StatusIndicator("updated", dry_run=True).add_values(old_value=path.name, new_value=new.name).emit()
    if plan and not args.dry_run and not args.no_preview:
        count = "1 font" if len(plan) == 1 else f"{len(plan)} fonts"
        if not cs.prompt_confirm(f"{count} will be renamed", action_prompt=f"Rename {count}?", default=True):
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
    notes = [f"{sum(w == why for _, w in left)} left alone: {why}" for why in dict.fromkeys(w for _, w in left)]
    cs.fmt_processing_summary(
        dry_run=args.dry_run, updated=renamed, unchanged=total - renamed - problems, errors=problems, additional_info=notes,
    )
    return 1 if problems else 0
