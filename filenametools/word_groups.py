"""The word groups `reorder` knows (weights, widths, slopes, optical), and the `groups` command that shows and edits them.

The built-in words come from FontCore. Edits live in a text file of their own, one per line (`weights + Slim`), and only
`reorder` and `pipeline` read them: a word that is right for every tool belongs in FontCore.
"""

from __future__ import annotations

import argparse
import re
import sys
import textwrap
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import FontCore.core_console_styles as cs
from FontCore.core_font_style_dictionaries import MODIFIERS, OPTICAL_BASES, SLOPE_BASES, WEIGHT_WORDS, WIDTH_BASES

Groups = Dict[str, Set[str]]
MODIFIER = f"(?:X+|(?:{'|'.join(sorted(MODIFIERS))}) ?)"
_LINE = re.compile(r"(weights|widths|slopes|optical) ([+-]) (\S.*)")


def builtin() -> Groups:
    compounds = {m.lower() + w for m in MODIFIERS for w in WEIGHT_WORDS}  # Semibold is Semi + bold
    return {
        "weights": {w.capitalize() for w in WEIGHT_WORDS - compounds if w.isalpha()},
        "widths": set(WIDTH_BASES),
        "slopes": set(SLOPE_BASES),
        "optical": set(OPTICAL_BASES) | {"Titling"},
    }


@lru_cache(maxsize=None)
def group_pattern(words: Tuple[str, ...]) -> re.Pattern:
    longest = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"(?:{MODIFIER}?(?:{longest})|{MODIFIER}(?:{longest.lower()}))(?![a-z])")


def _file() -> Path:
    return Path.home() / ".config" / "filenametools" / "groups.txt"


def edits() -> List[Tuple[str, str, str]]:
    """The saved edits as (group, "+" or "-", word)."""
    found = []
    lines = _file().read_text(encoding="utf-8").splitlines() if _file().exists() else []
    for number, line in enumerate(lines, 1):
        m = _LINE.fullmatch(line.strip())
        if m:
            found.append(m.groups())
        elif line.strip():
            print(f"{_file()}: line {number} isn't an edit like 'weights + Slim', so it's ignored", file=sys.stderr)
    return found


def load(changes: Sequence[Tuple[str, str, str]] = ()) -> Groups:
    """The built-in groups with the given edits applied."""
    groups = builtin()
    for group, sign, word in changes:
        (groups[group].add if sign == "+" else groups[group].discard)(word)
    return groups


def groups_in_use() -> Groups:
    """The groups with your edits, after saying which lists you changed."""
    changes = edits()
    for group in dict.fromkeys(g for g, _, _ in changes):
        cs.StatusIndicator("info").add_message(f"Using your {group} list (see: filenametools groups {group})").emit()
    return load(changes)


def _save(changes: List[Tuple[str, str, str]]) -> None:
    _file().parent.mkdir(parents=True, exist_ok=True)
    _file().write_text("".join(f"{g} {sign} {word}\n" for g, sign, word in changes), encoding="utf-8")


def _edit(group: str, add: List[str], remove: List[str]) -> str:
    """Save the changed words. Returns what is wrong instead, and then saves nothing."""
    changes = edits()
    for sign, words in (("+", add), ("-", remove)):
        for word in words:
            groups = load(changes)
            home = next((g for g, known in groups.items() if known and group_pattern(tuple(known)).fullmatch(word)), None)
            if "-" in word or not word[0].isalnum():
                return f"'{word}' can't be used: a word has no hyphen and starts with a letter or a number"
            if sign == "+" and home:
                return f"{word} is already in {home}" + ("" if home == group else ". Remove it there first")
            if sign == "-" and word not in groups[group]:
                return f"{word} isn't in the {group} list"
            undone = (group, "-" if sign == "+" else "+", word)
            changes = [c for c in changes if c != undone] if undone in changes else [*changes, (group, sign, word)]
    _save(changes)
    return ""


def _show(group: str) -> None:
    changes = edits()
    words = sorted(load(changes)[group], key=str.lower)
    print(f"{group} ({len(words)} words)")
    print(textwrap.fill(", ".join(words), 100, initial_indent="  ", subsequent_indent="  "))
    for sign, label in (("+", "You added"), ("-", "You removed")):
        mine = [w for g, s, w in changes if (g, s) == (group, sign)]
        if mine:
            print(f"  {label}: {', '.join(mine)}")


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Show the word groups that reorder uses, and change them. Your changes are saved for reorder only.",
        epilog="Example: filenametools groups weights --add Slim,Fett",
    )
    words = lambda text: [w.strip() for w in text.split(",") if w.strip()]  # noqa: E731
    parser.add_argument("group", nargs="?", choices=list(builtin()), help="the group to show or change (default: list them all)")
    parser.add_argument("--add", type=words, default=[], metavar="WORDS", help="add words to the group, comma-separated")
    parser.add_argument("--remove", type=words, default=[], metavar="WORDS", help="take words out of the group, comma-separated")
    parser.add_argument("--reset", action="store_true", help="go back to the built-in words of the group")
    args = parser.parse_args(argv)

    if not args.group:
        if args.add or args.remove or args.reset:
            parser.error("say which group to change: weights, widths, slopes or optical")
        for group, known in load(edits()).items():
            print(f"  {group:<8} {len(known):>3} words, such as {', '.join(sorted(known)[:3])}")
        print("\nSee one with: filenametools groups weights")
        return 0
    if args.reset:
        _save([c for c in edits() if c[0] != args.group])
    problem = _edit(args.group, args.add, args.remove) if args.add or args.remove else ""
    if problem:
        parser.error(f"{problem}. Nothing was changed")
    _show(args.group)
    if args.group != "optical":
        print(f"  Each one also counts with {', '.join(sorted(MODIFIERS))} or X in front.")
    return 0
