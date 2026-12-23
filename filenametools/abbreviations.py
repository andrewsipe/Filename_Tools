"""The abbreviations that `cleaner` expands in its heavier workflows."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

ABBREV_RULES: Dict[str, str] = {
    "Blk": "Black",
    "Bd": "Bold",
    "Bk": "Book",
    "Cd": "Condensed",
    "Cn": "Condensed",
    "Cnd": "Condensed",
    "Cond": "Condensed",
    "DBb": "Demibold",
    "DmBd": "Demibold",
    "DemBd": "Demibold",
    "DmBold": "Demibold",
    "DemBold": "Demibold",
    "Exp": "Expanded",
    "XCn": "ExtraCondensed",
    "XCnd": "ExtraCondensed",
    "XCond": "ExtraCondensed",
    "ExCn": "ExtraCondensed",
    "ExCnd": "ExtraCondensed",
    "ExCond": "ExtraCondensed",
    "ExtraCond": "ExtraCondensed",
    "XBd": "Extrabold",
    "XBold": "Extrabold",
    "ExBd": "Extrabold",
    "ExBold": "Extrabold",
    "XLt": "Extralight",
    "ExLt": "Extralight",
    "XLight": "Extralight",
    "ExLight": "Extralight",
    "It": "Italic",
    "Ita": "Italic",
    "italic": "Italic",
    "Lt": "Light",
    "Md": "Medium",
    "Med": "Medium",
    "Nr": "Narrow",
    "Nar": "Narrow",
    "Obl": "Oblique",
    "Obliq": "Oblique",
    "Rg": "Regular",
    "Reg": "Regular",
    "Rnd": "Round",
    "SmBd": "Semibold",
    "SemBd": "Semibold",
    "SemiBd": "Semibold",
    "SmBold": "Semibold",
    "SemBold": "Semibold",
    "SmLt": "Semilight",
    "SemLt": "Semilight",
    "SemiLt": "Semilight",
    "SmLight": "Semilight",
    "SemLight": "Semilight",
    "SmCd": "SemiCondensed",
    "SmCnd": "SemiCondensed",
    "SmCond": "SemiCondensed",
    "SemiCd": "SemiCondensed",
    "SemiCnd": "SemiCondensed",
    "SemiCond": "SemiCondensed",
    "Ult": "Ultra",
    "UltBd": "Ultrabold",
    "UltBold": "Ultrabold",
    "UltLt": "Ultralight",
    "UltLight": "Ultralight",
    "UltraCond": "UltraCondensed",
    "GX": "Variable",
    "VF": "Variable",
    "Var": "Variable",
    "Wd": "Wide",
    "Wid": "Wide",
    "SC": "Smallcaps",
}

# The abbreviations that only start the word they stand for (Cond, Condensed) run after the others.
_NON_TRUNCATED = {a: x for a, x in ABBREV_RULES.items() if not x.lower().startswith(a.lower())}
_TRUNCATED = {a: x for a, x in ABBREV_RULES.items() if a not in _NON_TRUNCATED}


def tokenize_style_segments(basename: str) -> List[str]:
    if not basename:
        return []
    parts: List[str] = []
    buf: List[str] = []
    is_alpha_prev = basename[0].isalpha()
    for ch in basename:
        is_alpha = ch.isalpha()
        if is_alpha == is_alpha_prev:
            buf.append(ch)
        else:
            parts.append("".join(buf))
            buf = [ch]
            is_alpha_prev = is_alpha
    if buf:
        parts.append("".join(buf))
    return parts


def _is_alpha_part(text: str) -> bool:
    return bool(text) and text[0].isalpha()


def _lookahead_matches_remainder(
    parts: List[str],
    index: int,
    token: str,
    abbrev_low: str,
    expansion_low: str,
) -> bool:
    remainder_needed = expansion_low[len(abbrev_low) :]
    if not remainder_needed:
        return False
    token_low = token.lower()
    in_token_remainder = token_low[len(abbrev_low) :]
    collected = in_token_remainder
    j = index + 1
    while len(collected) < len(remainder_needed) and j < len(parts):
        nxt = parts[j]
        if _is_alpha_part(nxt):
            collected += nxt.lower()
        j += 1
    if len(collected) < len(remainder_needed):
        return False
    return collected[: len(remainder_needed)] == remainder_needed


def safe_expand_abbrev(
    parts: List[str],
    index: int,
    token: str,
    abbrev: str,
    expansion: str,
) -> Optional[str]:
    if not token or not abbrev:
        return None
    token_low = token.lower()
    abbrev_low = abbrev.lower()
    expansion_low = expansion.lower()
    if token_low.startswith(expansion_low):
        return None
    if token_low == abbrev_low:
        if expansion_low.startswith(abbrev_low) and _lookahead_matches_remainder(
            parts, index, token, abbrev_low, expansion_low
        ):
            return None
        return expansion
    if token_low.startswith(abbrev_low):
        remainder_current = token[len(abbrev) :]
        if not remainder_current or remainder_current[0].isupper():
            if expansion_low.startswith(abbrev_low) and _lookahead_matches_remainder(
                parts, index, token, abbrev_low, expansion_low
            ):
                return None
            return f"{expansion}{remainder_current}"
    if (
        expansion_low.startswith(abbrev_low)
        and len(abbrev) < len(expansion)
        and token_low.endswith(abbrev_low)
    ):
        pos = len(token) - len(abbrev)
        if pos >= 1 and token[pos].isupper():
            return f"{token[:pos]}{expansion}"
    if token_low.endswith(abbrev_low):
        pos = len(token) - len(abbrev)
        if pos >= 1 and token[pos].isupper():
            return f"{token[:pos]}{expansion}"
    pos_infix = token.find(abbrev)
    if pos_infix > 0:
        end = pos_infix + len(abbrev)
        left_boundary = token[pos_infix - 1].islower() and token[pos_infix].isupper()
        right_boundary = (end == len(token)) or token[end].isupper()
        if left_boundary and right_boundary:
            return f"{token[:pos_infix]}{expansion}{token[end:]}"
    return None


def apply_abbreviation_rules_to_basename(
    basename: str, rules: Dict[str, str]
) -> Tuple[str, List[Tuple[str, str]]]:
    parts = tokenize_style_segments(basename)
    if not parts:
        return basename, []
    changes: List[Tuple[str, str]] = []
    new_parts: List[str] = []
    for idx, part in enumerate(parts):
        if not _is_alpha_part(part):
            new_parts.append(part)
            continue
        replaced = False
        for abbrev in sorted(rules.keys(), key=len, reverse=True):
            expansion = rules[abbrev]
            candidate = safe_expand_abbrev(parts, idx, part, abbrev, expansion)
            if candidate is not None and candidate != part:
                changes.append((part, candidate))
                new_parts.append(candidate)
                replaced = True
                break
        if not replaced:
            new_parts.append(part)
    new_basename = "".join(new_parts)
    return new_basename, changes


def expand(style: str) -> str:
    """BdIt becomes BoldItalic."""
    for rules in (_NON_TRUNCATED, _TRUNCATED):
        style = apply_abbreviation_rules_to_basename(style, rules)[0]
    return style
