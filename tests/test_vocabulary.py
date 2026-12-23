"""One vocabulary: the tools read their term lists from FontCore, so a word added there reaches every tool."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest
from FontCore import core_font_style_dictionaries as d

ROOT = Path(__file__).resolve().parents[1]


def mod(name):
    return importlib.import_module(f"filenametools.{name}")


def test_hyphen_terms_come_from_fontcore():
    for name in ("FNT_HyphenationConsistency", "FNT_StyleNameExpander"):
        m = mod(name)
        assert m.HYPHEN_LEFT_TERMS == set(d.HYPHEN_LEFT_TERMS), name
        assert m.HYPHEN_RIGHT_TERMS == set(d.HYPHEN_RIGHT_TERMS), name
        assert m.COMPOUND_PREFIXES == set(d.COMPOUND_PREFIXES), name


def test_the_unused_stat_lists_are_gone():
    assert not hasattr(d, "ELIDABLE_WEIGHT_NAMES")
    assert not hasattr(d, "ELIDABLE_WIDTH_NAMES")


def _regular(tmp_path, stem):
    (tmp_path / f"{stem}.otf").touch()
    result = subprocess.run(
        [sys.executable, "-m", "filenametools", "regular", str(tmp_path)],
        capture_output=True, text=True, cwd=ROOT, timeout=120, stdin=subprocess.DEVNULL,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return [p.stem for p in tmp_path.iterdir()][0]


@pytest.mark.parametrize(
    "stem, expected",
    [
        ("Probe-Italic", "Probe-RegularItalic"),
        ("Probe-Oblique", "Probe-RegularOblique"),
        ("Probe-Cursive", "Probe-RegularCursive"),
        ("Probe-Slanted", "Probe-RegularSlanted"),
        ("Probe-Backslant", "Probe-RegularBackslant"),
        ("Probe-Kursiv", "Probe-RegularKursiv"),
        ("Probe-Condensed", "Probe-CondensedRegular"),
        ("Probe-Compact", "Probe-CompactRegular"),
        ("Probe-Display", "Probe-Display"),  # ambiguous: left for review
        ("Probe-Carved", "Probe-Carved"),
        ("Probe-Bold", "Probe-Bold"),
        ("Probe-Roman", "Probe-Roman"),
    ],
)
def test_regular_uses_the_shared_slope_and_width_words(tmp_path, stem, expected):
    assert _regular(tmp_path, stem) == expected
