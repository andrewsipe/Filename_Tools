"""normalize, dedupe-words, regular and numbers: what each does to a name, and what it must leave alone."""

import pytest

from filenametools.FNT_Normalizer import normalize_filename
from filenametools.FNT_NumberWordConverter import build_new_filename as numbers
from filenametools.FNT_RegularInserterEnhanced import build_new_filename as regular
from filenametools.FNT_WordDeduplicator import build_new_filename as dedupe


def _normalize(stem, **options):
    return normalize_filename(f"{stem}.otf", **options)[0].removesuffix(".otf")


@pytest.mark.parametrize(
    "stem, expected",
    [
        ("Probe-SemiBold", "Probe-Semibold"),
        ("Probe-Semi Bold", "Probe-Semibold"),
        ("Probe-Extra Light", "Probe-Extralight"),
        ("Probe-SemiBoldItalic", "Probe-SemiboldItalic"),
        ("Probe-Semi Condensed", "Probe-SemiCondensed"),
        ("Probe-XX Condensed", "Probe-XXCondensed"),
        ("Probe-Small Caps", "Probe-Smallcaps"),
        ("Probe-BoldIt", "Probe-BoldItalic"),
        ("Probe-SemiLarge", "Probe-SemiLarge"),  # an optical size, not Semilight
        ("Probe-ExtraTallNeutralItalic", "Probe-ExtraTallNeutralItalic"),
        ("Probe-SemiBackslant", "Probe-SemiBackslant"),
        # capitals
        ("Probe-bold-italic", "Probe-Bold-Italic"),
        ("probe sans-bold", "ProbeSans-Bold"),
        ("Probe - bold", "Probe-Bold"),
        ("Probe-18ptBold", "Probe-18ptBold"),
        ("probeSans-Bold", "probeSans-Bold"),  # a family with capitals of its own
        ("AB_ProbeSans-Bold", "AB_ProbeSans-Bold"),
        ("Extra-Black", "Extra-Black"),  # a family named Extra: its only hyphen stays
        ("Probe-Extra-Black", "Probe-Extrablack"),
        ("ProbeTypeface-Bold", "Probe-Bold"),
        ("ProbeTypeFaces-Bold", "ProbeTypeFaces-Bold"),
        ("ab_probe-bold", "Ab_Probe-Bold"),
        # no hyphen: the spaces are all that shows where the family ends
        ("Probe Bold Italic", "Probe Bold Italic"),
        ("ProbeSemiBold", "ProbeSemibold"),
        # a copy mark stays as it is, so it can still be seen
        ("Probe-Semi Bold copy 2", "Probe-Semibold copy 2"),
        ("Probe-BoldIt~001", "Probe-BoldItalic~001"),
        ("Probe-bold (1)", "Probe-Bold (1)"),
        # Regular is the `regular` command's job
        ("Probe-ScriptPro", "Probe-ScriptPro"),
    ],
)
def test_normalize(stem, expected):
    assert _normalize(stem) == expected
    assert _normalize(expected) == expected


def test_normalize_sets_named_words_apart():
    assert _normalize("Probe-extracondensedbold", find=["condensed"]) == "Probe-ExtraCondensedBold"
    assert _normalize("Probe-cutbold", find=["cut", "rough"]) == "Probe-CutBold"


def test_normalize_title_case_spares_the_named_words():
    assert _normalize("PROBE RGB-BOLD", find=["RGB"], title_case=True) == "ProbeRGB-Bold"


@pytest.mark.parametrize(
    "stem, expected",
    [
        ("ProbeCondensed-ProbeCondensedRegularItalic", "ProbeCondensed-RegularItalic"),
        ("Probe-Condensed-Probe-CondensedBold", "Probe-Condensed-Bold"),
        ("AB_Probe-AB_ProbeBold", "AB_Probe-Bold"),
        ("Probe-Variable-Variable", "Probe-Variable"),
        ("ProbeVariable-Variable", "Probe-Variable"),
        ("ProbeVariable-VariableItalic", "Probe-VariableItalic"),
        ("Widget-Süd-Wide-Süd-Wide-SemiBold", "Widget-Süd-Wide-SemiBold"),
        ("AB_Probe-AB_Black", "AB_Probe-Black"),
        ("Probe-ProbertBold", "Probe-ProbertBold"),  # another word, not a repeat
        ("X37_X51-Bold", "X37_X51-Bold"),
        ("Probe-Probe", "Probe-Probe"),  # the style would be gone
        ("Variable-Variable", "Variable-Variable"),
        ("Probe-WidthVariableItalic", "Probe-WidthVariableItalic"),
    ],
)
def test_dedupe_words(stem, expected):
    assert dedupe(f"{stem}.ttf") == (f"{expected}.ttf", stem != expected)


@pytest.mark.parametrize(
    "stem, expected",
    [
        ("Probe-Light-Italic", "Probe-Light-Italic"),
        ("Probe-Black-Condensed-Italic", "Probe-Black-Condensed-Italic"),
        ("Probe-Mono-Ultra-Italic", "Probe-Mono-Ultra-Italic"),
        ("Probe-Mono-Italic", "Probe-Mono-RegularItalic"),
        ("Black-Probe-Italic", "Black-Probe-RegularItalic"),  # the family's own name comes first
        ("Probe Italic", "Probe Italic"),
        ("ProbeItalic", "ProbeItalic"),
        ("Probe", "Probe-Regular"),
        ("ProbeCondensed", "ProbeCondensed-Regular"),
        ("Probe Sans Outline", "Probe Sans Outline"),  # Outline may be the style
        ("Probe-ExtraCondensed", "Probe-ExtraCondensedRegular"),
        ("Probe-XXWideItalic", "Probe-XXWideRegularItalic"),
        ("Probe-Condensedish", "Probe-Condensedish"),
        ("Probe~001", "Probe-Regular~001"),
        ("Probe-Italic copy", "Probe-RegularItalic copy"),
    ],
)
def test_regular_adds_no_second_weight(stem, expected):
    assert regular(f"{stem}.otf")[0] == f"{expected}.otf"


@pytest.mark.parametrize(
    "stem, expected",
    [
        ("Probe-12Point", "Probe-12Point"),
        ("Probe-PointBold", "Probe-PointBold"),
        ("Probe-TwoPointFive", "Probe-2Point5"),
        ("Probe-OneHundred", "Probe-100"),
        ("ProbeTwo-Bold", "Probe2-Bold"),
    ],
)
def test_numbers_does_not_read_point_as_a_number(stem, expected):
    assert numbers(f"{stem}.otf")[0] == f"{expected}.otf"
