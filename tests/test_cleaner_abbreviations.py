"""`cleaner` expands only listed abbreviations, only in the style. It never guesses what a short piece means."""

import pytest

from filenametools.FontFiles_Cleaner import expand_abbreviations


@pytest.mark.parametrize(
    "stem, expected",
    [
        ("Probe-Cond", "Probe-Condensed"),
        ("Probe-BdIt", "Probe-BoldItalic"),
        ("Probe-Reg", "Probe-Regular"),
        ("Probe-Text-Cond-Black", "Probe-Text-Condensed-Black"),
        # these were guesses: the first known word that starts with the same letters
        ("Probe-R250", "Probe-R250"),
        ("Probe-No2Bold", "Probe-No2Bold"),
        ("Probe-Extra", "Probe-Extra"),
        ("Probe-B", "Probe-B"),
        # the family name is never touched
        ("Post-Bold", "Post-Bold"),
        ("R41_Probe-Light", "R41_Probe-Light"),
        ("ProbeLT-BdIt", "ProbeLT-BoldItalic"),
        ("ProbeReg", "ProbeReg"),  # no hyphen, so family and style can't be told apart
    ],
)
def test_only_listed_abbreviations_in_the_style_are_expanded(stem, expected):
    assert expand_abbreviations(f"{stem}.otf") == (f"{expected}.otf", stem != expected)
