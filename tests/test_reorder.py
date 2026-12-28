"""`reorder` puts widths, slopes and optical words in place, or moves words before or after others; `groups` edits the word lists."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from filenametools.reorder import arrange, families_with_widths, move
from filenametools.word_groups import builtin

ROOT = Path(__file__).resolve().parents[1]
GROUPS = builtin()


def _cli(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "filenametools", *map(str, args)],
        capture_output=True, text=True, cwd=ROOT, timeout=120, stdin=subprocess.DEVNULL,
    )


def _text(r) -> str:
    return " ".join((r.stdout + r.stderr).split())


def _names(folder) -> list:
    return sorted(p.stem for p in folder.iterdir())


@pytest.mark.parametrize(
    "stem, expected",
    [
        ("Probe-BoldCondensed", "Probe-CondensedBold"),
        ("Probe-ItalicBoldExtraCondensed", "Probe-ExtraCondensedBoldItalic"),
        ("Probe-DisplayBold", "ProbeDisplay-Bold"),
        ("Probe-TitlingBold", "ProbeTitling-Bold"),
        ("ProbeCondensed-Light", "Probe-CondensedLight"),
        ("Probe-CursiveBold", "Probe-BoldCursive"),
        ("Probe-Bold Condensed", "Probe-CondensedBold"),  # no gap left behind
        ("Probe-ItalicBold~001", "Probe-BoldItalic~001"),
        ("Probe-ItalicBold (2)", "Probe-BoldItalic (2)"),
        ("Probe-ExtraLightCondensed", "Probe-CondensedExtraLight"),  # Extra belongs to Light here
        ("Probe-57RegularCondensed", "Probe-57CondensedRegular"),
    ],
)
def test_the_standard_order(stem, expected):
    assert arrange(stem, GROUPS)[0] == expected
    assert arrange(expected, GROUPS)[0] == expected  # a second run changes nothing


@pytest.mark.parametrize(
    "stem",
    [
        "Probe-TextureBold", "Probe-BoldReversed", "Probe-FinestBold",  # part of a longer word
        "Probe-RegularSmallcaps", "Probe-LargeBold",  # Large and Small move only when named
        "ProbeCursive-Bold", "ProbeItalic-Bold", "WideProbe-Bold",  # part of the family name
        "ProbeWide-CondensedBold",  # the style has its own width
        "Probe-57CondensedRoman", "Probe-No2CondensedBold", "Probe-LNarrowBold", "Probe-XLWideBold",  # codes stay in front
        "Probe-Text", "Probe-Display",  # would leave no style
        "Probe-MediumItalic.v2",
    ],
)
def test_names_the_standard_order_leaves_alone(stem):
    assert arrange(stem, GROUPS)[0] == stem


@pytest.mark.parametrize("others, stem, expected", [
    (["ProbeInktrapSoft-Bold"], "ProbeExtendedInktrapSoft-BoldItalic", "ProbeInktrapSoft-ExtendedBoldItalic"),
    (["ProbeWideSoft-Bold"], "ProbeExtendedSoft-Bold", "ProbeSoft-ExtendedBold"),  # two widths, and no normal one
    (["Probe Soft-Bold"], "Probe Wide Soft-Bold", "Probe Soft-WideBold"),
    (["Probe-Bold", "ProbeWideRule-Light"], "ProbeWideRule-Bold", "ProbeWideRule-Bold"),  # part of the name
    (["ProbeSoft-Bold"], "ProbeWideSoft-CondensedBold", "ProbeWideSoft-CondensedBold"),  # the style has its own width
])
def test_a_width_inside_a_family_moves_when_the_other_names_show_it_is_one(others, stem, expected):
    known = families_with_widths([*others, stem], GROUPS)
    assert arrange(stem, GROUPS, known=known)[0] == expected
    assert arrange(expected, GROUPS, known=families_with_widths([*others, expected], GROUPS))[0] == expected
    assert bool(arrange(stem, GROUPS, known=known)[1]) == ("Rule" in stem)  # it says so when it can't tell


@pytest.mark.parametrize("command", [("reorder",), ("reorder", "widths"), ("pipeline",)])
def test_a_width_inside_a_family_moves_from_the_command_line(tmp_path, command):
    for stem in ("ProbeSoft-Bold", "ProbeWideSoft-Bold", "GadgetWideRule-Bold"):
        (tmp_path / f"{stem}.otf").touch()
    r = _cli(*command, tmp_path, "--no-preview")
    assert _names(tmp_path) == ["GadgetWideRule-Bold", "ProbeSoft-Bold", "ProbeSoft-WideBold"]
    assert "middle of the family name" in _text(r)


@pytest.mark.parametrize("stem", ["ProbeBoldCondensed", "Probe-Condensed-Bold", "-Bold", "Probe-"])
def test_a_name_without_exactly_one_hyphen_is_left_alone_and_says_why(stem):
    for new, why in (arrange(stem, GROUPS), move(stem, "Bold", "after", "widths", GROUPS)):
        assert new == stem and "hyphen" in why


@pytest.mark.parametrize(
    "stem, what, place, where, expected",
    [
        ("Probe-SuperblackCompact", "weights:Superblack,Superthin", "after", "widths:Compact", "Probe-CompactSuperblack"),
        ("Probe-SuperthinCompact", "weights,Superblack,Superthin", "after", "widths,Compact", "Probe-CompactSuperthin"),
        ("Probe-BlackCondensed", "weights:Superblack", "after", "widths:Compact", "Probe-CondensedBlack"),
        ("Probe-FettSchmal", "weights:Fett", "after", "widths:Schmal", "Probe-SchmalFett"),
        ("Probe-CompactSuperblack", "Superblack", "before", "widths", "Probe-SuperblackCompact"),
        ("Probe-Super black Compact", "weights:Super black", "after", "widths", "Probe-CompactSuper black"),
        # a named word goes right beside the other side, and takes its number along
        ("Probe-AltBoldItalic", "Alt", "after", "weights", "Probe-BoldAltItalic"),
        ("Probe-Alt4LightItalic", "Alt", "after", "weights", "Probe-LightAlt4Italic"),
        ("Probe-MinusBoldItalic", "Minus,Plus", "before", "slopes", "Probe-BoldMinusItalic"),
        ("Probe-PlusMinusBoldItalic", "Minus,Plus", "before", "slopes", "Probe-BoldMinusPlusItalic"),
        ("Probe-CondensedTextBold", "Text", "before", "widths", "Probe-TextCondensedBold"),
        ("Probe-AltNormalBold", "Alt", "after", "weights", "Probe-NormalBoldAlt"),
        # no width or slope in the name: the word goes where one would be
        ("Probe-MinusBold", "Minus,Plus", "before", "slopes", "Probe-BoldMinus"),
        ("Probe-BoldText", "Text", "before", "widths", "Probe-TextBold"),
        ("Probe-AltItalic", "Alt", "after", "weights", "Probe-AltItalic"),  # a weight's place can't be known
        # a whole group moves only when it is on the wrong side of something that is there
        ("Probe-BoldSoftCondensed", "widths", "before", "weights", "Probe-CondensedBoldSoft"),
        ("Probe-BoldSoftCondensed", "weights", "after", "widths", "Probe-SoftCondensedBold"),
        ("Probe-BoldAltItalic", "slopes", "after", "weights", "Probe-BoldAltItalic"),
        ("Probe-300Light", "weights", "after", "widths", "Probe-300Light"),
        ("Probe-UltraCondensedBold", "weights", "after", "widths", "Probe-UltraCondensedBold"),
        ("Probe-ExtraBlackCondensed", "Black", "after", "widths", "Probe-ExtraBlackCondensed"),  # ExtraBlack is not Black
        # the hyphen
        ("Probe-LargeBold", "Large", "before", "hyphen", "ProbeLarge-Bold"),
        ("Probe-Large", "Large", "before", "hyphen", "Probe-Large"),
        ("Probe-CondensedTextBold", "Text", "after", "hyphen", "Probe-TextCondensedBold"),
        ("ProbeText-Bold", "Text", "after", "hyphen", "Probe-TextBold"),
        ("Probe Foo Display-Bold", "Foo", "after", "hyphen", "Probe Display-FooBold"),
        ("Foo-Bold", "Foo", "after", "hyphen", "Foo-Bold"),
    ],
)
def test_moving_words_before_or_after_others(stem, what, place, where, expected):
    assert move(stem, what, place, where, GROUPS)[0] == expected
    assert move(expected, what, place, where, GROUPS)[0] == expected


def test_reorder_renames_everything_in_one_run(tmp_path):
    for stem in ("Probe-ItalicBoldCondensed", "Probe-DisplayBold", "Probe-Condensed-Light", "Probe-CondensedBold"):
        (tmp_path / f"{stem}.otf").touch()
    (tmp_path / "notes-BoldCondensed.txt").touch()
    r = _cli("reorder", tmp_path, "--no-preview")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _names(tmp_path) == ["Probe-Condensed-Light", "Probe-CondensedBold", "Probe-CondensedBoldItalic", "ProbeDisplay-Bold", "notes-BoldCondensed"]
    assert "Updated 2" in _text(r) and "hyphen" in _text(r)
    assert "Probe-Condensed-Light.otf: no hyphen, or more than one" in _text(_cli("reorder", "-n", "-v", tmp_path))


def test_the_preview_changes_nothing_and_neither_does_no_answer(tmp_path):
    (tmp_path / "Probe-BoldCondensed.otf").touch()
    r = _cli("reorder", "-n", tmp_path)
    assert "Probe-CondensedBold.otf" in _text(r) and "Would update 1" in _text(r)
    assert _cli("reorder", tmp_path).returncode == 0
    assert _names(tmp_path) == ["Probe-BoldCondensed"]


def test_one_part_only_by_group_and_by_the_old_names(tmp_path):
    for args in (("reorder", "widths"), ("reorder-widths",)):
        (tmp_path / "Probe-ItalicBoldWide.otf").touch()
        assert _cli(*args, "--no-preview", tmp_path).returncode == 0
        assert _names(tmp_path) == ["Probe-WideItalicBold"]
        next(tmp_path.iterdir()).unlink()


def test_moving_words_from_the_command_line_in_any_argument_order(tmp_path):
    (tmp_path / "Probe-AltBold.otf").touch()
    assert _cli("reorder", "Alt", "--after", "weights", tmp_path, "--no-preview").returncode == 0
    assert _names(tmp_path) == ["Probe-BoldAlt"]


def test_a_taken_name_gets_a_number(tmp_path):
    (tmp_path / "Probe-BoldWide.otf").write_bytes(b"A")
    (tmp_path / "Probe-WideBold.otf").write_bytes(b"B")
    _cli("reorder", "--no-preview", tmp_path)
    assert _names(tmp_path) == ["Probe-WideBold", "Probe-WideBold (1)"]
    assert (tmp_path / "Probe-WideBold.otf").read_bytes() == b"B"


@pytest.mark.parametrize(
    "args, says",
    [
        (["weights:Super", "black", "--after", "widths"], "quotes"),  # an unquoted space: nothing may be renamed
        (["Alt"], "--before"),
        (["weights"], "--before"),
        (["Alt", "--after", "hyphen", "--before", "widths"], "not allowed"),
        (["hyphen", "--after", "weights"], "hyphen"),
    ],
)
def test_unclear_commands_stop_before_renaming(tmp_path, args, says):
    (tmp_path / "Probe-BoldCondensed.otf").touch()
    r = _cli("reorder", *args, tmp_path, "--no-preview")
    assert r.returncode == 2 and says in _text(r), _text(r)
    assert _names(tmp_path) == ["Probe-BoldCondensed"]


# ---- groups ----------------------------------------------------------------------------------------------

def test_groups_shows_the_words():
    assert all(g in _text(_cli("groups")) for g in ("weights", "widths", "slopes", "optical"))
    assert "Condensed" in _text(_cli("groups", "widths"))


def test_an_added_word_is_remembered_and_reset_forgets_it(tmp_path, own_home):
    font = tmp_path / "Probe-AltSlim.otf"
    font.touch()
    run = lambda: _cli("reorder", "Alt", "--after", "weights", "-n", tmp_path)  # noqa: E731
    assert "Would update 0" in _text(run())
    assert _cli("groups", "weights", "--add", "Slim,Fett").returncode == 0
    assert (own_home / ".config/filenametools/groups.txt").exists()
    assert "Slim" in _text(_cli("groups", "weights"))
    out = _text(run())
    assert "Probe-SlimAlt.otf" in out and "your weights list" in out  # an old edit can't surprise anyone
    assert _cli("groups", "weights", "--reset").returncode == 0
    assert "Would update 0" in _text(run())


def test_a_removed_word_is_no_longer_in_the_group_and_can_come_back(tmp_path):
    (tmp_path / "Probe-BookBold.otf").touch()
    run = lambda: _text(_cli("reorder", "weights", "--after", "widths", "-n", tmp_path))  # noqa: E731
    _cli("groups", "widths", "--add", "Book")  # refused: Book is a weight
    assert "Book" not in _text(_cli("groups", "widths"))
    assert _cli("groups", "weights", "--remove", "Book").returncode == 0
    assert "You removed: Book" in _text(_cli("groups", "weights"))
    assert _cli("groups", "weights", "--add", "Book").returncode == 0
    assert "You removed" not in _text(_cli("groups", "weights"))
    assert "Would update 0" in run()


def test_groups_says_what_it_cannot_do(own_home):
    for args, says in (
        (("colors",), "colors"), (("--add", "Slim"), "which group"), (("weights", "--add", "Superblack"), "already"),
        (("weights", "--add", "Display"), "optical"), (("weights", "--remove", "Slim"), "isn't in"), (("weights", "--add", "A-B"), "hyphen"),
    ):
        r = _cli("groups", *args)
        assert r.returncode == 2 and says in _text(r), (args, _text(r))
    assert not (own_home / ".config").exists()


def test_a_line_the_groups_file_cannot_use_is_named_and_ignored(own_home):
    f = own_home / ".config/filenametools/groups.txt"
    f.parent.mkdir(parents=True)
    f.write_text("weights + Slim\nnonsense\n")
    out = _text(_cli("groups", "weights"))
    assert "Slim" in out and "line 2" in out


def test_the_groups_start_from_fontcore():
    from FontCore import core_font_style_dictionaries as d

    assert GROUPS["slopes"] == set(d.SLOPE_BASES) and GROUPS["widths"] == set(d.WIDTH_BASES)
    assert GROUPS["optical"] == set(d.OPTICAL_BASES) | {"Titling"}
    assert {"Bold", "Regular", "Book"} <= GROUPS["weights"]
