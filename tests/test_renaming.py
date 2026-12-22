"""Renaming commands touch only fonts, never overwrite one, and never add a copy number for a change of capitals."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from filenametools.cli import TARGETS

ROOT = Path(__file__).resolve().parents[1]
LOOK_ONLY = {"check", "patterns", "corpus"}
NOT_FONTS = ["photo-reg.jpg", "my-notes.txt", "Invoice (1).pdf", "list-Bold Bold.txt", "memo-One.doc", "deck-Semi Bold.key"]


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "filenametools", *args],
        capture_output=True, text=True, cwd=ROOT, timeout=120, stdin=subprocess.DEVNULL,
    )


@pytest.mark.parametrize("target", sorted(set(TARGETS) - LOOK_ONLY - {"reorder-replace"}))
def test_other_files_are_left_alone(tmp_path, target):
    for name in NOT_FONTS:
        (tmp_path / name).write_bytes(b"")
    _run(target, str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(NOT_FONTS)


def test_a_change_of_capitals_gets_no_copy_number(tmp_path):
    (tmp_path / "Probe-bold.otf").write_bytes(b"")
    _run("capitalize", str(tmp_path))
    assert [p.name for p in tmp_path.iterdir()] == ["Probe-Bold.otf"]


def test_a_taken_name_gets_a_number_and_overwrite_is_gone(tmp_path):
    (tmp_path / "Probe-Reg.otf").write_bytes(b"A")
    (tmp_path / "Probe-Regular.otf").write_bytes(b"B")
    assert _run("abbreviations", "--conflict", "overwrite", str(tmp_path)).returncode == 2
    _run("abbreviations", str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Probe-Regular (1).otf", "Probe-Regular.otf"]
    assert (tmp_path / "Probe-Regular.otf").read_bytes() == b"B"


@pytest.mark.parametrize("target", ["cleaner", "capitalize"])
def test_the_gaps_stay_when_there_is_no_hyphen(tmp_path, target):
    (tmp_path / "Probe Semi Bold Italic.otf").write_bytes(b"")
    (tmp_path / "Probe_bold-italic.otf").write_bytes(b"")
    _run(target, str(tmp_path))
    names = sorted(p.name for p in tmp_path.iterdir())
    assert "Probe Semi Bold Italic.otf" in names, names
    assert "ProbeBold-Italic.otf" in names, names


def test_capitalize_sets_a_named_word_apart(tmp_path):
    for name in ("Probe-boldcondensed.otf", "Probe-extracondensedbold.otf", "Probe-cutbold.otf"):
        (tmp_path / name).write_bytes(b"")
    _run("capitalize", "-F", "condensed,cut", str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "Probe-BoldCondensed.otf", "Probe-CutBold.otf", "Probe-ExtraCondensedBold.otf",
    ]


def test_the_old_capitalize_name_still_works(tmp_path):
    (tmp_path / "Probe-bold.otf").write_bytes(b"")
    assert _run("capitalize-after-hyphen", str(tmp_path)).returncode == 0
    assert [p.name for p in tmp_path.iterdir()] == ["Probe-Bold.otf"]
