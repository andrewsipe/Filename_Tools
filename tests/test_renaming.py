"""Renaming commands touch only fonts, never overwrite one, and never add a copy number for a change of capitals."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from filenametools.cli import TARGETS

ROOT = Path(__file__).resolve().parents[1]
LOOK_ONLY = {"check", "groups"}
NOT_FONTS = ["photo-reg.jpg", "my-notes.txt", "Invoice (1).pdf", "list-Bold Bold.txt", "memo-One.doc", "deck-Semi Bold.key"]


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "filenametools", *args],
        capture_output=True, text=True, cwd=ROOT, timeout=120, stdin=subprocess.DEVNULL,
    )


@pytest.mark.parametrize("target", sorted(set(TARGETS) - LOOK_ONLY))
def test_other_files_are_left_alone(tmp_path, target):
    for name in NOT_FONTS:
        (tmp_path / name).write_bytes(b"")
    _run(target, str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(NOT_FONTS)


def test_a_change_of_capitals_gets_no_copy_number(tmp_path):
    (tmp_path / "Probe-bold.otf").write_bytes(b"")
    _run("normalize", "--no-preview", str(tmp_path))
    assert [p.name for p in tmp_path.iterdir()] == ["Probe-Bold.otf"]


def test_a_taken_name_gets_a_number_and_overwrite_is_gone(tmp_path):
    (tmp_path / "Probe-Italic.otf").write_bytes(b"A")
    (tmp_path / "Probe-RegularItalic.otf").write_bytes(b"B")
    assert _run("regular", "--conflict", "overwrite", str(tmp_path)).returncode == 2
    _run("regular", str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Probe-RegularItalic (1).otf", "Probe-RegularItalic.otf"]
    assert (tmp_path / "Probe-RegularItalic.otf").read_bytes() == b"B"


def test_normalize_skips_a_taken_name(tmp_path):
    (tmp_path / "Probe-Semi Bold.otf").write_bytes(b"A")
    (tmp_path / "Probe-Semibold.otf").write_bytes(b"B")
    _run("normalize", "--no-preview", str(tmp_path))
    assert (tmp_path / "Probe-Semi Bold.otf").read_bytes() == b"A"
    assert (tmp_path / "Probe-Semibold.otf").read_bytes() == b"B"


@pytest.mark.parametrize("command", [("pipeline", "--no-preview"), ("normalize", "--no-preview")])
def test_the_gaps_stay_when_there_is_no_hyphen(tmp_path, command):
    (tmp_path / "Probe Semi Bold Italic.otf").write_bytes(b"")
    (tmp_path / "AB_Probe sans-italic.otf").write_bytes(b"")
    _run(*command, str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        f"AB_ProbeSans-{'Regular' if command[0] == 'pipeline' else ''}Italic.otf", "Probe Semi Bold Italic.otf",
    ]


@pytest.mark.parametrize("old_name", ["capitalize", "capitalize-after-hyphen"])
def test_the_old_capitalize_names_run_normalize(tmp_path, old_name):
    (tmp_path / "Probe-boldcondensed.otf").write_bytes(b"")
    assert _run(old_name, "-F", "Condensed", "--no-preview", str(tmp_path)).returncode == 0
    assert [p.name for p in tmp_path.iterdir()] == ["Probe-BoldCondensed.otf"]


def test_dedupe_words_works_on_variable_fonts(tmp_path):
    (tmp_path / "Probe-Variable-Variable.ttf").write_bytes(b"")
    _run("dedupe-words", str(tmp_path))
    assert [p.name for p in tmp_path.iterdir()] == ["Probe-Variable.ttf"]
