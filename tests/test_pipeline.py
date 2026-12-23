"""`filenametools pipeline` runs normalize, regular and reorder on each name, and renames each file once."""

import subprocess
import sys
from pathlib import Path

import pytest

from filenametools.pipeline import run_steps
from filenametools.word_groups import builtin

ROOT = Path(__file__).resolve().parents[1]


def _cli(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "filenametools", *map(str, args)],
        capture_output=True, text=True, cwd=ROOT, timeout=120, stdin=subprocess.DEVNULL,
    )


def _text(r) -> str:
    return " ".join((r.stdout + r.stderr).split())


@pytest.mark.parametrize(
    "stem, expected, steps",
    [
        ("Probe-Semi Bold", "Probe-Semibold", ["normalize"]),
        ("Probe-Italic", "Probe-RegularItalic", ["regular"]),
        ("Probe-LightCondensed", "Probe-CondensedLight", ["reorder"]),
        ("Probe-italic Condensed", "Probe-CondensedRegularItalic", ["normalize", "reorder", "regular"]),
        # one step makes work for another
        ("Probe-WideText", "ProbeText-WideRegular", ["reorder", "regular"]),
        ("ProbeCondensed", "Probe-CondensedRegular", ["regular", "reorder"]),
        ("Probe-ExtraCondensed", "Probe-ExtraCondensedRegular", ["regular"]),
        # left alone
        ("AB_ProbeSans-Bold", "AB_ProbeSans-Bold", []),
        ("Probe-Bold", "Probe-Bold", []),
        ("Probe Sans Outline", "Probe Sans Outline", []),
        ("Probe-Variable", "Probe-Variable", []),
        ("ProbeSuper-Bold", "ProbeSuper-Bold", []),
    ],
)
def test_the_steps(stem, expected, steps):
    name, ran, _ = run_steps(f"{stem}.otf", builtin())
    assert (name, sorted(ran)) == (f"{expected}.otf", sorted(steps))
    assert run_steps(name, builtin())[:2] == (name, [])


def test_it_says_which_steps_run_and_what_each_changed(tmp_path):
    for stem in ("Probe-Semi Bold", "Probe-Italic", "Probe-Bold", "Probe Sans Outline"):
        (tmp_path / f"{stem}.otf").touch()
    preview = _text(_cli("pipeline", tmp_path, "-n"))
    assert "normalize, regular, reorder" in preview and "Would update 2, unchanged 2" in preview
    done = _text(_cli("pipeline", tmp_path, "--no-preview"))
    assert "Updated 2, unchanged 2, no problems." in done and "normalize changed 1" in done and "regular changed 1" in done
    assert sorted(p.stem for p in tmp_path.iterdir()) == [
        "Probe Sans Outline", "Probe-Bold", "Probe-RegularItalic", "Probe-Semibold",
    ]


def test_it_uses_the_edited_word_groups(tmp_path):
    (tmp_path / "Probe-LightChunky.otf").touch()
    _cli("groups", "widths", "--add", "Chunky")
    out = _text(_cli("pipeline", tmp_path, "--no-preview"))
    assert "Using your widths list" in out
    assert [p.stem for p in tmp_path.iterdir()] == ["Probe-ChunkyLight"]


def test_a_missing_folder_stops_it(tmp_path):
    (tmp_path / "Probe-Italic.otf").touch()
    r = _cli("pipeline", tmp_path, tmp_path / "nope", "--no-preview")
    assert r.returncode == 2 and "Nothing was renamed" in _text(r)
    assert (tmp_path / "Probe-Italic.otf").exists()


def test_cleaner_points_to_pipeline_and_renames_nothing(tmp_path):
    (tmp_path / "Probe-Italic.otf").touch()
    r = _cli("cleaner", tmp_path)
    assert r.returncode == 2 and "filenametools pipeline" in r.stderr
    assert (tmp_path / "Probe-Italic.otf").exists()
