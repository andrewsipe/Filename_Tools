"""The `filenametools` entry point dispatches to the original scripts."""

from __future__ import annotations

import importlib
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

from filenametools import __version__
from filenametools.cli import TARGETS

ROOT = Path(__file__).resolve().parents[1]


def _cli(*args: str, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "filenametools", *args],
        capture_output=True,
        text=True,
        cwd=cwd,
        timeout=120,
        stdin=subprocess.DEVNULL,
    )


@pytest.mark.parametrize("target", sorted(TARGETS))
def test_every_target_imports_and_has_main(target):
    module = importlib.import_module(f"filenametools.{TARGETS[target][0]}")
    assert callable(module.main)
    assert len(inspect.signature(module.main).parameters) <= 1


def test_every_script_file_has_a_target():
    scripts = {p.stem for p in (ROOT / "filenametools").glob("F*.py")}
    assert scripts == {module for module, _ in TARGETS.values() if module.startswith("F")}


def test_version_and_target_list():
    assert __version__ in _cli("--version").stdout
    listing = _cli().stdout
    for name in TARGETS:
        assert name in listing


def test_unknown_target_fails():
    result = _cli("nope")
    assert result.returncode == 2
    assert "unknown target" in result.stderr


@pytest.mark.parametrize("target", ["normalize", "reorder", "cleaner"])
def test_help_names_the_command(target):
    out = _cli(target, "-h").stdout
    assert f"filenametools {target}" in out


def test_normalize_renames_files(tmp_path):
    (tmp_path / "Font Two-Regular.ttf").write_bytes(b"")
    result = _cli("normalize", "--no-preview", str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "FontTwo-Regular.ttf").exists()
    assert not (tmp_path / "Font Two-Regular.ttf").exists()


def test_dry_run_changes_nothing(tmp_path):
    (tmp_path / "Probe-LightWide.otf").write_bytes(b"")
    result = _cli("reorder", "-n", str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert [p.name for p in tmp_path.iterdir()] == ["Probe-LightWide.otf"]


def test_corpus_with_no_discoverable_terms_does_not_crash(tmp_path):
    """Single-word filenames yield no terms; the summary used to divide by zero."""
    (tmp_path / "Kappa.ttf").write_bytes(b"")
    (tmp_path / "Lambda.otf").write_bytes(b"")
    result = _cli("corpus", str(tmp_path))
    assert result.returncode == 0, result.stderr[-400:]
    assert "ZeroDivisionError" not in result.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Kappa.ttf", "Lambda.otf"]  # report on screen, no file


# ---- grouped help ---------------------------------------------------------------------------------------

def test_every_target_is_in_exactly_one_group():
    from filenametools.cli import GROUPS

    listed = [t for _, targets in GROUPS for t in targets]
    assert sorted(listed) == sorted(TARGETS)
    assert len(listed) == len(set(listed))


def test_the_help_shows_the_groups_in_order_with_every_target():
    from filenametools.cli import GROUPS

    out = _cli("-h").stdout
    positions = [out.index(title) for title, _ in GROUPS]
    assert positions == sorted(positions)
    for target in TARGETS:
        assert f"  {target} " in out or f"  {target}\n" in out


def test_the_look_first_group_comes_before_anything_that_renames():
    from filenametools.cli import GROUPS

    titles = [t for t, _ in GROUPS]
    assert titles[0].lower().startswith("look")
    assert set(GROUPS[0][1]) == {"check", "patterns", "corpus"}


def test_the_help_says_which_targets_change_nothing_and_suggests_an_order():
    out = _cli("-h").stdout
    assert "change nothing" in out and "Suggested order" in out


def test_every_target_has_help():
    for target in TARGETS:
        assert _cli(target, "-h").returncode == 0, target


@pytest.mark.parametrize("target", ["patterns", "corpus"])
def test_help_for_the_targets_that_read_their_own_arguments(target):
    result = _cli(target, "-h")
    assert result.returncode == 0 and f"usage: filenametools {target}" in result.stdout
    assert "No such file" not in result.stdout + result.stderr
