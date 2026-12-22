"""What every renaming command shares: which files it touches and when a new name is taken."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from FontCore.core_file_collector import iter_font_files


def iter_target_files(root: Path, recursive: bool) -> Iterator[Path]:
    """The font files at root (a file or a folder), never other files and never hidden ones."""
    for path in iter_font_files([root], recursive):
        yield Path(path)


def taken(destination: Path, source: Path) -> bool:
    """True when another file has the new name. A Mac disk sees Probe-bold and Probe-Bold as one name."""
    return destination.exists() and not destination.samefile(source)


def unique_destination(destination: Path) -> Path:
    """The first free 'Name (n).ext' next to destination."""
    counter = 1
    candidate = destination
    while candidate.exists():
        candidate = destination.with_name(f"{destination.stem} ({counter}){destination.suffix}")
        counter += 1
    return candidate
