"""Where the test sets live, and their old names.

test_sets/ is grouped by what a set may be used for (test_sets/README.md):
    dev/       tune prompts, filters and code on these freely
    test/      held out: run once per version, never tune on them
    detector/  the stairs/doors/railings/curbs/poles photos, with their own dev/test halves

A set can be named by its path ("dev/general_1"), its folder name alone ("general_1") or its
name before Nov 11 2026 ("set1"), which RESULTS.md and old run labels still use.
Standard library only: scripts/get_test_sets.py imports this before anything is installed.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "test_sets"

OLD_NAMES = {
    "set1": "dev/general_1",
    "set2": "dev/general_2",
    "unseen": "dev/general_3",
    "heldout2": "test/heldout_nov9",
    "hazards": "detector/hazards",
}


def all_sets(root: Path | None = None) -> list[str]:
    """Every set, as its path under test_sets/ ("dev/general_1")."""
    root = root or ROOT
    return sorted(p.parent.relative_to(root).as_posix() for p in root.glob("**/questions.csv"))


def set_name(name: str, root: Path | None = None) -> str:
    """The set's path under test_sets/ for any of its names; unknown names come back as given."""
    name = name.strip().strip("/")
    name = OLD_NAMES.get(name, name)
    if "/" in name:
        return name
    matches = [s for s in all_sets(root) if s.rsplit("/", 1)[-1] == name]
    return matches[0] if len(matches) == 1 else name


def set_folder(name: str, root: Path | None = None) -> Path:
    root = root or ROOT
    return root / set_name(name, root)
