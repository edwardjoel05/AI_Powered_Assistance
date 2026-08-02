"""Ensure V0.2 and repo root are importable during tests."""

from __future__ import annotations

import sys
from pathlib import Path

V0_2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V0_2_ROOT.parent

for path in (str(REPO_ROOT), str(V0_2_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)
