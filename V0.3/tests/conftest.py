"""Ensure V0.3 and the repository root are importable during tests."""

from __future__ import annotations

import sys
from pathlib import Path

V0_3_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V0_3_ROOT.parent

for path in (str(REPO_ROOT), str(V0_3_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)
