# harness-round-12
"""Pytest path setup for V0.1 tests."""

from __future__ import annotations

import sys
from pathlib import Path

V0_1_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V0_1_ROOT.parent

for path in (str(REPO_ROOT), str(V0_1_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)