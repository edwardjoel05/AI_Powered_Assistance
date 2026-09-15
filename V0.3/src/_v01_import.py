# Author: Anthony M. DiTano (Villanova ECE) — APA captain / hardware & Jetson lead
# Project: AI Powered Assistance — https://github.com/edwardjoel05/AI_Powered_Assistance

"""Load V0.1 modules by file path to avoid clashing with V0.2's ``src`` package."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

_REPO_ROOT = Path(__file__).resolve().parents[2]
_V01_SRC = _REPO_ROOT / "V0.1" / "src"

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def load_v01_module(name: str) -> ModuleType:
    """Import ``V0.1/src/<name>.py`` as ``v01_<name>`` (cached in sys.modules)."""
    module_key = f"v01_{name}"
    if module_key in sys.modules:
        return sys.modules[module_key]

    path = _V01_SRC / f"{name}.py"
    if not path.is_file():
        raise ImportError(f"V0.1 module not found: {path}")

    spec = importlib.util.spec_from_file_location(module_key, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_key] = module
    spec.loader.exec_module(module)
    return module
