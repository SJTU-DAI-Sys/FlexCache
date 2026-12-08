"""Pytest path configuration for FlexCache core and baseline test suites."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

for path in (str(SRC_DIR), str(REPO_ROOT / "tests")):
    if path not in sys.path:
        sys.path.insert(0, path)
