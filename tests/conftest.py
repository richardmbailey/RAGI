"""Make the standalone ``src/super_rag`` package importable in local tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def pytest_configure(config: pytest.Config) -> None:
    # Tests import modules from frozen studies, including during collection.
    # A bytecode cache there changes the inventory that the next run verifies.
    patch = pytest.MonkeyPatch()
    patch.setattr(sys, "dont_write_bytecode", True)
    config.add_cleanup(patch.undo)
