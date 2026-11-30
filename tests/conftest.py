"""pytest configuration: markers and automatic skipping of RTL tests when Icarus Verilog is missing."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def pytest_configure(config):
    config.addinivalue_line("markers", "rtl: needs Icarus Verilog (iverilog + vvp)")
    config.addinivalue_line("markers", "slow: full-size RTL simulation (~1 min); deselect with -m 'not slow'")


def pytest_collection_modifyitems(config, items):
    if shutil.which("iverilog") is None or shutil.which("vvp") is None:
        skip = pytest.mark.skip(reason="iverilog/vvp not installed")
        for item in items:
            if "rtl" in item.keywords:
                item.add_marker(skip)
