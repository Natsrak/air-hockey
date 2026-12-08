"""Run the suite from src/, whichever directory pytest was started in.

The tests open configs and fixtures by paths relative to src/ (for example
decision_making/rl/configs/...) and import the packages by name, so this lets
`pytest src/decision_making/tests` work from the repository root. The working
directory changes after collection, so pytest-xdist workers still find the
test paths given on the command line.

AI attribution: written with Claude Code (Dec 2026). See ATTRIBUTION.md.
"""
import os
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True, scope='session')
def run_from_src():
    previous = Path.cwd()
    os.chdir(SRC)
    yield
    os.chdir(previous)
