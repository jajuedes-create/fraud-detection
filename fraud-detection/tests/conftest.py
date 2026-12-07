"""Let the tests import the project code in src/ (e.g. `from risk_rules import ...`).

The scripts in src/ import each other by plain module name, so the tests need
src/ on the import path. This works whether pytest is run from the project
folder or from the repository root.
"""
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))
