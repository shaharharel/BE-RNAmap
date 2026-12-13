"""Put the repository root on the import path for the tests.

The package is used from the checkout rather than installed, and pytest
prepends the test directory, not the repository root.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
