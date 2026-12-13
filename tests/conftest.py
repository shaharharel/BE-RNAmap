"""Put the repository root on the import path for the tests.

Without this the first test module pytest imports cannot find ``berrnamap``,
because pytest prepends the test directory rather than the repository root and
the package is used from the checkout rather than installed. The suite happened
to work only because the module that sorted first imported nothing from the
package until later modules had already fixed the path, so adding a test file
whose name sorted earlier broke collection.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
