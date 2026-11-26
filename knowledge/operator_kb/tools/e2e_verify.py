"""Run the shared scenario suite through real CLI subprocesses; no NPU allocation."""
import sys
import unittest
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "tests")]
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(root / "tests")))
raise SystemExit(not result.wasSuccessful())
