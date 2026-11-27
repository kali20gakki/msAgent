"""Compatibility entry point for the shared scenario suite."""
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).with_name("e2e_verify.py")), run_name="__main__")
