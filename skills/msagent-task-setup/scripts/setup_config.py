#!/usr/bin/env python3
"""Run from the checkout/plugin bundle without relying on the user's cwd."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from tuner.setup.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
