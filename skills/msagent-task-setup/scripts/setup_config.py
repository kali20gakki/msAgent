#!/usr/bin/env python3
"""Run the bundled wizard from any working directory."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from msagent_setup.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
