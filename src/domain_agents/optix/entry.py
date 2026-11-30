"""Launch the OptiX role through Tuner's domain SDK entry."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from tuner.domains import sdk_entry


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    # An explicit deployment override retains precedence and fails loudly if invalid.
    config = os.environ.get("TUNER_DOMAIN_AGENT_CONFIG")
    if not config:
        config = str(Path(__file__).with_name("agent-sdk.yaml"))
    previous_python = os.environ.get("TUNER_PYTHON")
    os.environ["TUNER_PYTHON"] = sys.executable
    try:
        return sdk_entry.main(["--config", config, "--role", "optix", *args], cooperative_budget=True)
    finally:
        if previous_python is None:
            os.environ.pop("TUNER_PYTHON", None)
        else:
            os.environ["TUNER_PYTHON"] = previous_python


if __name__ == "__main__":
    sys.exit(main())
