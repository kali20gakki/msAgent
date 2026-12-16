"""Launch the OptiX role through Tuner's domain SDK entry."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from tuner.domains import sdk_entry


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args in (["-h"], ["--help"]):
        return sdk_entry.main(["--config", str(Path(__file__).with_name("agent-sdk.yaml")),
                               "--role", "optix", *args], cooperative_budget=True)
    from domain_agents.optix.prepare import missing_environment, prepare
    from domain_agents.optix.trial import read

    missing = missing_environment()
    if missing:
        print("OptiX Hyperparam requires: " + ", ".join(missing), file=sys.stderr)
        return 2
    parameters = read(Path(os.environ["TUNER_OPTIX_PARAMETERS"]))
    prepare(Path(args[-1]), parameters)
    config = os.environ.get("TUNER_DOMAIN_AGENT_CONFIG") or str(Path(__file__).with_name("agent-sdk.yaml"))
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
