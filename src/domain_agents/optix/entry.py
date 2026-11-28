"""Launch the OptiX role through Tuner's domain SDK entry."""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

from tuner.domains import sdk_entry

# The SDK deadline is removed for cooperative owners. Keep one lease-level bound so a
# hung role cannot outlive the resource lease: soft deadline + one round + delivery.
HARD_STOP_GRACE_S = 900.0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    # An explicit deployment override retains precedence and fails loudly if invalid.
    config = os.environ.get("TUNER_DOMAIN_AGENT_CONFIG")
    if not config:
        config = str(Path(__file__).with_name("agent-sdk.yaml"))
    # Anchor the lease before the role spends time reasoning or preparing. Child
    # commands inherit an absolute deadline rather than resetting a duration.
    previous = os.environ.get("TUNER_OPTIX_DEADLINE_EPOCH")
    previous_python = os.environ.get("TUNER_PYTHON")
    budget = os.environ.get("TUNER_DOMAIN_E2E_TIMEOUT_S")
    hard_deadline_epoch = None
    if budget:
        try:
            seconds = float(budget)
        except ValueError:
            seconds = 0
        if not math.isfinite(seconds) or seconds <= 0:
            print("OptiX: invalid lease self-stop budget", file=sys.stderr)
            return 2
        soft_deadline = time.time() + seconds
        os.environ["TUNER_OPTIX_DEADLINE_EPOCH"] = str(soft_deadline)
        hard_deadline_epoch = soft_deadline + HARD_STOP_GRACE_S
    os.environ["TUNER_PYTHON"] = sys.executable
    try:
        return sdk_entry.main(
            ["--config", config, "--role", "optix", *args],
            cooperative_budget=True,
            hard_deadline_epoch=hard_deadline_epoch,
        )
    finally:
        if previous is None:
            os.environ.pop("TUNER_OPTIX_DEADLINE_EPOCH", None)
        else:
            os.environ["TUNER_OPTIX_DEADLINE_EPOCH"] = previous
        if previous_python is None:
            os.environ.pop("TUNER_PYTHON", None)
        else:
            os.environ["TUNER_PYTHON"] = previous_python


if __name__ == "__main__":
    sys.exit(main())
