"""Configuration preparation only; never starts a service or tuning run."""

from pathlib import Path

# Keep tuner.setup.cli/config available to checkout callers without making
# the portable Claude Code skill import this package.
__path__.append(str(Path(__file__).resolve().parents[3] / "skills/msagent-task-setup/scripts/msagent_setup"))
