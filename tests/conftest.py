from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_msagent_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Prevent unit tests from reading or writing the user's real msAgent home.

    ``AppPaths.resolve()`` reads ``MSAGENT_HOME`` from the environment, so
    setting the variable redirects every path derived through it.
    """
    monkeypatch.setenv("MSAGENT_HOME", str(tmp_path / "msagent-home"))
    yield
