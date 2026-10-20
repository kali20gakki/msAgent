from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

import pytest

from msagent.core.paths import AppPaths


def test_app_paths_uses_msagent_home(tmp_path: Path) -> None:
    home = tmp_path / "custom-home"

    paths = AppPaths.resolve({"MSAGENT_HOME": str(home)})

    assert paths.home == home.resolve()
    assert paths.metadata_file == home.resolve() / "metadata.json"
    assert paths.config_dir == home.resolve() / "config"
    assert paths.projects_dir == home.resolve() / "state" / "projects"


def test_project_paths_are_stable_and_isolated(tmp_path: Path) -> None:
    app_paths = AppPaths.from_home(tmp_path / ".msagent")
    first = tmp_path / "a" / "same-name"
    second = tmp_path / "b" / "same-name"
    first.mkdir(parents=True)
    second.mkdir(parents=True)

    first_paths = app_paths.for_project(first)
    repeated = app_paths.for_project(first)
    second_paths = app_paths.for_project(second)

    assert first_paths.project_id == repeated.project_id
    assert first_paths.project_id != second_paths.project_id
    assert first_paths.root.parent == app_paths.projects_dir


def test_project_ensure_writes_only_under_global_home(tmp_path: Path) -> None:
    app_paths = AppPaths.from_home(tmp_path / "global" / ".msagent")
    working_dir = tmp_path / "workspace"
    working_dir.mkdir()
    project = app_paths.for_project(working_dir)

    project.ensure()

    assert project.metadata_file.is_file()
    assert not (working_dir / ".msagent").exists()


def test_project_persists_agent_and_model_preferences(tmp_path: Path) -> None:
    app_paths = AppPaths.from_home(tmp_path / "global" / ".msagent")
    working_dir = tmp_path / "workspace"
    working_dir.mkdir()
    project = app_paths.for_project(working_dir)

    project.set_current_agent("Minos")
    project.set_current_model("Minos", "fast")

    assert project.get_current_agent() == "Minos"
    assert project.get_current_model("Minos") == "fast"
    assert project.get_current_model("Profiler") is None
    metadata = json.loads(project.metadata_file.read_text(encoding="utf-8"))
    assert metadata["working_dir"] == str(working_dir.resolve())
    assert metadata["current_agent"] == "Minos"
    assert metadata["agent_models"] == {"Minos": "fast"}


def test_project_preferences_are_isolated_by_workspace(tmp_path: Path) -> None:
    app_paths = AppPaths.from_home(tmp_path / "global" / ".msagent")
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first = app_paths.for_project(first_dir)
    second = app_paths.for_project(second_dir)

    first.set_current_agent("Minos")

    assert first.get_current_agent() == "Minos"
    assert second.get_current_agent() is None


def test_metadata_temp_names_are_unique_per_write(tmp_path: Path) -> None:
    """Every metadata write must use its own temp file name.

    The name used to be keyed on ``id(self)``, identical for every write through
    the same instance (and reused after an instance is collected). Two writers then
    raced on one temp path: the first rename moved it away, the second failed with
    ENOENT. Seen on a device as a first-run failure that stopped reproducing once
    the project directory existed, so the property is asserted directly here rather
    than by racing threads -- a race only fails some of the time.
    """
    app_paths = AppPaths.from_home(tmp_path / "global" / ".msagent")
    working_dir = tmp_path / "workspace"
    working_dir.mkdir()
    project = app_paths.for_project(working_dir)

    seen: list[str] = []
    original = Path.replace

    def record(self: Path, target: object) -> object:
        seen.append(self.name)
        return original(self, target)

    with mock.patch.object(Path, "replace", record):
        project.ensure()
        project.set_current_agent("Minos")
        project.set_current_agent("Profiler")

    assert len(seen) == 3
    assert len(set(seen)) == 3, seen
    assert list(project.root.glob(".project.json.*.tmp")) == []


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows refuses to rename over a file another handle has open; that "
    "limitation is separate from the temp-name collision under test",
)
def test_concurrent_metadata_writes_do_not_collide(tmp_path: Path) -> None:
    """Concurrent writes through one instance must all succeed."""
    import threading

    app_paths = AppPaths.from_home(tmp_path / "global" / ".msagent")
    working_dir = tmp_path / "workspace"
    working_dir.mkdir()
    project = app_paths.for_project(working_dir)
    project.ensure()

    errors: list[BaseException] = []
    start = threading.Barrier(8)

    def write(index: int) -> None:
        start.wait()
        try:
            project.set_current_agent(f"Agent{index}")
        except BaseException as exc:  # noqa: BLE001 - recorded, asserted below
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors, errors
    metadata = json.loads(project.metadata_file.read_text(encoding="utf-8"))
    assert metadata["current_agent"].startswith("Agent")
    assert list(project.root.glob(".project.json.*.tmp")) == []
