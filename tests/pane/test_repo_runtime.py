"""Keep the repository's runtime current without losing the pane integration."""

import json
from pathlib import Path

import pytest

PLUGIN = Path(__file__).resolve().parents[2]


def test_role_prompts_exist_in_the_repository():
    yaml = pytest.importorskip("yaml")

    for role in ("kernel", "optix"):
        directory = PLUGIN / "src/domain_agents" / role
        config = yaml.safe_load((directory / "agent-sdk.yaml").read_text(encoding="utf-8"))
        for prompt in config["roles"][role]["system_prompt"]["files"]:
            assert (directory / prompt).is_file()
    config = yaml.safe_load((PLUGIN / "src/domain_agents/kernel/agent-sdk.yaml").read_text(encoding="utf-8"))
    for name in config["roles"]["kernel"]["subagents"]:
        agent = config["roles"][name]
        for prompt in agent["system_prompt"]["files"]:
            assert (PLUGIN / "src/domain_agents/kernel" / prompt).is_file()


def test_crash_stops_runtime_and_updates_pane(tmp_path, monkeypatch):
    import tuner.coordinator as runtime

    assert Path(runtime.__file__).resolve().is_relative_to((PLUGIN / "src").resolve())
    coordinator = runtime.Coordinator(tmp_path, "plugin-crash", params={"model": "demo"})
    released = []
    try:
        def explode():
            raise RuntimeError("synthetic plugin crash")

        monkeypatch.setattr(coordinator, "tick", explode)
        monkeypatch.setattr(coordinator, "_release_service", released.append)
        outcome = coordinator.run(max_ticks=1)
        assert outcome.stop_reason == "crashed"
        assert "synthetic plugin crash" in outcome.detail
        assert released == ["crashed"]
        pane = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
        assert pane["status"] == "crashed"
        assert isinstance(pane["stages"], list)
        assert coordinator.store.get_run()["stop_reason"] == "crashed"
    finally:
        coordinator.close()
