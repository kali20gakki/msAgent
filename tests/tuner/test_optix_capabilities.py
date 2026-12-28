"""Backend-derived search capabilities and rendering."""

import pytest

from domain_agents.optix.capabilities import parse_help
from domain_agents.optix.trial import patch_flags


def test_runtime_options_are_discovered_and_rendered_without_manual_table():
    help_text = """
usage: vllm serve [model] [options]
  --speculative-config SPECULATIVE_CONFIG
  --enable-expert-parallel, --no-enable-expert-parallel
  --decode-context-parallel-size DECODE_CONTEXT_PARALLEL_SIZE
  --disable-log-stats
  --lora-modules LORA_MODULES [LORA_MODULES ...]
  --host HOST
"""
    policy = parse_help(help_text)
    assert policy == {
        "speculative-config": "value", "enable-expert-parallel": "boolean",
        "decode-context-parallel-size": "value", "disable-log-stats": "switch", "host": "value",
    }
    argv = ["vllm", "serve", "model"]
    patch_flags(argv, {
        "speculative-config": {"op": "set", "value": {"method": "mtp", "num_speculative_tokens": 2}},
        "enable-expert-parallel": {"op": "set", "value": True},
        "decode-context-parallel-size": {"op": "set", "value": 2},
    }, policy, set())
    assert '--speculative-config={"method": "mtp", "num_speculative_tokens": 2}' in argv
    assert "--enable-expert-parallel" in argv
    assert "--decode-context-parallel-size=2" in argv
    with pytest.raises(ValueError, match="fixed or invalid"):
        patch_flags(argv, {"host": {"op": "set", "value": "elsewhere"}}, policy, set())
    with pytest.raises(ValueError, match="unsupported"):
        patch_flags(argv, {"not-in-backend": {"op": "set", "value": 1}}, policy, set())

def test_discovery_uses_the_capabilities_of_each_service_node(tmp_path, monkeypatch):
    from domain_agents.optix import capabilities

    deployment = {
        "nodes": [{"id": "p", "transport": "local", "env": {"VLLM_USE_V1": "1"}},
                  {"id": "d", "transport": "ssh", "container": {"id": "container"}}],
        "services": [{"id": "pre", "node": "p", "role": "prefill", "argv": ["vllm", "serve", "model"]},
                     {"id": "dec", "node": "d", "role": "decode", "argv": ["vllm", "serve", "model"]}],
    }
    monkeypatch.setattr(capabilities.DeploymentManager, "bind", lambda *_: deployment)
    monkeypatch.setattr(capabilities, "host_command", lambda node, command: [node["id"], *command])
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return ("  --speculative-config CONFIG" if command[0] == "d"
                else "  --max-num-seqs NUM")

    monkeypatch.setattr(capabilities, "run", run)
    assert capabilities.discover(deployment, {}, tmp_path) == {
        "pre": {"max-num-seqs": "value"}, "dec": {"speculative-config": "value"}}
    assert "VLLM_USE_V1=1" in commands[0]
    assert commands[1][:5] == ["d", "docker", "exec", "-i", "container"]
    assert all(command[-1] == "--help=all" for command in commands)
