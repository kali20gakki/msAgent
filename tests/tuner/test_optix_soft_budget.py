"""OptiX enables the SDK's existing cooperative deadline capability."""

from pathlib import Path

from tuner.domains import sdk_entry


def test_cooperative_budget_is_forwarded_without_role_special_cases(tmp_path, monkeypatch):
    calls = []

    class SDK:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def run_role(self, role_id, **kwargs):
            calls.append((role_id, kwargs))
            return object()

    monkeypatch.setattr(sdk_entry, "AgentSDK", SDK)
    common = dict(
        config_path=Path("role.yaml"),
        prompt="",
        brief={"run_id": "r", "process": {}},
        run_root=tmp_path,
        workspace=tmp_path,
        invocation_id="i",
        timeout_sec=30,
    )
    sdk_entry._invoke_role(role_id="optix", cooperative_budget=True, **common)
    sdk_entry._invoke_role(role_id="serving", **common)
    assert calls[0][1]["cooperative_budget"] is True
    assert calls[1][1]["cooperative_budget"] is False


def test_hard_deadline_cancels_a_hung_role(tmp_path, monkeypatch):
    import asyncio
    import time

    class SDK:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def run_role(self, role_id, **kwargs):
            await asyncio.sleep(30)

    monkeypatch.setattr(sdk_entry, "AgentSDK", SDK)
    result = sdk_entry._invoke_role(
        config_path=Path("role.yaml"),
        role_id="optix",
        prompt="",
        brief={"run_id": "r", "process": {}},
        run_root=tmp_path,
        workspace=tmp_path,
        invocation_id="i",
        timeout_sec=None,
        cooperative_budget=True,
        hard_deadline_epoch=time.time() + 0.05,
    )
    assert result.status == "timed_out"
    assert result.error["code"] == "hard_timeout"