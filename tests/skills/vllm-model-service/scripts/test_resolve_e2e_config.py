#!/usr/bin/env python3
"""resolve_e2e_config.py 冒烟口径照妖镜测试（11-06 刀）。

钉的案子：0.5B 冒烟的 max_rounds: 1 / no_gain_rounds: 1 被逐字复制进 27B/30B
正式配置（1.95/115 两机七份 yaml 实锤），run 在首个 E2E 判定轮即 stop_max_rounds
收口、机制未穷尽即关账——而旧告警只打 stderr，编排器 env.resolve 机器派发时
无人读，冒烟值静默生效。修法＝告警进 resolved JSON 的 warnings 字段。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[4]
        / "src"
        / "domain_agents"
        / "common"
        / "skills"
        / "tuner"
        / "vllm-model-service"
        / "scripts"
    ),
)

from resolve_e2e_config import main  # noqa: E402
import pytest


def _run_resolve(
    monkeypatch, tmp_path: Path, kernel_yaml: str, *, orchestration=False, expected_code=0, extra_args=()
) -> dict:
    """跑脚本主入口，出 resolved JSON 内容（warnings 字段是断言对象）。"""
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    cfg = tmp_path / "e2e_config.yaml"
    cfg.write_text(
        f"model_path: {model}\nnpu_devices: \"0,1\"\nport: 8123\n{kernel_yaml}",
        encoding="utf-8",
    )
    out = tmp_path / "resolved.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["resolve_e2e_config.py", "--config", str(cfg), "--output", str(out)]
        + (["--orchestration-mode"] if orchestration else []),
    )
    sys.argv.extend(extra_args)
    assert main() == expected_code
    return json.loads(out.read_text(encoding="utf-8")) if expected_code == 0 else {}


def test_round_defaults_and_cli_override(monkeypatch, tmp_path):
    resolved = _run_resolve(monkeypatch, tmp_path, "")
    assert "round_budget" not in resolved
    assert "time_budget" not in resolved
    assert resolved["kernel"]["no_gain_rounds"] == 3
    resolved = _run_resolve(monkeypatch, tmp_path, "round_budget:\n  total_rounds: 5\n",
                            extra_args=["--total-rounds", "3"])
    assert resolved["round_budget"]["total_rounds"] == 3
    assert resolved["value_source"]["round_budget"] == "cli"


def test_time_budget_cli_override_preserves_fixed_role_caps(monkeypatch, tmp_path):
    # 3×3 口径的测量预留是 90 分钟：总预算必须能在固定时段之外容纳它
    resolved = _run_resolve(monkeypatch, tmp_path,
        "time_budget:\n  total_minutes: 200\n  exact_minutes: {kernel: 50}\n",
        extra_args=["--budget-minutes", "210"])
    assert resolved["time_budget"]["total_minutes"] == 210
    assert resolved["time_budget"]["exact_minutes"] == {"kernel": 50}
    _run_resolve(monkeypatch, tmp_path,
        "time_budget:\n  total_minutes: 100\n  exact_minutes: {kernel: 50}\n", expected_code=1)


def test_optix_options_are_frozen_and_validated(monkeypatch, tmp_path):
    assert _run_resolve(monkeypatch, tmp_path, "")["optix"]["search_trials"] is None
    assert _run_resolve(monkeypatch, tmp_path, "optix:\n  search_trials: null\n")["optix"]["search_trials"] is None
    resolved = _run_resolve(
        monkeypatch,
        tmp_path,
        "optix:\n  search_trials: 6\n  allow_concurrency_search: true\n  forbidden_changes: [tp_degree]\n",
    )
    assert resolved["optix"] == {
        "search_trials": 6,
        "allow_concurrency_search": True,
        "forbidden_changes": ["tp_degree"],
        "ttft_limit_ms": None,
        "tpot_limit_ms": None,
    }
    # 延迟上限只作用于 hyperparam：声明面在 optix 段（毫秒）
    resolved = _run_resolve(
        monkeypatch,
        tmp_path,
        "optix:\n  ttft_limit_ms: 1000\n  tpot_limit_ms: 40\n",
    )
    assert resolved["optix"]["ttft_limit_ms"] == 1000
    assert resolved["optix"]["tpot_limit_ms"] == 40
    _run_resolve(monkeypatch, tmp_path, "optix:\n  ttft_limit_ms: 0\n", expected_code=1)
    _run_resolve(monkeypatch, tmp_path, "optix:\n  tpot_limit_ms: -1\n", expected_code=1)
    _run_resolve(monkeypatch, tmp_path, "optix:\n  tpot_limit_ms: fast\n", expected_code=1)
    _run_resolve(monkeypatch, tmp_path, "optix:\n  search_trials: 0\n", expected_code=1)
    _run_resolve(monkeypatch, tmp_path, "optix:\n  allow_concurrency_search: maybe\n", expected_code=1)


def test_optix_metrics_settings_are_optional_and_validated(monkeypatch, tmp_path):
    defaults = _run_resolve(monkeypatch, tmp_path, "")["optix"]
    assert "metrics_enabled" not in defaults
    resolved = _run_resolve(monkeypatch, tmp_path,
                            "optix:\n  metrics_enabled: true\n  metrics_interval_seconds: 2.5\n")
    assert resolved["optix"]["metrics_enabled"] is True
    assert resolved["optix"]["metrics_interval_seconds"] == 2.5
    _run_resolve(monkeypatch, tmp_path, "optix:\n  metrics_enabled: maybe\n", expected_code=1)
    _run_resolve(monkeypatch, tmp_path, "optix:\n  metrics_interval_seconds: 0\n", expected_code=1)


def test_legacy_round_limits_and_conflicts(monkeypatch, tmp_path):
    resolved = _run_resolve(monkeypatch, tmp_path, "", extra_args=["--legacy-round-limits"])
    assert "round_budget" not in resolved
    assert resolved["kernel"]["no_gain_rounds"] == 3
    _run_resolve(monkeypatch, tmp_path, "kernel:\n  max_rounds: 3\nround_budget:\n  total_rounds: 3\n", expected_code=1)
    _run_resolve(monkeypatch, tmp_path, "", extra_args=["--total-rounds", "0"], expected_code=1)


def test_smoke_tuning_caliber_lands_in_warnings(monkeypatch, tmp_path):
    """1.95/115 实锤形态（max_rounds: 1 / no_gain_rounds: 1）→ 两条告警进 warnings。

    修前告警只打 stderr：编排器机器派发无人读，冒烟值静默生效到收口。
    """
    resolved = _run_resolve(
        monkeypatch,
        tmp_path,
        "kernel:\n  max_rounds: 1\n  no_gain_rounds: 1\n",
    )
    warnings = resolved["warnings"]
    assert any("kernel.max_rounds=1 < 3" in w for w in warnings), warnings
    assert any("kernel.no_gain_rounds=1 < 2" in w for w in warnings), warnings
    # 告警里带修法指向（三层解析提醒：编排器 launch 旗标要一起清）
    assert any("--max-rounds" in w for w in warnings), warnings


def test_production_caliber_warns_nothing_and_idempotent(monkeypatch, tmp_path):
    """正式口径 → warnings 为空清单（键在场，与「旧 resolver 无此字段」可区分）；
    同进程先跑一次冒烟再跑正式，收集器不累积（main 入口清空的钉子）。
    """
    smoke = _run_resolve(
        monkeypatch,
        tmp_path,
        "kernel:\n  max_rounds: 1\n  no_gain_rounds: 1\n",
    )
    assert smoke["warnings"], "冒烟形态应有告警（前置）"
    production = _run_resolve(
        monkeypatch,
        tmp_path,
        "kernel:\n  max_rounds: 20\n  no_gain_rounds: 3\n",
    )
    assert production["warnings"] == []


@pytest.mark.parametrize("old", [
    "bench: {perf_rounds: 2}\n", "profiling: {window_seconds: 10}\n",
    "with_profiler_config: true\n", "profiler_output_dir: /old\n",
    "aisbench: {golden_dataset: /old}\n", "aisbench: {work_dir: /old}\n",
    "knowledge: {required: false}\n", "knowledge: {selfcheck: /old}\n",
    "knowledge: {audit: /old}\n",
])
def test_removed_fields_are_rejected_before_filesystem_probes(monkeypatch, tmp_path, old):
    _run_resolve(monkeypatch, tmp_path, old, expected_code=1)


def test_resolved_does_not_reintroduce_dead_defaults(monkeypatch, tmp_path):
    resolved = _run_resolve(monkeypatch, tmp_path, "", orchestration=True)
    for key in ("bench", "profiling", "with_profiler_config", "profiler_output_dir"):
        assert key not in resolved
        assert key not in resolved["value_source"]
    assert "--profiler-config" not in resolved["serve_command"]
    assert resolved["aisbench_args"]["accuracy_max_out_len"] == 512


def test_explicit_gpqa_settings_survive_yaml_resolution(monkeypatch, tmp_path):
    resolved = _run_resolve(monkeypatch, tmp_path,
                            "aisbench:\n  accuracy_max_out_len: 8192\n"
                            "  accuracy_generation_kwargs: {temperature: 0.7, top_p: 0.95}\n",
                            orchestration=True)
    assert resolved["aisbench_args"]["accuracy_max_out_len"] == 8192
    assert resolved["aisbench_args"]["accuracy_generation_kwargs"] == {"temperature": 0.7, "top_p": 0.95}


def test_defaults_are_production_caliber(monkeypatch, tmp_path):
    """不配 kernel 段 → max_rounds 缺省 None（11-06 skill 对齐：不设上限）、
    no_gain_rounds 默认 3、baseline_max_age_hours 缺省 None（11-07 候裁③与
    skill 对齐：无新鲜度概念），无冒烟告警——None 不触发照妖镜（告警只照
    显式小值）。

    修前默认 10（max_rounds）/ 48（baseline_max_age_hours）：yaml 缺键时
    resolver 静默注值，D 阶段落 user_goal 后判定面就有了编排器自己加的帽——
    11-06 用户直令「不要擅自加这种 max-rounds」、11-07 候裁③同款清案。
    """
    resolved = _run_resolve(monkeypatch, tmp_path, "")
    assert resolved["kernel"]["max_rounds"] is None
    assert resolved["kernel"]["no_gain_rounds"] == 3
    assert "round_budget" not in resolved
    assert "baseline_max_age_hours" not in resolved["kernel"]
    assert resolved["warnings"] == []


def test_kernel_startup_timeout_reaches_resolved(monkeypatch, tmp_path):
    resolved = _run_resolve(monkeypatch, tmp_path, "kernel: {health_timeout_sec: 3600}\n")
    assert resolved["kernel"]["health_timeout_sec"] == 3600
    _run_resolve(monkeypatch, tmp_path, "kernel: {health_timeout_sec: false}\n", expected_code=1)


@pytest.mark.parametrize("field", ["goal_throughput_pct", "baseline_max_age_hours", "env_tolerances", "op_gain_threshold_pct", "accuracy_suite_error_codes"])
def test_unused_kernel_overrides_are_removed(monkeypatch, tmp_path, field):
    _run_resolve(monkeypatch, tmp_path, f"kernel:\n  {field}: 24\n", expected_code=1)


def test_explicit_null_max_rounds_passes_validation(monkeypatch, tmp_path):
    """kernel 段显式 max_rounds: null → 不限制且过校验（None 守卫钉）。

    修前 None < 1 会 TypeError 崩（校验按数值写死）；与 skill 线
    stop_condition_eval 的 null=不限制同口径。
    """
    resolved = _run_resolve(
        monkeypatch,
        tmp_path,
        "kernel:\n  max_rounds: null\n  no_gain_rounds: 2\n",
    )
    assert resolved["kernel"]["max_rounds"] is None
    assert resolved["warnings"] == []


def test_kernel_config_values_survive_resolution(monkeypatch, tmp_path):
    resolved = _run_resolve(
        monkeypatch,
        tmp_path,
        "kernel:\n  max_rounds: 5\n  no_gain_rounds: 4\n"
        "  no_gain_pct: 0\n  cann_auto_clone: false\n",
    )
    assert "tuning" not in resolved
    assert resolved["kernel"]["max_rounds"] == 5
    assert resolved["kernel"]["cann_auto_clone"] is False
    assert resolved["value_source"]["kernel"] == "file"


def test_legacy_tuning_is_rejected(monkeypatch, tmp_path):
    _run_resolve(monkeypatch, tmp_path, "tuning:\n  max_rounds: 4\n", expected_code=1)


def test_two_envs_are_the_only_declarations(monkeypatch, tmp_path):
    """环境只允许 envs.cli_runtime / envs.aisbench_env；旧槽位与旧键直接拒绝。"""
    resolved = _run_resolve(
        monkeypatch,
        tmp_path,
        "envs:\n  cli_runtime:\n    python: /opt/msagent/bin/python\n"
        "  aisbench_env:\n    python: /opt/aisbench/bin/python\n"
        "    environment:\n      PATH: /opt/aisbench/bin:/usr/bin\n",
    )
    environment = resolved["environment"]
    assert environment["schema_version"] == "environment/2"
    assert environment["source"] == "yaml"
    assert environment["unverified"] == []
    assert environment["profiles"]["cli_runtime"]["python"] == "/opt/msagent/bin/python"
    assert environment["profiles"]["aisbench_env"]["python"] == "/opt/aisbench/bin/python"
    assert environment["profiles"]["aisbench_env"]["aisbench"] == "/opt/aisbench/bin/ais_bench"
    assert environment["profiles"]["aisbench_env"]["environment"] == {"PATH": "/opt/aisbench/bin:/usr/bin"}

    for legacy_yaml in (
        "runtime:\n  python: /opt/runtime/bin/python\n",
        "serving:\n  python: /usr/local/bin/python3\n",
        "aisbench:\n  tester:\n    python: /usr/local/bin/python3\n",
        "aisbench:\n  python: /usr/local/bin/python3\n",
        "aisbench:\n  env_cmd: \"source /opt/aisbench/bin/activate\"\n",
    ):
        _run_resolve(monkeypatch, tmp_path, legacy_yaml, expected_code=1)

    # torch_npu_python 不是环境入口：规范 envs 下它可以不同，只作 profiling 提示。
    profiling = _run_resolve(
        monkeypatch,
        tmp_path,
        "envs:\n  cli_runtime:\n    python: /opt/msagent/bin/python\n"
        "  aisbench_env:\n    python: /opt/aisbench/bin/python\n"
        "torch_npu_python: /opt/prof/bin/python\n",
    )
    assert profiling["environment"]["source"] == "yaml"
    assert profiling["environment"]["profiles"]["aisbench_env"]["python"] == "/opt/aisbench/bin/python"
    assert profiling["torch_npu_python"] == "/opt/prof/bin/python"

    fallback = _run_resolve(monkeypatch, tmp_path, "torch_npu_python: /usr/local/bin/python3\n")
    assert fallback["environment"]["source"] == "default"
    assert fallback["environment"]["unverified"] == ["envs.aisbench_env.python"]

    empty = _run_resolve(monkeypatch, tmp_path, "")
    assert empty["environment"]["unverified"] == ["envs.aisbench_env.python"]


def test_conflicting_sections_fail(monkeypatch, tmp_path):
    _run_resolve(monkeypatch, tmp_path, "kernel: {}\ntuning: {}\n", expected_code=1)


@pytest.mark.parametrize(
    "options",
    [
        "max_rounds: true",
        "no_gain_rounds: 1.5",
        "no_gain_pct: .nan",
        "cann_auto_clone: 'false'",
    ],
)
def test_invalid_kernel_options_fail(monkeypatch, tmp_path, options):
    with pytest.raises(SystemExit):
        _run_resolve(monkeypatch, tmp_path, f"kernel:\n  {options}\n")


def test_num_warmups_defaults_without_legacy_bench(monkeypatch, tmp_path):
    resolved = _run_resolve(monkeypatch, tmp_path, "")
    assert resolved["aisbench_args"]["perf"]["num_warmups"] == 3
    assert "bench" not in resolved


def test_num_warmups_explicit_aisbench_value_wins(monkeypatch, tmp_path):
    resolved = _run_resolve(monkeypatch, tmp_path, "aisbench:\n  perf:\n    num_warmups: 5\n")
    assert resolved["aisbench_args"]["perf"]["num_warmups"] == 5


def test_num_warmups_explicit_zero_respected(monkeypatch, tmp_path):
    """双向对照之二:显式 0 仍尊重(disable warmups 是 AISBench 合法语义,
    §5b 三件的既有语义)——0 不是缺席,不触发镜像。"""
    resolved = _run_resolve(
        monkeypatch, tmp_path,
        "aisbench:\n  perf:\n    num_warmups: 0\n")
    assert resolved["aisbench_args"]["perf"]["num_warmups"] == 0

def test_measurement_keys_are_not_injected_into_resolved(monkeypatch, tmp_path):
    """默认值单源在 tuner.measurement：用户没写，resolved 里就不出现。"""
    resolved = _run_resolve(monkeypatch, tmp_path, "")
    aisbench = resolved["aisbench_args"]
    for key in ("perf_rounds", "noise_band_limit_pct", "accuracy_drift_threshold_pp"):
        assert key not in aisbench, f"{key} 不应由解析器注入缺省"


def test_measurement_overrides_pass_through_and_are_validated(monkeypatch, tmp_path):
    resolved = _run_resolve(
        monkeypatch, tmp_path,
        "aisbench:\n  perf_rounds: 4\n  noise_band_limit_pct: 3.5\n"
        "  accuracy_drift_threshold_pp: 1.5\n")
    aisbench = resolved["aisbench_args"]
    assert aisbench["perf_rounds"] == 4
    assert aisbench["noise_band_limit_pct"] == 3.5
    assert aisbench["accuracy_drift_threshold_pp"] == 1.5
    # 非法输入由用户 YAML 契约（tuner.setup.contract）/ 解析器校验拒绝（返回 1）
    _run_resolve(monkeypatch, tmp_path, "aisbench:\n  perf_rounds: 2\n", expected_code=1)
    _run_resolve(monkeypatch, tmp_path, "aisbench:\n  accuracy_rounds: 4\n", expected_code=1)
    _run_resolve(monkeypatch, tmp_path, "aisbench:\n  noise_band_limit_pct: null\n", expected_code=1)
