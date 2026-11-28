#!/usr/bin/env python3
"""check_aisbench_env.py 已知依赖冲突规则测试。

预检链第 3 步（运行时依赖探针）按 detect_version_conflicts 判定 numpy ×
pyarrow ABI 冲突。规则 1（numpy<2 × pyarrow 21–24，矩阵 #1）此前无直测；
25+ 按 2026-12 双机镜像实测放行（无 numpy 依赖声明、转换链正常）。
规则 2（numpy>=2 × pyarrow<16，矩阵 #7）是 2026-11 profile-agent 首验的
真机实锤：venv 自由解析漂到 numpy 2.5.5、系统 pyarrow 15 按 numpy 1.x
ABI 编译，import pyarrow 直接崩——修法＝钉回 numpy 1.26.4 + pandas 2.2.3，
不是动系统 pyarrow。两条规则与未实证边界（16–20 × numpy 2 不判、
21+ × numpy 2 相容）都钉死。
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[4]
    / "src"
    / "domain_agents"
    / "common"
    / "skills"
    / "tuner"
    / "aisbench-model-benchmark"
    / "scripts"
    / "check_aisbench_env.py"
)

spec = importlib.util.spec_from_file_location("check_aisbench_env", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def test_no_conflict_on_the_verified_npu_stack_combo():
    """正腿：矩阵 #1 的实测共存组合（numpy 1.26.4 + pyarrow 20）不报冲突。"""
    assert check.detect_version_conflicts(
        {"numpy": "1.26.4", "pyarrow": "20.0.0", "pandas": "3.0.6"}
    ) == []


def test_pyarrow_ge_21_with_numpy1_is_reported():
    """规则 1（矩阵 #1）：numpy<2 且 pyarrow>=21 → 报冲突，指路降 pyarrow、
    禁升 numpy（triton-ascend 硬钉面）。"""
    problems = check.detect_version_conflicts({"numpy": "1.26.4", "pyarrow": "21.0.0"})
    assert len(problems) == 1
    assert "pyarrow<21" in problems[0]
    assert "numpy" in problems[0]


def test_pyarrow_25_with_numpy1_is_verified_compatible():
    """2026-12 双机 e2e 镜像实测：pyarrow 25.0.1 不再声明 numpy 依赖，
    numpy 1.26.4 的 numpy→pyarrow→pandas 转换链正常，故 25+ 不判冲突。"""
    assert check.detect_version_conflicts(
        {"numpy": "1.26.4", "pyarrow": "25.0.1", "pandas": "3.0.6"}
    ) == []


def test_numpy2_with_legacy_pyarrow_is_reported():
    """规则 2（矩阵 #7，真机实锤）：numpy 2.5.5 × pyarrow 15 → 报冲突，
    指路钉回 numpy 1.26.4 + pandas 2.2.3（NPU 栈不变量），不指路动系统
    pyarrow。"""
    problems = check.detect_version_conflicts({"numpy": "2.5.5", "pyarrow": "15.0.0"})
    assert len(problems) == 1
    assert "numpy" in problems[0]
    assert "1.26.4" in problems[0]
    assert "pyarrow" in problems[0]


def test_numpy2_with_pyarrow_16_through_20_is_not_judged():
    """边界照录：16–20 配 numpy 2 未见实证不判（规则只钉真机实证过的
    形态——16.1+ 才有 numpy 2 支持，16.0 与 16.1 的次版本差异不逐判）。"""
    assert check.detect_version_conflicts({"numpy": "2.5.5", "pyarrow": "20.0.0"}) == []
    assert check.detect_version_conflicts({"numpy": "2.5.5", "pyarrow": "16.1.0"}) == []


def test_numpy2_with_pyarrow_21_plus_is_compatible():
    """负腿：numpy 2 × pyarrow>=21 是相容组合，不报冲突。"""
    assert check.detect_version_conflicts({"numpy": "2.5.5", "pyarrow": "21.0.0"}) == []


def test_missing_versions_are_not_judged():
    """负腿：探针失败/版本采不到时不猜——空字典或半面缺席都不报冲突
    （探针失败由预检链另行上报，不在此伪造结论）。"""
    assert check.detect_version_conflicts({}) == []
    assert check.detect_version_conflicts({"numpy": "2.5.5"}) == []
    assert check.detect_version_conflicts({"pyarrow": "15.0.0"}) == []


def test_explicit_ais_bench_wins_without_path_and_missing_is_a_problem(tmp_path):
    """显式 --ais-bench 是唯一权威：存在即选中；不存在直接报缺口，不回退 PATH。"""
    executable = tmp_path / ("ais_bench.exe" if os.name == "nt" else "ais_bench")
    executable.write_text("")
    path, source, problems = check.resolve_ais_bench(str(executable), "/no/python", "", None)
    assert (path, source, problems) == (str(executable), "explicit", [])

    missing = str(tmp_path / "missing")
    path, source, problems = check.resolve_ais_bench(missing, "/no/python", "", None)
    assert path is None and source == "explicit" and problems


def test_sibling_ais_bench_next_to_tester_python_is_used(tmp_path):
    """未给 --ais-bench 时，优先用 tester python 同目录的 ais_bench。"""
    scripts = tmp_path / "venv" / ("Scripts" if os.name == "nt" else "bin")
    scripts.mkdir(parents=True)
    python = scripts / ("python.exe" if os.name == "nt" else "python")
    executable = scripts / ("ais_bench.exe" if os.name == "nt" else "ais_bench")
    python.write_text("")
    executable.write_text("")
    path, source, problems = check.resolve_ais_bench(
        None, str(python), str(tmp_path / "venv"), None)
    assert (path, source, problems) == (str(executable), "sibling", [])


def test_same_environment_is_the_tester_scripts_directory(tmp_path):
    prefix = tmp_path / "venv"
    scripts = prefix / ("Scripts" if os.name == "nt" else "bin")
    scripts.mkdir(parents=True)
    executable = scripts / ("ais_bench.exe" if os.name == "nt" else "ais_bench")
    executable.write_text("")
    assert check.same_environment(str(executable), str(prefix))
    other = tmp_path / "other" / ("ais_bench.exe" if os.name == "nt" else "ais_bench")
    other.parent.mkdir()
    other.write_text("")
    assert not check.same_environment(str(other), str(prefix))


# ------------------------------------------------- PF-7 污染剥离（131101 定谳）


def test_clean_output_strips_gdn_patch_warning_and_vllm_banner():
    """131101 定谳的污染形态：vllm_ascend import 向 stderr 打 gdn patch
    warning＋vLLM 启动横幅（INFO 前缀）＋transformers 弃用提示（反引号），
    合流后「最后一行」解析全被顶掉。剥离后 prefix/bin_dir/package_version
    三个探针恢复可解析。"""
    raw_stdout = "/usr/local/python3.12.13\nPKG_OK 0.23.0rc2.dev137+gc10e1c01d\n"
    raw_stderr = (
        "INFO 11-28 13:13:05 [__init__.py:44] Available plugins for group vllm.platform_plugins:\n"
        "INFO 11-28 13:13:05 [__init__.py:49] All plugins in this group will be loaded.\n"
        "`Qwen2VLImageProcessorFast` is deprecated. The `Fast` suffix for image processors has been removed; use `Qwen2VLImageProcessor` instead.\n"
        "WARNING:gdn_patch_rewire:[gdn_patch_rewire] wired: _dt_bias_for_gating,_rearrange_mixed_qkv_fused\n"
    )
    cleaned = check._clean_output(raw_stdout, raw_stderr)
    lines = cleaned.splitlines()
    assert lines[-1].startswith("PKG_OK "), "标记行必须保留在末位（按行解析的探针依赖它）"
    assert not any("gdn_patch_rewire" in line for line in lines)
    assert not any(line.startswith("INFO ") for line in lines)
    assert not any(line.startswith("`") for line in lines)


def test_clean_output_preserves_plain_content_and_empty():
    """无污染形态零损耗：普通输出原样；空输入返回空。"""
    plain = "/some/prefix\nPKG_OK 1.2.3"
    assert check._clean_output(plain + "\n", "") == plain
    assert check._clean_output("", "") == ""
    # 中间夹噪声行:标记行与路径行保留,噪声行删除,顺序不变
    mixed = check._clean_output(
        "INFO banner\n/real/path\nPKG_OK 1.0\n", "WARNING:gdn_patch_rewire: x\n"
    )
    assert mixed.splitlines() == ["/real/path", "PKG_OK 1.0"]


def test_clean_output_full_probe_replay_of_131101():
    """131101 现场重放（真机抓的原样输出形态）：sys.prefix 探针在污染
    环境下能解析出真实 prefix——此前它在 same_env 判定里被 warning 顶掉，
    under_prefix 误判 False → PF-7 拦停。"""
    raw_stderr = (
        "INFO 11-28 13:13:05 [__init__.py:44] Available plugins for group vllm.platform_plugins:\n"
        "INFO 11-28 13:13:05 [platform.py:62] Breakable cudagraph is force disabled on Ascend.\n"
        "`Qwen2VLImageProcessorFast` is deprecated. The `Fast` suffix for image processors has been removed.\n"
        "WARNING:gdn_patch_rewire:[gdn_patch_rewire] wired: _dt_bias_for_gating,_rearrange_mixed_qkv_fused\n"
    )
    cleaned = check._clean_output("/usr/local/python3.12.13\n", raw_stderr)
    assert cleaned == "/usr/local/python3.12.13"
    # 同款输入喂给同款「最后一行」解析:修前得到 warning 行,修后得到 prefix
    assert cleaned.splitlines()[-1] == "/usr/local/python3.12.13"


# ------------------------------------------------- --output 文件面(152906)


def test_output_flag_writes_report_to_file(tmp_path, capsys):
    """152906 定谳的修复面:--output 让报告落文件(stdout 面可能被
    usercustomize 横幅污染,文件面是唯一可信读取点);stdout 照打(日志面
    兼容);tmp+replace 原子写,不留半截文件。"""
    import json as _json

    # 检查退出码非 0(环境不全)但文件必须已落盘且是合法 JSON
    import subprocess
    import sys as _sys
    out_file = tmp_path / "nested2" / "report.json"
    subprocess.run(
        [_sys.executable, str(SCRIPT), "--output", str(out_file)],
        capture_output=True, text=True, timeout=120)
    assert out_file.is_file(), "--output 必须无条件落盘(检查失败也要有报告可查)"
    body = _json.loads(out_file.read_text(encoding="utf-8"))
    assert "ok" in body and "problems" in body
