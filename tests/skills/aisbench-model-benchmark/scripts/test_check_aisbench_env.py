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
