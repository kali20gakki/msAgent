#!/usr/bin/env python3
"""检查 AISBench 运行环境（python 版本 / 包 / CLI / 探活）。

D/E/Q 阶段任何 AISBench 调用前必须先过本检查。检查链与环境纪律和
skills/benchmark/run-aisbench-evaluation/SKILL.md 保持一致：

- 只检查，不自动激活、切换或修改任何 Python 环境；
- 未安装时输出安装指引，经用户明确授权后才允许执行安装；
- ais_bench 命令必须与被检查的 python 属于同一环境，否则视为不可用。

用法:
  # 检查当前环境
  python3 scripts/check_aisbench_env.py

  # 检查独立环境（激活命令来自 e2e_config.yaml 的 aisbench.env_cmd）
  python3 scripts/check_aisbench_env.py --env-cmd "conda activate ais_bench"

  # 指定解释器
  python3 scripts/check_aisbench_env.py --python /opt/conda/envs/ais_bench/bin/python

输出: stdout 一份 JSON（ok / 各检查项 / problems / install_hint）。
全部通过退出码 0，否则 1。agent 按退出码与 problems 决定：向用户索要
环境激活命令，或请求授权后按 install_hint 安装，再复检。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys

SUPPORTED_PYTHON = ("3.10", "3.11", "3.12")
PACKAGE_NAME = "ais-bench-benchmark"

INSTALL_HINT = [
    "# 方式一：PyPI 安装（基本功能）",
    "pip3 install ais_bench_benchmark",
    "# 服务化模型（vLLM 等）压测还需：",
    "pip3 install -r requirements/api.txt -r requirements/extra.txt",
    "",
    "# 方式二：源码安装（首选，可自定义配置）",
    "git clone https://github.com/AISBench/benchmark.git && cd benchmark",
    "pip3 install -e . --use-pep517",
    "pip3 install -r requirements/api.txt -r requirements/extra.txt",
    "",
    "# 纪律：未经用户明确授权不得执行安装；不自动激活/切换他人的 Python 环境。",
]


def run(cmd: list[str], env_cmd: str | None = None) -> tuple[int, str]:
    """执行命令；有 env_cmd 时在 login shell 中先激活再执行（conda 需要 profile）。

    解释器/命令不存在等 OSError 统一转为 (127, '[exec-error] ...')，
    保持 stdout 恒为可解析 JSON 的契约。"""
    if env_cmd:
        shell_line = f"{env_cmd} && " + " ".join(shlex.quote(c) for c in cmd)
        argv = ["bash", "-lc", shell_line]
    else:
        argv = cmd
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=180)
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, f"[exec-error] {type(e).__name__}: {e}"
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def normalize_dist_name(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def under_prefix(path: str, prefix: str) -> bool:
    """判断 path 是否位于 prefix 目录之下（commonpath 语义）。

    不用 startswith：'/usr' 会误匹配 '/usr/local/bin'，'/opt/conda' 会误匹配
    '/opt/conda2'。跨根路径等 commonpath 失效场景一律视为不在同一环境。"""
    try:
        abs_prefix = os.path.abspath(prefix)
        return os.path.commonpath([abs_prefix, os.path.abspath(path)]) == abs_prefix
    except ValueError:
        return False


def resolve_python(env_cmd: str | None) -> tuple[str, list[str]]:
    """挑一个装着 AISBench 的解释器。

    入：``env_cmd`` 环境激活命令（给定时在其中查找）。
    出：``(选定的解释器, 探测过的候选列表)``。

    **不要默认成裸 "python"。** 裸名靠 PATH 解析，于是"AISBench 装没装"这个事实
    取决于调用方的 PATH 顺序：真机上曾因给 PATH 前置了另一个虚拟环境的 bin 目录，
    同一份环境、同一份代码，检查结论从通过翻成不通过，而排查方向完全指向别处。

    候选顺序的依据是 **ais_bench 可执行文件的同目录解释器一定装着它**——这比依赖
    PATH 顺序可靠。一个都探不到时退回 ``python3``，由后续检查项如实报告问题。
    """
    candidates: list[str] = []
    code, out = run(["bash", "-lc", "command -v ais_bench"], env_cmd)
    if code == 0 and out.strip():
        bin_dir = os.path.dirname(out.strip().splitlines()[-1])
        candidates += [os.path.join(bin_dir, name) for name in ("python3", "python")]
    candidates += ["python3", "python"]

    probed: list[str] = []
    for candidate in candidates:
        if candidate in probed:
            continue
        probed.append(candidate)
        code, _ = run([candidate, "-c", "import ais_bench"], env_cmd)
        if code == 0:
            return candidate, probed
    return "python3", probed


def main() -> int:
    parser = argparse.ArgumentParser(description="Check AISBench runtime environment")
    parser.add_argument("--env-cmd", default=None,
                        help="AISBench 环境激活命令（如 'conda activate ais_bench'）；缺省检查当前环境")
    parser.add_argument("--python", default=None,
                        help="用于检查的 python 解释器；缺省时自动探测（优先 ais_bench 同目录的解释器，"
                             "再退回 PATH 里的 python3/python）。不要依赖 PATH 顺序")
    args = parser.parse_args()

    probed: list[str] = []
    if not args.python:
        args.python, probed = resolve_python(args.env_cmd)

    result = {
        "ok": False,
        "env_cmd": args.env_cmd,
        "python": args.python,
        # 探测过哪些候选：结论不通过时第一个要问的就是"查的是哪个 python"，
        # 而这个事实事后无法复原
        "python_probed": probed,
        "python_version": None,
        "version_supported": False,
        "package_installed": False,
        "ais_bench_path": None,
        "same_env": False,
        "cli_ok": False,
        "problems": [],
        "install_hint": INSTALL_HINT,
    }
    problems = result["problems"]

    # 1) python 版本：AISBench 仅支持 3.10 / 3.11 / 3.12
    code, out = run([args.python, "--version"], args.env_cmd)
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", out)
    if code != 0 or not m:
        problems.append(f"无法获取 python 版本: {out or 'exit ' + str(code)}")
    else:
        version = f"{m.group(1)}.{m.group(2)}"
        result["python_version"] = f"{m.group(1)}.{m.group(2)}.{m.group(3)}"
        if version in SUPPORTED_PYTHON:
            result["version_supported"] = True
        else:
            problems.append(
                f"python {result['python_version']} 不在支持范围 {SUPPORTED_PYTHON}（AISBench 不支持 3.9- 及 3.13+）")

    # 2) 包安装：pip list 中须有 ais-bench-benchmark（pip 显示名会规范化）
    code, out = run([args.python, "-m", "pip", "list"], args.env_cmd)
    installed = code == 0 and any(
        normalize_dist_name(line.split()[0]) == PACKAGE_NAME
        for line in out.splitlines() if line.strip())
    result["package_installed"] = installed
    if not installed:
        problems.append(f"当前环境未安装 {PACKAGE_NAME}（用 python -m pip 检查的是解释器对应环境）")

    # 3) ais_bench 命令存在，且与被检查 python 同环境
    code, out = run(["bash", "-c", "command -v ais_bench"], args.env_cmd)
    ais_bench_path = out.strip().splitlines()[-1] if code == 0 and out.strip() else None
    result["ais_bench_path"] = ais_bench_path
    if not ais_bench_path:
        problems.append("找不到 ais_bench 可执行命令（PATH 中不存在）")
    else:
        code, out = run([args.python, "-c", "import sys; print(sys.prefix)"], args.env_cmd)
        prefix = out.strip().splitlines()[-1] if code == 0 and out.strip() else ""
        if prefix and under_prefix(ais_bench_path, prefix):
            result["same_env"] = True
        else:
            problems.append(
                f"ais_bench ({ais_bench_path}) 与 python ({prefix or '未知'}) 不在同一环境；"
                "请提供该 AISBench 安装环境的激活命令（--env-cmd）")

    # 4) CLI 探活：ais_bench -h 能正常加载（用已定位的绝对路径，避免 PATH 再漂移）
    if ais_bench_path and result["same_env"]:
        code, out = run([ais_bench_path, "-h"], args.env_cmd)
        result["cli_ok"] = code == 0
        if code != 0:
            problems.append(f"ais_bench -h 加载失败（exit {code}）：{out[:300]}")

    result["ok"] = not problems
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["ok"]:
        print("[HINT] 修复方式（按 problems 逐项处理）：", file=sys.stderr)
        for line in INSTALL_HINT:
            print(f"  {line}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
