#!/usr/bin/env python3
"""检查 AISBench 运行环境（python 版本 / 包 / 运行时依赖 / CLI / 探活）。

D/E/Q 阶段任何 AISBench 调用前必须先过本检查。检查链与环境纪律和
skills/benchmark/run-aisbench-evaluation/SKILL.md 保持一致：

- 只检查，不自动激活、切换或修改任何 Python 环境；
- 未安装时输出安装指引，经用户明确授权后才允许执行安装；
- ais_bench 命令必须与被检查的 python 属于同一环境，否则视为不可用。

用法:
  # 检查当前环境
  python3 scripts/check_aisbench_env.py

  # 指定 tester 解释器与 ais_bench 绝对路径（推荐；不依赖 PATH/env_cmd）
  python3 scripts/check_aisbench_env.py \
      --python /opt/conda/envs/ais_bench/bin/python \
      --ais-bench /opt/conda/envs/ais_bench/bin/ais_bench

  # 旧方式：给激活命令（aisbench.tester.aisbench 未配置时仍可用）
  python3 scripts/check_aisbench_env.py --env-cmd "conda activate ais_bench"

输出: stdout 一份 JSON（ok / 各检查项 / problems / install_hint）。
全部通过退出码 0，否则 1。agent 按退出码与 problems 决定：向用户索要
环境激活命令，或请求授权后按 install_hint 安装，再复检。

已知冲突的根因与修复矩阵见 references/aisbench-env-setup.md（实战沉淀：
pyarrow>=21 × numpy<2 ABI 冲突、uv venv 无 pip 误报、PATH 未激活等）。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

SUPPORTED_PYTHON = ("3.10", "3.11", "3.12")
PACKAGE_NAME = "ais-bench-benchmark"

# 包探测：经解释器自身的 importlib.metadata 判断，不依赖 pip——
# uv 创建的 venv 默认无 pip，`python -m pip list` 会直接失败，把"已安装"
# 误报为"未安装"（实战案例：m3-env，2026-10）。
PACKAGE_PROBE = (
    "import importlib.metadata as md\n"
    f"print('PKG_OK ' + md.version('{PACKAGE_NAME}'))"
)

# 运行时依赖探针：`import ais_bench` 顶层与 `ais_bench -h` 都不会触发
# pyarrow/pandas 的加载，numpy × pyarrow 的 ABI 冲突只有真正跑基准时才崩
# （实战案例：pandas 3.x 依赖链拉入 pyarrow>=21 要求 numpy>=2，与
# triton-ascend 3.2.x 硬钉的 numpy 1.26.4 冲突，import pyarrow 直接
# ImportError）。本探针显式走完整依赖链，把该类冲突拦在预检阶段。
RUNTIME_PROBE = (
    "import importlib.metadata as md\n"
    "import numpy, pandas, pyarrow, ais_bench\n"
    "print('RUNTIME_OK numpy=%s pyarrow=%s pandas=%s ais_bench=%s' % ("
    "numpy.__version__, pyarrow.__version__, pandas.__version__, "
    f"md.version('{PACKAGE_NAME}')))"
)

ENV_SETUP_REF = "references/aisbench-env-setup.md"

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
    "# 已知依赖冲突（pyarrow>=21 要 numpy>=2 / uv venv 无 pip / PATH 未激活）",
    f"# 的修复矩阵见 skills/tuner/aisbench-model-benchmark/{ENV_SETUP_REF}",
    "",
    "# 纪律：未经用户明确授权不得执行安装；不自动激活/切换他人的 Python 环境。",
]


def run(cmd: list[str], env_cmd: str | None = None) -> tuple[int, str]:
    """执行命令；有 env_cmd 时在 login shell 中先激活再执行（conda 需要 profile）。

    解释器/命令不存在等 OSError 统一转换为 (127, '[exec-error] ...')，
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
    return proc.returncode, _clean_output(proc.stdout, proc.stderr)


def _clean_output(stdout: str, stderr: str) -> str:
    """合并输出并剥离环境污染行（PF-7 误拦 131101 定谳的修复）。

    vllm_ascend 在 KP 补丁栈改码后的环境里，**任何 import 都会向 stderr 打
    ``WARNING:gdn_patch_rewire: ... wired: ...``**（patch hook 的运行时
    warning）——本脚本此前把 stdout+stderr 合流后按「最后一行」解析
    （prefix/bin_dir/package_version 三个探针都这么读），warning 恰好最后
    打，把 prefix 顶掉 → same_env 判 false → PF-7 拦停。所以这里按行过滤：
    vLLM 启动横幅（INFO 前缀）、transformers 的弃用提示（反引号包裹）、
    gdn patch warning——全是「不携带本脚本所消费信息」的行。标记行
    （PKG_OK/RUNTIME_OK/绝对路径/sys.prefix 输出）永不被误伤：过滤只删
    「已知形态的噪声」，不猜内容。
    """
    merged = (stdout + stderr).strip()
    if not merged:
        return ""
    kept: list[str] = []
    for line in merged.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(("INFO ", "WARNING:gdn_patch_rewire", "`")):
            continue
        kept.append(s)
    return "\n".join(kept)


def same_environment(ais_bench: str, prefix: str) -> bool:
    """出：ais_bench 是否位于该 python 的 scripts 目录（同一 venv/conda 环境）。"""
    if not prefix:
        return False
    scripts = os.path.join(prefix, "Scripts" if os.name == "nt" else "bin")
    return (os.path.normcase(os.path.abspath(os.path.dirname(ais_bench)))
            == os.path.normcase(os.path.abspath(scripts)))


def resolve_ais_bench(explicit: str | None, python: str, prefix: str,
                      env_cmd: str | None) -> tuple[str | None, str | None, list[str]]:
    """定位 ais_bench：显式绝对路径 > python 同目录 > PATH > prefix/bin。

    出：``(路径, 来源, 问题)``。给出 ``explicit`` 时它是唯一权威，不存在就报错，
    不再回退 PATH——避免“配错了却悄悄换了另一个环境”的假通过。
    """
    problems: list[str] = []
    if explicit:
        if not os.path.isabs(explicit):
            problems.append(f"--ais-bench 必须是绝对路径: {explicit}")
            return None, "explicit", problems
        if not os.path.isfile(explicit):
            problems.append(f"--ais-bench 指向的文件不存在: {explicit}")
            return None, "explicit", problems
        return explicit, "explicit", problems

    sibling = None
    if os.path.isabs(python):
        sibling = os.path.join(os.path.dirname(python),
                               "ais_bench.exe" if os.name == "nt" else "ais_bench")
    code, out = run(["bash", "-c", "command -v ais_bench"], env_cmd)
    on_path = out.strip().splitlines()[-1] if code == 0 and out.strip() else None
    scripts = os.path.join(prefix, "Scripts" if os.name == "nt" else "bin")
    under_scripts = os.path.join(scripts, "ais_bench.exe" if os.name == "nt" else "ais_bench")
    for source, candidate in (("sibling", sibling), ("path", on_path), ("prefix", under_scripts)):
        if candidate and os.path.isfile(candidate):
            return candidate, source, problems
    return None, None, problems


def parse_runtime_versions(out: str) -> dict[str, str]:
    """从 RUNTIME_PROBE 输出解析版本字典。

    形如 "RUNTIME_OK numpy=1.26.4 pyarrow=20.0.0 pandas=3.0.6 ais_bench=..."；
    无 RUNTIME_OK 行（探针失败/输出被污染）返回空字典。
    """
    for line in out.splitlines():
        line = line.strip()
        if not line.startswith("RUNTIME_OK"):
            continue
        versions: dict[str, str] = {}
        for token in line.split()[1:]:
            key, sep, value = token.partition("=")
            if sep and key and value:
                versions[key] = value
        return versions
    return {}


def detect_version_conflicts(versions: dict[str, str]) -> list[str]:
    """已知依赖冲突规则（返回问题列表，空列表 = 无冲突）。

    规则 1（实战沉淀，2026-10 MiniMax-M2.7 Tuner 闭环）：numpy<2 且
    pyarrow>=21 → pyarrow 21+ 要求 numpy>=2，import pyarrow 运行时崩溃。
    numpy<2 通常是被 triton-ascend 3.2.x 硬钉（NPU 推理栈依赖），**不要升级
    numpy**，降 pyarrow 即可：pip install 'pyarrow<21'（实测 pyarrow 20.0.0
    与 pandas 3.0.6 + numpy 1.26.4 共存，AISBench 3.1 全功能可用）。
    pyarrow 25 起不再声明 numpy 依赖：2026-12 双机 e2e 镜像实测 25.0.1 与
    numpy 1.26.4 的 numpy→pyarrow→pandas 转换链正常，故 25+ 不判。

    规则 2（真机实锤，2026-11 profile-agent 首验）：numpy>=2 且 pyarrow<16
    → pyarrow 15 及更早按 numpy 1.x ABI 编译，import pyarrow 运行时崩溃
    ——venv 自由解析漂到 numpy 2.5.5 + pandas 3.x、系统/随栈 pyarrow 15
    的组合。**钉回 numpy**：pip install 'numpy==1.26.4' 'pandas==2.2.3'
    （numpy 1.26.4 是 NPU 栈不变量；实测该组合全链恢复，勿动系统 pyarrow）。
    16–20 配 numpy 2 未见实证不判；21+ 与 numpy 2 相容不判。
    """
    problems: list[str] = []
    numpy_major = _major(versions.get("numpy", ""))
    pyarrow_major = _major(versions.get("pyarrow", ""))
    if numpy_major is not None and pyarrow_major is not None:
        if numpy_major < 2 and 21 <= pyarrow_major < 25:
            problems.append(
                f"依赖冲突：pyarrow {versions['pyarrow']} 要求 numpy>=2，但当前 numpy "
                f"{versions['numpy']}（通常被 triton-ascend 硬钉，禁止升级 numpy）。"
                "修复：pip install 'pyarrow<21'（实测 pyarrow 20.0.0 + pandas 3.0.6 + "
                f"numpy 1.26.4 共存）；根因与完整矩阵见 {ENV_SETUP_REF}")
        if numpy_major >= 2 and pyarrow_major < 16:
            problems.append(
                f"依赖冲突：pyarrow {versions['pyarrow']} 按 numpy 1.x ABI 编译，与当前 "
                f"numpy {versions['numpy']} 不兼容，import pyarrow 运行时崩溃（venv 自由"
                "解析漂移）。修复：pip install 'numpy==1.26.4' 'pandas==2.2.3'（钉回 "
                "NPU 栈不变量，实测该组合全链恢复；勿动系统 pyarrow）；根因与完整矩阵见 "
                f"{ENV_SETUP_REF}")
    return problems


def _major(version: str) -> int | None:
    match = re.match(r"(\d+)\.", version.strip())
    return int(match.group(1)) if match else None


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
    parser.add_argument("--ais-bench", default=None,
                        help="ais_bench 可执行文件绝对路径；给出时优先使用，不再依赖 PATH/env_cmd")
    parser.add_argument("--output", default=None,
                        help="检查报告 JSON 落盘路径（缺省只打 stdout）。152906 定谳：环境里"
                        " usercustomize 在 site 阶段 import vllm，stdout 会被横幅污染——"
                        "报告写文件后调用方从文件读，stdout 面的噪声不再能破坏报告。"
                        "落盘侧 fail-closed：路径不可写即失败（报告必须可信）")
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
        "package_version": None,
        "runtime_import_ok": False,
        "versions": {},
        "ais_bench_path": None,
        "ais_bench_path_fallback": None,
        "ais_bench_source": None,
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

    # 2) 解释器 prefix（后续包/CLI 归属与 PATH 回退探测都要用）
    prefix = ""
    code, out = run([args.python, "-c", "import sys; print(sys.prefix)"], args.env_cmd)
    if code == 0 and out.strip():
        prefix = out.strip().splitlines()[-1]

    # 3) 包安装：经解释器自身的 importlib.metadata 探测（uv venv 无 pip 也不误报）
    code, out = run([args.python, "-c", PACKAGE_PROBE], args.env_cmd)
    if code == 0 and "PKG_OK" in out:
        result["package_installed"] = True
        result["package_version"] = out.strip().splitlines()[-1].split("PKG_OK ", 1)[-1].strip() or None
    elif code != 0 and "PackageNotFoundError" in out:
        problems.append(f"当前环境未安装 {PACKAGE_NAME}（importlib.metadata 于解释器对应环境探测）")
    elif code != 0:
        problems.append(f"包探测失败（exit {code}）：{out[:200]}")

    # 4) 运行时依赖探针：完整 import 链（numpy/pandas/pyarrow/ais_bench）
    #    ——拦下 "-h 探活通过但真跑基准才崩" 的依赖 ABI 冲突
    if result["package_installed"]:
        code, out = run([args.python, "-c", RUNTIME_PROBE], args.env_cmd)
        versions = parse_runtime_versions(out)
        result["versions"] = versions
        if code == 0 and versions:
            result["runtime_import_ok"] = True
            for conflict in detect_version_conflicts(versions):
                problems.append(conflict)
        else:
            problems.append(
                f"运行时依赖导入失败（顶层 import / -h 探活测不到该层）：{out[:300]}；"
                f"常见根因与修复见 {ENV_SETUP_REF}")

    # 5) 定位 ais_bench：显式 --ais-bench > python 同目录 > PATH > prefix/bin
    ais_bench_path, source, resolve_problems = resolve_ais_bench(
        args.ais_bench, args.python, prefix, args.env_cmd)
    problems.extend(resolve_problems)
    result["ais_bench_path"] = ais_bench_path
    result["ais_bench_source"] = source
    if ais_bench_path:
        if source in ("sibling", "prefix"):
            result["ais_bench_path_fallback"] = ais_bench_path
        if same_environment(ais_bench_path, prefix):
            result["same_env"] = True
        else:
            problems.append(
                f"ais_bench ({ais_bench_path}) 与 python ({prefix or '未知'}) 不在同一环境；"
                "请把 aisbench.tester.aisbench 指向该 tester venv 的 bin/ais_bench")
    elif not resolve_problems:
        problems.append(
            "找不到 ais_bench 可执行命令（--ais-bench、python 同目录、PATH 与解释器 bin 均不存在）")

    # 6) CLI 探活：ais_bench -h 能正常加载（用已定位的绝对路径，避免 PATH 再漂移）
    if ais_bench_path and result["same_env"]:
        code, out = run([ais_bench_path, "-h"], args.env_cmd)
        result["cli_ok"] = code == 0
        if code != 0:
            problems.append(f"ais_bench -h 加载失败（exit {code}）：{out[:300]}")

    result["ok"] = not problems
    report_json = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        # fail-closed：报告必须可信地落盘——写失败宁可检查失败（调用方按
        # 报告缺失处置），也不静默退回 stdout（那正是被污染的面）
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(out_path.name + ".tmp")
        tmp.write_text(report_json + "\n", encoding="utf-8")
        tmp.replace(out_path)
    print(report_json)
    if not result["ok"]:
        print("[HINT] 修复方式（按 problems 逐项处理）：", file=sys.stderr)
        for line in INSTALL_HINT:
            print(f"  {line}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
