#!/usr/bin/env python3
"""探测本机 CANN 版本并匹配 ops-* 远程仓的配套分支。

用法：
  python3 resolve_cann_version.py                    # 只读本机版本与 soc
  python3 resolve_cann_version.py --remote           # 本机版本 + 远程分支匹配
  python3 resolve_cann_version.py --remote --repo ops-transformer
  python3 resolve_cann_version.py --json             # 机器可读输出（供 scope.json 记录）

输出（--remote 时）：
  cann_version   本机 CANN 版本（ascend_toolkit_install.info 的 version 字段）
  cann_path      本机 CANN 安装路径
  soc_family     家族级 soc（build.sh --soc / build_aclnn.sh 参数用）
  soc_version    带型号后缀 soc（SOC_VERSION 环境变量用，供参考）
  branch         建议克隆分支（精确匹配 > 最接近版本，模糊匹配时带 needs_confirm=true）
  clone_command  可直接执行的克隆命令

防呆规则：
  1. 精确匹配：远程存在与本机版本同名的分支 → 直接建议
  2. 模糊匹配：无同名分支时取主版本.次版本相同的最新分支，并标记 needs_confirm=true
  3. 无任何匹配 → 非零退出并给出可用分支清单，交人工/Agent 判断
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

SET_ENV_CANDIDATES = (
    "/usr/local/Ascend/ascend-toolkit/set_env.sh",
    "/usr/local/Ascend/cann/set_env.sh",
)

REPOS = ("ops-nn", "ops-transformer", "ops-math", "ops-cv")

# npu-smi Name 字段（如 910B3 / 310P3 / 910C）→ (SOC_VERSION 带后缀, 家族级)
SOC_MAP = {
    "910b": ("ascend910b1", "ascend910b"),
    "310p": ("ascend310p1", "ascend310p"),
    "910c": ("ascend910_9391", "ascend910_93"),
    "950": ("ascend950", "ascend950"),
}


def log(msg: str) -> None:
    print(msg, file=sys.stderr)


def detect_ascend_home() -> str | None:
    """返回 ASCEND_HOME_PATH；未设置时从候选 set_env.sh 探测（不污染当前进程环境）。"""
    import os

    env = os.environ.get("ASCEND_HOME_PATH")
    if env and Path(env).exists():
        return env
    for cand in SET_ENV_CANDIDATES:
        if not Path(cand).exists():
            continue
        try:
            out = subprocess.run(
                ["bash", "-c", f"source {cand} >/dev/null 2>&1; echo $ASCEND_HOME_PATH"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            home = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
            if home and Path(home).exists():
                log(f"[info] ASCEND_HOME_PATH 未设置，已从 {cand} 探测到: {home}")
                return home
        except (subprocess.TimeoutExpired, OSError) as exc:
            log(f"[warn] source {cand} 失败: {exc}")
    return None


def read_cann_version(home: str) -> tuple[str, str]:
    """从 ascend_toolkit_install.info 读版本与安装路径。"""
    info_files = sorted(Path(home).glob("*-linux/ascend_toolkit_install.info"))
    if not info_files:
        info_files = sorted(Path(home).glob("**/ascend_toolkit_install.info"))
    if not info_files:
        raise SystemExit(f"[error] {home} 下未找到 ascend_toolkit_install.info，无法确定 CANN 版本")
    version, path = "", home
    for f in info_files:
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("version=") and not version:
                version = line.split("=", 1)[1].strip()
            elif line.startswith("path="):
                path = line.split("=", 1)[1].strip()
        if version:
            break
    if not version:
        raise SystemExit(f"[error] {info_files[0]} 中未解析到 version 字段")
    return version, path


def detect_soc() -> tuple[str, str, str]:
    """npu-smi 读芯片型号 → (name, soc_version, soc_family)。"""
    try:
        out = subprocess.run(
            ["npu-smi", "info"], capture_output=True, text=True, timeout=15
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        out = ""
    # 匹配 Name 列芯片型号前缀（910B3 / 910C / 310P3 / 950 等，忽略大小写）
    names = set(re.findall(r"\b(910[ABC]|310P|950)", out, flags=re.IGNORECASE))
    if not names:
        return "unknown", "", ""
    name = sorted(names)[0].lower()
    soc_version, soc_family = SOC_MAP.get(name, ("", ""))
    return name, soc_version, soc_family


def version_key(v: str) -> tuple[int, ...]:
    parts = re.findall(r"\d+", v)
    return tuple(int(p) for p in parts)


def list_remote_branches(repo: str) -> list[str]:
    """git ls-remote 列远程分支名，按版本号降序返回。"""
    url = f"https://gitcode.com/cann/{repo}.git"
    try:
        out = subprocess.run(
            ["git", "ls-remote", "--heads", url],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"[error] 访问 {url} 失败: {exc}")
    if out.returncode != 0:
        raise SystemExit(f"[error] git ls-remote 失败: {out.stderr.strip()[:200]}")
    branches = []
    for line in out.stdout.splitlines():
        ref = line.split("\t", 1)[1] if "\t" in line else ""
        m = re.match(r"refs/heads/(.+)$", ref)
        if m:
            branches.append(m.group(1))
    versioned = [b for b in branches if re.fullmatch(r"[\d.]+[\w.-]*", b) and version_key(b)]
    return sorted(set(versioned), key=version_key, reverse=True)


def match_branch(cann_version: str, branches: list[str]) -> tuple[str, bool]:
    """精确 > 主.次相同最新 > 失败。返回 (branch, needs_confirm)。"""
    if cann_version in branches:
        return cann_version, False
    major_minor = ".".join(cann_version.split(".")[:2])
    prefix_matches = [b for b in branches if b.startswith(major_minor)]
    if prefix_matches:
        return prefix_matches[0], True
    raise SystemExit(
        f"[error] 远程仓无与本机 CANN {cann_version} 配套的分支（无同名、无 {major_minor}.* 前缀）。\n"
        f"可用版本分支: {', '.join(branches[:15])}\n"
        "请人工确认版本配套关系后再选择分支（版本不配套会编译失败或运行时不兼容）。"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="探测本机 CANN 版本并匹配 ops-* 配套分支")
    parser.add_argument("--remote", action="store_true", help="访问远程仓匹配配套分支（需网络）")
    parser.add_argument("--repo", default="ops-transformer", choices=REPOS, help="目标 ops-* 仓")
    parser.add_argument("--json", action="store_true", help="JSON 输出（供 scope.json / agent 记录）")
    args = parser.parse_args()

    home = detect_ascend_home()
    if not home:
        raise SystemExit(
            "[error] 未找到 ASCEND_HOME_PATH，且候选路径均不可用: "
            + ", ".join(SET_ENV_CANDIDATES)
        )
    version, path = read_cann_version(home)
    chip, soc_version, soc_family = detect_soc()

    result = {
        "cann_version": version,
        "cann_path": path,
        "chip": chip,
        "soc_version": soc_version,
        "soc_family": soc_family,
        "repo": args.repo if args.remote else None,
    }

    if args.remote:
        branches = list_remote_branches(args.repo)
        branch, needs_confirm = match_branch(version, branches)
        result["branch"] = branch
        result["needs_confirm"] = needs_confirm
        result["clone_command"] = (
            f"git clone -b {branch} https://gitcode.com/cann/{args.repo}.git"
        )
        if needs_confirm:
            result["note"] = (
                f"远程无与本机 {version} 同名的分支，建议的 {branch} 为主.次版本相同的最新分支，"
                "克隆前须与用户确认配套关系"
            )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"cann_version : {version}")
        print(f"cann_path    : {path}")
        print(f"chip         : {chip}")
        print(f"soc_version  : {soc_version or '<见 SKILL.md 映射表>'}")
        print(f"soc_family   : {soc_family or '<见 SKILL.md 映射表>'}")
        if args.remote:
            print(f"repo         : {args.repo}")
            print(f"branch       : {branch}" + ("  [needs_confirm]" if needs_confirm else "  [exact]"))
            print(f"clone        : {result['clone_command']}")
            if needs_confirm:
                print(f"note         : {result['note']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
