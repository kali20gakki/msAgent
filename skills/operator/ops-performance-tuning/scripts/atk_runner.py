#!/usr/bin/env python3
"""ATK 测试执行适配层 — Tuner/ops-performance-tuning 的 ATK 引擎封装。

子命令（详见各 cmd_* docstring 与方案文档 §5.4/§5.7/§5.8）：
  probe    检测 atk 包 / CLI / 版本；失败输出环境侧待办（exit 2）
  install  确认式自动安装：Releases API → 版本矩阵匹配 → 下载 → 隔离 venv → 复验
  gen      调 atk case 生成用例 JSON
  run      调 atk task/node 执行；产物完整性校验 + 引擎故障计数
  parse    解析 atk_output（atk.log + xlsx）→ result_saver 兼容 JSON（含 ATK 口径指纹）

退出码约定：
  0  成功
  2  probe 失败（环境缺失）— 附环境侧待办
  3  引擎故障（run 崩溃/产物不完整/性能数字异常）— 应按 §5.8.2 降级 legacy 重跑
  4  引擎故障累计达阈值 — 建议 test_engine 固定 legacy
  5  install 失败（网络/矩阵无匹配/依赖装不上）

口径纪律：parse 产出的 JSON 与 result_saver.py 契约一致，新增 atk_* 指纹字段；
跨引擎（atk/event）性能数字禁止同表比较，由 delta_report.py HARD_KEYS 拦截。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

RELEASES_API = "https://gitcode.com/api/v5/repos/AscendTest/ATK/releases"
RAW_DOC_TMPL = "https://raw.gitcode.com/AscendTest/ATK/raw/{tag}/{path}"
DOWNLOAD_TMPL = "https://gitcode.com/AscendTest/ATK/releases/download/{tag}/{file}"
BROWSER_UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

# 引擎故障计数阈值：同一算子内累计 >= 该值 → 输出固定 legacy 建议（§5.8.2）
FAULT_LIMIT = 2

WHEEL_RE = re.compile(
    r"^(?P<pkg>atk|ATK)-(?P<ver>[^-]+)-cp(?P<py>\d+)-cp\w+-linux_(?P<arch>x86_64|aarch64)\.whl$")


# ----------------------------------------------------------------------------
# 通用工具
# ----------------------------------------------------------------------------

def _die(code: int, message: str) -> int:
    print(f"[atk_runner] ERROR: {message}", file=sys.stderr)
    return code


def _http_get(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _resolve_atk_entry(explicit: str | None) -> list[str] | None:
    """解析 atk CLI 入口：--atk 显式 > ATK_VENV_DIR 环境变量 > PATH。

    返回 argv 前缀（如 ["/x/.atk-venv/bin/atk"]），不可用时返回 None。
    """
    if explicit:
        return [explicit]
    venv = os.environ.get("ATK_VENV_DIR")
    if venv:
        candidate = Path(venv) / "bin" / "atk"
        if candidate.is_file():
            return [str(candidate)]
    found = shutil.which("atk")
    return [found] if found else None


def _run_cmd(argv: list[str], timeout: int | None = None,
             env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True,
                          timeout=timeout, env=env)


def _read_fault_counter(artifacts_dir: Path) -> int:
    counter = artifacts_dir / "atk_fault_count.json"
    if counter.is_file():
        try:
            return int(json.loads(counter.read_text(encoding="utf-8")).get("count", 0))
        except (json.JSONDecodeError, ValueError):
            return 0
    return 0


def _bump_fault_counter(artifacts_dir: Path, reason: str) -> int:
    count = _read_fault_counter(artifacts_dir) + 1
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "atk_fault_count.json").write_text(
        json.dumps({"count": count, "last_reason": reason,
                    "updated_at": datetime.now(timezone.utc).isoformat()}, indent=2),
        encoding="utf-8")
    return count


# ----------------------------------------------------------------------------
# probe
# ----------------------------------------------------------------------------

def cmd_probe(args: argparse.Namespace) -> int:
    """检测 atk 包/CLI/版本。成功输出 JSON（atk_version 等），失败输出环境侧待办。"""
    entry = _resolve_atk_entry(args.atk)

    # venv 模式下 atk 装在 venv 内，import 检测须用 venv 的解释器（与 CLI 入口一致）
    venv = os.environ.get("ATK_VENV_DIR")
    if args.atk:
        python = args.python or (str(Path(args.atk).parent.parent / "bin" / "python")
                                if Path(args.atk).parent.name == "bin" else sys.executable)
    elif venv and (Path(venv) / "bin" / "atk").is_file():
        python = str(Path(venv) / "bin" / "python")
        if not args.python:
            args.python = python
    else:
        python = args.python or sys.executable

    result = {"python": python, "atk_cli": entry[0] if entry else None}

    # 1) 包可用性（用目标解释器检测，禁止按 msagent 自身 Python 猜）
    probe = _run_cmd([python, "-c", "import atk; print(getattr(atk, '__version__', 'unknown'))"])
    if probe.returncode != 0:
        result["installed"] = False
        print(json.dumps(result, ensure_ascii=False))
        print(_env_todo_text(), file=sys.stderr)
        return 2
    result["installed"] = True
    result["package_version"] = probe.stdout.strip().splitlines()[-1]

    # 2) CLI 入口
    if entry is None:
        result["atk_cli"] = None
        print(json.dumps(result, ensure_ascii=False))
        print(_env_todo_text(missing_cli=True), file=sys.stderr)
        return 2

    # 3) CLI 可用性
    cli = _run_cmd(entry + ["--help"], timeout=60)
    if cli.returncode != 0:
        result["cli_ok"] = False
        print(json.dumps(result, ensure_ascii=False))
        print(_env_todo_text(cli_broken=True), file=sys.stderr)
        return 2
    result["cli_ok"] = True

    if args.require_version and result["package_version"] != args.require_version:
        print(f"[atk_runner] WARN: atk 版本 {result['package_version']} != 期望 "
              f"{args.require_version}；口径指纹以实际检出为准", file=sys.stderr)
    print(json.dumps(result, ensure_ascii=False))
    return 0


def _env_todo_text(missing_cli: bool = False, cli_broken: bool = False) -> str:
    lines = ["[环境侧待办] ATK 不可用（检测而非自动安装的默认路径）："]
    if missing_cli:
        lines.append("- atk CLI 不在 PATH 且未设置 ATK_VENV_DIR；"
                     "若已安装请 export ATK_VENV_DIR=<venv> 或将 <venv>/bin 加入 PATH")
    elif cli_broken:
        lines.append("- atk 包可导入但 CLI 报错，检查安装完整性与 CANN 环境变量")
    else:
        lines.append("- 未检测到 atk 包。获取渠道：https://gitcode.com/AscendTest/ATK/releases"
                     "（whl 下载需带浏览器 UA）")
        lines.append("- 手工安装（隔离 venv，勿装主环境）：")
        lines.append("    python3 -m venv <workdir>/.atk-venv && "
                     "<workdir>/.atk-venv/bin/pip install <atk-*.whl>")
        lines.append("    export ATK_VENV_DIR=<workdir>/.atk-venv")
    lines.append("- 或使用自动安装：python3 atk_runner.py install --yes")
    lines.append("- 降级：test_engine=legacy（本次调优不阻塞，comparison.md 注明引擎口径）")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# install
# ----------------------------------------------------------------------------

def cmd_install(args: argparse.Namespace) -> int:
    """确认式自动安装：仅装隔离 venv，绝不写用户主环境（§5.7.3）。"""
    arch = "x86_64" if platform.machine() in ("x86_64", "amd64") else "aarch64"
    python = args.python or sys.executable
    py_version = _run_cmd([python, "--version"]).stdout.strip()  # e.g. Python 3.11.9
    match = re.search(r"3\.(\d+)", py_version)
    if not match:
        return _die(5, f"无法解析目标解释器版本: {py_version!r}")
    cp_tag = f"3{match.group(1)}"

    # 1) 查询 Releases
    try:
        releases = json.loads(_http_get(RELEASES_API, timeout=60))
    except Exception as exc:  # noqa: BLE001
        return _die(5, f"Releases API 不可达: {exc}")
    if not isinstance(releases, list) or not releases:
        return _die(5, "Releases API 返回为空")

    # 2) 版本矩阵匹配：显式 tag 优先；否则按 latest 正式版 → 时间序正式版回退
    ordered = ([r for r in releases if r.get("tag_name") == args.tag] if args.tag
               else sorted([r for r in releases if not r.get("prerelease")],
                           key=lambda r: r.get("created_at", ""), reverse=True))
    if not ordered:
        return _die(5, f"未找到候选 release（tag={args.tag or 'latest 正式版'}）")

    chosen = whl_url = None
    for release in ordered:
        for asset in release.get("assets", []):
            name = asset.get("name", "")
            wheel = WHEEL_RE.match(name)
            if not wheel:
                continue
            # wheel py 组为 "312" 形态（cp312），与 cp_tag（"3"+minor）对齐比较
            if wheel.group("arch") == arch and wheel.group("py") == cp_tag:
                chosen, whl_url = release, asset["browser_download_url"]
                break
        if chosen:
            break
    if not chosen:
        return _die(5, f"版本矩阵无匹配：arch={arch}, python=cp{cp_tag}；"
                       f"候选 tags={[r.get('tag_name') for r in ordered[:3]]}... "
                       f"请人工安装（见 probe 待办输出）")

    print(f"[atk_runner] 匹配: {chosen['tag_name']} -> {Path(whl_url).name} ({arch}, cp{cp_tag})")
    if args.dry_run:
        print("[atk_runner] dry-run: 仅匹配不下载")
        return 0

    # 3) 授权门（--yes 显式确认；one-shot 默认拒绝）
    if not args.yes:
        print("[atk_runner] 需要 --yes 确认（交互场景由 agent 征询用户后传入）；"
              "未确认则走 probe 待办 + legacy 降级路径")
        return 5

    # 4) 下载 + 校验（zip 头 PK）；临时文件保留原始 wheel 文件名（pip 命名规范校验）
    venv_dir = Path(args.venv_dir or Path.cwd() / f".atk-venv-{chosen['tag_name'].lstrip('v')}")
    if (venv_dir / "bin" / "atk").is_file():
        print(f"[atk_runner] venv 已存在，复用: {venv_dir}")
        return 0
    tmp_dir = venv_dir.parent / f"atk_download_{chosen['tag_name']}"
    tmp_whl = tmp_dir / Path(whl_url).name
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        data = _http_get(whl_url, timeout=600)
        if len(data) < 1024 or data[:2] != b"PK":
            raise ValueError(f"下载内容非 whl（大小 {len(data)}，头 {data[:2]!r}）")
        tmp_whl.write_bytes(data)
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(venv_dir, ignore_errors=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return _die(5, f"下载失败: {exc}；转人工安装（见 probe 待办输出）")

    # 5) 隔离 venv 安装（--system-site-packages：复用调优环境的 torch/CANN，不污染主环境）
    venv_argv = [Path(python).resolve() if Path(python).exists() else python,
                 "-m", "venv"]
    if not args.no_system_site:
        venv_argv.append("--system-site-packages")
    venv_argv.append(str(venv_dir))
    create = _run_cmd(venv_argv, timeout=300)
    pip_argv = [str(venv_dir / "bin" / "pip"), "install",
                "--timeout", "60", "--retries", "5", str(tmp_whl)]
    if args.pip_index:
        pip_argv += ["-i", args.pip_index]
    install = _run_cmd(pip_argv, timeout=1800)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    if create.returncode != 0 or install.returncode != 0:
        shutil.rmtree(venv_dir, ignore_errors=True)
        return _die(5, f"venv/pip 安装失败: pip={install.stderr[-800:]}；"
                       f"转人工安装并检查 pip 源（--pip-index）")

    # 6) 复验：import atk 必须成功；atk --help 因 torch 缺失降级为 WARN
    #    （torch 由调优环境提供，whl 未声明为依赖——裸容器属预期，非安装问题）
    verify_py = _run_cmd([str(venv_dir / "bin" / "python"), "-c", "import atk"])
    verify_cli = _run_cmd([str(venv_dir / "bin" / "atk"), "--help"], timeout=60)
    cli_check = "ok"
    if verify_py.returncode != 0:
        shutil.rmtree(venv_dir, ignore_errors=True)
        return _die(5, "安装后复验失败（import atk 报错）")
    if verify_cli.returncode != 0:
        if "No module named 'torch'" in verify_cli.stderr:
            cli_check = "deferred(needs torch in runtime env)"
            print("[atk_runner] WARN: atk CLI 需要 torch（由调优环境提供）；"
                  "请在含 torch/torch_npu/CANN 的环境中运行（--system-site-packages 已启用时"
                  "基于调优解释器创建即可复用）")
        else:
            shutil.rmtree(venv_dir, ignore_errors=True)
            return _die(5, f"安装后复验失败（atk --help）: {verify_cli.stderr[-300:]}")

    # 7) 落盘安装记录（进审计链）
    record = {
        "tag": chosen["tag_name"], "whl": Path(whl_url).name, "url": whl_url,
        "size_bytes": len(data), "arch": arch, "python": py_version,
        "venv": str(venv_dir), "cli_check": cli_check,
        "system_site_packages": not args.no_system_site,
        "installed_at": datetime.now(timezone.utc).isoformat(),
    }
    log_path = Path(args.log_dir or Path.cwd()) / "atk_env.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[atk_runner] 安装完成: {venv_dir}")
    print(f"[atk_runner] 后续使用: export ATK_VENV_DIR={venv_dir}")
    print(f"[atk_runner] 记录: {log_path}")
    return 0


# ----------------------------------------------------------------------------
# gen / run
# ----------------------------------------------------------------------------

def cmd_gen(args: argparse.Namespace) -> int:
    """调 atk case 生成用例 JSON，并校验产物落盘。"""
    entry = _resolve_atk_entry(args.atk)
    if entry is None:
        return _die(2, "atk 不可用，先执行 probe/install")
    out_dir = Path(args.out_dir or Path.cwd())
    out_dir.mkdir(parents=True, exist_ok=True)
    argv = entry + ["case", "-f", args.yaml, "-p", args.plugin or ".", "-l", "info"]
    if args.dtype_numbers:
        argv += ["-dt", str(args.dtype_numbers)]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True,
                              timeout=args.timeout, cwd=str(out_dir))
    except subprocess.TimeoutExpired:
        return _die(3, "atk case 超时")
    if proc.returncode != 0:
        return _die(3, f"atk case 失败（引擎侧，允许 1 次修复重试；再失败降级 legacy）: "
                       f"{proc.stderr[-800:]}")
    jsons = sorted(out_dir.rglob("json/all_*.json"))
    if not jsons:
        return _die(3, "atk case 退出 0 但未找到 json/all_*.json 产物")
    print(json.dumps({"case_json": str(jsons[-1])}, ensure_ascii=False))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """调 atk task/node 执行；产物完整性校验 + 引擎故障计数（§5.8.2）。"""
    entry = _resolve_atk_entry(args.atk)
    if entry is None:
        return _die(2, "atk 不可用，先执行 probe/install")
    workdir = Path(args.out_dir or Path.cwd())
    workdir.mkdir(parents=True, exist_ok=True)

    if args.node:
        argv = entry + ["task", "-c", args.case, "-n", args.node]
    else:
        argv = entry + ["node", "--backend", args.backend, "--devices", str(args.devices),
                        "node", "--backend", "cpu",
                        "task", "-c", args.case]
    argv += ["--task", args.task, "-p", args.plugin or "."]
    if args.performance_data:
        argv += ["--performance_data", args.performance_data]
    if args.loop:
        argv += ["--loop_nums", str(args.loop)]
    argv += ["-to", str(args.timeout), "-l", "info"]

    try:
        proc = subprocess.run(argv, capture_output=True, text=True,
                              timeout=args.timeout * 2 + 300, cwd=str(workdir))
    except subprocess.TimeoutExpired:
        return _engine_fault(workdir, args, "atk task 整体超时")

    if proc.returncode != 0:
        return _engine_fault(workdir, args,
                             f"atk task 退出码 {proc.returncode}: {proc.stderr[-500:]}")

    # 产物完整性：atk_output 下最新任务目录须含 atk.log 与至少一个 xlsx
    logs = sorted(workdir.rglob("atk_output/**/atk.log")) or \
           sorted(workdir.glob("atk_output/*/log/atk.log"))
    reports = sorted(workdir.rglob("atk_output/**/*.xlsx")) or \
              sorted(workdir.glob("atk_output/*/report/*.xlsx"))
    if not logs:
        return _engine_fault(workdir, args, "atk_output 缺失 atk.log（产物不完整）")
    if "accuracy" in args.task and not reports:
        return _engine_fault(workdir, args, "accuracy 任务缺失 xlsx 报告（产物不完整）")

    print(json.dumps({"exit_code": proc.returncode,
                      "atk_log": str(logs[-1]),
                      "reports": [str(r) for r in reports]},
                     ensure_ascii=False))
    return 0


def _engine_fault(workdir: Path, args: argparse.Namespace, reason: str) -> int:
    """引擎故障统一出口：计数 + 固定 legacy 建议 + 失败证据落盘（§5.8.2/§5.8.4）。"""
    artifacts = Path(args.artifacts_dir) if args.artifacts_dir else workdir
    count = _bump_fault_counter(artifacts, reason)
    fault_dir = artifacts / "atk_failure" / f"{count:02d}"
    fault_dir.mkdir(parents=True, exist_ok=True)
    (fault_dir / "reason.txt").write_text(
        f"{datetime.now(timezone.utc).isoformat()}\n{reason}\n", encoding="utf-8")
    print(json.dumps({
        "engine_fault": True, "count": count, "reason": reason,
        "action": ("该轮降级 legacy 重跑；性能数字不进结论（comparison.md 标注 engine）"
                   if count < FAULT_LIMIT else
                   f"引擎故障累计 {count} 次达阈值：test_engine 固定 legacy + 重建基线"),
    }, ensure_ascii=False), file=sys.stderr)
    return 4 if count >= FAULT_LIMIT else 3


# ----------------------------------------------------------------------------
# parse
# ----------------------------------------------------------------------------

def cmd_parse(args: argparse.Namespace) -> int:
    """解析 atk_output → result_saver 兼容 JSON（含 atk_* 口径指纹）。

    解析策略：atk.log 汇总表（必须）+ xlsx（openpyxl 可用时增强）。
    性能数字提取为多模式（Task Duration / 平均耗时），P3 对照期用真实产物校准。
    """
    out_root = Path(args.atk_output)
    task_name = args.task_name or ""
    log_path = Path(args.log) if args.log else _latest(out_root, "atk.log", task_name)
    if log_path is None or not log_path.is_file():
        return _die(3, f"未找到 atk.log（{out_root}）；产物不完整按引擎故障处理")

    text = log_path.read_text(encoding="utf-8", errors="replace")
    precision, acc_rate, total_cases = _parse_log_summary(text)

    # xlsx 增强（openpyxl 可用时优先，实证：statistic 表 Device性能（us）列）
    xlsx_us, xlsx_std = _parse_xlsx_perf_us(out_root, task_name)
    kernel_us = xlsx_us if xlsx_us is not None else _parse_perf_us(text)
    if args.kernel_avg_us is not None:
        kernel_us = args.kernel_avg_us  # 允许人工覆盖

    # 性能数字合理性（NaN/0/超物理边界视为引擎故障，§5.8.2）
    if "performance" in (args.task or ""):
        if kernel_us is None:
            return _die(3, "performance 任务未提取到耗时数字（parse 失败，引擎故障）")
        if math.isnan(kernel_us) or kernel_us <= 0:
            return _die(3, f"性能数字异常: {kernel_us}（引擎故障）")

    if precision is None:
        return _die(3, "atk.log 未解析出精度结论（parse 失败，引擎故障；"
                       "勿据此判定算子精度，先 baseline 交叉验证）")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    payload = {
        "op": args.op, "variant": args.variant, "soc": args.soc,
        "mode": args.mode, "status": "ok" if kernel_us is not None else "partial",
        "precision": precision,
        "mismatch": 0 if precision == "pass" else (total_cases or 0),
        "maxAbsErr": args.max_abs_err, "maxRelErr": args.max_rel_err,
        "kernel_avg_us": kernel_us if kernel_us is not None else 0.0,
        "timing_method": args.timing_method,
        "baseline_kind": args.baseline_kind,
        "cann_version": args.cann_version, "repo_commit": args.repo_commit,
        "device_id": args.device_id, "shape": args.shape, "dtype": args.dtype,
        "format": args.format, "tiling_key": args.tiling_key,
        "block_dim": args.block_dim,
        "warmup": args.warmup, "repeat": args.repeat,
        "msprof_dir": None, "exit_code": 0, "timestamp": timestamp,
        # ---- ATK 口径指纹（delta_report 硬校验字段，禁止与 event 口径混比）----
        "atk_version": args.atk_version,
        "atk_task_type": args.task,
        "atk_performance_data": args.performance_data,
        "atk_case_count": total_cases,
        "atk_acc_pass_rate": acc_rate,
        "atk_perf_std_us": xlsx_std,
        "atk_report_path": str(_latest(out_root, ".xlsx", task_name) or ""),
        "atk_log_path": str(log_path),
    }
    if args.test_engine:
        payload["test_engine"] = args.test_engine

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / f"{args.variant}_{args.mode}_{timestamp}.json"
    filepath.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(f"Result saved: {filepath}")
    print(f"precision={precision} acc_pass_rate={acc_rate} "
          f"kernel_avg_us={kernel_us} cases={total_cases}")
    return 0


def _latest(root: Path, suffix: str, name_contains: str = "") -> Path | None:
    """按 mtime 取最新产物；name_contains 非空时按路径名过滤（多任务产物防串台）。"""
    hits = [p for p in root.rglob(f"*{suffix}")
            if not name_contains or name_contains in str(p)]
    hits.sort(key=lambda p: p.stat().st_mtime)
    return hits[-1] if hits else None


def _parse_log_summary(text: str) -> tuple[str | None, float | None, int | None]:
    """从 atk.log 提取精度结论（真实产物校准 v26.7.8：11 列汇总表）。

    表头：名称|总用例数|执行成功|执行失败|通过|错误信息匹配|通过率|device性能通过率|
          平均device性能比|精度是否达标|device性能是否达标
    另有单行标志：acc_pass_result:Pass（Summary info 行）
    """
    total, rate, verdict = None, None, None
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if "总用例数" in line and "精度是否达标" in line and line.strip().startswith("|"):
            headers = [cell.strip() for cell in line.strip().strip("|").split("|")]
            try:
                col_total = headers.index("总用例数")
                col_rate = headers.index("通过率")
                col_acc = headers.index("精度是否达标")
            except ValueError:
                continue
            for data_line in lines[index + 1:]:
                stripped = data_line.strip()
                if stripped.startswith("+"):     # 分隔线 +----+----+
                    continue
                if not stripped.startswith("|"):
                    break
                cells = [cell.strip() for cell in stripped.strip("|").split("|")]
                if len(cells) < len(headers):
                    break
                try:
                    total = int(cells[col_total])
                except ValueError:
                    continue
                try:
                    rate = float(cells[col_rate])
                except ValueError:
                    rate = None
                verdict = "pass" if "pass" in cells[col_acc].lower() and \
                    "fail" not in cells[col_acc].lower() else "fail"
            break
    if verdict is None:
        for line in lines:
            if "acc_pass_result" in line or "精度是否达标" in line:
                if "pass" in line.lower() and "fail" not in line.lower():
                    verdict = "pass"
                elif "fail" in line.lower():
                    verdict = "fail"
    return verdict, rate, total


def _parse_xlsx_perf_us(out_root: Path, name_contains: str = "") -> tuple[float | None, float | None]:
    """xlsx 增强解析（openpyxl 可用时优先）：statistic 表的 Device性能（us）与性能标准差。"""
    try:
        from openpyxl import load_workbook
    except ImportError:
        return None, None
    xlsx = _latest(out_root, ".xlsx")
    if xlsx is None:
        return None, None
    try:
        book = load_workbook(xlsx, read_only=True, data_only=True)
        if "statistic" not in book.sheetnames:
            return None, None
        rows = list(book["statistic"].iter_rows(values_only=True))
        if len(rows) < 2:
            return None, None
        header = [str(cell) if cell is not None else "" for cell in rows[0]]
        perf_col = std_col = None
        for idx, name in enumerate(header):
            if "Device性能" in name and "（us）" in name:
                perf_col = idx
            elif "性能标准差" in name:
                std_col = idx
        perf = std = None
        for row in rows[1:]:
            if perf_col is not None and perf_col < len(row) and isinstance(row[perf_col], (int, float)):
                value = float(row[perf_col])
                perf = value if perf is None else max(perf, value)  # 多 case 取最慢（保守）
            if std_col is not None and std_col < len(row) and isinstance(row[std_col], (int, float)):
                std = float(row[std_col])
        return perf, std
    except Exception:  # noqa: BLE001
        return None, None


def _parse_perf_us(text: str) -> float | None:
    """多模式提取 kernel 平均耗时（µs）。模式按真实产物校准（v26.7.8 实证）。"""
    patterns = [
        r"task_duration\s*[=:：]\s*([\d.]+)",                  # 实证：task_duration: 188.81（µs）
        r"(?:Task\s*Duration|task_duration)\s*[=:：]?\s*([\d.]+)\s*(?:us|µs|μs)",
        r"平均耗时\s*[=:：]?\s*([\d.]+)\s*(?:us|µs|μs)",
        r"kernel[_ ]avg\s*[=:：]?\s*([\d.]+)\s*(?:us|µs|μs)",
        r"([\d.]+)\s*(?:us|µs|μs)\s*/\s*(?:iter|launch)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                continue
    return None


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("probe", help="检测 atk 环境（失败输出环境侧待办）")
    p.add_argument("--python", help="目标解释器（默认当前解释器）")
    p.add_argument("--atk", help="atk CLI 显式路径")
    p.add_argument("--require-version", help="期望版本（不匹配仅告警）")
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("install", help="确认式自动安装（隔离 venv，绝不写主环境）")
    p.add_argument("--tag", help="指定 release tag（默认 latest 正式版，排除 prerelease）")
    p.add_argument("--venv-dir", help="venv 目录（默认 <cwd>/.atk-venv-<ver>）")
    p.add_argument("--pip-index", help="pip 源（内网环境适配）")
    p.add_argument("--python", help="目标解释器（版本矩阵匹配 + venv 基础解释器；"
                                    "应传调优环境解释器以复用 torch/CANN）")
    p.add_argument("--no-system-site", action="store_true",
                   help="禁用 --system-site-packages（默认启用以复用调优环境 torch）")
    p.add_argument("--log-dir", help="atk_env.log 输出目录")
    p.add_argument("--yes", action="store_true", help="授权确认（交互场景由 agent 征询后传入）")
    p.add_argument("--dry-run", action="store_true", help="仅匹配不下载")
    p.set_defaults(func=cmd_install)

    p = sub.add_parser("gen", help="生成用例 JSON")
    p.add_argument("--yaml", required=True, help="用例设计文件")
    p.add_argument("--plugin", help="参数约束插件路径")
    p.add_argument("--dtype-numbers", type=int, help="每 dtype 用例数（Tuner 定向模式固定 1）")
    p.add_argument("--out-dir", help="工作目录")
    p.add_argument("--atk", help="atk CLI 显式路径")
    p.add_argument("--timeout", type=int, default=600)
    p.set_defaults(func=cmd_gen)

    p = sub.add_parser("run", help="执行测试任务（含产物校验与故障计数）")
    p.add_argument("--case", required=True, help="用例 JSON")
    p.add_argument("--node", help="node.yaml（与 --backend 二选一）")
    p.add_argument("--backend", default="npu", help="待测 backend（默认 npu；aclnn 用 pyaclnn）")
    p.add_argument("--devices", default="0", help="NPU 设备 ID")
    p.add_argument("--task", default="accuracy,performance_device",
                   help="任务类型，逗号分隔")
    p.add_argument("--plugin", help="插件目录（executor/generate）")
    p.add_argument("--performance-data", help="warmup,per_times,perf_ntimes")
    p.add_argument("--loop", type=int, help="用例重复次数")
    p.add_argument("--out-dir", help="工作目录（atk_output 落盘处）")
    p.add_argument("--artifacts-dir", help="tuning_artifacts/<op>（故障计数落盘处）")
    p.add_argument("--atk", help="atk CLI 显式路径")
    p.add_argument("--timeout", type=int, default=1800, help="单任务超时（秒）")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("parse", help="解析 atk_output → result_saver 兼容 JSON")
    p.add_argument("--atk-output", required=True, help="atk_output 目录")
    p.add_argument("--op", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--soc", required=True)
    p.add_argument("--mode", default="board", choices=("board", "sim"))
    p.add_argument("--task", default="accuracy", help="本次解析对应的任务类型")
    p.add_argument("--timing-method", default="atk_performance_device",
                   choices=("atk_performance_device", "atk_performance_e2e"))
    p.add_argument("--baseline-kind", default="self_before_after",
                   choices=("system", "self_before_after"))
    p.add_argument("--cann-version", default=None)
    p.add_argument("--repo-commit", default=None)
    p.add_argument("--device-id", default=None)
    p.add_argument("--shape", default=None, help="多组时写用例 ID")
    p.add_argument("--dtype", default=None)
    p.add_argument("--format", default=None)
    p.add_argument("--tiling-key", default=None)
    p.add_argument("--block-dim", type=int, default=None)
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--repeat", type=int, default=None)
    p.add_argument("--atk-version", default=None, help="probe 检出版本（口径指纹）")
    p.add_argument("--performance-data", default=None, help="口径指纹")
    p.add_argument("--test-engine", default="atk")
    p.add_argument("--kernel-avg-us", type=float, default=None,
                   help="人工覆盖性能数字（xlsx 提取后传入）")
    p.add_argument("--max-abs-err", type=float, default=0.0)
    p.add_argument("--max-rel-err", type=float, default=0.0)
    p.add_argument("--task-name", help="任务产物目录名过滤（如 case_demo_max；"
                                        "atk_output 下多任务共存时防串台，默认取最新）")
    p.add_argument("--log", help="显式 atk.log 路径（默认自动找最新）")
    p.add_argument("--output", required=True, help="结果 JSON 输出目录")
    p.set_defaults(func=cmd_parse)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
