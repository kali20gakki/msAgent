"""analysis.code_search 执行器：只读源码检索（刀B，S1-9）。

契约（与 ``tasks/code_search_tools.py`` 共用一份入参校验——两套标准必漂移，
漂移的那套会被当成权威）：

* **只读**：不写工程树、不写已登记产物；唯一写入＝run 目录内
  ``code-search/<task_id>.json``。检索不改变被检索的世界——这是它与测量/
  编辑动作的分界，也是「零命中也是证据」的前提。
* **子串不是正则**：pattern 按字面量子串匹配，执行器不做任何 pattern 语法
  解释（坑库「regex 转义多逃」家族——op.accuracy 三连死的同族；「给字面量」
  在契约层教死，不指望执行器猜）。
* **护栏**（caller_scan 同一条「清单是判读样本不是全量镜像」纪律）：黑名单
  目录（.git/__pycache__/node_modules/.venv 等无源码价值的目录）不进、单件
  1MB 不读、命中 200 条封顶、单树访问 20000 件封顶、命中行截 400 字——到帽
  如实标 ``truncated``，不静默截。
* **零命中＝成功**：「树里没有」本身是证据（catalogue 条目原文），不造
  「无结果即失败」的假象。
* **roots 全体不在盘＝environment**：接线层给的树一棵都不在是现场问题不是
  检索结论，如实报（不把「无树可查」说成「树里没有」）；部分缺席照扫在场
  树，缺席名单进 stats 与 metrics——判读的人看得见覆盖面。

deps 形参保留注册表同构（register(registry, deps) 族形）：本执行器是纯读
检索，无外部依赖可耗。
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.executors.base import (
    ERROR_ENVIRONMENT,
    ExecutorDeps,
    artifact,
    failed,
    succeeded,
)
from msagent.tuner_orchestrator.tasks.code_search_tools import (
    validate_code_search_inputs,
)
from msagent.tuner_orchestrator.tasks.model import RunnerContext

__all__ = ["register", "run_code_search"]

# 无源码价值的目录不进（caller_scan 的 _CALLER_SCAN_SKIP_DIRS 同一超集——
# 两处清单本就该一致，独立抄写必漂移）
_CODE_SEARCH_SKIP_DIRS = frozenset(
    {".git", ".hg", ".svn", "__pycache__", "node_modules", ".venv", "venv", ".tox",
     ".mypy_cache", ".pytest_cache"}
)

# 单件 1MB：源码文件远小于此，超者按数据/产物面跳过（计入 files_skipped）
_CODE_SEARCH_MAX_FILE_BYTES = 1_048_576

# 单次任务全树合计访问帽：帽满停扫、truncated=True（清单是判读样本）
_CODE_SEARCH_MAX_FILES = 20_000

# 命中条数帽：帽满停扫、truncated=True（收窄靠 path_glob，不靠放开帽）
_CODE_SEARCH_MAX_MATCHES = 200

# 命中行摘要帽（caller_scan 同值）：长行截断不整页回传
_CODE_SEARCH_MAX_LINE_CHARS = 400

# 预览条数：答面只带前几条，全量清单走产物（get_artifact 读）
_CODE_SEARCH_PREVIEW_ROWS = 5


def run_code_search(context: RunnerContext, deps: ExecutorDeps) -> Any:
    """入：``context``（任务与 run_dir）、``deps``（族形保留，未用）。出：
    TaskResult——成功带 ``code-search/<task_id>.json`` 产物与预览 metrics；
    roots 全体不在盘→environment 失败；入参不合规→contract_violation。

    遍历与命中都排序（caller_scan 同一条纪律）：同一棵树产出同一份产物——
    幂等复用按任务行对账，乱序会让「复用」长出一份新文件。
    """
    task = context.task
    run_dir = Path(context.run_dir)
    params, refusal = validate_code_search_inputs(
        (task.params or {}).get("pattern"),
        (task.params or {}).get("roots"),
        (task.params or {}).get("path_glob"),
    )
    if refusal:
        return failed(f"检索输入不合规：{refusal}", "contract_violation")

    matches: list[dict[str, Any]] = []
    stats = {"visited": 0, "files_scanned": 0, "files_skipped": 0}
    missing_roots: list[str] = []
    truncated = False
    for root_text in params["roots"]:
        root = Path(root_text)
        if not root.is_dir():
            missing_roots.append(root_text)
            continue
        if _scan_root(
            root, params["pattern"], params.get("path_glob"), matches, stats
        ):
            truncated = True
            break

    if len(missing_roots) == len(params["roots"]):
        named = "；".join(missing_roots[:3])
        return failed(
            f"检索树全体不在盘上：{named}——接线层给的工程树一棵都不在，"
            "这是现场问题不是「树里没有」；核对树路径后重试（无 agent 可修的"
            "缺口）",
            ERROR_ENVIRONMENT,
            metrics={"missing_roots": missing_roots},
        )

    payload = {
        "task_id": task.task_id,
        "pattern": params["pattern"],
        "path_glob": params.get("path_glob"),
        "roots": params["roots"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "stats": {
            "files_scanned": stats["files_scanned"],
            "files_skipped": stats["files_skipped"],
            "matches": len(matches),
            "truncated": truncated,
            "missing_roots": missing_roots,
        },
        "matches": matches,
    }
    rel = f"code-search/{task.task_id}.json"
    try:
        path = run_dir / "code-search" / f"{task.task_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        return failed(
            f"检索清单落盘失败（{type(exc).__name__}: {exc}）——run 目录不可写是"
            "现场问题；检索本身已跑完，修复后重试本任务即幂等复用",
            ERROR_ENVIRONMENT,
            metrics={"matches": len(matches), "truncated": truncated},
        )
    return succeeded(
        artifacts=[artifact(rel, "code_search")],
        metrics={
            "matches": len(matches),
            "truncated": truncated,
            "files_scanned": stats["files_scanned"],
            "files_skipped": stats["files_skipped"],
            "missing_roots": missing_roots,
            "preview": matches[:_CODE_SEARCH_PREVIEW_ROWS],
            "search_file": rel,
        },
    )


def _scan_root(
    root: Path,
    pattern: str,
    glob: str | None,
    matches: list[dict[str, Any]],
    stats: dict[str, int],
) -> bool:
    """入：树根、子串、路径过滤、命中累积清单、跨树计数器。出：是否命中
    护栏（帽满即停，跨树保持同一顶帽）。

    计数器就地累加（跨树共享同一帽）；命中按遍历序追加（目录与文件都排序，
    caller_scan 同款）。返回 True 只表达「帽满」，调用方置 truncated 停扫。
    """
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _CODE_SEARCH_SKIP_DIRS)
        for name in sorted(filenames):
            if (
                stats["visited"] >= _CODE_SEARCH_MAX_FILES
                or len(matches) >= _CODE_SEARCH_MAX_MATCHES
            ):
                return True
            stats["visited"] += 1
            path = Path(dirpath) / name
            try:
                rel = path.relative_to(root).as_posix()
                if glob is not None and not fnmatch(rel, glob):
                    continue
                if path.stat().st_size > _CODE_SEARCH_MAX_FILE_BYTES:
                    stats["files_skipped"] += 1
                    continue
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                # 二进制/不可读件跳过（计入 skipped）：检索的是源码文本面
                stats["files_skipped"] += 1
                continue
            stats["files_scanned"] += 1
            for lineno, line in enumerate(text.splitlines(), start=1):
                if pattern in line:
                    matches.append(
                        {
                            "file": rel,
                            "line": lineno,
                            "text": line.strip()[:_CODE_SEARCH_MAX_LINE_CHARS],
                        }
                    )
                    if len(matches) >= _CODE_SEARCH_MAX_MATCHES:
                        return True
    return False


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块
    的动作——catalogue-entry-has-executor 用例据此保持绿）。"""
    registry.register("analysis.code_search", lambda ctx: run_code_search(ctx, deps))
