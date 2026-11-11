"""E′ 轻量档（S3a/S3b）：profile 原料 → 热点中性文件（纯程序 Top-N＋预聚合＋栈指纹）。

开发计划 §S3：ATTRIBUTION 相内两步化——E′ 步读 profile 原料产**域中立**的
hotspots 中性文件（脊柱持有、多相位共享），G 步读它产各域自有的
attribution_plan（判断权在各域）。本模块是 E′ 的**轻量档**：纯程序、零调起；
全量档（analyst 咨询，S3d）以同一 schema 接入——两档同 schema（``mode``
词表 ``lightweight``/``full``），轻量档失败可降级继续、降级不阻塞相位。
全量档执行器 :func:`distill_full` 也在本模块——写侧单源 :func:`write_neutral`
不变，变的只是调用方（analyst 会话经 ``attribution.distill`` 提案进来）。

原料与多源纪律（热点排行不得单源）：
- **位置多源**（S3e 钉位 ①(c)「多源同池须两处都读」）：G 侧归因采集落
  ``round-N/profiling/``（collect ``archive_scope=attribution``）、Q 轮复验
  采集落 ``round-N/e2e/profiling/``（``archive_scope=e2e``——collect 的
  scope 分流正是为不覆盖 G 侧目录，E′ 读侧照抄同一分流）；两处都读、
  合池成账，换任一处采集都变指纹。e2e 侧无独立 manifest（validate 只扫
  G 侧 ``profiling/``）：截断过滤不适用、rank 选择退化为排序首个，落披露
  不静默；
- AI_Core 面读 ``op_shape_topn.csv``——刀④ 预聚合摘要（per-rank colocate、
  ``Share(%)`` 分母＝operator_details 全表，免读 14MB 明细），按 Name 跨
  shape 二次聚合；hcom 名的行路由通信面记账、不进算子面（防同算子双面重复
  记账）；
- 通信面扫 ``kernel_details.csv`` 的通信行（判据与 analyst 第一手脚本同源：
  名含 hcom／Type 含 COMMUNICATION／Accelerator Core 含 HCCL），分母＝同
  文件 kernel busy（与 op_statistic「Ratio 分母＝设备 busy」同口径家族）；
- rank 选择遵循 manifest 截断判定（``profile_manifest.json`` 各负载
  ``rank_completeness.truncated``，刀③ 刀D 口径）：截断 rank 不得作为排行
  依据，判定单源在 manifest、此处不重算；取排序后首个非截断 rank（e2e
  侧同负载名不受 G 侧截断名单波及——那是另一次采集的判定，跨采集不适用）。

判断权边界（「共享先验不共享判断权」）：本档只产 name／score_pct／evidence，
不赋 dsl、不下选型结论——那是 G 步的判断面。分母口径、截断处置、已知边界
全部进 notes 交判读者。

落盘（S3b＝轮私有 ``round-N/`` 下；**S3f 起＝run 级共享位** ``hotspots_
neutral.json``——§5.2「位置」行：脊柱持有、跨轮共享，换候选边的新轮不走
PROFILE、共享先验是它唯一的结构先验来源）——与老 ``round-N/hotspots.json``
（candidates 形态、既有消费者零改动）**分名并存**，互不替代（S1-6 分野）。
轮私有旧位置由盘面迁移链接走（migration v0→1 ``hotspots-shared-location``，
StateStore 装载点先备后改：最高轮件搬共享位、旧轮件原样留档）；读侧另带
v0 回退（:func:`read_neutral` 兼容旧轮私有位置——不经装载面的直接读也能
找到证据）。**不进 ``ARTIFACT_TYPES``**：该表是 agent 可提交产物的登记面，
E′ 产物是脊柱持有的机器产物（谁产谁所有，§5.2），写侧只有本模块的
:func:`write_neutral`。

指纹门（同指纹不重跑、栈变必重跑）：:func:`stack_fingerprint`＝代码身份
（:func:`codeid.compute`，进程内贴近 import 时刻的那份）＋采集身份（manifest
在场性＋窗口＋code_state_matches＋各负载非截断 rank 名单——rank 目录名内嵌
pid＋时间戳，换一次采集必变）＋轮号。写侧过词表门
（:func:`schema.validate_hotspots_neutral`，拒非法顶层字段与 dsl 词表外值），
读侧同样过门——中途被外手改坏的中性文件不装作新鲜证据。
"""

import csv
from pathlib import Path
from typing import Any

from ..state import codeid
from ..state.artifacts import atomic_write_json
from ..state.schema import validate_hotspots_neutral
from ..tasks.model import RunnerContext, TaskResult
from .base import ERROR_CONTRACT, ExecutorDeps, artifact, failed, succeeded
from .profiling import (
    OP_SHAPE_SUMMARY_NAME,
    _ascend_pt_dirs,
    _duration_value,
    _json_or_none_local,
    _nonempty,
)

#: 轻量档 Top-N 条目数。热点中性文件是共享先验不是选型结论，宽进严出：
#: 给 G 步留足视野，真正的候选排序与工具链判断在 G。
LIGHT_TOP_N = 20

#: 采集位置多源表（S3e 钉位 ①(c)）：``archive_scope`` → 轮内归档目录。与
#: collect 写侧的 scope 分流（profiling.py ``scope_dir``）同词表同语义——
#: 写侧 ``e2e`` 落 ``round-N/e2e/profiling/`` 正是为不覆盖 G 侧目录，读侧
#: 照抄同一分流两处都读。加 scope＝写侧先加，此处跟随（顺序稳定＝指纹稳定）。
_SOURCE_DIRS: tuple[tuple[str, str], ...] = (
    ("attribution", "profiling"),
    ("e2e", "e2e/profiling"),
)

#: E′ 中性文件名。S3b 落轮私有位 ``round-N/`` 下，S3f 起升 **run 级共享位**
#: （:func:`neutral_rel`）——名不变、只挪位置；轮私有旧位置由盘面迁移链接走
#: （migration v0→1），读侧 :func:`read_neutral` 另带 v0 回退。与老
#: ``round-N/hotspots.json``（candidates 形态）分名并存、互不替代（S1-6 分野）。
NEUTRAL_NAME = "hotspots_neutral.json"

#: 通信面权威账本（msprof 产物，per-rank；prefill 型负载只有时间线级件）。
KERNEL_DETAILS_NAME = "kernel_details.csv"

#: op_shape_topn.csv 的分享列与计数列（刀④ 写入面定形的列名）。
_SUMMARY_SHARE_KEY = "Share(%)"
_SUMMARY_COUNT_KEY = "Count"

#: 方法披露（固定面，始终在场——判读者据此核对分母与已知边界）。
_METHOD_NOTES = (
    "AI_Core 面：读各负载排序后首个非截断 rank 的 op_shape_topn.csv（刀④ 预聚合"
    "摘要，Share(%) 分母＝operator_details 全表），按 Name 跨 shape 二次聚合。",
    "通信面：扫同一 rank 的 kernel_details.csv（名含 hcom／Type 含 COMMUNICATION／"
    "Accelerator Core 含 HCCL），分母＝同文件 kernel busy；op_shape_topn 里 hcom "
    "名的行路由通信面记账、不进算子面。两源分母各自成账，跨源比较为近似。",
    "本文件系共享先验不是选型结论（「共享先验不共享判断权」）：不赋 dsl、不排"
    "选型——候选排序与工具链判断归 G 步（analyst）。",
)


def distill_light(run_dir: Path, round_no: int) -> dict[str, Any] | None:
    """入：``run_dir`` run 根目录、``round_no`` 轮号。

    出：E′ 轻量档中性核心载荷（``mode``＝``"lightweight"``、``top_n`` 条目
    列表、``notes`` 方法与事故披露）；**两处采集位置都无负载目录可读时为
    None**（降级信号：材料不在场，G 步照走原料、不阻塞相位）。负载在场而
    材料不可解析时仍返回载荷——``top_n`` 为空、缺失面逐项进 ``notes``
    （在场与可读是两个事实，都须对判读者说清）。

    多源同池（S3e 钉位 ①(c)）：G 侧 ``round-N/profiling/`` 与 Q 轮
    ``round-N/e2e/profiling/`` 两处都读、合池取最高面——Q 轮 E2E 复采
    材料是轮转移前 hook 的三面之一（次轮 ATTRIBUTION tick 头读的是新轮
    目录，不读旧轮的 e2e 位）。evidence 与逐负载披露带 ``scope:`` 前缀：
    两处同轮同负载名，前缀是溯源面——判读者据此分得清哪份读数来自哪次
    采集。e2e 侧截断过滤不适用（无独立 manifest）。
    """
    truncated_by_load, manifest_present = _truncated_by_load(run_dir, round_no)
    notes = list(_METHOD_NOTES)
    if not manifest_present:
        notes.append(
            "无 profile_manifest.json：截断过滤未适用，rank 选择退化为排序首个"
        )

    pool: dict[str, dict[str, Any]] = {}
    seen_load = False
    for scope, rel in _SOURCE_DIRS:
        profiling_dir = run_dir / f"round-{round_no}" / rel
        if not profiling_dir.is_dir():
            continue
        loads = [item for item in sorted(profiling_dir.iterdir()) if item.is_dir()]
        if not loads:
            continue
        seen_load = True
        if scope == "e2e":
            notes.append(
                "e2e: 复采侧无独立 manifest（validate 只扫 G 侧 profiling/），"
                "截断过滤不适用、rank 选择退化为排序首个"
            )
        for load_dir in loads:
            truncated = (
                truncated_by_load.get(load_dir.name, [])
                if scope == "attribution"
                else []
            )
            _distill_load(
                load_dir,
                load_dir.name,
                truncated,
                pool,
                notes,
                scope=scope,
            )
    if not seen_load:
        return None

    ordered = sorted(pool.items(), key=lambda item: item[1]["score"], reverse=True)
    top_n = [
        {
            "name": name,
            "score_pct": round(node["score"], 2),
            "evidence": node["evidence"],
        }
        for name, node in ordered[:LIGHT_TOP_N]
    ]
    return {"mode": "lightweight", "top_n": top_n, "notes": notes}


def _manifest(run_dir: Path, round_no: int) -> tuple[dict[str, Any] | None, bool]:
    """入：``run_dir`` run 根目录、``round_no`` 轮号。

    出：(manifest 数据, 是否在场且可读)。截断名单与指纹窗口字段的**单源
    读取面**——manifest 的解析逻辑只此一份。
    """
    data = _json_or_none_local(
        run_dir / f"round-{round_no}" / "profile_manifest.json"
    )
    if not isinstance(data, dict):
        return None, False
    return data, True


def _truncated_from_manifest(data: dict[str, Any]) -> dict[str, list[str]]:
    """入：``data`` manifest 数据。出：负载名 → 截断 rank 名单。"""
    result: dict[str, list[str]] = {}
    loads = data.get("loads")
    if isinstance(loads, dict):
        for name, info in loads.items():
            if not isinstance(info, dict):
                continue
            block = info.get("rank_completeness")
            if not isinstance(block, dict):
                continue
            names = block.get("truncated")
            if isinstance(names, list):
                result[str(name)] = [str(item) for item in names]
    return result


def _truncated_by_load(run_dir: Path, round_no: int) -> tuple[dict[str, list[str]], bool]:
    """入：``run_dir`` run 根目录、``round_no`` 轮号。

    出：(负载名 → 截断 rank 名单, manifest 是否在场)。manifest 不可读时
    ({}, False)——截断判定单源在 manifest（刀③ 刀D 已判过的事实），此处
    只读不重算；缺席即不过滤，交由调用方落披露。
    """
    data, present = _manifest(run_dir, round_no)
    if not present:
        return {}, False
    return _truncated_from_manifest(data), True


def _distill_load(
    load_dir: Path,
    load: str,
    truncated: list[str],
    pool: dict[str, dict[str, Any]],
    notes: list[str],
    *,
    scope: str,
) -> None:
    """入：``load_dir`` 负载目录、``load`` 负载名、``truncated`` 截断名单
    （e2e 侧恒空）、``pool`` 跨负载合池（就地更新）、``notes`` 披露列表
    （就地追加）、``scope`` 采集位置（``attribution``/``e2e``——G 侧与 Q 轮
    复采同轮同负载名，披露与 evidence 带它才可溯源）。

    出：无。单负载蒸馏：选首个非截断 rank，读两源账本，逐面入池（每条
    evidence 自带 ``scope:负载·rank`` 前缀——多源合池后仍可溯源到采集实体）。
    """
    raw = load_dir / "raw"
    if not raw.is_dir():
        notes.append(f"{scope}:{load}: 无 raw/ 采集目录，本负载跳过")
        return
    ranks = _ascend_pt_dirs(raw)
    if not ranks:
        notes.append(f"{scope}:{load}: raw/ 下无 *_ascend_pt rank 目录，本负载跳过")
        return
    kept = [rank for rank in ranks if rank.name not in truncated]
    if not kept:
        notes.append(
            f"{scope}:{load}: 全部 rank 被 manifest 判截断（{'、'.join(truncated)}），"
            "本负载摘出排行"
        )
        return
    primary = kept[0]
    if len(kept) < len(ranks):
        kept_names = {rank.name for rank in kept}
        skipped = "、".join(rank.name for rank in ranks if rank.name not in kept_names)
        notes.append(
            f"{scope}:{load}: 截断 rank 摘出（{skipped}），以 {primary.name} 为排行依据"
        )
    output = primary / "ASCEND_PROFILER_OUTPUT"
    if not output.is_dir():
        notes.append(f"{scope}:{load}: {primary.name} 无 ASCEND_PROFILER_OUTPUT，本负载跳过")
        return

    label = f"{scope}:{load}·{primary.name}"
    faces, note = _summary_faces(output)
    if note:
        notes.append(f"{scope}:{load}: {note}")
    for face in faces:
        kind = "通信" if face["comm"] else "AI_Core"
        evidence = (
            f"{label}: {kind} 占比 {face['share']:.2f}%"
            f"（op_shape_topn.csv 跨 shape 聚合：总耗时 {face['dur_us'] / 1000:.1f}ms、"
            f"调用 {face['calls']} 次）"
        )
        _pool_add(pool, face["name"], face["share"], evidence)

    comm_faces, busy_us, note = _kernel_comm_faces(output)
    if note:
        notes.append(f"{scope}:{load}: {note}")
    for face in comm_faces:
        evidence = (
            f"{label}: 通信占比 {face['share']:.2f}%"
            f"（kernel_details.csv 通信行聚合：总耗时 {face['dur_us'] / 1000:.1f}ms、"
            f"busy {busy_us / 1000:.1f}ms、调用 {face['calls']} 次）"
        )
        _pool_add(pool, face["name"], face["share"], evidence)


def _summary_faces(output_dir: Path) -> tuple[list[dict[str, Any]], str | None]:
    """入：``output_dir`` 某 rank 的 ASCEND_PROFILER_OUTPUT。出：(算子面条目
    列表, 缺席/不可读披露)。

    条目＝{"name", "share"(占比%), "dur_us", "calls", "comm"(是否通信名)}，
    按 Name 跨 shape 聚合。分享口径：``Share(%)`` 列在场且全行可解析则直接
    取（分母＝operator_details 全表，免读明细）；否则按 Duration 以全行总
    耗时重算——同文件内必须同分母，不与列头分享混账。hcom 名的行标 ``comm``
    交由调用方路由通信面。
    """
    path = output_dir / OP_SHAPE_SUMMARY_NAME
    if not _nonempty(path):
        return [], (
            "无 op_shape_topn.csv：该 rank 无算子级预聚合摘要"
            "（prefill 型负载，或解析发生在刀④ 之前的形态）"
        )
    rows: list[dict[str, str]] = []
    try:
        with path.open(
            "r", encoding="utf-8-sig", errors="replace", newline=""
        ) as stream:
            reader = csv.DictReader(stream)
            names = reader.fieldnames or []
            if "Name" not in names:
                return [], "op_shape_topn.csv 缺 Name 列（列头漂移），算子面跳过"
            duration_key = next(
                (key for key in names if key and "Device Total Duration" in key),
                None,
            )
            if duration_key is None:
                # 与刀④ 写入面同判据：没有耗时列的分享是误导性账目，不产比产错好
                return [], "op_shape_topn.csv 缺 Device Total Duration 列，算子面跳过"
            share_key = _SUMMARY_SHARE_KEY if _SUMMARY_SHARE_KEY in names else None
            rows.extend(reader)
    except (OSError, csv.Error):
        return [], "op_shape_topn.csv 不可读，算子面跳过"

    shares: list[float | None] | None = None
    if share_key is not None:
        shares = [_float_or_none(row.get(share_key)) for row in rows]
    if shares is None or any(value is None for value in shares):
        # 重算口径：全行总耗时为分母（含 hcom 行——分母是设备耗时全集，不是
        # 摘出后的子集），与刀④ 的 Share 分母同精神
        total = sum(_duration_value(row.get(duration_key)) for row in rows)
        shares = [
            (
                _duration_value(row.get(duration_key)) / total * 100
                if total > 0
                else 0.0
            )
            for row in rows
        ]

    per: dict[str, dict[str, float]] = {}
    for row, share in zip(rows, shares):
        name = (row.get("Name") or "").strip()
        if not name:
            continue
        bucket = per.setdefault(name, {"share": 0.0, "dur_us": 0.0, "calls": 0.0})
        bucket["share"] += share or 0.0
        bucket["dur_us"] += _duration_value(row.get(duration_key))
        if _SUMMARY_COUNT_KEY in row:
            bucket["calls"] += _duration_value(row.get(_SUMMARY_COUNT_KEY))
    faces = [
        {
            "name": name,
            "share": bucket["share"],
            "dur_us": bucket["dur_us"],
            "calls": int(bucket["calls"]),
            "comm": "hcom" in name.lower(),
        }
        for name, bucket in per.items()
    ]
    return faces, None


def _kernel_comm_faces(
    output_dir: Path,
) -> tuple[list[dict[str, Any]], float, str | None]:
    """入：``output_dir`` 某 rank 的 ASCEND_PROFILER_OUTPUT。出：(通信面
    条目列表, busy 微秒数, 缺席/不可读披露)。

    通信判据与 analyst 第一手脚本同源（名含 hcom／Type 含 COMMUNICATION／
    Accelerator Core 含 HCCL——列不在场则相应腿自动失效，不臆造）。busy＝
    同文件全部 kernel 耗时之和（分享分母）；非通信行只入分母不入池。
    """
    path = output_dir / KERNEL_DETAILS_NAME
    if not _nonempty(path):
        return [], 0.0, "无 kernel_details.csv：该 rank 无 kernel 明细（时间线级负载形态）"
    per: dict[str, dict[str, float]] = {}
    busy = 0.0
    try:
        with path.open(
            "r", encoding="utf-8-sig", errors="replace", newline=""
        ) as stream:
            reader = csv.DictReader(stream)
            names = reader.fieldnames or []
            if "Name" not in names:
                return [], 0.0, "kernel_details.csv 缺 Name 列（列头漂移），通信面跳过"
            duration_key = next(
                (key for key in names if key and key.startswith("Duration")),
                None,
            )
            if duration_key is None:
                return [], 0.0, "kernel_details.csv 缺 Duration 列，通信面跳过"
            type_key = "Type" if "Type" in names else None
            core_key = "Accelerator Core" if "Accelerator Core" in names else None
            for row in reader:
                name = (row.get("Name") or "").strip()
                if not name:
                    continue
                duration = _duration_value(row.get(duration_key))
                busy += duration
                row_type = (row.get(type_key) or "") if type_key else ""
                row_core = (row.get(core_key) or "") if core_key else ""
                is_comm = (
                    "hcom" in name.lower()
                    or "COMMUNICATION" in row_type
                    or "HCCL" in row_core
                )
                if not is_comm:
                    continue
                bucket = per.setdefault(name, {"dur_us": 0.0, "calls": 0.0})
                bucket["dur_us"] += duration
                bucket["calls"] += 1
    except (OSError, csv.Error):
        return [], 0.0, "kernel_details.csv 不可读，通信面跳过"

    faces = [
        {
            "name": name,
            "share": bucket["dur_us"] / busy * 100 if busy > 0 else 0.0,
            "dur_us": bucket["dur_us"],
            "calls": int(bucket["calls"]),
        }
        for name, bucket in per.items()
    ]
    return faces, busy, None


def _pool_add(
    pool: dict[str, dict[str, Any]], name: str, score: float, evidence: str
) -> None:
    """入：``pool`` 合池、``name`` 热点名、``score`` 本面占比、``evidence`` 本面
    证据行。出：无（就地入池）。

    跨负载合池取最高面（主负载口径）；evidence 逐面全收——判读者须看到
    每个负载各自的读数，不是只有最大值。
    """
    node = pool.setdefault(name, {"score": 0.0, "evidence": []})
    if score > node["score"]:
        node["score"] = score
    node["evidence"].append(evidence)


def _float_or_none(raw: Any) -> float | None:
    """入：``raw`` 单元格值。出：浮点值；空/坏值为 None（区别于合法的 0.0——
    分享重算与否须以「可不可解析」定，不能把坏值当零蒙混过关）。"""
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return None


# ==================================================== S3b 落盘与指纹门


def neutral_rel() -> str:
    """出：中性文件相对 run 目录的 POSIX 路径（S3f 起＝run 级共享位）。"""
    return NEUTRAL_NAME


def _legacy_neutral_rel(round_no: int) -> str:
    """入：``round_no`` 轮号。出：S3b 期的轮私有旧位置（v0 读时兼容的回退面）。

    共享位由盘面迁移链接走（migration v0→1 搬最高轮件）；本函数只服务读侧
    回退——不经装载面（StateStore 走链）直接调本模块的场（离线工具、测试、
    迁移被跳过的应急读）也能找到旧位证据。
    """
    return f"round-{round_no}/{NEUTRAL_NAME}"


def neutral_path(run_dir: Path, round_no: int) -> Path:
    """入：``run_dir`` run 根目录、``round_no`` 轮号。出：中性文件**现居**
    路径——共享位在场即共享位，否则轮私有旧位在场即旧位，都不在则共享位
    （写侧目标）。reuse 分支回报的真实落点靠它：文件挪了位置，回报的路径
    不能还指旧地方。
    """
    shared = run_dir / neutral_rel()
    if shared.is_file():
        return shared
    legacy = run_dir / _legacy_neutral_rel(round_no)
    if legacy.is_file():
        return legacy
    return shared


def stack_fingerprint(run_dir: Path, round_no: int) -> dict[str, Any]:
    """入：``run_dir`` run 根目录、``round_no`` 轮号。出：栈指纹（非空 dict、
    JSON 可比——指纹幂等门的数据面）。

    成分照录（任一变即指纹变——「栈变必重跑」）：

    - ``code_id``：进程实际 import 的那份代码（:func:`codeid.compute`，
      进程内缓存、贴近 import 时刻——换代码必变）；
    - 采集身份：``manifest`` 在场性＋``window_seconds``＋
      ``code_state_matches``＋``bases``（**两处采集位置**（:data:`_SOURCE_DIRS`
      ）各负载**排行依据** rank 名单、按 scope 嵌套——与 :func:`distill_light`
      排行依据同基：attribution 侧按 manifest 截断名单过滤、e2e 侧无独立
      manifest 不过滤；rank 目录名内嵌 pid＋时间戳，换任一处采集必变——
      Q 轮 E2E 复采落 ``e2e/profiling/``，不入指纹则复采不触发重蒸＝
      S3e 钉位 ①(c) 第一面搁浅）；
    - ``round_no``。
    """
    data, manifest_present = _manifest(run_dir, round_no)
    truncated = _truncated_from_manifest(data) if manifest_present else {}
    bases: dict[str, dict[str, list[str]]] = {}
    for scope, rel in _SOURCE_DIRS:
        profiling_dir = run_dir / f"round-{round_no}" / rel
        loads = (
            [item for item in sorted(profiling_dir.iterdir()) if item.is_dir()]
            if profiling_dir.is_dir()
            else []
        )
        per: dict[str, list[str]] = {}
        for load_dir in loads:
            raw = load_dir / "raw"
            names = [
                rank.name
                for rank in (_ascend_pt_dirs(raw) if raw.is_dir() else [])
            ]
            if scope == "attribution":
                names = [
                    name
                    for name in names
                    if name not in truncated.get(load_dir.name, [])
                ]
            per[load_dir.name] = names
        bases[scope] = per
    return {
        "code_id": codeid.compute()["code_id"],
        "round_no": round_no,
        "manifest": manifest_present,
        "window_seconds": data.get("window_seconds") if data else None,
        "code_state_matches": data.get("code_state_matches") if data else None,
        "bases": bases,
    }


def write_neutral(run_dir: Path, round_no: int, payload: dict[str, Any]) -> Path:
    """入：``run_dir`` run 根目录、``round_no`` 轮号、``payload`` 中性核心
    载荷（``mode``/``top_n``/``notes``——轻量档或全量档的产出）。出：落盘
    路径。

    组入栈指纹后过**词表门**（:func:`validate_hotspots_neutral`：顶层词表
    封闭、dsl 过 ``CANDIDATE_DSL_VALUES``、evidence 非空）——写侧拒绝
    （:class:`ValueError` 带逐条错误），不靠读侧自觉。原子落盘
    （:func:`atomic_write_json`，与 codeid 同款）；位置＝run 级共享位
    （S3f，:func:`neutral_rel`）——**写侧只写共享位**，不回写旧位。
    """
    composed = dict(payload)
    composed["stack_fingerprint"] = stack_fingerprint(run_dir, round_no)
    rel = neutral_rel()
    errors = validate_hotspots_neutral(composed, path=rel)
    if errors:
        raise ValueError(
            "热点中性文件契约违规、拒绝落盘（词表门）：\n"
            + "\n".join(f"- {error}" for error in errors)
        )
    path = run_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, composed)
    return path


def read_neutral(run_dir: Path, round_no: int) -> dict[str, Any] | None:
    """入：``run_dir`` run 根目录、``round_no`` 轮号。出：中性文件内容；
    不在／坏 JSON／过不了词表门时为 None（视为无证据，交重蒸）。

    位置序：run 级共享位（S3f 正位）优先，缺席则回退轮私有旧位
    （:func:`_legacy_neutral_rel`，迁移纪元前的 v0 存量 run——「读时兼容
    旧轮私有位置」；写侧不回写旧位，回退只是读容忍）。共享位持有的是
    **现行先验**：内容里 ``stack_fingerprint.round_no`` 标明它蒸自哪一轮，
    换轮后的新鲜度对账在 :func:`neutral_is_fresh`／指纹门，不在读侧。

    读侧同样过门：中途被外手改坏的中性文件不能装作新鲜证据（schema 稳定
    是脊柱持有的三保证之一，读侧是它的兜底面）。
    """
    data = _json_or_none_local(run_dir / neutral_rel())
    if not isinstance(data, dict):
        data = _json_or_none_local(run_dir / _legacy_neutral_rel(round_no))
    if not isinstance(data, dict):
        return None
    if validate_hotspots_neutral(data, path=neutral_rel()):
        return None
    return data


def neutral_is_fresh(run_dir: Path, round_no: int) -> bool:
    """入：``run_dir`` run 根目录、``round_no`` 轮号。出：在场的的中性文件
    栈指纹是否等于当前指纹（同指纹＝新鲜＝不重跑）。"""
    stored = read_neutral(run_dir, round_no)
    if stored is None:
        return False
    return stored.get("stack_fingerprint") == stack_fingerprint(run_dir, round_no)


def refresh_neutral_detailed(
    run_dir: Path, round_no: int
) -> tuple[Path | None, str, dict[str, Any] | None]:
    """入：``run_dir`` run 根目录、``round_no`` 轮号。出：``(路径, 动作,
    载荷)`` 三元组——E′ 轻量档**维持动作**的完整面（S3c 起协调器 ATTRIBUTION
    tick 头、S3e 各 hook 的调用点）。

    ``动作`` 三态（指纹门）：

    - ``"reuse"``：同指纹 → 原文件照用（不重跑），载荷＝在盘内容；
    - ``"distilled"``：指纹变（栈变／换采集）→ 重蒸重写，载荷＝新蒸产物；
    - ``"absent"``：材料不在场（无采集负载目录）→ 路径与载荷均 None，
      不写不删——在场的旧件是上一次成功采集的证据，留着（其新鲜度由
      读侧指纹门把关，不冒充当前栈）。

    事件纪律：调用方只在 ``"distilled"`` 上记账（幂等 tick 不刷事件流）。
    """
    if neutral_is_fresh(run_dir, round_no):
        return (
            neutral_path(run_dir, round_no),
            "reuse",
            read_neutral(run_dir, round_no),
        )
    payload = distill_light(run_dir, round_no)
    if payload is None:
        return None, "absent", None
    return write_neutral(run_dir, round_no, payload), "distilled", payload


def refresh_neutral(run_dir: Path, round_no: int) -> Path | None:
    """入：``run_dir`` run 根目录、``round_no`` 轮号。出：E′ 轻量档**维持
    动作**的路径形态（``refresh_neutral_detailed`` 的薄壳）：新鲜文件路径，
    或 None（材料不在场）。要区分「重用／重蒸／缺席」或要拿蒸出的载荷，
    用 :func:`refresh_neutral_detailed`。
    """
    return refresh_neutral_detailed(run_dir, round_no)[0]


# ==================================================== S3d 全量档（analyst 咨询）


def distill_full(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """E′ 全量档执行器（S3d）：把 analyst 会话的结构判读提案落成中性文件。

    与轻量档的关系（两档同 schema）：载荷同为 ``mode``/``top_n``/``notes``；
    ``mode`` 由本执行器定 ``"full"``——档别是控制面的记账，不是提案方可
    自报的。栈指纹由 :func:`write_neutral` 单源组入，**提案不带指纹**：指纹
    是「这份证据站在哪个栈上」的对账面，不是提案方自证得了的。词表门同一道
    （:func:`validate_hotspots_neutral`，写侧拒绝）；失败＝整提案拒收不落盘
    （写不进去比写进去再报错强），错误逐条回给提案方——照着改可重提。

    边界（「共享先验不共享判断权」的执行器面）：本执行器不排序、不裁剪、
    不赋 dsl——``top_n`` 条目原样落盘（条目内未知键容忍＝域细节在条目内
    生长），排序与工具链判断归 G。``notes`` 是方法与边界披露（读了哪些件、
    分母口径、哪些形态没读到），全量档同样要给：判读者据此核对，缺席就是
    黑箱先验。
    """
    params: dict[str, Any] = context.task.params
    raw = params.get("top_n")
    if not isinstance(raw, list):
        return failed(
            "缺少热点清单（top_n）——E′ 的交付物是热点 Top-N，零命中也须给空列表"
            "（那是合法结论不是缺件）。每条需 name／score_pct／evidence"
            "（证据引用＝非空字符串列表），补齐后重提",
            ERROR_CONTRACT,
        )
    notes_raw = params.get("notes")
    if notes_raw is not None and (
        not isinstance(notes_raw, list)
        or any(not isinstance(item, str) or not item.strip() for item in notes_raw)
    ):
        return failed(
            "notes 应为非空字符串列表——方法与边界披露（读了哪些件、分母口径、"
            "哪些形态没读到），判读者据此核对；缺席的先验是黑箱，改好后重提",
            ERROR_CONTRACT,
        )
    round_no = int(params.get("round_no", 1))
    payload: dict[str, Any] = {
        "mode": "full",
        "top_n": raw,
        "notes": list(notes_raw or []),
    }
    try:
        path = write_neutral(deps.run_dir, round_no, payload)
    except ValueError as exc:
        return failed(
            f"热点中性文件契约违规，未落盘：{exc}——逐条修正 top_n"
            "（name 非空、score_pct 数值、evidence 非空字符串列表）后重提",
            ERROR_CONTRACT,
        )
    rel = path.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "hotspots_neutral")],
        metrics={"mode": "full", "top_n": len(raw)},
        evidence=[
            {
                "path": rel,
                "fields": ["top_n[].name", "top_n[].score_pct", "top_n[].evidence"],
            }
        ],
    )


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块
    的动作）。

    只有一个动作：全量档蒸馏。轻量档不是动作——它由协调器在 tick 头直接
    调 :func:`refresh_neutral_detailed`（零调起、零额度），进注册表反而会给
    它开一条提案旁路。
    """
    registry.register("attribution.distill", lambda ctx: distill_full(ctx, deps))
