"""keep 判定的物化执行器（DECIDE 阶段）——把语义半边补上物理半边。

判定库裁 keep 只是记了「这轮改动保留」（``round_directive`` 进
``state/verdict-N.json``），但树本身仍是未提交改动的形态——CLOSE 只关账面
不关树，残留的 modified 会在下一个 run 的 op.baseline 脏树前置上撞停（真机
27B 即如此：0.5B run 干净 CLOSE、Cast patch 以未提交改动残留、27B 首个
op.baseline 即被拦）。与 EV-5 / RD-4 同族：边界处状态不落地。

一个动作 ``keep.execute``，判定裁 keep 的同一 tick 内完成物化：

1. **git commit**——``editable_trees`` 中有已跟踪改动的树逐棵转正。只提交已
   跟踪改动（``git add -u``），未跟踪文件不碰：它们是「别人的东西」（与
   :func:`~msagent.tuner_orchestrator.executors.patch.revert_tree` 同一条
   纪律），提交来路不明的脏文件违背本刀「只物化自己判定过的改动」。commit
   message 是 provenance 全链（run / 模型 / 算子 / 轮号 / 双级读数 / golden /
   code-id / verdict 引用）——手工正账走同一格式，两边互为 dry-run。
2. **``state/kept-<轮>.json``**——物化记录，DECIDE 迁移门
   （``keep_materialized``）的输入。**两阶段落盘**：commit 毕先落占位
   （``executed: false``），账本与生效态改写毕才翻真（``executed: true``）
   ——DECIDE 的判定只吃冻结注入、不看任务行成败，打穿发生在翻真之前时，
   同 tick 步 5 的再冻结读到假、迁移门拦下停泊，重派由幂等入口按
   committed 明细验树补齐并翻真（见 :func:`_resume_or_idempotent`）。与
   ``rollback-<轮>.json``（落盘即完成）不同，这半步之差正是 keep 与回退
   的结构差异：不把中断的物化留成半账，也不放半账过门。
3. **``state/kept_ops.json``**——正面资产账本（``rejected_ops.json`` 的正面
   版）：commit sha＋双级读数＋文件指纹。纯 provenance 注解、零控制流；唯一
   附加动作＝文件名面交集检查——轮 keep 撞上账内条目覆盖的文件时旧条目记
   一笔「被 round-N 局部取代」，不删条目不改判定面。
4. **生效态指针改写**——commit 后代码内容未变，但形态从「工作树改动」变成
   「HEAD 转正」。生效态账本若不跟着改（commit 换新 HEAD、diff 收干净树指
   纹），下一轮对账会把「账本记带 diff 的态 vs 实际干净树」判 rebuildable，
   触发一次完全不必要的错恢复。service / binary / measurement 段照抄现有
   记录——物化只改代码态，服务与口径面不动。

树主权归控制面：agent 会话不 commit，只有本执行器（机器派发的动作）落
这个动作。周边无需改动即自然成立：``revert_tree`` 的 ``git checkout -- .``
只丢未提交改动（转正内容在后续轮回退中存活）、``generate_diff`` 量未提交
diff（转正后树回干净基线，下一轮不混已转正内容）、op.baseline 的脏树前置
只看 modified（commit 后即空、前置过）。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.executors.base import (
    ERROR_CONTRACT,
    ERROR_ENVIRONMENT,
    ExecutorDeps,
    failed,
    succeeded,
)
from msagent.tuner_orchestrator.executors import patch as pt
from msagent.tuner_orchestrator.state import codeid
from msagent.tuner_orchestrator.state.effective import EffectiveState, fingerprint_dict
from msagent.tuner_orchestrator.tasks.model import RunnerContext, TaskResult

__all__ = ["execute", "register"]

# 机器转正用的提交身份。与真机 git config 可能缺失（commit 直接失败）的现实
# 解耦：身份是 provenance 的一部分，固定且可识别——树上的转正提交一眼可辨
# 是控制面所为，与人工提交区分。
_COMMIT_IDENTITY = (
    "-c",
    "user.name=msagent-tuner",
    "-c",
    "user.email=msagent-tuner@local",
    "-c",
    "commit.gpgsign=false",
)


def execute(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """执行 keep 物化序列。

    入：``context.task.params`` 支持 ``round_no``（判定轮号）、``repo_dir``（树根
    列表；缺省取 ``editable_trees``，与回退的恢复面同一口径）。出：成功时把
    keep 判定的改动转正并落齐三份记录（kept-<轮> 占位先落、末步翻真/
    kept_ops/生效态指针）；判定轮的 ``state/verdict-<轮>.json`` 缺席或
    directive 非 keep 时拒收——本动作物化的是判定结论，结论不存在不物化。
    """
    params: dict[str, Any] = context.task.params
    round_no = int(params.get("round_no") or context.task.round_no or 0)
    if round_no <= 0:
        return failed("缺轮号，无法定位判定与产物——派发参数里带上 round_no", ERROR_CONTRACT)

    verdict = _json_or_none(deps.run_dir / "state" / f"verdict-{round_no}.json")
    if verdict is None:
        return failed(
            f"缺 state/verdict-{round_no}.json——keep.execute 物化的是判定结论，"
            "判定产物不在不物化；先让 decide.evaluate 落盘后重提",
            ERROR_CONTRACT,
        )
    directive = (verdict.get("round_directive") or {}).get("directive")
    if directive != "keep":
        return failed(
            f"verdict 裁的是 {directive!r} 非 keep——keep.execute 只物化 keep 判定，"
            "不接受其他指令的树操作；核对 state/verdict-"
            f"{round_no}.json 的 round_directive，各指令走各自通道"
            "（rollback 由规划器派 rollback.execute），勿手工改派",
            ERROR_CONTRACT,
        )

    trees = _targets(deps, params)
    if not trees:
        return failed(
            "无法确定代码树（配置解析的 vllm_ascend_root 与 vllm_root 都没有）"
            "——keep 判定的改动不物化，树以未提交形态跨 run 残留",
            ERROR_ENVIRONMENT,
        )

    # 物化幂等：同轮已物化过（kept-<轮>.json 在）则按首跑记录收口，不重复
    # commit——重跑的入口是失败重派或手术后 resume，树已干净。记录可能停在
    # 占位（executed=false，首跑在翻真之前被打穿），也可能已是真值——一律按
    # 记录校验后两步，已齐收口、缺则补齐翻真
    kept_path = deps.run_dir / "state" / f"kept-{round_no}.json"
    kept_record = _json_or_none(kept_path)
    if kept_record is not None:
        return _resume_or_idempotent(deps, round_no, verdict, kept_record)

    provenance = _provenance(deps, round_no, verdict)
    steps: dict[str, Any] = {"trees": trees}

    # 第一步：逐棵转正——只提交已跟踪改动，未跟踪是别人的东西不碰
    committed: list[dict[str, Any]] = []
    for tree in trees:
        status = pt.tree_status(deps, tree)
        if not status.is_git:
            return failed(
                f"{tree} 不是 git 工作树（{status.detail}）——keep 判定的改动应落"
                "在可转正的树上，先核配置解析的树根",
                ERROR_ENVIRONMENT,
                metrics={"steps": steps},
            )
        if not status.modified:
            steps[tree] = "无已跟踪改动，跳过"
            continue
        digests = _file_digests(deps, tree, status.modified)
        ok, detail = _run_git(deps, tree, ["add", "-u"])
        if not ok:
            return failed(
                f"git add -u 失败（{tree}）：{detail}",
                ERROR_ENVIRONMENT,
                metrics={"steps": steps},
            )
        ok, detail = _run_git(
            deps, tree, [*_COMMIT_IDENTITY, "commit", "-m", _message(provenance, round_no)]
        )
        if not ok:
            return failed(
                f"keep 转正 commit 失败（{tree}）：{detail}",
                ERROR_ENVIRONMENT,
                metrics={"steps": steps},
            )
        head = _rev_parse(deps, tree)
        if not head:
            return failed(
                f"commit 已落但量不到新 HEAD（{tree}）——先核树状态，树可能被外部动了",
                ERROR_ENVIRONMENT,
                metrics={"steps": steps},
            )
        steps[tree] = f"已转正 {len(status.modified)} 个已跟踪改动 → {head[:12]}"
        committed.append({"tree": tree, "head": head, "files": digests})

    if not committed:
        # verdict 裁 keep 而所有树都干净，且本轮无物化记录：改动或是被外部提交/
        # 撤销了。如实报环境问题交人工——静默落一个「物化完成」会把「改动去了
        # 哪里」变成没人能答的问题
        return failed(
            "verdict 裁 keep，但各树都没有已跟踪改动、也没有本轮物化记录——判定"
            "基于的改动已不在树上（被外部提交或撤销），须先查清树的历史再继续",
            ERROR_ENVIRONMENT,
            metrics={"steps": steps},
        )

    steps["committed"] = [f"{item['tree']} → {item['head'][:12]}" for item in committed]

    # 第二步：kept-<轮>.json 物化记录（迁移门输入）——占位先落。门读的正是
    # executed 键（freeze 里 bool(kept.get("executed"))）：占位在场、后两步
    # 被打穿时，同 tick 步 5 的再冻结读到假，DECIDE 不放行（判定只吃注入、
    # 不看任务行成败），停泊后重派才能从幂等入口按 committed 明细补齐翻真；
    # 占位不落则无从补齐、重走完整物化
    kept_record: dict[str, Any] = {
        "round": round_no,
        "executed": False,
        "committed": committed,
        "steps": steps,
    }
    _atomic_write_json(kept_path, kept_record)

    # 第三步：正面资产账本（rejected_ops 的正面版；纯 provenance，零控制流）
    steps["kept_ops"] = _append_kept_ops(deps, round_no, committed, provenance)

    # 第四步：生效态指针改写——commit 换新 HEAD、diff 收干净树指纹，其余段
    # 照抄现有记录（物化只改代码态）。不改则下一轮对账按「账本记带 diff 的态
    # vs 实际干净树」误判 rebuildable，触发一次不必要的错恢复
    _rewrite_effective_state(deps, round_no, committed, provenance)

    # 第五步：翻真。占位在场期间迁移门读到的恒是假，真值只在账本与生效态都
    # 落齐之后出现——半账永远过不了门，这是两阶段的全部意义
    _mark_executed(deps, round_no, kept_record)

    return succeeded(
        metrics={
            "keep_materialized": True,
            "committed": {item["tree"]: item["head"] for item in committed},
            "op": provenance["op"] or "",
            "steps": steps,
        }
    )


def _resume_or_idempotent(
    deps: ExecutorDeps,
    round_no: int,
    verdict: dict[str, Any],
    kept_record: dict[str, Any],
) -> TaskResult:
    """幂等入口的校验补齐：记录在场时按记录判后两步，已齐收口、缺则补齐。

    为什么要校验而不只看记录在不在：记录先以占位（``executed: false``）
    落盘、翻真在后，首跑可能在占位落下后被异常打穿（IO 异常直穿 executor）
    ——若入口按「记录在即收口」，第三/四步永久缺席，生效态账本停在转正前
    的旧记录上，下一轮对账把「账本记带 diff 的态 vs 实际干净树」误判
    rebuildable——恰是第四件要防的实害在它自己的失败窗口内仍然发生。
    ``executed`` 键就是物化进度，各形态分别对待：

    * 真值且生效态已齐（或已被更晚轮次推进——更晚轮次只能在本轮物化毕
      之后出现）——后两步已落，纯幂等收口；
    * 占位但生效态已在本轮转正 HEAD 上——物化在翻真之前被打穿，账本与
      生效态已齐、只欠真值键：补翻真收口，不重跑任何一步；
    * 占位且生效态落后——首跑中断的补齐窗口：先验各树 HEAD 仍在转正记录
      上（树被外部动了就停手，别把陈旧指针写进生效态），再补账本与生效态
      改写、翻真；
    * 占位却见更晚轮次的生效态——轮次史与记录矛盾（更晚轮次以本轮翻真为
      先决），必有一方被外部改过，如实报错交人工，不走补齐；
    * committed 明细形态异常——无从校验补齐，如实报错交人工，不猜。
    """
    committed = kept_record.get("committed")
    if (
        not isinstance(committed, list)
        or not committed
        or not all(
            isinstance(item, dict)
            and item.get("tree")
            and item.get("head")
            and isinstance(item.get("files"), list)
            for item in committed
        )
    ):
        return failed(
            f"state/kept-{round_no}.json 在但 committed 明细缺失或形态异常——"
            "首跑的物化记录不完整，无从校验补齐第三/四步；先核该文件与树上的"
            "msagent-tuner 转正提交再继续",
            ERROR_ENVIRONMENT,
        )
    executed = bool(kept_record.get("executed"))
    keep_state_id = f"effective-r{round_no:03d}-keep"
    existing = EffectiveState.read(deps.run_dir)
    if existing is not None and existing.round_no > round_no:
        if not executed:
            return failed(
                f"state/kept-{round_no}.json 还是占位（executed=false），生效态"
                f"却已推进到第 {existing.round_no} 轮——轮次史以本轮翻真为先决，"
                "物化记录与生效态必有一方被外部改过；先核 state/kept-"
                f"{round_no}.json 与 state/effective_state.json 再继续",
                ERROR_ENVIRONMENT,
            )
        return succeeded(
            metrics={
                "keep_materialized": True,
                "steps": {
                    "idempotent": (
                        f"state/kept-{round_no}.json 已在，生效态已由更晚轮次"
                        "推进——按首跑记录收口"
                    ),
                },
            }
        )
    if existing is not None and (
        existing.state_id == keep_state_id
        and str(existing.source.get("commit")) == str(committed[0].get("head"))
    ):
        if executed:
            return succeeded(
                metrics={
                    "keep_materialized": True,
                    "steps": {
                        "idempotent": f"state/kept-{round_no}.json 已在，按首跑记录收口"
                    },
                }
            )
        # 占位在场而生效态已齐：物化在翻真之前被打穿，账面只欠真值键——补翻真
        # 即完整收口，不重跑任何一步
        _mark_executed(deps, round_no, kept_record)
        return succeeded(
            metrics={
                "keep_materialized": True,
                "committed": {item["tree"]: item["head"] for item in committed},
                "steps": {
                    "resumed": (
                        f"账本与生效态已齐、只差标记翻真——按 kept-{round_no}.json "
                        "补齐收口"
                    ),
                },
            }
        )
    for item in committed:
        head_now = _rev_parse(deps, str(item.get("tree")))
        if head_now != str(item.get("head")):
            detail = head_now[:12] if head_now else "量不到 HEAD"
            return failed(
                f"{item.get('tree')} 的 HEAD 已离开转正记录"
                f"（记录 {str(item.get('head'))[:12]} / 实际 {detail}）——"
                "树在物化中断后被外部动过，先查清树历史再重派，"
                "别把陈旧指针写进生效态",
                ERROR_ENVIRONMENT,
            )
    provenance = _provenance(deps, round_no, verdict)
    note = _append_kept_ops(deps, round_no, committed, provenance)
    _rewrite_effective_state(deps, round_no, committed, provenance)
    if executed:
        # 真值在场而生效态落后：后两步不是被打穿的——是落齐之后被外部动了，
        # 按记录重建（同输入重建），但读的人需要知道这不是正常的补齐窗口
        resumed_note = (
            f"生效态落后于已翻真的物化记录，按 kept-{round_no}.json 重建账本与生效态"
        )
    else:
        _mark_executed(deps, round_no, kept_record)
        resumed_note = (
            f"首跑物化在占位标记后中断，按 kept-{round_no}.json 补齐账本与生效态并翻真"
        )
    return succeeded(
        metrics={
            "keep_materialized": True,
            "committed": {item["tree"]: item["head"] for item in committed},
            "op": provenance["op"] or "",
            "steps": {
                "resumed": resumed_note,
                "kept_ops": note,
            },
        }
    )


def _mark_executed(
    deps: ExecutorDeps, round_no: int, kept_record: dict[str, Any]
) -> None:
    """把占位物化记录翻真（``executed: true``）并落盘。

    单独成步（而非并进第三/四步）是因为它是物化序列的收口笔：真值只在账本
    与生效态都落齐之后出现，迁移门（``keep_materialized``）自此才放行；单成
    函数也让「翻真之前被打穿」的重派形态可测——幂等入口按记录找到此步即收口。
    """
    kept_record["executed"] = True
    _atomic_write_json(deps.run_dir / "state" / f"kept-{round_no}.json", kept_record)


def _targets(deps: ExecutorDeps, params: dict[str, Any]) -> list[str]:
    """出：要物化的树列表（主树在前）。

    显式 ``repo_dir``（列表或单值）优先；缺省取 ``editable_trees``——与回退的
    恢复面同一口径：编辑可落上游 vllm 仓，只转正主树会留着另一棵上的改动以
    未提交形态跨 run 残留。
    """
    raw = params.get("repo_dir")
    if isinstance(raw, (list, tuple)):
        return [str(x) for x in raw if x]
    if raw:
        return [str(raw)]
    return pt.editable_trees(deps)


def _provenance(
    deps: ExecutorDeps, round_no: int, verdict: dict[str, Any]
) -> dict[str, Any]:
    """组装 commit message 与账本共用的 provenance 材料。

    各字段取自产物事实而非参数复述：E2E 读数取 ``round-N.json``、算子名取
    ``hotspots.json`` 的 selected 候选、算子级读数取 ``tuning/<op>/perf.json``
    ——哪份产物缺席就记哪份缺席，不拿缺省值冒充实测。
    """
    round_dir = deps.run_dir / f"round-{round_no}"
    round_json = _json_or_none(round_dir / f"round-{round_no}.json") or {}
    e2e = round_json.get("e2e") or {}
    hotspots = _json_or_none(round_dir / "hotspots.json") or {}
    op = ""
    for item in hotspots.get("candidates") or []:
        if isinstance(item, dict) and item.get("status") == "selected":
            op = str(item.get("op") or "")
            break
    op_us: float | None = None
    if op:
        perf = _json_or_none(round_dir / "tuning" / op / "perf.json")
        if perf is not None:
            raw = perf.get("kernel_avg_us")
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                op_us = float(raw)
    resolved = _json_or_none(deps.run_dir / "baseline" / "resolved.json") or {}
    return {
        "run_id": deps.run_dir.name,
        "model": str(resolved.get("model_name") or ""),
        "op": op,
        "round_no": round_no,
        "op_us": op_us,
        "e2e_throughput": e2e.get("throughput_median"),
        "e2e_gain_baseline_pct": e2e.get("gain_vs_baseline_pct"),
        "e2e_gain_last_effective_pct": e2e.get("gain_vs_last_effective_pct"),
        "precision_pass": e2e.get("precision_pass"),
        "verdict_action": verdict.get("action"),
        "verdict_reason": verdict.get("reason"),
        "code_id": codeid.compute()["code_id"],
    }


def _message(provenance: dict[str, Any], round_no: int) -> str:
    """出：转正 commit 的 provenance message（多行）。

    手工正账（处理存量残留）走同一格式，两边互为 dry-run——字段面一致，线上
    人工排查时两种来源的转正提交可读性相同。
    """
    op_us = (
        f"{provenance['op_us']:.4g}"
        if provenance["op_us"] is not None
        else "不可得（tuning 产物缺席）"
    )
    gain = provenance["e2e_gain_baseline_pct"]
    gain_text = f"{gain:+.3f}%" if isinstance(gain, (int, float)) else "不可得"
    incremental = provenance["e2e_gain_last_effective_pct"]
    incremental_text = (
        f"{incremental:+.3f}%" if isinstance(incremental, (int, float)) else "不可得"
    )
    golden = (
        "pass"
        if provenance["precision_pass"]
        else ("fail" if provenance["precision_pass"] is False else "不可得")
    )
    return (
        f"tuner keep: round-{round_no} op={provenance['op'] or '未知'}\n"
        f"\n"
        f"run: {provenance['run_id']}\n"
        f"model: {provenance['model'] or '未知'}\n"
        f"operator: {provenance['op'] or '未知'} (round-{round_no})\n"
        f"op reading: kernel_avg_us={op_us}\n"
        f"e2e: throughput_median={provenance['e2e_throughput']}, "
        f"gain_vs_baseline={gain_text}, gain_vs_last_effective={incremental_text}\n"
        f"golden: precision_pass={golden}\n"
        f"verdict: keep (state/verdict-{round_no}.json, "
        f"round-{round_no}/round-{round_no}.json)\n"
        f"code-id: {provenance['code_id']}\n"
        f"\n"
        f"由 keep.execute 物化：判定裁 keep 的树转正（msagent tuner_orchestrator）"
    )


def _append_kept_ops(
    deps: ExecutorDeps,
    round_no: int,
    committed: list[dict[str, Any]],
    provenance: dict[str, Any],
) -> str:
    """把本轮 keep 追加进正面资产账本，返回说明。

    纯 provenance、零控制流；唯一附加动作＝文件名面交集检查——轮 keep 撞上账内
    条目覆盖的文件（内容已变正是「局部取代」发生的形态，按带指纹的全串比对会把
    这形态漏成不相交）时，旧条目记「被 round-N 局部取代」，条目不删：正面账本的
    意义是「这条线上曾经转正过什么」，取代是它的历史，不是要抹掉的错。
    """
    archive_path = deps.run_dir / "state" / "kept_ops.json"
    archive = _json_or_none(archive_path) or {}
    if not isinstance(archive, dict):
        archive = {}
    op = provenance["op"] or f"round-{round_no}"
    new_files = {name for item in committed for name in item["files"]}
    new_names = {str(f).rsplit("@", 1)[0] for f in new_files}
    # 轮 keep 撞上账内**任何**条目覆盖的文件都记取代——撞文件的是轮的改动面，
    # 不是同算子的改动面（跨算子改同一文件正是取代的真实形态，只查同键会漏）
    superseded: list[str] = []
    for key, entry in archive.items():
        if key == op or not isinstance(entry, dict):
            continue  # 同名键的新条目在下面整体替换——那一条即该资产最新态
        entry_names = {str(f).rsplit("@", 1)[0] for f in entry.get("files") or []}
        overlap = sorted(entry_names & new_names)
        if overlap:
            entry["superseded_by_round"] = round_no
            entry["superseded_overlap"] = overlap
            superseded.append(key)
    note = "新增条目"
    if superseded:
        note = f"旧条目被 round-{round_no} 局部取代（{'、'.join(superseded)}）"
    archive[op] = {
        "round": round_no,
        "commit": committed[0]["head"],
        "repo": committed[0]["tree"],
        "op_reading_us": provenance["op_us"],
        "e2e_gain_vs_baseline_pct": provenance["e2e_gain_baseline_pct"],
        "e2e_gain_vs_last_effective_pct": provenance["e2e_gain_last_effective_pct"],
        "precision_pass": provenance["precision_pass"],
        "files": sorted(new_files),
        "code_id": provenance["code_id"],
        "verdict_ref": f"state/verdict-{round_no}.json",
        "kept_at": _now(),
    }
    _atomic_write_json(archive_path, archive)
    return note


def _rewrite_effective_state(
    deps: ExecutorDeps,
    round_no: int,
    committed: list[dict[str, Any]],
    provenance: dict[str, Any],
) -> None:
    """生效态指针改写：commit 换新 HEAD、diff 收干净树指纹，其余段照抄。

    服务 / 二进制 / 口径面不动——物化只改代码态的**记录形态**（内容未变）。
    现有记录缺席时按可得的材料建新账（服务字段如实为空：服务面本来就没账）。
    """
    existing = EffectiveState.read(deps.run_dir)
    service = (existing.service if existing else {}) or {}
    measurement = (existing.measurement if existing else {}) or {}
    state = EffectiveState.build(
        round_no,
        action="keep",
        repo=str(committed[0]["tree"]),
        commit=str(committed[0]["head"]),
        diff_sha256=fingerprint_dict({"diff": ""}),
        service_pid=service.get("pid"),
        port=service.get("port"),
        launch_sha256=str(service.get("launch_sha256") or ""),
        binaries=(list(existing.binary) if existing else None),
        bench_lock=dict(measurement.get("bench_lock") or {}),
        evidence=[
            f"state/verdict-{round_no}.json",
            f"round-{round_no}/round-{round_no}.json",
            f"state/kept-{round_no}.json",
        ],
    )
    state.write(deps.run_dir)


def _file_digests(deps: ExecutorDeps, tree: str, names: list[str]) -> list[str]:
    """入：``tree`` 树根、``names`` 已跟踪改动文件名（相对树根）。出：带内容
    指纹的文件名列表（``name@sha256[:12]``）。

    commit 前算与 commit 后算同值（内容不随提交变），故在转正前取——失败时
    树仍留原形态，排障能看到的是一份没被动过的现场。
    """
    digests: list[str] = []
    for name in names:
        digest = ""
        try:
            data = (Path(tree) / name).read_bytes()
            digest = hashlib.sha256(data).hexdigest()[:12]
        except OSError:
            digest = "unreadable"
        digests.append(f"{name}@{digest}")
    return digests


def _run_git(deps: ExecutorDeps, tree: str, args: list[str]) -> tuple[bool, str]:
    """入：``tree`` 工作目录、``args`` git 参数。出：``(是否成功, 输出/错误)``。"""
    result = deps.scripts.run_command(["git", "-C", tree, *args], timeout_sec=300)
    if result.ok:
        return True, (result.stdout or "").strip()
    return False, (result.stderr or result.stdout or "").strip()[-300:]


def _rev_parse(deps: ExecutorDeps, tree: str) -> str:
    """出：该树当前 HEAD；量不到为空串。"""
    ok, out = _run_git(deps, tree, ["rev-parse", "HEAD"])
    return out if ok else ""


def _json_or_none(path: Path) -> dict[str, Any] | None:
    """入：``path`` 文件路径。出：解析后的字典；不可读或非字典时为 None。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """入：``path`` 落盘路径、``payload`` 内容。出：无（原子写，目录自建）。"""
    from msagent.tuner_orchestrator.state.artifacts import atomic_write_json

    atomic_write_json(path, payload)


def _now() -> str:
    """出：当前 UTC 时刻（ISO 形态，账本时间戳用）。"""
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register("keep.execute", lambda ctx: execute(ctx, deps))
