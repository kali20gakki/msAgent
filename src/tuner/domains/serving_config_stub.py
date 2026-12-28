"""serving-config 确定性参数扫描桩（SB2-4 参考插件）。

**定位**：开发计划 SB2 收口门「参考插件全链一弧（注册→brief→调起→回账→
脊柱判读，伪件或短弧真机）」的**伪件端**——注册真装载、调起真子进程、
回账真验账，只有插件内容是确定性的（无 LLM、无热点判断）。它同时是
``docs/tuner/domain_plugin_guide.md``（SB2-6）的活样例：插件作者照着它
理解「拿到 brief 之后怎么交一份过验账的 result」。

**调起形态**（注册件 invocation 样例）::

    {"serving": {
        "entry": "serving-config-stub",
        "invocation": [
            "<python>", "-m",
            "tuner.domains.serving_config_stub",
            "--brief", "{brief}"
        ]
    }}

``{brief}`` 占位由 spawn 执行器替换成落盘路径（注册件装载时强制在场）。
租借型（分型退役后的唯一形态）：brief 带租借凭证，交付单元＝**完整生效面
快照**（恰一支、kind=config_snapshot）——脊柱对整体起服终审，测量主权
在脊柱的 pair/golden；插件不拆增量支。

**扫描面**（确定性启发式，轴面单源＝brief 的 launch 段，v1.2①）：

* ``--max-num-batched-tokens`` ×2／×4——批窗放大让 decode 聚批更满
  （同旗标取更大倍率）；
* ``--max-model-len`` ×0.75——上下文缩 3/4，KV 足迹让位批窗。

全部可扫轴合成**一份**累积快照提案；全部轴缺席＝``exhausted``（合法负
路径：确定性扫描面穷尽，不带提案——交付纪律「exhausted 不得携带提案」）。

**诚实面**（参考插件的示范价值所在）：

* ``internal_validation.self_tested=False``——桩没自测，不冒充；
* ``claimed_summary`` 全 null——claims 列归脊柱实测（双锚记账：claims 与
  measurements 两列分记，插件声明永不冒充判定）；
* ``provenance.agent.runtime="python-stub"``、``turns_used=0``——身份
  如实申报，不冒充 LLM 代理；
* ``expected_effect`` 有启发式数值但 ``confidence="low"``——预期是声明
  非判定（快照取最强单轴的预期值，组合收益不宣称）。

**交付纪律**：``result.json`` 原子落盘（临时件＋``os.replace``）——读到的
必是完整件；半写卷会被 spawn 闸①隔离重发，原子写让「读到即完整」。
提案产物件（``proposals/<id>.json``）先落，result 最后原子交卷。

**fail-closed**：brief 读不出/关键面缺失＝stderr 报因、退出码 2、**不写
result**——spawn/collect 侧判「无卷退出」带 stdout 尾，不产生半份回账。

**三层超时梯**：本桩亚秒级完成，不消费 ``TUNER_DOMAIN_E2E_TIMEOUT_S``
（内层自停预算）；真插件**必须**读它——到期前把自己的 result flush
出来（宽限 180s 是让位不是余量）。``TUNER_COMPONENT`` 归因标记同理
（黑盒内 LLM 花费按它归因到域轮；本桩无 LLM）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

__all__ = ["AGENT_NAME", "AGENT_VERSION", "main"]

# 桩身份（provenance.agent——诚实申报：确定性桩，不是 LLM 代理）
AGENT_NAME = "serving-config-stub"
AGENT_VERSION = "1.0.0"
AGENT_RUNTIME = "python-stub"

# 扫描轴定义：(旗标名, 倍率, priority, 方向说明, 预期 delta_pct, 成立条件)。
# priority 小者先测（domain_machine.ordered_proposals 的次序语义）；
# 预期数值是声明列（confidence=low），不是判定。
_SWEEP_AXES: tuple[tuple[str, float, int, str, float, str], ...] = (
    (
        "max-num-batched-tokens",
        2.0,
        1,
        "批窗×2（decode 聚批更满）",
        4.0,
        "同窗同机 pair、负载与基线一致；批窗受 HBM 容量约束，超限起服即败＝脊柱 pair 会拒",
    ),
    (
        "max-num-batched-tokens",
        4.0,
        2,
        "批窗×4（激进面）",
        7.0,
        "同窗同机 pair、负载与基线一致；批窗受 HBM 容量约束，超限起服即败＝脊柱 pair 会拒",
    ),
    (
        "max-model-len",
        0.75,
        3,
        "上下文缩 3/4（KV 足迹让位批窗）",
        2.0,
        "同窗同机 pair、负载与基线一致；对长提示负载有截断风险（golden 门会拦）",
    ),
)

# 可扫描轴的旗标面（exhausted 判据与 status_detail 用——与 _SWEEP_AXES 同源）
_SWEEP_FLAGS = ("max-num-batched-tokens", "max-model-len")


class _BadBrief(Exception):
    """brief 不可用（读不出/关键面缺失）——fail-closed 的错误面。"""


def _load_brief(path: Path) -> dict[str, Any]:
    """读 brief（spawn 执行器落盘的 handoff_brief.json）；坏件抛 _BadBrief。"""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _BadBrief(
            f"brief 读不出/不是合法 JSON（{type(exc).__name__}: {exc}）"
        ) from exc
    if not isinstance(payload, dict):
        raise _BadBrief(f"brief 不是 JSON 对象（{type(payload).__name__}）")
    return payload


def _require_str(mapping: Any, key: str, where: str) -> str:
    """取一个必填字符串面；缺失/非串抛 _BadBrief（不猜不补）。"""
    value = mapping.get(key) if isinstance(mapping, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise _BadBrief(f"{where}.{key} 缺失/非字符串（{value!r}）——桩无法对账")
    return value


def _flag_int(argv: list[str], flag: str) -> int | None:
    """从 launch.argv 取 ``--flag`` 的整数值。

    两形态都认：``--flag 8192``（空格分隔）／``--flag=8192``。值非整数＝
    None（不猜）；旗标缺席＝None。首个命中为准。
    """
    space_form = f"--{flag}"
    equal_form = f"--{flag}="
    for index, token in enumerate(argv):
        if token == space_form:
            if index + 1 >= len(argv):
                return None
            try:
                return int(argv[index + 1])
            except ValueError:
                return None
        if token.startswith(equal_form):
            try:
                return int(token[len(equal_form) :])
            except ValueError:
                return None
    return None


def _factor_tag(factor: float) -> str:
    """倍率标签（proposal id 的一段）：2.0→"x2"、0.75→"x0p75"。"""
    if factor == int(factor):
        return f"x{int(factor)}"
    return f"x{str(factor).replace('.', 'p')}"


def _evidence_refs(brief: dict[str, Any]) -> list[str]:
    """证据引用——只引**真读过**的面（可审计推理链，§2.1）。

    * ``brief.baseline_reference.launch.argv``：扫描轴的单源（必引）；
    * ``shared_evidence.prior_artifacts[i]``：上一轮产物（五裁③——首轮
      空数组）；引用前真读一遍，读不出的不引（不冒充 consulted）。
    """
    refs = ["brief.baseline_reference.launch.argv"]
    shared = brief.get("shared_evidence")
    prior = shared.get("prior_artifacts") if isinstance(shared, dict) else None
    if not isinstance(prior, list):
        return refs
    for index, raw in enumerate(prior):
        if not isinstance(raw, str) or not raw:
            continue
        try:
            json.loads(Path(raw).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # 读不出＝没读过＝不引
        refs.append(f"shared_evidence.prior_artifacts[{index}]")
    return refs


def _sweep(
    argv: list[str], *, maximize: str, refs: list[str]
) -> dict[str, Any] | None:
    """按 _SWEEP_AXES 合成一份完整生效面快照提案（确定性：同 brief 恒同提案）。

    全部可扫轴累积进同一个 serving_flags 面（同旗标多条轴取后者覆盖前者，
    登记序 ×2 在前 ×4 在后＝激进面胜出）；expected 取最强单轴的声明值，
    组合收益不宣称（confidence=low 之外，声明面也不越权）。

    **快照以基线全量旗标为底**（真机 115 实锤）：``config_snapshot`` 的
    契约语义是整体替换——脊柱落面时把现有旗标全摘、只按快照落位。此前本
    函数只把扫到的两三个轴放进 ``serving_flags`` 却声明 config_snapshot，
    于是起服 argv 只剩那两三个旗标，``--port``/``--served-model-name``/
    ``--tensor-parallel-size`` 全丢：vllm 用缺省值在 0.0.0.0:8000 健康起来，
    而就绪探测打 127.0.0.1:8004，900s 超时、确定性重试三次。「完整生效面」
    这句话 docstring 和 rationale 都写了，代码没做——现在做了。
    """
    from tuner.domains.brief import serving_flags_from_command

    # 基线全量旗标面＝快照的底（扫描增量在其上覆盖）
    flags: dict[str, Any] = serving_flags_from_command(argv)
    changes: list[str] = []
    best_pct = 0.0
    best_conditions = ""
    swept: dict[str, int] = {}
    for flag, factor, priority, note, expect_pct, conditions in _SWEEP_AXES:
        base = _flag_int(argv, flag)
        if base is None or base <= 0:
            continue
        new_value = int(round(base * factor))
        if new_value == base:
            continue  # 倍率落地后无变化（如 base=1 ×0.75）＝该轴不出
        if swept.get(flag, new_value) != new_value and flag in swept:
            changes = [c for c in changes if not c.startswith(f"{flag} ")]
        swept[flag] = new_value
        flags[flag] = new_value
        changes.append(f"{flag} {base}→{new_value}（{_factor_tag(factor)}）")
        if expect_pct > best_pct:
            best_pct = expect_pct
            best_conditions = conditions
    if not swept:
        return None  # 一个轴都没扫到＝无提案（不交一份与基线等同的"快照"）
    return {
        "id": "stub-serving-snapshot",
        "priority": 1,
        "title": "serving flags 完整生效面（" + "；".join(changes) + "）",
        "kind": "config_snapshot",
        # 三面全在场、空面写空——apply 面不猜（契约 §2 change 段）
        "change": {
            "serving_flags": flags,
            "env": {},
            "files": [],
        },
        "rationale": (
            "确定性启发式扫描的累积快照：轴面单源＝"
            "brief.baseline_reference.launch.argv，全部可扫轴合成一份完整"
            "生效面交脊柱整体终审；桩不做热点归因——增量面留真插件。"
        ),
        "evidence_refs": list(refs),
        "expected_effect": {
            "metric": maximize,
            "delta_pct": best_pct,
            "confidence": "low",
            "conditions": (
                best_conditions
                + "；快照为多轴组合，预期值取最强单轴的声明——组合收益不宣称"
            ),
        },
        "internal_validation": {
            "self_tested": False,
            "protocol": None,
            "observed": None,
        },
        "reversible": True,  # serving 旗标——重启即回（审批分级参考）
        "artifacts": [],
    }


def _identity_echo(brief: dict[str, Any]) -> dict[str, Any]:
    """身份回声（identity_echo）——从 brief.identity 抄送，不臆造。

    值比对挂 v2（五裁⑤），但形状是 schema 硬面——回声键不齐＝brief 本身
    不成形，fail-closed。
    """
    identity = brief.get("identity")
    if not isinstance(identity, dict):
        raise _BadBrief("brief.identity 缺席——身份回声无从抄送")
    framework = identity.get("framework") or {}
    versions = framework.get("versions") or {}
    nodes = (identity.get("hardware") or {}).get("nodes")
    echo: dict[str, Any] = {}
    for key, value in (
        ("model_name", (identity.get("model") or {}).get("name")),
        ("framework_name", framework.get("name")),
        ("framework_version", versions.get("vllm_ascend")),
    ):
        if not isinstance(value, str) or not value:
            raise _BadBrief(f"brief.identity 的回声键 {key} 不齐（{value!r}）")
        echo[key] = value
    if not isinstance(nodes, list) or not nodes:
        raise _BadBrief("brief.identity.hardware.nodes 缺席——回声无拓扑面")
    echoed: list[dict[str, Any]] = []
    for index, node in enumerate(nodes):
        if (
            not isinstance(node, dict)
            or not isinstance(node.get("host"), str)
            or not node.get("host")
            or not isinstance(node.get("cards"), list)
            or not node["cards"]
        ):
            raise _BadBrief(f"brief.identity.hardware.nodes[{index}] 不成形")
        echoed.append({"host": node["host"], "cards": list(node["cards"])})
    echo["nodes"] = echoed
    return echo


def _iso(epoch: float) -> str:
    """epoch 秒 → ISO-8601 Z 串（provenance.timing 的时刻面）。"""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """原子落盘（临时件＋``os.replace``）——读到的必是完整件。

    半写卷（被杀在 flush 中途）会被 spawn 闸①隔离重发；原子写从源头
    杜绝「读到半份」。同目录 rename 在 POSIX/Windows 都是原子面。
    """
    partial = path.with_name(f"{path.name}.partial-{os.getpid()}")
    _write_json(partial, payload)
    os.replace(partial, path)


def main(argv: list[str] | None = None) -> int:
    """桩入口（``python -m … --brief <path>``）。出：0＝交卷；2＝brief 不可用。"""
    parser = argparse.ArgumentParser(
        prog=AGENT_NAME,
        description="serving-config 确定性参数扫描桩（SB2-4 参考插件）",
    )
    parser.add_argument(
        "--brief",
        required=True,
        help="handoff_brief.json 落盘路径（spawn 执行器单点写盘）",
    )
    args = parser.parse_args(argv)

    started = time.time()
    try:
        brief = _load_brief(Path(args.brief))
        process = brief.get("process")
        if not isinstance(process, dict):
            raise _BadBrief("brief.process 缺席——工作区布局是交付前提")
        workspace = Path(_require_str(process, "workspace_dir", "brief.process"))
        result_path = Path(_require_str(process, "result_path", "brief.process"))
        brief_id = _require_str(brief, "brief_id", "brief")
        launch = brief.get("baseline_reference", {}).get("launch")
        argv_face = launch.get("argv") if isinstance(launch, dict) else None
        if not isinstance(argv_face, list) or not argv_face:
            raise _BadBrief(
                "brief.baseline_reference.launch.argv 缺席——扫描轴单源不齐"
            )
        objective = brief.get("objective")
        maximize = (
            _require_str(objective, "maximize", "brief.objective")
            if isinstance(objective, dict)
            else ""
        ) or "throughput_qps"
        echo = _identity_echo(brief)
        refs = _evidence_refs(brief)
        snapshot = _sweep(
            [str(token) for token in argv_face], maximize=maximize, refs=refs
        )
    except _BadBrief as exc:
        print(f"{AGENT_NAME}: brief 不可用：{exc}", file=sys.stderr)
        return 2

    # 提案产物件先落（路径制——五裁②：result 只带相对路径）；租借型交付
    # 单元＝恰一支快照，缺席＝负结果零提案
    proposals_dir = workspace / "proposals"
    proposals_dir.mkdir(parents=True, exist_ok=True)
    rel_paths = []
    if snapshot is not None:
        rel = f"proposals/{snapshot['id']}.json"
        _write_json(proposals_dir / f"{snapshot['id']}.json", snapshot)
        rel_paths.append(rel)

    ended = time.time()
    result: dict[str, Any] = {
        "schema_version": "1.3",
        "brief_id": brief_id,
        "status": "completed" if rel_paths else "exhausted",
        "identity_echo": echo,
        "proposals": rel_paths,
        # v1.2②：无内部迭代的代理没有迭代账（字段保留、如实置 null）
        "iteration_log": None,
        # 诚实面：claims 列全空——权威 E2E 在脊柱侧账本（双锚记账）
        "claimed_summary": {
            "best_proposal_id": None,
            "claimed_e2e_delta_pct": None,
            "claimed_vs": None,
            "best_round": None,
        },
        "provenance": {
            "agent": {
                "name": AGENT_NAME,
                "version": AGENT_VERSION,
                "runtime": AGENT_RUNTIME,
            },
            "timing": {
                "started": _iso(started),
                "ended": _iso(ended),
                # 整秒口径（schema 钉死：预算账本扣账依据）——亚秒级轮如实报 0
                "wall_clock_s": int(ended - started),
                "turns_used": 0,  # 确定性桩无 LLM 轮次
            },
            "budget_exhausted": False,
        },
    }
    if not rel_paths:
        result["status_detail"] = (
            "launch.argv 无本桩可扫描的轴（"
            + "／".join(f"--{flag}" for flag in _SWEEP_FLAGS)
            + " 均缺席或值不成形）——确定性扫描面穷尽"
        )
    _write_json_atomic(result_path, result)
    print(
        f"{AGENT_NAME}: {len(rel_paths)} 支提案落 {proposals_dir}；"
        f"result → {result_path}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口（测试经 main() 直调）
    sys.exit(main())
