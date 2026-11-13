"""交接契约：每个交接阶段期望什么产物、该产物有哪些必填字段。

这份契约有**四个消费方**，故不能挂在任一方身上：协调器用它生成交接提示与错误回显、
提示词装配用它告诉 AI 会话该交什么、状态投影用它校验盘上那份交接产物（错误进
agent 视图）、契约测试用它核对每个交接阶段都声明了产物与校验器。
此前它是 ``Coordinator`` 的类属性，而提示词装配要用就得反过来 import 协调器——
那条依赖在协调器开始调起 AI 会话之后必成环。

**必填字段清单与 ``state/schema.py`` 的校验规则同源，改校验须同改此处。** 两处不一致
时，报给 AI 会话的契约就是错的，而它只会按这里写。
"""

from __future__ import annotations

from typing import Any, Callable

from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.state import schema

__all__ = [
    "HANDOFF_PRODUCTS",
    "HANDOFF_REQUIRED_FIELDS",
    "product_path",
    "required_fields",
    "validate_product",
]


# 交接阶段 → (产物相对路径, 该产物的校验错误键, 校验器)
#
# 第三个元素是 state/schema.py 里校验这份产物的那个函数——"哪份产物归哪个校验器"
# 此前只活在谓词层的冻结函数里（predicates 逐段手写调用），agent 视图要复现就得
# 再抄一份分发表。两份表必漂移，而漂移的那份一定是没人维护的那份，故校验器进
# 契约表本身：改校验规则时，路径、错误键、校验器在同一行上一起改。
# F 蒸馏的等待物＝热点中性文件（run 级共享位，机器 tick 头蒸馏产出）；错误键为
# None——冻结输入不校验它，机器出口也不设门（维持失败降级、G 照走原料），
# 该行只服务交接提示与 agent 视图的「本阶段产物是什么」。
def _validate_neutral(
    data: Any, *, path: str, round_no: int  # noqa: ARG001
) -> tuple[list, list]:
    """中性文件的契约表形态包装：schema 校验器无告警面，补空告警列表对齐。"""
    return schema.validate_hotspots_neutral(data, path=path), []


HANDOFF_PRODUCTS: dict[
    str, tuple[str, str | None, Callable[..., tuple[list, list]]]
] = {
    pm.F_DISTILL: (
        "hotspots_neutral.json",
        None,
        _validate_neutral,
    ),
    # G 派生的等待物＝候选档：建池与选中都写它，机器门 AT-1..AT-7 读它
    pm.G_PLAN: (
        "round-{round}/hotspots.json",
        "hotspots_schema_errors",
        schema.validate_hotspots,
    ),
    pm.OPERATOR_TUNING: (
        "round-{round}/tuning/tuning_result.json",
        "tuning_result_schema_errors",
        schema.validate_tuning_result,
    ),
    pm.REDEPLOY: (
        "round-{round}/redeploy_result.json",
        "redeploy_result_schema_errors",
        schema.validate_redeploy_result,
    ),
}

# F 蒸馏（热点中性文件）的必填字段——与 state/schema.py 的
# validate_hotspots_neutral 同源，改校验须同改此处。
_NEUTRAL_FIELDS: tuple[str, ...] = (
    "stack_fingerprint 非空对象（栈指纹——同指纹不重蒸、栈变必重蒸的判据面；",
    "  轻量档与全量档都由控制面组，会话侧不要自造）",
    "mode            lightweight | full（两档词表）",
    "top_n           列表，零命中也给空列表；每项含：",
    "  name          非空字符串（热点标识）",
    "  score_pct     数值，占比百分比",
    "  evidence      非空字符串列表（证据引用：哪个负载·rank·哪份账本·占比多少——",
    "  热点排序可溯）",
    "  dsl           可选；给则须在 ascendc | triton | torch 词表内",
    "notes           可选；给了须为字符串列表（方法与边界披露：读了哪些件、",
    "  分母口径、哪些形态没读到）",
)

# G 派生（候选档 hotspots.json）的必填字段清单。
_HOTSPOTS_FIELDS: tuple[str, ...] = (
    "round          整数，须等于所在目录的轮号（不是 round_no）",
    "non_operator   布尔，是否为纯策略层瓶颈",
    "candidates[]   候选数组，每项含：",
    "  op           算子名（不是 name）",
    "  source       vllm-ascend | vllm | cann",
    "  dsl          ascendc | triton | torch",
    "  status       selected | pending | exhausted | blocked",
    "  score_pct    数值，耗时占比（必填，排序与天花板预估的基数）",
    "selected 候选另须 source_path 非空、shapes_topn 非空，",
    "且一轮只允许一个 selected，其 source/dsl 须为单值",
    "（双源候选在 attribution.select 提案时以 args 的 source 定夺单值）",
    "  notes 可选（非必填）：字符串数组注记段——采集 rank 截断等机器面事实",
    "  随产物落档（截断 rank 已摘出归因输入，注记写明谁被摘、依据是什么），",
    "  供后续轮次与终报追溯；写的话须是非空字符串数组",
)

# 交接阶段 → 回传产物的必填字段清单（随交接提示一并输出，每项一行）。
# 与 state/schema.py 的校验规则同源，改校验须同改此处——两处不一致时，报给
# AI 会话的契约就是错的，而它只会按这里写。
# 逐行而非一整段：终端里几百字一行要靠自动折行读，而字段名正是要看清的东西。
HANDOFF_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    pm.F_DISTILL: _NEUTRAL_FIELDS,
    pm.G_PLAN: _HOTSPOTS_FIELDS,
    pm.OPERATOR_TUNING: (
        # 缩进行是形态总述不是字段（router 逐行取首词拼必填清单，缩进行跳过）
        "  下面十个字段全部写在根对象上（顶层平铺），不得嵌套分组——",
        "  写成 operator:{name} 或 precision:{final_state} 会被 schema 拒收",
        "round              整数，须等于所在目录的轮号",
        "op                 本轮调优的算子名",
        "converged          布尔，纯工作态：终稿交卷写 true、迭代中写 false",
        "  （与负结果申报分家，各说各的——结局正负不由它承载）",
        "declared_negative  布尔，负结果申报：机制清单收口且无收益可保留的终局",
        "  写 true（须同时 converged=true）；中间态/正收益收口/build_failed 一律",
        "  写 false——⑥e 只认这个字段",
        "build_failed       布尔，编译或工程正确性全集是否失败",
        "precision_pass     布尔，精度是否通过",
        "op_speedup_pct     数值，算子级净收益",
        "gain_threshold_pct 数值，本轮回灌门槛",
        "critic_verdict     approve | advise | redirect | reject（不得省略）",
        "comparison         comparison.md 相对 run 目录的路径（文件须真实存在）",
        "  comparison.md 的内容须足以支撑独立审查：计时方法、warmup/repeat、",
        "  测试 shape/dtype 前后是否一致，编辑前与基线两份数值各自多少——",
        "  审查者据它验口径一致性，口径栏空缺或两基线关系不明会被拒（真机",
        "  round 2 实测：数字对而口径栏 shape/dtype=None，被按证据不全拒）",
        "  写盘≠交卷：tuning_result.json 落盘后还须 SUBMIT_RESULT 登记",
        "  （artifact_type=tuning_result、path 指向该文件），控制面只认登记面",
        "  ——直写盘不登记＝机器视角「仍在迭代」，反馈环会再召你补登记",
        "  （真机 serial 5 实锤：写完收工，结论永远进不了收口门）",
    ),
    pm.REDEPLOY: (
        "round              整数，须等于所在目录的轮号",
        "applied            布尔，改动是否已合入",
        "effective_verified 布尔，三层生效验证是否通过",
        "source             vllm-ascend | vllm | cann（单值）",
        "rollback_path      回退路径说明（必填）",
        "verification       对象，三项均为布尔：",
        "  binary_mtime_ok  目标算子二进制 mtime 为刚刚",
        "  maps_path_ok     /proc/<pid>/maps 加载路径指向新产物",
        "  no_jit_fallback  首轮请求无 JIT 207000 / Custom hand fail",
        "三项全真才允许 effective_verified=true。以下五项非必填，但**控制面会把它们"
        "转录进生效态账本**，缺了那几格就是空的（回退与对账据它进行，故尽量给全）：",
        "  repo             代码仓路径",
        "  commit           合入后的 commit",
        "  diff_sha256      本轮 diff 的摘要（diff 文件原样 sha256sum，",
        "  勿自造 JSON 包装口径——对账认 observe 两种口径，会话侧约定是原样口径）",
        "  service_pid      重启后的服务进程号",
        "  service_port     重启后的服务端口",
        "  binaries         受影响的二进制清单（路径 + mtime + sha256）",
        "  支撑文件位置也是契约：redeploy.log 须写在本轮目录（round-N/）顶层",
        "  （机器推进门 RD-2 与账本 evidence 读的都是这个位置，写进子目录＝门",
        "  读不到＝停泊）；手工重启 vLLM 后立即回写服务登记两件套 baseline/serve.pid",
        "  ＋同目录 service_lease.json（RD-4 探活读的就是这份登记，缺席＝停泊）",
    ),
}

# 生效态账本从回传产物里转录的字段。**契约与转录器只能有一份名字**：
# 回放时发现转录器读 ``port`` 而契约从未要求过这个名字，于是那一格在真实使用中
# 必然为空——而空值不报错，只是让后续"按账本回退"少了一个落点。
TRANSCRIBED_FIELDS: tuple[str, ...] = (
    "repo",
    "commit",
    "diff_sha256",
    "service_pid",
    "service_port",
    "binaries",
)


def product_path(phase: str, round_no: int) -> str:
    """入：``phase`` 交接阶段、``round_no`` 轮号。
    出：该阶段期望产物的相对路径；未声明产物的阶段返回空串。
    """
    template = HANDOFF_PRODUCTS.get(phase, ("", None, None))[0]
    return template.format(round=round_no) if template else ""


def error_key(phase: str) -> str | None:
    """入：``phase`` 交接阶段。出：该产物校验错误在冻结输入里的键名；无则为 None。"""
    return HANDOFF_PRODUCTS.get(phase, ("", None, None))[1]


def required_fields(phase: str) -> tuple[str, ...]:
    """入：``phase`` 交接阶段。出：该产物的必填字段清单（每项一行）。"""
    return HANDOFF_REQUIRED_FIELDS.get(phase, ())


def validate_product(
    phase: str, data: Any, *, path: str, round_no: int
) -> tuple[list[str], list[str]]:
    """入：``phase`` 交接阶段、``data`` 解析后的产物 JSON、``path`` 相对路径、
    ``round_no`` 目录轮号。
    出：``(错误文本列表, 告警列表)``——错误非空即该产物未过校验。

    按契约表分发到 state/schema.py 的对应校验器。谓词层在冻结函数里逐段手写
    调用（那边要的是错误键与门槛输入，各取所需）；本函数给**只需要校验结论**
    的消费方（agent 视图的投影）一个同源入口——两处不会各判各的。
    """
    validator = HANDOFF_PRODUCTS.get(phase, ("", None, None))[2]
    if validator is None:
        return [], []
    errors, warnings = validator(data, path=path, round_no=round_no)
    return [str(e) for e in errors], list(warnings)
