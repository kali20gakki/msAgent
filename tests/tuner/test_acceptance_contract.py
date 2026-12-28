"""现役执行器拒绝提示与产物字段错误的契约测试。"""

from __future__ import annotations

import ast
import io
import tokenize
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "tuner"

# 指引用语词表：拒绝文案命中其一即算带「下一步怎么做」段。词表从存量文案
# 校准（run_test 的 hint、#57 的真话带出口、stop_condition_eval 的指路句式、
# benchmark/operator 执行器的方向句）——新增拒绝点写文案时对齐这里的动词族：
# 告知改什么/用什么/走哪条路/交给谁
WAY_OUT_MARKERS: tuple[str, ...] = (
    "重提",
    "重试",
    "重跑",
    "改用",
    "改成",
    "换成",
    "补上",
    "补齐",
    "带上",
    "给上",
    "给出",
    "探测",
    "须由",
    "配 ",
    "修 ",
    "先用",
    "先写",
    "先跑",
    "先探测",
    "写明",
    "按「",
    "按 ",
    "走 ",
    "用 ",
    "换次",
    "核对",
    "确认",
    "对照",
    "参见",
    "参考",
    "见 ",
    "自纠",
    "交人工",
)

# 单点取数口清单：函数/常量名 → 定义文件（相对 SRC_ROOT，POSIX 形态）。
# 在别处出现必须带模块限定（om./schema.），裸用法即「第二个实现」
SINGLE_SOURCE_NAMES: dict[str, str] = {
    "declared_goal_pct": "state/decision.py",
    "decaying_keep_threshold_pct": "state/decision.py",
}


def _py_files() -> list[Path]:
    return sorted(p for p in SRC_ROOT.rglob("*.py") if "__pycache__" not in p.parts)


# 窗内文案面：字符串字面量（3.12 起 f-string 拆为 FSTRING_* token，静态文案
# 段是 FSTRING_MIDDLE；更早版本整个 f-string 是一个 STRING token）
_STRING_TOKEN_TYPES: set[int] = {tokenize.STRING}
if hasattr(tokenize, "FSTRING_MIDDLE"):
    _STRING_TOKEN_TYPES.add(tokenize.FSTRING_MIDDLE)


def test_every_refusal_copy_carries_a_way_out():
    """拒绝文案必须带「下一步怎么做」段——每处机器拒绝都是可执行的指引。

    扫描面＝agent 可读、且 **agent 能自纠**的机器拒绝：执行器 ``failed(...)``
    中错误类为 ``ERROR_CONTRACT``/``ERROR_BUILD`` 的调用（提案/参数的毛病，
    修好重提即过）与触发通道 ``_refusal(...)``（run_test/bound/caller 三个
    thin-trigger 通道）。``ERROR_SCRIPT``/``ERROR_ENVIRONMENT`` 是环境与
    脚本错误的如实转述——agent 修不了环境，逼它写指引只会产出「请检查环境」
    类模板废话，不属本条款的「门」。门禁 ``policy_denial`` 自带 rule+hint
    结构由 intents 层测试覆盖，不在此重复。

    实现为 tokenize 括号配对定窗：每个调用只核**自己的实参**——固定字符
    窗会把相邻调用的错误类常量误圈进来（ERROR_SCRIPT 挨着 ERROR_CONTRACT
    时两条都被算门）。指引判定只认窗内的字符串字面量（``STRING``/
    ``FSTRING_MIDDLE``）——行内注释、变量名不算：「指引不在渲染面＝不
    存在」的机械化，写死在调用点文案里才算数。
    """
    offenders: list[str] = []
    for path in _py_files():
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(SRC_ROOT).as_posix()
        try:
            toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
        except (tokenize.TokenError, IndentationError) as exc:
            offenders.append(f"{rel}: tokenize 失败（{exc}），须人审")
            continue
        lines = text.splitlines()
        for idx, tok in enumerate(toks):
            if tok.type != tokenize.NAME or tok.string not in ("failed", "_refusal"):
                continue
            if idx + 1 >= len(toks) or toks[idx + 1].string != "(":
                continue  # 引用/属性访问，不是调用
            prev = toks[idx - 1] if idx > 0 else None
            if prev is not None and prev.string == "def":
                continue  # 定义行不是拒绝产出点
            if prev is not None and prev.string == ".":
                continue  # 属性调用（obj.failed）非执行器拒绝通道
            depth = 0
            close: int | None = None
            for j in range(idx + 1, len(toks)):
                if toks[j].type != tokenize.OP:
                    continue
                if toks[j].string in ("(", "[", "{"):
                    depth += 1
                elif toks[j].string in (")", "]", "}"):
                    depth -= 1
                    if depth == 0:
                        close = j
                        break
            if close is None:
                offenders.append(f"{rel}:{tok.start[0]}: 调用括号未闭合，须人审")
                continue
            args = toks[idx + 1 : close + 1]
            is_refusal = tok.string == "_refusal"
            names_gate = any(
                t.type == tokenize.NAME
                and t.string in ("ERROR_CONTRACT", "ERROR_BUILD")
                for t in args
            )
            if not is_refusal and not names_gate:
                continue  # 环境错误如实转述，不是「门」
            copy = "".join(t.string for t in args if t.type in _STRING_TOKEN_TYPES)
            if not any(marker in copy for marker in WAY_OUT_MARKERS):
                row = tok.start[0] - 1
                line = lines[row].strip() if 0 <= row < len(lines) else ""
                offenders.append(
                    f"{rel}:{tok.start[0]}: 拒绝文案缺指引——{line[:100]!r}"
                )
    assert not offenders, (
        "拒绝文案缺「下一步怎么做」段（3.5 验收条款）——被弹回的一方只能靠猜：\n"
        + "\n".join(offenders)
    )


def test_schema_refusals_name_the_field():
    """保留的基线与轮次校验须点名缺失字段。"""
    from tuner.state import schema

    cases = (
        (schema.validate_baseline, "throughput_median", {"throughput_median": 1.0}, {}),
        (schema.validate_round, "status", {"round": 3, "status": "active"}, {"round_no": 3}),
    )
    for validator, field, payload, extra in cases:
        stripped = {key: value for key, value in payload.items() if key != field}
        result = validator(stripped, path="demo/artifact.json", **extra)
        errors = result if isinstance(result, list) else result[0]
        assert any(error.field == field and field in str(error) for error in errors)


def test_baseline_goal_declaration_rejects_values_that_would_read_as_undeclared():
    """目标声明段的值在落盘期就查型（声明了却不生效的无声形态要拦下）。

    读侧（``declared_goal_pct``／``declared_latency_slo``）对坏值一律按
    「未声明」fail-closed——这对判定是对的，但对人是最坏的沉默：目标明明
    配了，判式却回落「打过基线读数」且全程无话。故 ``validate_baseline``
    在写入期拦：三键全可选（缺席＝没声明），在场必须是正数。
    """
    from tuner.state import schema

    ok = {
        "throughput_median": 1.0,
        "bench_lock": {},
        "latency_slo": {"ttft_limit_ms": 2500.0},
    }
    assert schema.validate_baseline(ok, path="baseline/baseline.json") == []
    # 未声明＝空段/缺段都合法
    for undeclared in ({}, None):
        payload = {**ok, "latency_slo": undeclared}
        if undeclared is None:
            payload.pop("latency_slo")
        assert schema.validate_baseline(payload, path="p") == []
    # 存量 run 的旧段名仍按同规则校验（段名双读，11-25 D3）
    legacy = {
        "throughput_median": 1.0,
        "bench_lock": {},
        "user_goal": {"goal_throughput_pct": 8.0, "ttft_limit_ms": 2500.0},
    }
    assert schema.validate_baseline(legacy, path="p") == []

    for bad in ("8.0", True, 0, -1):
        for segment in ("latency_slo", "user_goal"):
            for key in ("ttft_limit_ms", "tpot_limit_ms"):
                errors = schema.validate_baseline(
                    {
                        "throughput_median": 1.0,
                        "bench_lock": {},
                        segment: {key: bad},
                    },
                    path="p",
                )
                assert errors, f"{segment}.{key}={bad!r} 应被拒"
                assert any(key in error.field for error in errors)


def test_shared_facts_read_through_single_sources():
    """共享事实单点取数口——清单内名字在定义文件之外只许限定名出现。

    第二个内联实现的出现形态就是本条要拦的：先有一处「顺手再读一遍」，
    再有两层各读各的（真机 115 门槛两层同轮翻转、1.95 审查词表五处手抄
    四处缺 redirect）。词表外的共享事实按需增补本清单——增补即立法。

    判定走 ``ast``：只核**代码引用**（``Name`` 节点）——注释/docstring 里的
    提及不进 AST，不算读法；``om.``/``schema.`` 限定形态是 ``Attribute``
    节点，不触发。``from … import NAME`` 绑定放行：import 进来的就是
    单点那个对象，消费即挂单点，不是第二实现。
    """
    bare: list[str] = []
    for path in _py_files():
        rel = path.relative_to(SRC_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))  # src 语法错须红
        for name, defining in SINGLE_SOURCE_NAMES.items():
            if rel == defining:
                continue
            imported = any(
                isinstance(n, ast.ImportFrom)
                and any((a.asname or a.name) == name for a in n.names)
                for n in ast.walk(tree)
            )
            if imported:
                continue  # from-import 绑定＝挂单点消费
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id == name:
                    bare.append(
                        f"{rel}: 裸 {name!r}"
                        f"（应写 om.{name} / schema.{name}，或 from-import 绑定）"
                    )
                    break
    assert not bare, (
        "共享事实出现第二读法（3.5 验收条款——单点取数口清单）：\n" + "\n".join(bare)
    )
