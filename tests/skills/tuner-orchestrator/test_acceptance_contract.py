"""3.5 验收条款的契约测试（盘顺文档「验收基线变化」三件套）。

收敛批次（九态→四段）落地时立的三条验收基线，逐条写成机械契约——不靠纪律
约定，靠测试红绿。三条的公共精神：**拒绝不是终审，是引导**——被门弹回的一
方（agent 或人）必须能从拒绝文案里读到「下一步怎么做」；判断所依据的事实必
须只有一个读法，两个读法迟早漂成两个口径。

- **每道拒绝必须带「下一步怎么做」段**（``test_every_refusal_copy_carries_a_way_out``）：
  扫 src 全部拒绝产出点（执行器 ``failed``、触发通道 ``_refusal``），断言文案
  含指引用语。真机案号铺满这条的必要性：serial 25 两门互指成环、serial 26
  读懂了拒绝却无处可去、115 0032 假话文案带零诊断——「说真话带出口」从纪律
  升为契约。存量文案缺口按红名单逐条补齐（补文案，不进豁免清单）。
- **schema 拒收必须报到字段级**（``test_schema_refusals_name_the_field``）：
  五类产物校验函数各跑一遍「缺字段」最小 payload，断言报错点名字段
  （``FieldError.field`` 与文案里的「字段 <名>」）。d0dfd86 的嵌套分组键定向
  报错是真机换来的先例——agent 靠猜自纠烧的是整次调起。
- **共享事实必须挂单点取数口**（``test_shared_facts_read_through_single_sources``）：
  冻结一份「已单点化」清单（纪元、套件自爆码、审查词表、身份章/拒收回执），
  断言每个名字在 src 里除定义文件外只以限定名（``om.``/``schema.``）出现——
  第二个内联实现出现即红。真机 115 门槛两层同轮翻转、1.95 词表五处手抄四处
  缺 redirect，都是两个读法的实测代价。
"""

from __future__ import annotations

import ast
import io
import tokenize
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[3] / "src" / "msagent" / "tuner_orchestrator"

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
    "plan_epoch": "phases/op_machine.py",
    "collect_args_signature": "phases/op_machine.py",
    "suite_error_codes": "phases/op_machine.py",
    "last_edit_refusal": "phases/op_machine.py",
    "active_plan_refusal": "phases/op_machine.py",
    "bench_failure_state": "phases/op_machine.py",
    "prof_failure_state": "phases/op_machine.py",
    "gate_failure_state": "phases/op_machine.py",
    "CRITIC_VERDICT_VALUES": "state/schema.py",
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
    """schema 拒收报到字段级——五类产物校验各验一遍缺字段报错。

    ``FieldError.__str__`` 已带「字段 <名>」结构；本条立的是**普遍形态**：
    无论哪类校验、无论缺哪个字段，报错都必须点名。报错只说「缺失」不说
    「缺什么」的代价已实测（1.95 attempt 1 嵌套形态靠猜自纠烧一整轮）。
    校验函数的返回形态不一致（baseline 为裸列表、其余为 (errors, warnings)），
    按形态归一后断言。
    """
    from msagent.tuner_orchestrator.state import schema

    # 与 test_state_layer 的 _tuning_payload/_redeploy_payload 同形（tests 非包，
    # 跨文件 import 不可行，此处自包含最小合规基座）
    tuning = {
        "round": 3,
        "op": "demo_op",
        "converged": True,
        "build_failed": False,
        "precision_pass": True,
        "declared_negative": False,
        "op_speedup_pct": 8.5,
        "gain_threshold_pct": 0.0,
        "critic_verdict": "approve",
        "comparison": "round-3/tuning/demo_op/comparison.md",
    }
    redeploy = {
        "round": 3,
        "applied": True,
        "effective_verified": True,
        "source": "vllm-ascend",
        "rollback_path": "git checkout -- ops/triton/bincount.py",
        "commit": "c1",
        "verification": {
            "binary_mtime_ok": True,
            "maps_path_ok": True,
            "no_jit_fallback": True,
        },
    }
    cases: list[tuple[str, str, dict[str, object], dict[str, object]]] = [
        # (校验函数, 抽掉的字段, 最小合规基座, 额外 kwargs)
        ("validate_tuning_result", "critic_verdict", tuning, {"round_no": 3}),
        ("validate_tuning_result", "declared_negative", tuning, {"round_no": 3}),
        ("validate_redeploy_result", "round", redeploy, {"round_no": 3}),
        ("validate_baseline", "throughput_median", {"throughput_median": 1.0}, {}),
        ("validate_hotspots", "candidates", {"round": 1, "candidates": []}, {}),
        ("validate_round", "status", {"round": 3, "status": "active"}, {"round_no": 3}),
    ]

    missing: list[str] = []
    for func_name, field, payload, extra in cases:
        func = getattr(schema, func_name)
        stripped = {k: v for k, v in payload.items() if k != field}
        out = func(stripped, path="demo/artifact.json", **extra)
        errors = out if isinstance(out, list) else out[0]
        named = [e for e in errors if e.field == field and field in str(e)]
        if not named:
            missing.append(
                f"{func_name}: 缺 {field!r} 的报错未点名字段——"
                f"{[str(e) for e in errors][:3]}"
            )
    assert not missing, (
        "schema 拒收未报到字段级（3.5 验收条款）：\n" + "\n".join(missing)
    )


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
