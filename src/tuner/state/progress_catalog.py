"""AST 解析 ``handlers.py`` 的任务骨架：phase → 有序 kind 序列 + 轮数。

展示面的**结构信息**（每 phase 有哪些步骤、什么顺序、跑几轮）单源于规划
代码本身：``handlers.py`` 改了派发序，下个 run 的解析结果自动跟随——步骤
名即 kind 原名（中文文案层已删，没有第二套标题），结构住这里读出的代码
事实。解析在 run 进程装载 progress 时做一次（毫秒级），运行期零开销。

约定（与 handlers.py 现状对齐，打破约定由 ``tests/test_catalog.py`` 的
金样本断言拦住，不会静默错序）：

- 相位归属按函数名：``_init``/``_preflight``/``_baseline``/``_close``
  （``plan_tasks`` 的路由表正是这几个函数；PROFILE 已不派发任务——画像
  工作委托给 kernel agent 的 profile-agent 子代理，相位仅存旧 checkpoint
  恢复入口，无骨架）；
- 步骤 kind 来自 ``context.task/done/count/count_since_code/
  done_by_current_code/done_with("kind", ...)`` 的字符串字面量，按代码
  出现序去重——现有代码书写序 = 派发序；
- 轮数来自 ``context.count("kind") < 模块常量`` 的比较（读常量值）；
  非常量比较（``len(...)``、局部变量）＝轮数运行时才知道
  （``rounds=None``，运行期由带号轮次实例补齐）；
- agent 域函数（``_kernel_agent_plan``、``_domain_*``、``_ensure_service``
  等辅助函数）不在归属表里，自然不解析——agent 相位与异常重启路径
  不进步骤目录。

解析失败不抛（文件缺席、语法错）：返回空骨架，该 phase 无 checklist，
前端退化为 outputs 事件流——目录是展示面，错不该拦业务。纯标准库。
"""

from __future__ import annotations

import ast
import warnings
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "HANDLER_OF_PHASE",
    "StepSpec",
    "parse_catalog",
    "parse_catalog_file",
]


@dataclass(frozen=True)
class StepSpec:
    """一个步骤的结构事实：kind 与轮数（``None``＝运行时才定）。"""

    kind: str
    rounds: int | None


# 规划函数名 → state.json 的 phase key（与 progress.PHASE_CATALOG 对齐）。
# 表里没有的函数（域函数 ``_domain_*``、``_kernel_brief_at_plan``、
# ``_ensure_service`` 等辅助函数）不解析。
HANDLER_OF_PHASE: dict[str, str] = {
    "_init": "initialization",
    "_preflight": "preflight",
    "_baseline": "baseline",
    "_final_baseline": "final_baseline",
    "_close": "close",
}

# context 上取 kind 的方法名（第一个参数是字符串字面量处）。
_KIND_METHODS = frozenset(
    {
        "task",
        "done",
        "count",
        "count_since_code",
        "done_by_current_code",
        "done_with",
    }
)

# 每个 phase 的步骤数硬上限：超了说明解析出的不是「人读的清单」而是别的
# 什么（比如未来重构出了循环生成）——该 phase 放弃目录而非画一屏清单。
MAX_STEPS_PER_PHASE = 20

# handlers.py 与本文件同包（tuner/）下的相对位置。
_HANDLERS_PATH = Path(__file__).resolve().parent.parent / "phases" / "handlers.py"


def parse_catalog_file(path: Path | None = None) -> dict[str, list[StepSpec]]:
    """出：``{phase_key: [StepSpec...]}``；文件缺席/坏件时为空映射。"""
    source_path = path if path is not None else _HANDLERS_PATH
    try:
        source = source_path.read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        return parse_catalog(source)
    except SyntaxError as exc:
        warnings.warn(f"handlers.py 解析失败（{exc}），步骤目录回退为空", stacklevel=2)
        return {}


def parse_catalog(source: str) -> dict[str, list[StepSpec]]:
    """入：handlers.py 的源码文本。出：``{phase_key: [StepSpec...]}``。

    空列表对 initialization 是合法形态（该 phase 无可派任务）；其余 phase
    为空或超上限时告警并放弃该 phase 的目录（不抛——展示面不拦业务）。
    """
    tree = ast.parse(source)
    constants = _module_constants(tree)
    funcs = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }
    out: dict[str, list[StepSpec]] = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        phase = HANDLER_OF_PHASE.get(node.name)
        if phase is None:
            continue
        specs = _specs_of(node, constants)
        if not specs:
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.Return)
                    and isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id in funcs
                ):
                    specs = _specs_of(funcs[stmt.value.func.id], constants)
                    if specs:
                        break
        if not specs:
            if phase != "initialization":
                warnings.warn(
                    f"handlers.py 的 {node.name} 未解析出任何步骤，"
                    f"{phase} 相位不画步骤目录",
                    stacklevel=2,
                )
            out[phase] = []
            continue
        if len(specs) > MAX_STEPS_PER_PHASE:
            warnings.warn(
                f"{phase} 相位解析出 {len(specs)} 步（上限 {MAX_STEPS_PER_PHASE}），"
                "目录放弃",
                stacklevel=2,
            )
            continue
        out[phase] = specs
    return out


# ---------------------------------------------------------------- 内部


def _kind_of_call(call: ast.Call) -> str | None:
    """出：``context.<method>("kind", ...)`` 的 kind；不是这个形状为 None。"""
    func = call.func
    if not isinstance(func, ast.Attribute) or func.attr not in _KIND_METHODS:
        return None
    receiver = func.value
    if not isinstance(receiver, ast.Name) or receiver.id != "context":
        return None
    if not call.args:
        return None
    first = call.args[0]
    if not isinstance(first, ast.Constant) or not isinstance(first.value, str):
        return None
    return first.value


def _module_constants(tree: ast.Module) -> dict[str, int]:
    """模块级 ``NAME = <int>`` 的常量表（轮数上限 ``GOLDEN_ROUNDS`` 等）。"""
    out: dict[str, int] = {}
    for node in tree.body:
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        if value is None or not isinstance(value, ast.Constant):
            continue
        held = value.value
        if not isinstance(held, int) or isinstance(held, bool):
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                out[target.id] = held
    return out


def _rounds_of(func: ast.FunctionDef, constants: dict[str, int]) -> dict[str, int]:
    """``context.count("kind") < 常量`` 的轮数表。

    count 与比较在现有代码里是**分离**的两句（``done = context.count(k)``
    再 ``done < GOLDEN_ROUNDS``），故先收局部绑定再判比较。常量名必须在
    模块级常量表里（``GOLDEN_ROUNDS``）；``len(loads)``、局部变量等非常量
    比较不在表里——那种轮数运行时才知道，``StepSpec.rounds`` 保持 ``None``。
    """
    bound: dict[str, str] = {}
    for node in _walk_source_order(func):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and isinstance(node.value, ast.Call):
                kind = _kind_of_call(node.value)
                if kind is not None and _method_of(node.value) == "count":
                    bound[target.id] = kind
    out: dict[str, int] = {}
    for node in _walk_source_order(func):
        if not isinstance(node, ast.Compare):
            continue
        if len(node.ops) != 1 or not isinstance(node.ops[0], ast.Lt):
            continue
        left = node.left
        kind: str | None = None
        if isinstance(left, ast.Call) and _method_of(left) == "count":
            kind = _kind_of_call(left)
        elif isinstance(left, ast.Name):
            kind = bound.get(left.id)
        if kind is None:
            continue
        if len(node.comparators) != 1 or not isinstance(node.comparators[0], ast.Name):
            continue
        name = node.comparators[0].id
        if name in constants:
            out[kind] = constants[name]
    return out


def _method_of(call: ast.Call) -> str | None:
    func = call.func
    return func.attr if isinstance(func, ast.Attribute) else None


def _specs_of(func: ast.FunctionDef, constants: dict[str, int]) -> list[StepSpec]:
    """一个规划函数的步骤序列：kind 按代码出现序去重，轮数挂比较表。"""
    rounds = _rounds_of(func, constants)
    kinds: list[str] = []
    seen: set[str] = set()
    for node in _walk_source_order(func):
        if not isinstance(node, ast.Call):
            continue
        kind = _kind_of_call(node)
        if kind is None or kind in seen:
            continue
        seen.add(kind)
        kinds.append(kind)
    return [StepSpec(kind, rounds.get(kind)) for kind in kinds]


def _walk_source_order(node: ast.AST):
    """先序 DFS——**代码书写序**，不是 ``ast.walk`` 的广度优先。

    步骤目录的顺序契约是「kind 在规划函数里的书写序 = 派发序」：广度优先
    会按 AST 深度重排（浅层的 ``perf_done = context.count(...)`` 跑到深层
    嵌套 if 里的 ``context.done("service.start")`` 前面），先序才是读代码的
    人看到的顺序。
    """
    yield node
    for child in ast.iter_child_nodes(node):
        yield from _walk_source_order(child)
