"""任务门禁：派发前的四项检查（PolicyGate 第二层）。

设计 §1.5 把门禁分四层：intent 门禁（``policy/gate.py``）、**任务门禁**、阶段门禁、
模型门禁。这一层查的是"这个任务现在该不该被执行"，而非"这个动作该不该被提议"。

===========================  =================================================
``gate_task_not_registered`` 派发时重放校验：任务在控制态里必须有登记行
``gate_task_altered``        登记行与手里这个任务对象必须一致（防伪造 DB 行）
``gate_input_missing``       显式声明的输入必须存在
``gate_input_altered``       **已登记过的产物必须与登记的 sha256 一致**
===========================  =================================================

**最后一项补的是一个"算了存了但从不比对"的缺口。** ``ArtifactStore`` 在登记产物时
就算了 sha256 并写进 ``artifacts`` 表，``ArtifactStore.verify`` 也早就写好并有单测，
但**生产代码里没有任何调用点**——于是产物的"存在性"受保护、"同一性"不受保护：
若 ``baseline.json`` 被外部改动（或上一轮残留、半应用的 patch），系统照旧拿它算收益。
环境劣化会让数字偏低（看得出来），产物被改会让数字**错而看不出来**。

**为什么查"已登记过的"而不是"声明过的"**：登记是写入方在落盘时自动做的，故这条检查
对现有的全部规划器**立即生效，无需逐个补声明**。反过来按声明查则要retrofit每个规划器，
而漏了声明的那一处正是不会报错的那一处。显式 ``input_artifacts`` 仍然支持，用来表达
"这个输入必须存在"——存在性无法从登记推出（没登记过的文件没有基准）。

**未登记过的文件不是"通过"，是"无法校验"。** 两者混同会让"查过了"这句话变得没有意义，
故返回值里单列未校验的数量，由调用方决定是否要让它可见。

**不改控制态 schema。** 声明放在 ``params`` 的保留键里而非新增列：``SCHEMA_VERSION``
不匹配是硬报错（无迁移），加列会让现存 run 全部打不开，而真机此刻正有 run 在跑。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from msagent.tuner_orchestrator.state.artifacts import ArtifactStore
    from msagent.tuner_orchestrator.state.store import StateStore
    from msagent.tuner_orchestrator.tasks.model import Task

__all__ = [
    "INPUT_ARTIFACTS_PARAM",
    "REPLAY_CHECKED_FIELDS",
    "TaskGateResult",
    "validate_dispatch",
]

# 显式输入声明在 params 里的保留键。规划器把"这个任务读哪几份产物"写在这里，门禁
# 据它查存在性。
INPUT_ARTIFACTS_PARAM = "input_artifacts"

# 重放校验比对的字段。只比**库里真的有列**的那些——``requires_resources`` /
# ``side_effects`` / ``lease_ttl_sec`` / ``timeout_sec`` 在 ``to_dict`` 里有，但
# tasks 表没有对应列，故登记行里根本没有它们。拿它们比对会恒不一致。
REPLAY_CHECKED_FIELDS: tuple[str, ...] = (
    "kind",
    "phase",
    "round_no",
    "idempotency_key",
)


@dataclass
class TaskGateResult:
    """任务门禁的判定结果。

    ``violations`` 非空即拒。``unverified`` 是**无法校验**的输入数（未登记过，没有
    基准可比）——它不是违规，但也不是"查过了"，故单列。
    """

    violations: list[str] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)
    unverified: int = 0

    @property
    def ok(self) -> bool:
        """出：是否放行。"""
        return not self.violations

    def summary(self) -> str:
        """出：一行说明（供任务错误字段与事件使用）。"""
        return "；".join(self.violations)


def validate_dispatch(
    task: Task,
    *,
    store: StateStore,
    artifacts: ArtifactStore | None = None,
    run_dir: Path | None = None,
) -> TaskGateResult:
    """派发前校验一个任务。

    入：``task`` 待派发任务、``store`` 控制态、``artifacts`` 产物库（为 None 时跳过
    hash 校验并如实计入 ``unverified``）、``run_dir`` run 目录（解析相对路径用，
    缺省取 ``artifacts`` 的根）。
    出：:class:`TaskGateResult`。

    **不抛异常**：门禁拒绝是常态结局，由调用方转成任务失败并记事件。
    """
    result = TaskGateResult()
    _check_replay(task, store, result)
    root = Path(run_dir) if run_dir is not None else _artifact_root(artifacts)
    _check_declared_inputs(task, root, result)
    _check_registered_inputs(task, store, artifacts, result)
    return result


def _artifact_root(artifacts: ArtifactStore | None) -> Path | None:
    """入：``artifacts`` 产物库。出：run 目录；取不到时为 None。"""
    root = getattr(artifacts, "run_dir", None)
    return Path(root) if root is not None else None


def _check_replay(task: Task, store: StateStore, result: TaskGateResult) -> None:
    """派发时重放校验：手里的任务必须与控制态里登记的那一行一致。

    入：``task``、``store``、``result`` 累积结果。出：无（就地累积）。

    **防的是"伪造 DB 行"，也防"提交后被改"。** 派发链路信任传进来的对象，若它与登记
    行不符，事后审计读到的是登记行，而真正跑的是对象——两者不一致时没有任何记录会
    显示这件事。
    """
    row = store.get_task(task.task_id)
    if row is None:
        result.violations.append(
            f"任务 {task.task_id} 未在控制态登记——派发链路只执行登记过的任务"
        )
        result.rules.append("gate_task_not_registered")
        return

    altered = [
        f"{name}（登记 {row.get(name)!r} ≠ 待派 {getattr(task, name)!r}）"
        for name in REPLAY_CHECKED_FIELDS
        if _differs(row.get(name), getattr(task, name, None))
    ]
    if altered:
        result.violations.append("登记行与待派任务不一致：" + "；".join(altered))
        result.rules.append("gate_task_altered")


def _differs(recorded: Any, pending: Any) -> bool:
    """入：``recorded`` 登记值、``pending`` 待派值。出：是否不一致。

    空串与 None 视为同值：登记时未给的字段读回来是 None，而任务对象上的默认是 ``""``,
    那种差异是存储表示而非篡改。
    """
    if recorded in (None, "") and pending in (None, ""):
        return False
    if isinstance(recorded, int) and isinstance(pending, int):
        return recorded != pending
    return str(recorded) != str(pending)


def _check_declared_inputs(
    task: Task, run_dir: Path | None, result: TaskGateResult
) -> None:
    """显式声明的输入必须存在。

    入：``task``、``run_dir`` run 目录、``result``。出：无（就地累积）。

    声明是 opt-in 的：存在性无法从登记推出（没登记过的文件没有基准），故要让门禁
    在派发前拦住"输入不存在"，规划器须自己说出读哪几份。**没声明不等于没有输入**，
    这一点由注释与文档说明，不由本函数假装覆盖。
    """
    declared = task.params.get(INPUT_ARTIFACTS_PARAM)
    if not declared:
        return
    if run_dir is None:
        result.unverified += len(declared) if isinstance(declared, list) else 1
        return

    missing = []
    for item in declared if isinstance(declared, list) else [declared]:
        rel = str(item)
        target = run_dir / rel
        if target.is_dir():
            # 目录型输入（如 msopprof 采集目录）空着等同于没有
            if not any(target.iterdir()):
                missing.append(f"{rel}（目录为空）")
        elif not target.is_file():
            missing.append(rel)
    if missing:
        result.violations.append("声明的输入不存在：" + "、".join(missing))
        result.rules.append("gate_input_missing")


def _check_registered_inputs(
    task: Task,
    store: StateStore,
    artifacts: ArtifactStore | None,
    result: TaskGateResult,
) -> None:
    """任务参数里出现的、已登记过的产物，必须与登记的 sha256 一致。

    入：``task``、``store``、``artifacts``、``result``。出：无（就地累积）。

    **按登记表查而非按声明查**，故对现有全部规划器立即生效。路径从 params 里取字符串
    值去登记表精确匹配——不做"看起来像路径"的猜测，匹配不上就是未登记，不产生误拦。
    """
    candidates = _param_paths(task.params)
    if not candidates:
        return
    for rel in candidates:
        if store.get_artifact(rel) is None:
            continue  # 未登记过，没有基准可比；不计入 unverified（它不是本任务的输入声明）
        if artifacts is None:
            result.unverified += 1
            continue
        ok, note = artifacts.verify(rel)
        if not ok:
            result.violations.append(note)
            result.rules.append("gate_input_altered")


def _param_paths(params: dict[str, Any], *, depth: int = 0) -> list[str]:
    """入：``params`` 任务参数、``depth`` 递归深度。出：其中的字符串值（去重保序）。

    递归限深 3 层：参数里嵌套的结构（如 ``state`` 里各轮记录）可能很深，而产物路径
    不会埋在深处；无限递归会把大结构整棵走一遍，派发前的检查不该有这种代价。
    """
    found: list[str] = []
    if depth > 3:
        return found
    for key, value in params.items():
        if key == INPUT_ARTIFACTS_PARAM:
            continue  # 已由存在性检查覆盖，且它不必是登记过的产物
        if isinstance(value, str):
            found.append(value)
        elif isinstance(value, dict):
            found.extend(_param_paths(value, depth=depth + 1))
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str):
                    found.append(item)
                elif isinstance(item, dict):
                    found.extend(_param_paths(item, depth=depth + 1))
    seen: set[str] = set()
    unique = []
    for item in found:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique
