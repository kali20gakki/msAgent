"""run_test：精度/性能测量的会话内触发通道（P2.7 thin-trigger）。

设计定位（计划文档 P2.7）：**触发权归 agent，执行权归代码。** ``run_test`` 不是新
动作——动作目录不变，``op.accuracy`` / ``op.perf`` 仍是 internal-only、不可提案；
它是这两个动作的**新触发通道**：会话内由 agent 触发，任务由本模块按规划器同形
构造，走同一条 ``Dispatcher.submit/execute``——门禁、租约、提交全部复用，
"两条通道产出同一执行器、同一产物 schema"由构造保证，而非由纪律约定。幂等机制
也是同一条，但**键不同形**：本通道的键带测量时刻的工作树指纹（见
``_build_task``）——测量参数不含树态，同参数跨树态会被派发层当同一次执行而复用
旧成功，执行器不跑、产物不翻新，agent 拿到的是改动前那份读数的幻影 ok，且同键
复用使它此后永远测不到新树。

与 intent 通道的分工：intent 是**提案**通道（agent 说要做什么，经门禁校验后路由，
参数由 agent 给）；本通道是**触发**通道（agent 只能选测哪一类，命令、口径、目录、
卡号、超时全部由控制面绑定——测量参数不由 agent 给一个字）。所以它不经
``IntentChannel``，也不写 ``intent_*`` 事件：自己的审计键是 ``run_test_triggered``。

四个安全设计（计划文档"缺一不可"表）在本模块的落点：

- **产物直落盘**：执行器照旧把结论写 ``tuning/<op>/rounds/<i>/`` 下的产物；本通道
  返回给 agent 的只有"跑完了 + 产物路径 + 失败说明"，**数字一律不回传**——数字经
  agent 转述就是自证，要用 ``get_artifact`` 读产物。
- **预算**：单会话调用次数上限（``budget``，与 max_turns 同层的护栏；缺省
  不设、显式给值才生效——11-07 与 skill 对齐，见常量注）。只数实际执行
  的测量：词表/状态/服务起不来与租约被占（blocked）的不计——那些没跑；
  预量重建环里编译失败（``failure_stage=rebuild``，刀8）、参考对齐未过
  （``failure_stage=alignment``，刀8 Step 2）与生效探针判负
  （``failure_stage=effectiveness``，生效门批件）同样不计——门没过就没测到
  数，烧的应是编辑轮不是测量预算。
- **租约**：经 Dispatcher 的既有机制 acquire/release（任务从动作目录带 ``npu``）。
- **时效绑定**不在本模块：执行器在测量开始前抄工作树指纹盖章（见
  ``executors/patch.py`` 的 ``worktree_fingerprint``），提交时由 op.edit 执行器
  校验——测的是 A、提交的是 A′，在提交那一步被拒。

同步执行的先例是 ``intents/router.py`` 的 REQUEST 同步答复。阻塞会占住 agent 会话
的事件循环——测量以分钟计，调起级的 deadline 看门狗在测量期间唤不醒；测量自身的
超时由派发层（默认 1800s）与执行器超时兜底，这是接受的边界（记入计划文档）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.policy import actions as ac
from msagent.tuner_orchestrator.tasks.model import (
    Task,
    TaskResult,
    make_idempotency_key,
    make_task_id,
)

if TYPE_CHECKING:
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.state.store import StateStore
    from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher

__all__ = ["DEFAULT_RUN_TEST_BUDGET", "KIND_BY_TEST", "RunTestTrigger"]

# 会话内测量次数上限的缺省。None＝不设（11-07 候裁①裁定「和skill保持一致」：
# skill 线 agent 在会话内自由跑测、无次数帽——对账件 docs/tuner/
# orchestrator_vs_skill_audit.md §3.1 定谳此为编排器自加）。护栏改为显式
# opt-in：命令行（``--agent-run-test-budget``）或 run 级参数给整数才设上限，
# 机制本身保留。
DEFAULT_RUN_TEST_BUDGET: int | None = None

# run_test 的 kind 字面量 → 动作目录里的动作名。词表封闭：测量的两类之外不接受
# （e2e 复测、采集不在"会话内触发"的设计范围——前者不由提议方触发，后者参数
# 须先经 op.plan 冻结）
KIND_BY_TEST: dict[str, str] = {"accuracy": "op.accuracy", "perf": "op.perf"}


def _read_json(path: Path) -> Any:
    """入：``path``。出：解析后的 JSON；不可读/损坏时为 None（调用方自行回落）。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


class RunTestTrigger:
    """``op.accuracy`` / ``op.perf`` 的会话内同步触发器（P2.7）。

    构造后即可调用：``trigger("accuracy")`` / ``trigger("perf")``。每次 agent 调起
    一个新实例——预算随实例走，"单会话"由构造寿命保证，不靠跨调起记账。
    """

    def __init__(
        self,
        *,
        deps: ExecutorDeps,
        store: StateStore,
        dispatcher: Dispatcher,
        run_dir: Path | str,
        phase: str,
        round_no: int,
        budget: int | None = DEFAULT_RUN_TEST_BUDGET,
    ) -> None:
        self._deps = deps
        self._store = store
        self._dispatcher = dispatcher
        self._run_dir = Path(run_dir)
        self._phase = phase
        self._round_no = round_no
        self._budget = None if budget is None else int(budget)
        self._used = 0
        # 代起机会整会话一次：起不来的失败是环境问题，重按扳机换不来不同的
        # 结果，只会多一条同样的失败任务行
        self._service_start_attempted = False

    def __call__(self, kind: str) -> dict[str, Any]:
        """触发一次测量。

        入：``kind`` ``accuracy`` 或 ``perf``。出：结果字典——``ok`` / ``status`` /
        ``task_id`` / ``artifacts``（产物相对路径）/ ``error`` / ``hint`` / ``used`` /
        ``budget``。**没有测量数字**：结论在产物里，用 ``get_artifact`` 读。
        不抛异常：词表外、状态不符、服务起不来、超预算都如实返回 ``ok=False`` 与
        可操作的指引——工具面抛异常会让整个会话崩掉，比一次失败的调用糟得多。
        """
        try:
            return self._trigger(kind)
        except Exception as exc:  # noqa: BLE001 - 工具契约：不抛
            return {
                "ok": False,
                "status": "error",
                "kind": kind,
                "task_id": "",
                "artifacts": [],
                "error": f"触发通道自身故障（{type(exc).__name__}: {exc}）",
                "hint": "这不是测量失败——可重试一次；仍如此则基于已有实测结论提交 op.edit",
                "used": self._used,
                "budget": self._budget,
            }

    # ------------------------------------------------------------ 内部

    def _trigger(self, kind: str) -> dict[str, Any]:
        action = KIND_BY_TEST.get(kind)
        if action is None:
            return self._refusal(
                f"kind 须是 accuracy 或 perf——{kind!r} 不在词表内",
                "精度全集测 accuracy，同口径 microbench 测 perf；"
                "其他测量不在会话内触发范围",
                reason="vocab",
                kind=kind,
            )

        # 状态门：只有改码会话（CANDIDATE_EDIT）里可测。提交之后测量归机器
        # （OP_ACCURACY/OP_PERF），别处触发会把"会话内探索"与"提交态验证"两段
        # 流程搅在一起
        state = _read_json(self._run_dir / "state" / f"op-r{self._round_no}.json") or {}
        op_state = str(state.get("op_state") or "")
        if op_state != om.CANDIDATE_EDIT:
            return self._refusal(
                "run_test 只在改码会话（子状态 CANDIDATE_EDIT）里可用，"
                f"当前是 {op_state or '未记录'}",
                "本子状态的推进不靠测量——按「控制面此刻在等什么」一节行动",
                reason="state",
                kind=kind,
            )

        if self._budget is not None and self._used >= self._budget:
            return self._refusal(
                f"本会话 run_test 已用 {self._used} 次（上限 {self._budget}）",
                "测量预算耗尽——基于已有实测结论提交 op.edit",
                reason="budget",
                kind=kind,
            )

        facts = self._facts(state)
        if facts is None:
            return self._refusal(
                "选不出调优算子（round 目录里没有 status=selected 的候选）",
                "这是状态不一致——用 get_state 核对当前事实，不要猜",
                reason="no_facts",
                kind=kind,
            )

        # 服务门（perf 基准打在推理服务上；accuracy 的工程测试集不打）。
        # **查活＋不活时经机器同一配方代起**（#55 翻批次 8 的「查活不代起」）：
        # 停泊态服务已释放，而失配读数的唯一刷新通道就是会话内重测——只查
        # 不代时两道门互指成环（1.95 serial 25 实锤：本门旧 hint 指提交、
        # 提交校验门指 run_test，会话按 #54 文案真去按了扳机，被本门弹回）。
        # 「启停归控制面」不靠拒答保证，靠共享配方保证：代起经
        # ensure_start_request 拿到与 OP_ACCURACY/OP_PERF handler 完全同一的
        # 任务形状，走同一条 Dispatcher，副作用标记使幂等层不复用旧成功——
        # 不存在触发器私设的启动参数。有界：每会话至多代起一次，失败由
        # 执行器如实落任务行，环境问题按环境问题浮出
        if action == "op.perf" and not self._service_alive():
            ensure = self._ensure_service(facts)
            if ensure is None:
                return self._refusal(
                    "perf 基准打在推理服务上；本会话已试过代起，服务仍未运行"
                    "——环境问题，不是改动的问题",
                    "改用 run_test(kind=\"accuracy\") 走工程测试集（不依赖服务），"
                    "或基于已有实测结论提交 op.edit",
                    reason="service_start_once",
                    kind=kind,
                )
            if ensure.status == "blocked":
                return self._refusal(
                    "服务启动任务被资源占用（service/port 租约），本 tick 跳过",
                    "稍后重试本次调用（不计入次数上限）；持续被占则改用 "
                    "run_test(kind=\"accuracy\")，或基于已有实测结论提交 op.edit",
                    reason="service_start_blocked",
                    kind=kind,
                )
            if not ensure.ok:
                return self._refusal(
                    "perf 基准打在推理服务上，代起未成功——"
                    + (ensure.error or "执行器未给出原因")
                    + "；这是环境问题，不是改动的问题",
                    "本会话不再自动重试起服务；改用 run_test(kind=\"accuracy\") "
                    "走工程测试集（不依赖服务），或基于已有实测结论提交 op.edit",
                    reason="service_start_failed",
                    kind=kind,
                )

        task = self._build_task(action, facts)
        if not self._dispatcher.submit(task):
            # 同 id 重放被 append-only 拒收（11-08 件2）：不执行不烧预算，
            # 拒收痕在 task_submit_refused 事件里
            return self._refusal(
                f"测量任务 {task.task_id} 与已有任务行撞号，未执行——这是控制面"
                "内部异常，不是你的调用有问题",
                "原样重试一次；再撞就把 task_submit_refused 事件号报给人工",
                reason="duplicate_task_id",
                kind=kind,
            )
        # 审计键与 intent_* 分开：这不是提案，是触发。used 记本次调用的序号
        # （blocked 不计数，故可能与返回值差一——事件记"第几次按了扳机"，
        # 返回值记"烧了几发"）
        self._store.append_event(
            "run_test_triggered",
            {
                "kind": kind,
                "action": action,
                "task_id": task.task_id,
                "op": facts["op"],
                "edit_round": facts["edit_round"],
                "used": self._used + 1,
                "budget": self._budget,
            },
            phase=self._phase,
            round_no=self._round_no,
        )
        result = self._dispatcher.execute(task)
        # 预算只数实际执行的测量（刀8收窄）：预量重建环里编译失败（failure_stage=
        # rebuild）、参考对齐未过（failure_stage=alignment，刀8 Step 2）与生效
        # 探针判负（failure_stage=effectiveness，生效门批件）都没测到数——门没过
        # 就没测到数，烧的应是编辑轮（修码/修环境/改申报）不是测量预算。blocked
        # （没跑）与本判据并列，同一条纪律
        premeasure_failed = (
            result.status != "blocked"
            and not result.ok
            and (result.metrics or {}).get("failure_stage")
            in {"rebuild", "alignment", "effectiveness"}
        )
        if result.status != "blocked" and not premeasure_failed:
            self._used += 1

        if result.status == "blocked":
            hint = (
                "npu 租约被占用——稍后重试本次调用（不计入次数上限）；"
                "持续被占则基于已有实测结论提交 op.edit"
            )
        elif premeasure_failed:
            hint = (
                "编译、参考对齐或生效探针没过（预量重建环）——读 error 里的日志尾/"
                "最差 shape 读数/期望件与加载账摘录修编辑后再测；这次不占测量次数"
                "（预算只数实际执行的测量）"
            )
        elif result.ok and result.metrics.get("reused_from"):
            hint = (
                "工作树与上次测量时一致，复用了那次实测（没有重跑）——结论同样在"
                "产物里，用 get_artifact 读"
            )
        elif result.ok:
            hint = "跑完了。结论与数字在产物里，用 get_artifact 读；要继续改-测循环就再改码再测"
        else:
            hint = "读 error 里的说明修正后重试；测量失败不等于探索失败——换变量或换方向也是合法的下一步"
        paths = [
            item.get("path") for item in result.artifacts if isinstance(item, dict)
        ]
        if result.ok and not paths:
            # 复用的成功记录不带产物清单（执行器没跑）；盘上那份就是本次的结论
            # 载体——同指纹才复用。读数的入口不能因为复用而消失
            artifact_name = "accuracy.json" if action == "op.accuracy" else "perf.json"
            expected = (
                self._run_dir
                / f"round-{self._round_no}"
                / "tuning"
                / facts["op"]
                / "rounds"
                / str(facts["edit_round"])
                / artifact_name
            )
            if expected.is_file():
                paths = [expected.relative_to(self._run_dir).as_posix()]
        return {
            "ok": result.ok,
            "status": result.status,
            "kind": action,
            "task_id": task.task_id,
            "artifacts": paths,
            "error": result.error if not result.ok else None,
            "hint": hint,
            "used": self._used,
            "budget": self._budget,
        }

    def _refusal(
        self, error: str, hint: str, *, reason: str = "", kind: str = ""
    ) -> dict[str, Any]:
        """入：拒绝说明、指引、拒绝原因与所请求的 kind。出：未派发的拒绝结果。

        拒绝也落事件（``run_test_refused``，#55）：工具层被拒的调用此前零机器侧
        痕迹、会话自述是唯一证据（serial 25：会话确实按了扳机，事件流里却看不
        到）——「证据不在渲染面＝不存在」，这笔账要记进事件流，离线复算才分得
        清「会话没试」与「试了被门弹回」。
        """
        self._store.append_event(
            "run_test_refused",
            {
                "reason": reason,
                "kind": kind,
                "used": self._used,
                "budget": self._budget,
            },
            phase=self._phase,
            round_no=self._round_no,
        )
        return {
            "ok": False,
            "status": "refused",
            "kind": "",
            "task_id": "",
            "artifacts": [],
            "error": error,
            "hint": hint,
            "used": self._used,
            "budget": self._budget,
        }

    def _facts(self, state: dict[str, Any]) -> dict[str, Any] | None:
        """读触发一次测量所需的事实——全部来自产物文件，与提示词投影同源。

        选中算子取 ``round-N/hotspots.json`` 里 ``status=selected`` 的候选（投影的
        ``selected`` 同一处）；计划取 ``round-N/tuning/<op>/plan.json``（精度命令与
        工作目录由 op.plan 提案冻结）；卡号与仓根取 ``baseline/resolved.json``
        （配置解析的产出，不由调用方复述）。
        """
        round_dir = self._run_dir / f"round-{self._round_no}"
        hotspots = _read_json(round_dir / "hotspots.json") or {}
        op = ""
        for candidate in hotspots.get("candidates") or []:
            if isinstance(candidate, dict) and candidate.get("status") == "selected":
                op = str(candidate.get("op") or "")
                break
        if not op:
            return None
        tuning_dir = round_dir / "tuning" / op
        plan = _read_json(tuning_dir / "plan.json") or {}
        resolved = _read_json(self._run_dir / "baseline" / "resolved.json") or {}
        return {
            "op": op,
            "edit_round": int(state.get("edit_round") or 1),
            "plan": plan if isinstance(plan, dict) else {},
            "resolved": resolved if isinstance(resolved, dict) else {},
            # 套件自爆码的取数口（``om.suite_error_codes``：plan 优先、config 回退）
            # ——与冻结侧同一合并口径，直调函数不走白名单别名
            "tuning_dir": tuning_dir,
        }

    def _build_task(self, action: str, facts: dict[str, Any]) -> Task:
        """按规划器直派的同形构造测量任务（OP_ACCURACY/OP_PERF handler 的形状）。

        资源与副作用取自动作目录（提案不能决定占什么资源的同一纪律，触发也不
        能）；任务超时按动作给足总口径（刀8 起测量前可能先走预量重建环＋参考
        对齐门）：派发层对任务超时是**事后判**，留 0 走 1800 默认会把"重建
        1800＋安装 300＋对齐两腿 900×2＋测量 1800/3600"的合法慢任务判成超时
        ——perf 给 7200、accuracy 给 9000（全链和数再加裕量），不与测量子进程
        自身的超时（1800/3600）混算。任务序号与本轮任务总数同源
        （``PlanContext.next_seq`` 同式）。

        **幂等键带测量时刻的工作树指纹**（与机器通道唯一的形状差别）。测量参数
        不含树态——``op``/``edit_round``/命令在改码会话里都是常量，agent 每改一
        版码参数一个字不变；若键同形，改码后的重测会命中改码前的成功记录而"复
        用"：执行器不跑、产物不翻新，返回的 ok 是幻影，且同键复用使该轮此后
        永远测不到新树（重测→复用→提交被指纹门拒→再重测→再复用的死循环）。
        键入指纹后：同树重测复用（预算友好，测的本来就是同一份编辑）；树变了
        键就变，必然重跑。机器通道的键不带指纹也不受影响——其 params 含
        ``edit_round``，翻轮自然换键；而本通道的键因带指纹不会与机器通道相撞，
        机器侧的重派（产物缺背书时）也不会吞掉会话测量后的补测。
        """
        from msagent.tuner_orchestrator.executors import patch as pt

        meta = ac.action(action)
        plan = facts["plan"]
        resolved = facts["resolved"]
        params: dict[str, Any] = {
            "op": facts["op"],
            "round_no": self._round_no,
            "edit_round": facts["edit_round"],
            # cwd/npu_devices 缺着就缺着（与 handler 同形）：执行器按 None 处置，
            # 失败说明会回来——不在触发层臆造
            "cwd": plan.get("work_dir") or resolved.get("vllm_ascend_root"),
            "npu_devices": str(resolved["npu_devices"])
            if resolved.get("npu_devices")
            else None,
        }
        if action == "op.accuracy":
            # 精度命令只能来自工程现有测试（op.plan 提案冻结），缺了由执行器拒收
            # 并说明——不在触发层复制那条契约
            params["command"] = plan.get("accuracy_command")
            # 精度读法与套件自爆码同源传下（原 OP_ACCURACY 派发分支的传参，随该
            # 分支撤并入——run_test 是收敛后的唯一测量轨道，"同形"不是风格偏好：
            # 缺 accuracy_regex 则双判据退化成纯退出码，服务空转的外壳照样 0
            # （真机 27B 假 pass）；缺自爆码则套件自爆被记成 pass=false 的业务
            # 结论（#50，烧的是 agent 自判的轮次），而冻结侧按同源合并口径判
            # 「套件自爆不落 accuracy_pass」，两侧各读各的就漂成两个口径
            params["accuracy_regex"] = plan.get("accuracy_regex")
            params["accuracy_suite_error_codes"] = (
                list(om.suite_error_codes(facts["tuning_dir"])) or None
            )
        fingerprint = pt.worktree_fingerprint(self._deps)
        return Task(
            task_id=make_task_id(
                self._round_no, action, self._store.next_task_seq(self._round_no)
            ),
            kind=action,
            phase=self._phase,
            round_no=self._round_no,
            params=params,
            # 指纹只进键不进 params：任务行里的参数仍是 handler 同形（读账的人
            # 按 params 对账不会被通道私键干扰）
            idempotency_key=make_idempotency_key(
                action, {**params, "worktree_fingerprint": fingerprint}
            ),
            requires_resources=list(meta.requires_resources) if meta else ["npu"],
            side_effects=list(meta.side_effects) if meta else [],
            # 总口径＝重建(1800)＋安装(300)＋对齐两腿(900×2，刀8 Step 2)＋测量
            # (perf 1800 / accuracy 3600)＋裕量；见 docstring——派发层的事后判
            # 不容合法慢任务
            timeout_sec=7200 if action == "op.perf" else 9000,
            # 度量类任务由代码发起（Task 模块的不变式）；通道之别在事件流里
            # （run_test_triggered），不在 origin 字段上另造词表
            origin="coordinator",
        )

    def _ensure_service(self, facts: dict[str, Any]) -> TaskResult | None:
        """出：代起的执行结果；本会话已试过一次后为 None（不再自动重试）。

        走与机器完全同一的配方（``ensure_start_request``）与派发路径，同形
        保证见服务门注释。blocked（租约被占）不算试过——没起就没有消耗这次
        机会，与测量任务的 blocked 不计数同一条纪律。``run_test_service_start``
        事件与任务行一起，把「会话请求代起」留进机器侧账本。
        """
        if self._service_start_attempted:
            return None
        from msagent.tuner_orchestrator.executors import service as svc

        request = svc.ensure_start_request(
            facts["resolved"], health_timeout_sec=svc.DEFAULT_HEALTH_TIMEOUT_SEC
        )
        task = Task(
            task_id=make_task_id(
                self._round_no,
                "service.start",
                self._store.next_task_seq(self._round_no),
            ),
            kind="service.start",
            phase=self._phase,
            round_no=self._round_no,
            params=request["params"],
            requires_resources=request["requires_resources"],
            side_effects=request["side_effects"],
            # 超时留 0 走派发层默认——健康等待以分钟计（模型加载），与机器
            # 派发同一待遇；幂等键由 Task 按参数自生（与机器同形），而
            # side_effects 非空使派发层不复用旧成功——代起永远真跑
            timeout_sec=0,
            origin="coordinator",
        )
        if not self._dispatcher.submit(task):
            # 同 id 重放被 append-only 拒收（11-08 件2）：代起按未成功处置，
            # 不执行（拒收痕在 task_submit_refused 事件里）
            return TaskResult(
                status="failed",
                error=f"service.start 任务 {task.task_id} 与已有任务行撞号，未执行"
                "（控制面内部异常，见 task_submit_refused 事件）",
                error_class="duplicate_task_id",
            )
        self._store.append_event(
            "run_test_service_start",
            {"kind": "perf", "action": "service.start", "task_id": task.task_id},
            phase=self._phase,
            round_no=self._round_no,
        )
        result = self._dispatcher.execute(task)
        if result.status != "blocked":
            self._service_start_attempted = True
        return result

    def _service_alive(self) -> bool:
        """出：推理服务是否在运行；查不活按不活处置。

        与协调器冻结 ``service_healthy`` 同一个调用（``deps.service_manager()
        .is_running()``）。宁可拒一次触发，不盲跑一次注定失败的基准。
        """
        try:
            return bool(self._deps.service_manager().is_running())
        except Exception:  # noqa: BLE001 - 查询失败视同不活
            return False
