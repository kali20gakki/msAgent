"""阶段任务规划与协调器 tick 循环测试。

覆盖 `phases/handlers.py`（八个确定性阶段的任务规划）与 `coordinator.py`
（tick 循环、交接点、阻塞判定、断点恢复）。

脚本执行、服务进程与 HTTP 请求均以假实现注入，故整条循环可在无昇腾环境下驱动。
规划用例直接断言"给定进度下该派哪一步"，循环用例断言阶段迁移序列与停止原因。
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from msagent.tuner_orchestrator.coordinator import (
    MAX_IDLE_TICKS,
    MAX_KIND_FAILURES,
    Coordinator,
    TickOutcome,
)
from msagent.tuner_orchestrator import process
from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.executors.script import ScriptResult
from msagent.tuner_orchestrator.phases import handlers
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.phases import predicates
from msagent.tuner_orchestrator.resources.service import ServiceHandle
from msagent.tuner_orchestrator.state.store import StateStore

RESOLVED: dict[str, Any] = {
    "serve_command": ["vllm", "serve", "/models/demo", "--profiler-config", "{}"],
    "port": 8000,
    "npu_devices": "0,1",
    "model_path": "/models/demo",
    "served_model_name": "demo",
    "env": {"ASCEND_RT_VISIBLE_DEVICES": "0,1"},
    "aisbench_args": {
        "host": "127.0.0.1",
        "port": 8000,
        "model_name": "demo",
        "model_path": "/models/demo",
        # 压测口径在嵌套 perf 段内（与 resolve_e2e_config 的实际输出一致）；
        # 决定吞吐可比性的四项须齐备，否则 bench_lock 锁不住东西
        "perf": {
            "num_prompts": 48,
            "batch_size": 4,
            "input_len": 128,
            "output_len": 32,
            "seed": 0,
            "temperature": 0,
        },
    },
    "profiling": {
        "window_seconds": 60,
        "warmup_rounds": 3,
        "loads": [
            {"name": "decode_128", "input_len": 128, "output_len": 128},
            {"name": "prefill_2048", "input_len": 2048, "output_len": 512},
        ],
    },
}

INTENT = {
    "mode": "full_loop",
    "goal": {"target_gain_pct": 5},
    "budget_minutes": 480,
    "user_goal": "吞吐提升 5%",
}

# 预检的运行期事实，无法从产物推导，正常流程由协调器注入
PREFLIGHT_OK = {
    "model_path_exists": True,
    "tools_available": True,
    "port_available": True,
}


# ---------------------------------------------------------------- 脚手架


class FakeScripts:
    """按脚本名预设行为的假脚本执行器，并记录调用顺序。"""

    def __init__(self, behaviors: dict[str, Any] | None = None) -> None:
        self.behaviors = behaviors or {}
        self.calls: list[str] = []
        self.python = "python3"

    def run(
        self,
        skill: str,
        script: str,
        args: Any,
        *,
        output_path: Path | None = None,
        **kw: Any,
    ) -> ScriptResult:
        """出：:class:`ScriptResult`；未预设行为的脚本按成功且无产物处理。

        例外：``check_aisbench_env.py`` 的成功面默认带 package_version——
        真脚本总在 stdout 打 JSON 报告（含装机包版本），量具口径冻结件
        ``bench_spec.json`` 从报告取版本钉 ``tool_version``，空 stdout 的
        「成功」在这只脚本上不是忠实形态。
        """
        self.calls.append(script)
        handler = self.behaviors.get(script)
        if handler is None:
            if script == "check_aisbench_env.py":
                report = json.dumps(
                    {"package_version": "3.1.20260630", "problems": []}
                )
                return ScriptResult(0, report, "", 0.0)
            return ScriptResult(0, "", "", 0.0)
        code, out, err = handler(list(args), output_path)
        output = None
        if output_path is not None and Path(output_path).is_file():
            output = json.loads(Path(output_path).read_text(encoding="utf-8"))
        return ScriptResult(code, out, err, 0.0, output=output)

    def spawn(self, skill: str, script: str, args: Any, **kw: Any) -> Any:
        """出：立即结束的假进程句柄。"""
        self.calls.append(f"spawn:{script}")
        return _FakeProcess()

    def _executor(self, command: list[str], *, cwd: Any, env: Any, timeout: Any):
        """出：非 skill 脚本（git、离线解析）的执行结果，默认成功。"""
        self.calls.append("<direct>")
        return 0, "", ""

    def run_command(self, command, *, cwd=None, env=None, timeout_sec=None):
        """出：非 skill 命令（git 等）的执行结果——与真件同走 ``_executor``。

        控制面的拨回回退要跑 git（``patch.py`` 的原语经 ``run_command``）；此前
        这个假件没有该通道，凡走到 git 的路径只能靠子类各造一个。
        """
        code, out, err = self._executor(
            list(command), cwd=cwd, env=env, timeout=timeout_sec
        )
        return ScriptResult(code, out, err, 0.0)


class _FakeProcess:
    def poll(self) -> int | None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        pass


class FakeService:
    """假服务管理器：记录启停并按预设决定健康检查结果。

    入参 ``run_dir`` 给定时，启动与停止会像真实实现一样写入与清理
    ``baseline/serve.pid`` 和 ``baseline/service_lease.json``。这两个文件是
    BL-1 与 BL-5 门禁的输入，假件不写会使门禁恒为假，从而掩盖阶段判定缺陷
    （真机冒烟即因此暴露出 BASELINE 被提前判死）。
    """

    def __init__(self, *, healthy: bool = True, run_dir: Path | None = None) -> None:
        self.healthy = healthy
        self.running = False
        self.start_count = 0
        self.stop_count = 0
        self.run_dir = run_dir

    def is_running(self) -> bool:
        return self.running

    def read_pid(self) -> int | None:
        return os.getpid() if self.running else None

    def _write_artifacts(self, port: int) -> None:
        """出：无（写 PID 文件与服务登记，与真实实现一致）。

        写入**当前进程号**而非虚构号码：Reconciler 每 tick 会把 PID 文件所指的
        已死进程当孤儿清理，虚构号码会让服务登记在第一个 tick 就被回收，从而
        掩盖后续门禁的真实行为。
        """
        if self.run_dir is None:
            return
        baseline = self.run_dir / "baseline"
        baseline.mkdir(parents=True, exist_ok=True)
        (baseline / "serve.pid").write_text(str(os.getpid()), encoding="utf-8")
        (baseline / "service_lease.json").write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "pgid": os.getpid(),
                    "port": port,
                    "pid_namespace": {"hostname": "test", "in_container": False},
                    "stop_command": "kill -- -1234",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def _clear_artifacts(self) -> None:
        """出：无（清理 PID 文件与服务登记）。"""
        if self.run_dir is None:
            return
        for name in ("serve.pid", "service_lease.json"):
            path = self.run_dir / "baseline" / name
            if path.exists():
                path.unlink()

    def start(self, command, *, port, env=None, cwd=None) -> ServiceHandle:
        self.start_count += 1
        self.running = True
        self._write_artifacts(port)
        return ServiceHandle(
            pid=1234,
            pgid=1234,
            port=port,
            command=list(command),
            log_path=Path("serve.log"),
            pid_path=Path("serve.pid"),
        )

    def wait_healthy(self, port, *, timeout_sec=0.0) -> bool:
        if not self.healthy:
            self.running = False
            self._clear_artifacts()
        return self.healthy

    def stop(self, *, timeout_sec=0.0) -> bool:
        self.stop_count += 1
        self.running = False
        self._clear_artifacts()
        return True


def resolve_behavior(resolved: dict[str, Any] | None = None):
    """入：``resolved`` 要写出的已解析配置。
    出：模拟 ``resolve_e2e_config.py`` 的行为函数。
    """

    def _resolve(args, output_path):
        payload = resolved if resolved is not None else RESOLVED
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        return 0, "Resolved config saved", ""

    return _resolve


def aisbench_behaviors(throughput: float = 180.0) -> dict[str, Any]:
    """入：``throughput`` 归一化结果中写出的吞吐。
    出：模拟 AISBench 执行与结果解析的行为映射。

    AISBench 把结果写入工作目录下以时间戳命名的子目录，目录名无法预先推算，
    执行器据"执行前后新增了哪个子目录"定位本次产物。故假件须每次产出**不同名**
    的目录，否则第二轮起会被判为"未出现新的结果目录"。
    """
    counter = itertools.count(1)

    def _gen(args, output_path):
        work_dir = Path(args[args.index("--work-dir") + 1])
        mode = args[args.index("--mode") + 1]
        stamp = work_dir / f"20261014-{next(counter):04d}"
        (stamp / "performances").mkdir(parents=True, exist_ok=True)
        if mode == "golden":
            predictions = stamp / "predictions" / "demo"
            predictions.mkdir(parents=True, exist_ok=True)
            (predictions / "0.json").write_text("{}", encoding="utf-8")
        return 0, "", ""

    def _parse(args, output_path):
        payload = {"output_throughput": throughput, "stable_confidence_ok": True}
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload), encoding="utf-8")
        return 0, "Normalized perf result saved", ""

    def _compare(args, output_path):
        # 判读端「仅建底座」真形态（floor-only）：只落 baseline_pairwise＋最差
        # 计数＋note，不写 baseline_floor/passed——下沿由执行器就地聚合（min 逐对
        # 一致率），聚合分支在 coordinator 层真跑而非靠假件直落数字。带
        # --optimized 的轮侧调用走同一假件：passed 缺席折叠 False 与旧假件一致
        # （精度值不在本假件的断言面）。
        baseline_count = args.count("--baseline")
        pairs = [
            {
                "pair": f"baseline_r{i}_vs_r{j}",
                "match_rate": 100.0,
                "mismatch_count": 0,
            }
            for i, j in itertools.combinations(range(1, baseline_count + 1), 2)
        ]
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {
                    "note": "仅建底座（无 optimized）；Q 阶段复验时再带 --optimized 对比",
                    "baseline_pairwise": pairs,
                    "mismatch_count": 0,
                    "total": 16,
                }
            ),
            encoding="utf-8",
        )
        return 0, "", ""

    return {
        "resolve_e2e_config.py": resolve_behavior(),
        "gen_aisbench_cmd.py": _gen,
        "parse_aisbench_result.py": _parse,
        "compare_aisbench_predictions.py": _compare,
    }


def make_coordinator(
    tmp_path: Path,
    *,
    scripts: Any = None,
    service: Any = None,
    params: dict[str, Any] | None = None,
) -> Coordinator:
    """入：``tmp_path`` 临时目录、``scripts`` 假脚本执行器、``service`` 假服务管理器、
    ``params`` 覆盖的 run 级参数。
    出：已接好假依赖的 :class:`Coordinator`。
    """
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir(exist_ok=True)
    # golden 数据集须真实存在：PF-8 校验的是文件存在性，不是参数非空
    dataset = tmp_path / "golden.jsonl"
    if not dataset.exists():
        dataset.write_text('{"prompt": "hi"}\n', encoding="utf-8")
    merged: dict[str, Any] = {
        "intent": INTENT,
        "intent_mode": "full_loop",
        "predicate_overrides": dict(PREFLIGHT_OK),
        "custom_dataset_path": str(dataset),
        "health_timeout_sec": 0.01,
    }
    if params:
        overrides = params.pop("predicate_overrides", None)
        merged.update(params)
        if overrides:
            merged["predicate_overrides"] = {**PREFLIGHT_OK, **overrides}
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=scripts or FakeScripts({"resolve_e2e_config.py": resolve_behavior()}),
        services=service or FakeService(run_dir=run_dir),
        http_post=lambda url, timeout: 200,
        service_probe=lambda port: True,
    )
    return Coordinator(run_dir, "tuner-demo", params=merged, deps=deps)


def make_plan_context(
    tmp_path: Path,
    phase: str,
    *,
    round_no: int = 1,
    done: list[tuple[str, int]] | None = None,
    params: dict[str, Any] | None = None,
    inputs: dict[str, Any] | None = None,
    metrics: dict[str, dict[str, Any]] | None = None,
) -> handlers.PlanContext:
    """入：``phase`` 阶段、``round_no`` 轮号、``done`` 已成功任务（类型与次数）、
    ``params`` run 级参数、``inputs`` 冻结输入、``metrics`` 按类型预置的任务指标。
    出：:class:`handlers.PlanContext`，其进度由 ``done`` 预置。

    ``metrics`` 让用例能模拟"前序任务算出了什么"——规划器从任务指标取前序结论，
    而不是从 run 级参数取，故不预置指标的用例看到的是"结论尚未产出"。
    """
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir(exist_ok=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    seq = 0
    for kind, count in done or []:
        for _ in range(count):
            seq += 1
            task_id = f"r{round_no:03d}-{kind}-{seq:04d}"
            store.insert_task(
                {
                    "task_id": task_id,
                    "kind": kind,
                    "phase": phase,
                    "round_no": round_no,
                    "state": "queued",
                    "idempotency_key": task_id,
                }
            )
            store.update_task(task_id, state="succeeded")
            if metrics and kind in metrics:
                store.record_task_metrics(task_id, metrics[kind])
    # 默认视服务存活：BASELINE 规划现在依赖它，而多数用例不关心该维度
    merged_inputs = {"service_healthy": True, "serve_pid_present": True}
    merged_inputs.update(inputs or {})
    return handlers.PlanContext(
        store,
        phase=phase,
        round_no=round_no,
        inputs=merged_inputs,
        resolved=RESOLVED,
        params=params or {},
    )


def kinds_of(tasks) -> list[str]:
    """入：``tasks`` 任务列表。出：其类型列表。"""
    return [t.kind for t in tasks]


def test_retry_gates_count_only_successes_the_current_code_judged(tmp_path):
    """重试门只数当前代码判定的成功——旧代码的假成功行顶不死新代码的门。

    真机的死法：旧代码把"msprof 退 0 无 CSV"记成功，又被幂等复用三次，四条
    成功行对着上限为 2 的重试门——门永远关死，重采预算加到多少都轮不到派发。
    幂等停派（``count``）的口径不变：工作做过了就是做过了，重做只是浪费。
    """
    context = make_plan_context(tmp_path, pm.OPERATOR_TUNING, done=[("op.msopprof", 4)])
    store = context.store
    try:
        context.code_since = "2099-01-01T00:00:00+00:00"
        assert context.count("op.msopprof") == 4, "停派口径不变：做过就算"
        assert context.count_since_code("op.msopprof") == 0, "旧代码的账不认"

        # 分界点之后判定的成功照常计数
        store.update_task(
            "r001-op.msopprof-0004", finished_at="2100-01-01T00:00:00+00:00"
        )
        assert context.count_since_code("op.msopprof") == 1

        # 无分界点时全算——与失败计数同一降级方向
        context.code_since = ""
        assert context.count_since_code("op.msopprof") == 4
    finally:
        store.close()


# ---------------------------------------------------------------- 规划：顺序


def test_init_plans_nothing():
    """INIT 无可派任务：意图来自用户输入，不是可执行动作。"""
    context = handlers.PlanContext(
        None,
        phase=pm.INIT,
        round_no=1,
        inputs={},  # type: ignore[arg-type]
    )
    assert handlers.plan_tasks(context) == []


def test_preflight_resolves_before_checking_env(tmp_path):
    """按"解析配置 → 核对环境事实 → 检查 AISBench → 落版本快照"推进。

    解析须最先完成：后续阶段的全部参数都来自它，环境核对也要用其中的模型路径与端口。
    版本快照排最后：复用前两步已探到的解释器，不重新探测。
    """
    progress: list[tuple[str, int]] = []
    for step in (
        "env.resolve",
        "env.preflight_check",
        "env.check_aisbench",
        "env.versions",
    ):
        context = make_plan_context(tmp_path, pm.PREFLIGHT, done=list(progress))
        planned = kinds_of(handlers.plan_tasks(context))
        context.store.close()
        assert planned == [step], f"进度 {progress} 下应派 {step}，实际 {planned}"
        _bump(progress, step)


def test_preflight_plans_nothing_when_complete(tmp_path):
    """四步都完成后不再派任务，交由出口谓词判断能否迁移。"""
    context = make_plan_context(
        tmp_path,
        pm.PREFLIGHT,
        done=[
            ("env.resolve", 1),
            ("env.preflight_check", 1),
            ("env.check_aisbench", 1),
            ("env.versions", 1),
        ],
    )
    assert handlers.plan_tasks(context) == []
    context.store.close()


def test_baseline_follows_fixed_order(tmp_path):
    """基线阶段按"起服务 → golden×3 → 五轮 perf → 汇总 → 底座互比 → 摘要"
    推进，每 tick 一步。

    golden 三份逐 tick 各派一轮（关联项 3）：序号接续、产物互不覆盖；三份齐后
    在汇总与摘要之间派底座互比——判据组装面，与轮侧 compare 排在 aggregate
    之后同构。perf 五轮（刀② b：首轮弃 warmup、四轮入统计）。
    """
    progress: list[tuple[str, int]] = []
    run_dir = tmp_path / "tuner-demo"
    golden_rounds = 0
    expected = [
        "service.start",
        "bench.golden",
        "bench.golden",
        "bench.golden",
        # 环境快照紧贴第一轮 perf 之前：它与复测侧同一位置，两份才是同一种测量
        "env.snapshot",
        *["bench.perf"] * handlers.PERF_ROUNDS,
        "bench.aggregate",
        "report.golden_compare",
        "report.baseline_summary",
    ]
    for step in expected:
        context = make_plan_context(
            tmp_path,
            pm.BASELINE,
            done=list(progress),
            params={"custom_dataset_path": "qa.jsonl"},
        )
        planned = kinds_of(handlers.plan_tasks(context))
        context.store.close()
        assert planned == [step], f"进度 {progress} 下应派 {step}，实际 {planned}"
        _bump(progress, step)
        if step == "bench.golden":
            # 模拟执行器落件：底座互比的派发由盘上清单驱动（产物即状态）
            golden_rounds += 1
            _write_golden_index(run_dir, "baseline", repeat=golden_rounds)

    context = make_plan_context(
        tmp_path, pm.BASELINE, done=list(progress), params={"custom_dataset_path": "q"}
    )
    assert handlers.plan_tasks(context) == []
    context.store.close()


def _bump(progress: list[tuple[str, int]], kind: str) -> None:
    """入：``progress`` 进度列表、``kind`` 刚完成的类型。出：无（就地累加计数）。"""
    for index, (name, count) in enumerate(progress):
        if name == kind:
            progress[index] = (name, count + 1)
            return
    progress.append((kind, 1))


def test_baseline_runs_exactly_three_perf_rounds(tmp_path):
    """性能测试跑满三轮即停，且接着派汇总。

    断言"不再派 perf"的同时必须断言"该派什么"——**沉默的缺失不会让用例变红**：
    若规划器因别的原因一条都不派，只查"perf 不在其中"的断言照样通过。夹具不保真
    第三次（E2E_VALIDATE 把精度比对被跳过当正常）正是这么藏住的。
    """
    context = make_plan_context(
        tmp_path,
        pm.BASELINE,
        done=[
            ("env.snapshot", 1),
            ("service.start", 1),
            ("bench.perf", handlers.PERF_ROUNDS),
        ],
    )
    planned = kinds_of(handlers.plan_tasks(context))
    context.store.close()
    assert "bench.perf" not in planned
    assert planned == ["bench.aggregate"]


def test_baseline_perf_repeat_index_follows_progress(tmp_path):
    """每轮 perf 的序号接着已完成的轮次，产物不会相互覆盖。"""
    context = make_plan_context(
        tmp_path,
        pm.BASELINE,
        done=[("service.start", 1), ("env.snapshot", 1), ("bench.perf", 2)],
    )
    task = handlers.plan_tasks(context)[0]
    assert task.kind == "bench.perf" and task.params["repeat"] == 3
    context.store.close()


def test_baseline_skips_golden_without_dataset(tmp_path):
    """未提供问答数据集时跳过精度底座，由门禁拦住并说明原因，而非在此报错。"""
    context = make_plan_context(
        tmp_path, pm.BASELINE, done=[("service.start", 1), ("env.snapshot", 1)]
    )
    assert kinds_of(handlers.plan_tasks(context)) == ["bench.perf"]
    context.store.close()


def test_baseline_golden_repeat_index_follows_progress(tmp_path):
    """每轮 golden 的序号接着已完成的轮次，清单互不覆盖——与 perf 同型。

    固定名覆盖写形态下三轮互冲只剩末轮，判读端底座法的多基线分支成死代码。
    """
    context = make_plan_context(
        tmp_path,
        pm.BASELINE,
        done=[("service.start", 1), ("bench.golden", 2)],
        params={"custom_dataset_path": "qa.jsonl"},
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "bench.golden" and task.params["repeat"] == 3


def test_baseline_floor_compare_dispatches_with_full_baseline_set(tmp_path):
    """golden 采满后派底座互比：带全量基线清单、不带 optimized（仅建底座）。

    此前派发只带单份基线，判读端多 --baseline 的底座分支成死代码，底座一致率
    只能拿无轮数支撑的缺省 1.0 充数（关联项 3 的核心病灶）。
    """
    context = make_plan_context(
        tmp_path,
        pm.BASELINE,
        done=[
            ("service.start", 1),
            ("bench.golden", handlers.GOLDEN_ROUNDS),
            ("env.snapshot", 1),
            ("bench.perf", handlers.PERF_ROUNDS),
            ("bench.aggregate", 1),
        ],
        params={"custom_dataset_path": "qa.jsonl"},
    )
    run_dir = context.store.run_dir
    for repeat in (1, 2, 3):
        _write_golden_index(run_dir, "baseline", repeat=repeat)
    tasks = handlers.plan_tasks(context)
    context.store.close()
    assert kinds_of(tasks) == ["report.golden_compare"]
    task = tasks[0]
    assert task.params["scope"] == "baseline"
    assert task.params["baseline"] == _golden_index_paths(run_dir, "baseline", 3)
    assert "optimized" not in task.params


def test_baseline_summary_reads_floor_metric_not_default(tmp_path):
    """基线摘要的底座一致率取自底座互比指标（下沿实测）——空转数字（无任何
    轮数支撑的缺省 1.0）自此有产出方，前序结论一律取自任务指标。指标是判读端
    百分比口径，字段是 skill 线分数口径——读处 /100 边界换算（98.5→0.985）。"""
    context = make_plan_context(
        tmp_path,
        pm.BASELINE,
        done=[
            ("service.start", 1),
            ("bench.golden", handlers.GOLDEN_ROUNDS),
            ("report.golden_compare", 1),
            ("env.snapshot", 1),
            ("bench.perf", handlers.PERF_ROUNDS),
            ("bench.aggregate", 1),
        ],
        params={"custom_dataset_path": "qa.jsonl"},
        metrics={"report.golden_compare": {"baseline_floor": 98.5, "mismatch_count": 2}},
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "report.baseline_summary"
    assert task.params["golden_consistency"] == 0.985


def test_baseline_summary_degrades_to_one_when_floor_absent(tmp_path):
    """互比不在场（单份 golden／无数据集）时按退化值 1.0 记——单份无从互比，
    BL-4 门要的是非空值；退化值非实测，与有轮数支撑的下沿分家。"""
    context = make_plan_context(
        tmp_path,
        pm.BASELINE,
        done=[
            ("service.start", 1),
            ("env.snapshot", 1),
            ("bench.perf", handlers.PERF_ROUNDS),
            ("bench.aggregate", 1),
        ],
    )
    _write_golden_index(context.store.run_dir, "baseline")
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "report.baseline_summary"
    assert task.params["golden_consistency"] == 1.0


def test_baseline_service_task_declares_resources(tmp_path):
    """起服务须声明资源与副作用：据此与度量互斥，并在迁移栅栏处被识别。"""
    context = make_plan_context(tmp_path, pm.BASELINE)
    task = handlers.plan_tasks(context)[0]
    assert set(task.requires_resources) == {"service", "port"}
    assert "service_lifecycle" in task.side_effects
    context.store.close()


def test_profile_plans_then_collects_each_load(tmp_path):
    """先出计划，再按计划逐个负载采集——计划一旦落盘即为本轮采集的依据。"""
    run_dir = tmp_path / "tuner-demo"
    # 清理排在最前（见 _profile 说明：排队尾会被阶段迁移抢先）
    context = make_plan_context(tmp_path, pm.PROFILE)
    assert kinds_of(handlers.plan_tasks(context)) == ["profile.cleanup"]
    context.store.close()

    context = make_plan_context(tmp_path, pm.PROFILE, done=[("profile.cleanup", 1)])
    assert kinds_of(handlers.plan_tasks(context)) == ["profile.plan"]
    context.store.close()

    plan_path = run_dir / "round-1" / "profiling" / "plan.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(
        json.dumps(
            {
                "round_no": 1,
                "loads": [
                    {"name": "decode_128", "window_seconds": 60},
                    {"name": "prefill_2048", "window_seconds": 60},
                ],
            }
        ),
        encoding="utf-8",
    )

    context = make_plan_context(
        tmp_path, pm.PROFILE, done=[("profile.cleanup", 1), ("profile.plan", 1)]
    )
    first = handlers.plan_tasks(context)[0]
    assert first.kind == "profile.collect"
    assert first.params["load"]["name"] == "decode_128"
    assert set(first.requires_resources) == {"service", "npu"}
    context.store.close()

    context = make_plan_context(
        tmp_path,
        pm.PROFILE,
        done=[("profile.cleanup", 1), ("profile.plan", 1), ("profile.collect", 1)],
    )
    planned = handlers.plan_tasks(context)
    context.store.close()
    # 第一次采集已完成但尚无原始数据目录记录，故先推进第二个负载的采集
    assert planned[0].params["load"]["name"] == "prefill_2048"


def test_profile_ensures_service_before_first_collect(tmp_path):
    """[1407] 实锤形态：服务不在时进 PROFILE 采集——先派 service.start、
    下 tick 才轮到 collect（顺序钉）。

    采集打在推理服务上：服务不在时 collect 不报「服务未运行」，只会以
    「服务返回 0」连败熔断收场。rollback 收口释放服务（[1387]）、[1382]
    continue 直送 PROFILE 重采集即此形态，而派发链此前零 service 前置。
    """
    run_dir = tmp_path / "tuner-demo"
    dead = {"service_healthy": False, "serve_pid_present": False}

    # 服务不活也不拦 cleanup/plan：纯本地操作不打服务，前置只护采集
    context = make_plan_context(tmp_path, pm.PROFILE, inputs=dead)
    assert kinds_of(handlers.plan_tasks(context)) == ["profile.cleanup"]
    context.store.close()

    plan_path = run_dir / "round-1" / "profiling" / "plan.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps({"loads": [{"name": "decode_128"}]}), encoding="utf-8")

    # cleanup/plan 已毕、服务不在：本 tick 派的是 service.start 而非 collect
    context = make_plan_context(
        tmp_path,
        pm.PROFILE,
        done=[("profile.cleanup", 1), ("profile.plan", 1)],
        inputs=dead,
    )
    tasks = handlers.plan_tasks(context)
    context.store.close()
    assert kinds_of(tasks) == ["service.start"]
    # 参数面同 BASELINE（resolved/health_timeout_sec/reuse_running 复用在位服务）
    assert tasks[0].params["reuse_running"] is True
    assert tasks[0].params["resolved"] == RESOLVED
    assert tasks[0].params["health_timeout_sec"] > 0
    assert set(tasks[0].requires_resources) == {"service", "port"}
    assert "service_lifecycle" in tasks[0].side_effects

    # start 已毕、服务在位：下 tick 才派 collect——顺序闭环
    context = make_plan_context(
        tmp_path,
        pm.PROFILE,
        done=[("profile.cleanup", 1), ("profile.plan", 1), ("service.start", 1)],
    )
    tasks = handlers.plan_tasks(context)
    context.store.close()
    assert kinds_of(tasks) == ["profile.collect"]
    assert tasks[0].params["load"]["name"] == "decode_128"


def test_profile_with_live_service_collects_without_restart(tmp_path):
    """服在位 → 直接派 collect、不派 service.start（复用钉）。

    重起会使采集口径偏离基线口径，复用在位服务的语义在 PROFILE 侧同款。
    """
    run_dir = tmp_path / "tuner-demo"
    plan_path = run_dir / "round-1" / "profiling" / "plan.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps({"loads": [{"name": "decode_128"}]}), encoding="utf-8")
    context = make_plan_context(
        tmp_path,
        pm.PROFILE,
        done=[("profile.cleanup", 1), ("profile.plan", 1)],
        inputs={"service_healthy": True, "serve_pid_present": True},
    )
    tasks = handlers.plan_tasks(context)
    context.store.close()
    assert kinds_of(tasks) == ["profile.collect"]


def test_profile_start_quota_exhausted_still_dispatches_collect(tmp_path):
    """start 额度耗尽 → 不再派 start、collect 照旧派（交熔断收口钉）。

    不新造门禁：连败由 3-strike 熔断收口（[1407] 实弹已验熔断面正常）。
    """
    run_dir = tmp_path / "tuner-demo"
    plan_path = run_dir / "round-1" / "profiling" / "plan.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps({"loads": [{"name": "decode_128"}]}), encoding="utf-8")
    context = make_plan_context(
        tmp_path,
        pm.PROFILE,
        done=[
            ("profile.cleanup", 1),
            ("profile.plan", 1),
            ("service.start", handlers.MAX_SERVICE_STARTS),
        ],
        inputs={"service_healthy": False, "serve_pid_present": False},
    )
    tasks = handlers.plan_tasks(context)
    context.store.close()
    assert kinds_of(tasks) == ["profile.collect"]


def test_profile_validates_as_last_step(tmp_path):
    """两个负载都采集并解析后校验交付件——校验是本阶段末位，清理已前移到队首。"""
    run_dir = tmp_path / "tuner-demo"
    plan_path = run_dir / "round-1" / "profiling" / "plan.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(
        json.dumps({"loads": [{"name": "a"}, {"name": "b"}]}), encoding="utf-8"
    )
    done = [
        ("profile.cleanup", 1),
        ("profile.plan", 1),
        ("profile.collect", 2),
        ("profile.parse", 2),
    ]
    context = make_plan_context(tmp_path, pm.PROFILE, done=done)
    assert kinds_of(handlers.plan_tasks(context)) == ["profile.validate"]
    context.store.close()

    # 校验完成后本阶段无可派之事，交由出口谓词迁移
    context = make_plan_context(
        tmp_path, pm.PROFILE, done=[*done, ("profile.validate", 1)]
    )
    assert handlers.plan_tasks(context) == []
    context.store.close()


def test_profile_parse_reads_raw_dir_from_collect_metrics(tmp_path):
    """解析的输入目录取自采集任务的指标：目录名由服务侧落盘时生成，无法预先推算。"""
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir(exist_ok=True)
    plan_path = run_dir / "round-1" / "profiling" / "plan.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps({"loads": [{"name": "a"}]}), encoding="utf-8")

    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    for task_id, kind in (
        ("t0", "profile.cleanup"),
        ("t1", "profile.plan"),
        ("t2", "profile.collect"),
    ):
        store.insert_task(
            {
                "task_id": task_id,
                "kind": kind,
                "phase": pm.PROFILE,
                "round_no": 1,
                "state": "queued",
                "idempotency_key": task_id,
            }
        )
        store.update_task(task_id, state="succeeded")
    store.record_task_metrics("t2", {"raw_dir": "/prof/run_rank0_ascend_pt"})

    context = handlers.PlanContext(
        store, phase=pm.PROFILE, round_no=1, inputs={}, resolved=RESOLVED
    )
    task = handlers.plan_tasks(context)[0]
    store.close()
    assert task.kind == "profile.parse"
    assert task.params["raw_dir"] == "/prof/run_rank0_ascend_pt"


def test_e2e_validate_assembles_summary_last(tmp_path):
    """轮次摘要最后组装：它要汇总前面全部结果，且是判定阶段的唯一输入。"""
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
    ]
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        round_no=2,
        done=done,
        params={"candidates_remaining": 3},
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "report.round_summary"
    assert task.params["round_no"] == 2
    assert task.params["candidates_remaining"] == 3


def test_e2e_validate_perf_uses_round_scope(tmp_path):
    """复测的产物范围是轮号，与基线分开存放，否则轮次计数会把基线算进去。"""
    context = make_plan_context(
        tmp_path, pm.E2E_VALIDATE, round_no=3, done=[("env.snapshot", 1)]
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "bench.perf" and task.params["scope"] == 3


def test_e2e_validate_skips_projection_without_operator_inputs(tmp_path):
    """双缺席（段缺×盘上推算也缺）时跳过折算步交门禁拦——BLOCKED 报人
    （结构口刀后语义：推算兜底接手了「段缺」单缺席，只剩双缺席走到这）。

    并断言跳过之后接着组装轮次摘要——只查"折算报告不在其中"时，整个阶段卡住不派
    任何任务也会让断言通过。
    """
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
    ]
    context = make_plan_context(
        tmp_path, pm.E2E_VALIDATE, done=done, params={"candidates_remaining": 1}
    )
    planned = kinds_of(handlers.plan_tasks(context))
    context.store.close()
    assert "report.projection" not in planned
    assert planned == ["report.round_summary"]


def test_e2e_validate_plans_projection_with_operator_inputs(tmp_path):
    """算子级结果齐备时生成折算报告——该文件存在是进入判定阶段的门禁条件。"""
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
    ]
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        done=done,
        params={
            "candidates_remaining": 1,
            "projection": {
                "op": "matmul",
                "operator_baseline": "a.json",
                "operator_optimized": "b.json",
                "e2e_perf_baseline": "c.json",
                "e2e_perf_optimized": "d.json",
            },
        },
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "report.projection" and task.params["op"] == "matmul"


def _seed_projection_facts(
    run_dir: Path,
    round_no: int,
    *,
    op: str,
    baseline_us: float,
    optimized_us: float,
    baseline_board: str,
    optimized_board: str,
    baseline_rounds: list[float],
    optimized_rounds: list[float],
    candidates: list[dict] | None = None,
) -> None:
    """入：推算兜底所需的盘上事实——hotspots 候选池、state 游标、算子级两件
    计时件、两侧 E2E 每轮一件归一化件。出：无（全落 ``run_dir`` 下）。

    ``baseline_board``/``optimized_board`` 是文件名（带时间戳，钉 4 复刻真机
    件名形态用）；归一化件带 ``mean_ttft_ms`` 是键全形态——中位选件只核吞吐
    键，TTFT 在场只是让件更接近真机。``candidates`` 缺省＝selected 单候选；
    传入＝整池覆写（钉 5 复刻保底回桌改写后的护送态池形态用）。
    """
    round_dir = run_dir / f"round-{round_no}"
    tuning = round_dir / "tuning" / op
    (tuning / "baseline").mkdir(parents=True, exist_ok=True)
    (tuning / "baseline" / baseline_board).write_text(
        json.dumps({"kernel_avg_us": baseline_us}), encoding="utf-8"
    )
    edit_dir = tuning / "rounds" / "1"
    edit_dir.mkdir(parents=True, exist_ok=True)
    (edit_dir / optimized_board).write_text(
        json.dumps({"kernel_avg_us": optimized_us}), encoding="utf-8"
    )
    pool = candidates if candidates is not None else [
        {"op": op, "status": "selected"}
    ]
    (round_dir / "hotspots.json").write_text(
        json.dumps({"candidates": pool}),
        encoding="utf-8",
    )
    (run_dir / "state").mkdir(exist_ok=True)
    (run_dir / "state" / f"op-r{round_no}.json").write_text(
        json.dumps({"op_state": om.ACCEPT, "edit_round": 1}), encoding="utf-8"
    )
    for scope, rounds in (
        ("baseline", baseline_rounds),
        (f"round-{round_no}", optimized_rounds),
    ):
        perf = run_dir / scope / "e2e" / "perf"
        perf.mkdir(parents=True, exist_ok=True)
        for repeat, throughput in enumerate(rounds, 1):
            (perf / f"r{repeat}.json").write_text(
                json.dumps({"output_throughput": throughput, "mean_ttft_ms": 30.0}),
                encoding="utf-8",
            )


_E2E_DONE = [
    ("env.snapshot", 1),
    ("bench.perf", handlers.PERF_ROUNDS),
    ("bench.aggregate", 1),
]


def test_e2e_validate_derives_projection_params_from_disk(tmp_path):
    """钉 1（推算兜底）：run 级段缺席×盘上五件齐 → present 真、任务参数五值
    带绝对路径——「折算参数产物侧无从推导」的 115修 A 口径就此勘误（结构口
    刀，同族先例 golden_baseline_index）。派发面与冻结面（projection_params_
    present）同一辅助单源，本钉两面一起断。"""
    _seed_projection_facts(
        tmp_path / "tuner-demo",
        1,
        op="matmul",
        baseline_us=100.0,
        optimized_us=80.0,
        baseline_board="baseline_board_20261102T080814Z.json",
        optimized_board="round1_board_20261102T082143Z.json",
        baseline_rounds=[10.0, 20.0, 30.0],
        optimized_rounds=[21.0, 22.0, 23.0],
    )
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        round_no=1,
        done=_E2E_DONE,
        params={"candidates_remaining": 1},
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "report.projection"
    assert task.params["op"] == "matmul"
    for key in (
        "operator_baseline",
        "operator_optimized",
        "e2e_perf_baseline",
        "e2e_perf_optimized",
    ):
        assert Path(task.params[key]).is_absolute()
    assert task.params["operator_baseline"].endswith(
        "baseline_board_20261102T080814Z.json"
    )
    assert task.params["operator_optimized"].endswith(
        "round1_board_20261102T082143Z.json"
    )
    # 三轮 [10, 20, 30] 的中位是 r2——不是末轮 r3，机器不按新近度挑件
    assert Path(task.params["e2e_perf_baseline"]).name == "r2.json"
    assert Path(task.params["e2e_perf_optimized"]).name == "r2.json"

    coordinator = make_coordinator(tmp_path)
    try:
        frozen = coordinator._freeze(pm.E2E_VALIDATE, 1)
        assert frozen["projection_params_present"] is True
    finally:
        coordinator.close()


def test_e2e_validate_explicit_projection_segment_wins_over_disk(tmp_path):
    """钉 2（显式段优先）：run 级段在场＝原样用（人工口径压过机器推算，含
    相对路径也是人自己签的字），盘上事实再齐全也不顶——推算是兜底不是覆盖。"""
    _seed_projection_facts(
        tmp_path / "tuner-demo",
        1,
        op="gemm",
        baseline_us=100.0,
        optimized_us=80.0,
        baseline_board="baseline_board_20261102T080814Z.json",
        optimized_board="round1_board_20261102T082143Z.json",
        baseline_rounds=[10.0, 20.0, 30.0],
        optimized_rounds=[21.0, 22.0, 23.0],
    )
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        round_no=1,
        done=_E2E_DONE,
        params={
            "candidates_remaining": 1,
            "projection": {
                "op": "matmul",
                "operator_baseline": "a.json",
                "operator_optimized": "b.json",
                "e2e_perf_baseline": "c.json",
                "e2e_perf_optimized": "d.json",
            },
        },
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "report.projection"
    # 逐值原样：盘上推得出的是 gemm 与绝对路径，一个字都不采
    assert task.params == {
        "round_no": 1,
        "op": "matmul",
        "operator_baseline": "a.json",
        "operator_optimized": "b.json",
        "e2e_perf_baseline": "c.json",
        "e2e_perf_optimized": "d.json",
    }


def test_e2e_projection_double_absence_blocks(tmp_path):
    """钉 3（双缺席）：段缺×盘上推算也缺 → present 假——谓词面据此 BLOCKED
    （test_predicates 已钉），此处钉冻结面取假与「任一不齐＝None」的半套
    语义：五件去一件，推算整体作废，不带残缺半套派报告。"""
    coordinator = make_coordinator(tmp_path)
    try:
        frozen = coordinator._freeze(pm.E2E_VALIDATE, 1)
        assert frozen["projection_params_present"] is False
    finally:
        coordinator.close()

    _seed_projection_facts(
        tmp_path / "tuner-demo",
        1,
        op="matmul",
        baseline_us=100.0,
        optimized_us=80.0,
        baseline_board="baseline_board_20261102T080814Z.json",
        optimized_board="round1_board_20261102T082143Z.json",
        baseline_rounds=[10.0, 20.0, 30.0],
        optimized_rounds=[21.0, 22.0, 23.0],
    )
    # 五件去一（基线侧 E2E 件全下架）：必需五参任一缺＝整体 None
    shutil.rmtree(tmp_path / "tuner-demo" / "baseline" / "e2e")
    assert (
        handlers.effective_projection_params(
            {}, tmp_path / "tuner-demo", 1
        )
        is None
    )


def test_e2e_projection_derivation_replicates_27b_round3(tmp_path):
    """钉 4（27B round-3 现场复刻，取证件 11-02 逐值复刻）：Transpose、
    board 件名带真机时间戳、基线三轮 4.71/32.89/68.11（离散 192.78%）。
    断言中位轮选件：基线侧引 r2（中位 32.8856，与判定库 baseline.json 的
    throughput_median 同源）而非 r3「干净水位」68.11——机器不做基线重建的
    越权裁量，量具质量交 comparable 门与 needs_review 路由把关。只断派发
    参数面，脚本不真跑。"""
    run_dir = tmp_path / "tuner-demo"
    _seed_projection_facts(
        run_dir,
        3,
        op="Transpose",
        baseline_us=68.164,
        optimized_us=4.343,
        baseline_board="baseline_board_20261102T080814Z.json",
        optimized_board="round1_board_20261102T082143Z.json",
        baseline_rounds=[4.7117, 32.8856, 68.1096],
        optimized_rounds=[69.5, 70.2911, 71.2],
    )
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        round_no=3,
        done=_E2E_DONE,
        params={"candidates_remaining": 0},
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "report.projection"
    assert task.params["op"] == "Transpose"
    # 算子级两件＝freeze 键现值（[3504] 逐位对应的两份 board 件）
    assert Path(task.params["operator_baseline"]).as_posix().endswith(
        "tuning/Transpose/baseline/baseline_board_20261102T080814Z.json"
    )
    assert Path(task.params["operator_optimized"]).as_posix().endswith(
        "tuning/Transpose/rounds/1/round1_board_20261102T082143Z.json"
    )
    # E2E 两件＝两侧中位轮：基线 r2（32.8856）不是 r3（68.1096）；优化侧
    # 中位 70.2911 落在 r2——报告口径与判定库同源
    assert Path(task.params["e2e_perf_baseline"]).name == "r2.json"
    assert Path(task.params["e2e_perf_optimized"]).name == "r2.json"
    assert (run_dir / "baseline" / "e2e" / "perf" / "r2.json").exists()


def test_e2e_projection_derivation_follows_escorted_candidate(tmp_path):
    """护送态跟随：保底回桌的现场处置把 selected 改写成
    qualified_pending_review（防 G 派生把送审候选当活候选再调）后，
    「本轮算子」口径要跟着候选走完 E2E 终审——只认 selected 的推算面
    让护送流永远凑不齐折算五参，EV-4 双缺席 BLOCKED、报告卡死。夹具摆
    护送池形态：护送候选带 qualified_round/qualified_speedup_pct 登记键。
    两面一起断：派发面 report.projection 五参照常装配、冻结面 present 真。
    """
    run_dir = tmp_path / "tuner-demo"
    _seed_projection_facts(
        run_dir,
        6,
        op="ConcatD",
        baseline_us=137770.8,
        optimized_us=68068.5,
        baseline_board="baseline_board_20261106T044734Z.json",
        optimized_board="round1_board_20261106T050038Z.json",
        baseline_rounds=[69.8322, 77.5733, 70.123],
        optimized_rounds=[69.6188, 71.0087, 69.7162],
        candidates=[
            {
                "op": "ConcatD",
                "status": "qualified_pending_review",
                "qualified_round": 6,
                "qualified_speedup_pct": 50.593,
            }
        ],
    )
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        round_no=6,
        done=_E2E_DONE,
        params={"candidates_remaining": 0},
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "report.projection"
    assert task.params["op"] == "ConcatD"
    # 算子级两件＝freeze 键现值（round-6 现场的两份 board 件名）
    assert Path(task.params["operator_baseline"]).is_absolute()
    assert Path(task.params["operator_baseline"]).as_posix().endswith(
        "tuning/ConcatD/baseline/baseline_board_20261106T044734Z.json"
    )
    assert Path(task.params["operator_optimized"]).as_posix().endswith(
        "tuning/ConcatD/rounds/1/round1_board_20261106T050038Z.json"
    )
    # 两侧三轮中位都落 r3（基线 70.123、优化 69.7162——现场读数）
    assert Path(task.params["e2e_perf_baseline"]).name == "r3.json"
    assert Path(task.params["e2e_perf_optimized"]).name == "r3.json"

    coordinator = make_coordinator(tmp_path)
    try:
        frozen = coordinator._freeze(pm.E2E_VALIDATE, 6)
        assert frozen["projection_params_present"] is True
    finally:
        coordinator.close()


def test_selected_op_prefers_active_selection_over_escorted(tmp_path):
    """钉 5b（次序钉）：护送态与 selected 并存（理论上换轮重选后的形态）取
    selected——活选先于送审、按状态不按池内先后（护送候选刻意放池首，
    按先后取会取错）。直接钉读取面。"""
    run_dir = tmp_path / "tuner-demo"
    round_dir = run_dir / "round-1"
    round_dir.mkdir(parents=True)
    (round_dir / "hotspots.json").write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "op": "escorted_op",
                        "status": "qualified_pending_review",
                        "qualified_round": 1,
                    },
                    {"op": "active_op", "status": "selected"},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert handlers._selected_op(run_dir, 1) == "active_op"


def _seed_ev_green_round(
    run_dir: Path,
    round_no: int,
    *,
    producer: dict | None,
) -> None:
    """入：EV-1~EV-4 全绿的盘面＋带 ``producer`` 戳的 schema 合法轮摘要。
    出：无（全落 ``run_dir`` 下）。

    【第五案接线·自愈钉夹具】EV-1（基线与轮摘要同锁）、EV-2（本轮精度件）、
    EV-3（三轮压测件）、EV-4（折算报告）齐备——EV-5 是唯一变量，由轮摘要的
    ``producer`` 戳与 monkeypatch 的当前身份共同决定。golden 清单刻意不落
    ``baseline/e2e/accuracy/golden.json``：规划器的精度比对分支由此跳过，
    夹具不掺无关变量。
    """
    (run_dir / "baseline").mkdir(parents=True, exist_ok=True)
    (run_dir / "baseline" / "baseline.json").write_text(
        json.dumps({"throughput_median": 100.0, "bench_lock": {"seed": 0}}),
        encoding="utf-8",
    )
    round_dir = run_dir / f"round-{round_no}"
    (round_dir / "e2e" / "accuracy").mkdir(parents=True, exist_ok=True)
    (round_dir / "e2e" / "accuracy" / "golden-1.json").write_text(
        json.dumps({"precision_pass": True}), encoding="utf-8"
    )
    perf = round_dir / "e2e" / "perf"
    perf.mkdir(parents=True, exist_ok=True)
    for repeat in range(1, handlers.PERF_ROUNDS + 1):
        (perf / f"r{repeat}.json").write_text(
            json.dumps({"output_throughput": 101.0}), encoding="utf-8"
        )
    (round_dir / "projection_report.md").write_text("# 折算报告\n", encoding="utf-8")
    payload = {
        "round": round_no,
        "status": "active",
        "action": None,
        "candidates_remaining": 0,
        "bench_lock": {"seed": 0},
        "e2e": {
            "throughput_median": 101.0,
            "gain_vs_baseline_pct": 1.0,
            "gain_vs_last_effective_pct": 1.0,
            "precision_pass": True,
            "service_stable": True,
            "comparable": True,
        },
    }
    if producer is not None:
        payload["producer"] = producer
    (round_dir / f"round-{round_no}.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def test_e2e_stale_producer_stays_and_redispatches_round_summary(
    tmp_path, monkeypatch
):
    """钉 1（自愈钉·第五案接线）：EV-1~EV-4 全绿×轮摘要 producer 失配——
    EV-5 关、阶段**不判 BLOCKED 也不迁 DECIDE**（BLOCKED 分支收窄为 schema
    专属），规划器按当前代码键控重派 report.round_summary（旧码成功行不顶
    门）；同轮重写盖新戳后重冻 EV-5 开、迁 DECIDE。

    修前此形态直通 DECIDE 才被消费面拦成 BLOCKED_ROUND_ARTIFACT（resume24
    实锤——aggregate/golden/projection 新界重派而 round_summary 派发格被同
    tick 迁移跳过），且处方说「重跑该轮 E2E」而压测是幂等键控的、永不重跑
    ——修后装配面自愈，报人面不再被触发。"""
    from msagent.tuner_orchestrator.phases.predicates import (
        decide_next_phase,
        freeze_predicate_inputs,
    )
    from msagent.tuner_orchestrator.state import codeid

    monkeypatch.setattr(
        codeid, "compute", lambda: {"code_id": "fresh-code", "files": 1}
    )
    run_dir = tmp_path / "tuner-demo"
    _seed_ev_green_round(
        run_dir, 1, producer={"code_id": "old-code", "task_id": "r001-x-0009"}
    )

    frozen = freeze_predicate_inputs(run_dir, pm.E2E_VALIDATE, 1)
    assert frozen["round_json_present"] is True
    assert frozen["round_schema_ok"] is True
    assert frozen["round_json_current_producer"] is False
    decision = decide_next_phase(frozen)
    assert decision is None  # 自愈：停留本阶段，不 BLOCKED、不迁 DECIDE

    # 规划面：其余 E2E 步的成功行 finished_at 缺省＝计入（当前码认账），唯
    # 轮摘要的成功行拨回分界点之前（resume24 的 0035 即此形态）→ 重派
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        done=[
            ("env.snapshot", 1),
            ("bench.perf", handlers.PERF_ROUNDS),
            ("bench.aggregate", 1),
            ("report.projection", 1),
            ("report.round_summary", 1),
        ],
    )
    try:
        for row in context.store.tasks_by_state("succeeded"):
            if row["kind"] == "report.round_summary":
                context.store.update_task(
                    row["task_id"], finished_at="2020-01-01T00:00:00+00:00"
                )
        context.code_since = "2021-01-01T00:00:00+00:00"
        assert kinds_of(handlers.plan_tasks(context)) == ["report.round_summary"]
    finally:
        context.store.close()

    # 同轮重写（新代码落新戳）→ 重冻 EV-5 开 → 迁 DECIDE
    _seed_ev_green_round(
        run_dir, 1, producer={"code_id": "fresh-code", "task_id": "r001-x-0010"}
    )
    frozen = freeze_predicate_inputs(run_dir, pm.E2E_VALIDATE, 1)
    assert frozen["round_json_current_producer"] is True
    decision = decide_next_phase(frozen)
    assert decision is not None and decision.target == pm.DECIDE
    assert decision.gate_results["EV-5"] is True


def test_e2e_stale_producer_selfheal_replicates_27b_resume24(tmp_path, monkeypatch):
    """钉 2（27B 现场复刻·resume24 实锤形态）：round-3.json 的 producer 戳是
    42e53db 时代的 b9737c17ec830b76、当前进程是装机后的新身份，EV-1~EV-4
    全绿（projection_report.md 已落、三轮压测件在、精度件在、口径锁一致）。
    修前：EV 门全过→同 tick 迁 DECIDE→evaluate 消费面拦 BLOCKED_ROUND_
    ARTIFACT；修后：EV-5 在装配面即关→停留→重派 round_summary 同轮重写→
    重冻迁 DECIDE。两步与钉 1 同款，戳值逐位取自真机取证件。"""
    from msagent.tuner_orchestrator.phases.predicates import (
        decide_next_phase,
        freeze_predicate_inputs,
    )
    from msagent.tuner_orchestrator.state import codeid

    monkeypatch.setattr(
        codeid, "compute", lambda: {"code_id": "post-install", "files": 1}
    )
    run_dir = tmp_path / "tuner-demo"
    _seed_ev_green_round(
        run_dir, 3, producer={"code_id": "b9737c17ec830b76", "task_id": "r003-x-0035"}
    )

    frozen = freeze_predicate_inputs(run_dir, pm.E2E_VALIDATE, 3)
    assert frozen["round_json_current_producer"] is False
    assert decide_next_phase(frozen) is None

    # 装机单捎的手术步之外的机器面：重写即自愈（不动 DB、不动压测件）
    _seed_ev_green_round(
        run_dir, 3, producer={"code_id": "post-install", "task_id": "r003-x-0036"}
    )
    frozen = freeze_predicate_inputs(run_dir, pm.E2E_VALIDATE, 3)
    decision = decide_next_phase(frozen)
    assert decision is not None and decision.target == pm.DECIDE


def test_decide_plans_once(tmp_path):
    """判定一轮只需一次：它只读产物不改状态，重复执行无意义。"""
    context = make_plan_context(tmp_path, pm.DECIDE, params={"max_rounds": 20})
    assert kinds_of(handlers.plan_tasks(context)) == ["decide.evaluate"]
    context.store.close()

    context = make_plan_context(tmp_path, pm.DECIDE, done=[("decide.evaluate", 1)])
    assert handlers.plan_tasks(context) == []
    context.store.close()


def test_decide_passes_exhausted_entry_from_frozen_inputs(tmp_path):
    """池耗尽入口事实随规划进任务参数：freeze 注入 → 执行器透传判定库
    （10-30 拍板「候选池耗尽＝整体停」）。"""
    context = make_plan_context(tmp_path, pm.DECIDE, inputs={"exhausted_entry": True})
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "decide.evaluate"
    assert task.params["exhausted_entry"] is True


def test_decide_defaults_exhausted_entry_when_not_injected(tmp_path):
    """冻结面没有该键时缺省 False：人工补跑/未注入路径＝旧语义。"""
    context = make_plan_context(tmp_path, pm.DECIDE, params={"max_rounds": 20})
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.params["exhausted_entry"] is False


def test_rollback_declares_code_and_service_effects(tmp_path):
    """回退会改动代码与服务，故声明相应资源与副作用，确保不与度量并发。"""
    context = make_plan_context(tmp_path, pm.ROLLBACK, params={"repo_dir": "/repo"})
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "rollback.execute"
    assert set(task.requires_resources) == {"service", "worktree"}
    assert "workspace_write" in task.side_effects
    assert task.params["serve_command"] == RESOLVED["serve_command"]


def test_rollback_params_cover_every_editable_tree(tmp_path):
    """回退的恢复面覆盖编辑的落点面：resolved 配了上游 vllm 仓根就两棵都给——
    只回主树会把落上游的改动留在树上继续被 import（r25 真机案的回退侧）。"""
    store = StateStore(tmp_path / "tuner-demo", "tuner-demo")
    store.create_run(model="demo")
    try:
        context = handlers.PlanContext(
            store,
            phase=pm.ROLLBACK,
            round_no=1,
            inputs={},
            resolved={
                **RESOLVED,
                "vllm_ascend_root": "/repo/vllm-ascend",
                "vllm_root": "/repo/vllm",
            },
            params={},
        )
        task = handlers.plan_tasks(context)[0]
        assert task.kind == "rollback.execute"
        assert task.params["repo_dir"] == ["/repo/vllm-ascend", "/repo/vllm"]
    finally:
        store.close()


def test_close_stops_service(tmp_path):
    """终态停服，释放共享集群的卡与端口。"""
    context = make_plan_context(tmp_path, pm.CLOSE)
    assert kinds_of(handlers.plan_tasks(context)) == ["service.stop"]
    context.store.close()


def test_handoff_phases_do_not_race_the_human_path(tmp_path):
    """交接阶段不得与人工路径抢跑。

    G 派生无规划器（判断全由 AI 会话承担）；REDEPLOY 批次 5 起有了
    执行器通道，但**人工已回灌的产物优先**——产物在时规划为空，交 RD 门禁判定，
    执行器不得覆盖（双产出方的先后规则在规划层的第一道体现）。
    """
    context = make_plan_context(tmp_path, pm.G_PLAN)
    assert handlers.plan_tasks(context) == []
    context.store.close()

    context = make_plan_context(
        tmp_path, pm.REDEPLOY, inputs={"redeploy_result_present": True}
    )
    assert handlers.plan_tasks(context) == []
    context.store.close()


def test_failed_tasks_do_not_count_as_progress(tmp_path):
    """失败的任务不算进度，会被重新规划——否则一次失败就会让该步被跳过。"""
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir(exist_ok=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    store.insert_task(
        {
            "task_id": "t1",
            "kind": "env.resolve",
            "phase": pm.PREFLIGHT,
            "round_no": 1,
            "state": "queued",
            "idempotency_key": "t1",
        }
    )
    store.update_task("t1", state="failed")
    context = handlers.PlanContext(store, phase=pm.PREFLIGHT, round_no=1, inputs={})
    planned = kinds_of(handlers.plan_tasks(context))
    store.close()
    assert planned == ["env.resolve"]


def test_progress_is_scoped_to_round(tmp_path):
    """进度按轮隔离：上一轮完成的复测不能让本轮跳过复测。"""
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        round_no=2,
        done=[("env.snapshot", 1), ("bench.perf", handlers.PERF_ROUNDS)],
    )
    # done 写在 round_no=2 上，故本轮视为已完成；同时断言接下来派汇总，
    # 避免"一条都没派"也让本断言通过
    planned = kinds_of(handlers.plan_tasks(context))
    context.store.close()
    assert "bench.perf" not in planned
    assert planned == ["bench.aggregate"]

    run_dir = tmp_path / "tuner-demo"
    store = StateStore(run_dir, "tuner-demo")
    context = handlers.PlanContext(
        store, phase=pm.E2E_VALIDATE, round_no=3, inputs={}, resolved=RESOLVED
    )
    planned = handlers.plan_tasks(context)
    store.close()
    # 第 3 轮从环境快照重新开始：快照也按轮隔离，否则第 3 轮会拿第 2 轮的环境去比，
    # 而"那一轮的环境"恰恰是可比性判定的全部依据
    assert planned[0].kind == "env.snapshot", "第 3 轮应重新采快照"
    assert planned[0].params["scope"] == "round-3"


# ---------------------------------------------------------------- tick 循环


def test_loop_advances_init_to_baseline(tmp_path):
    """循环驱动前两次迁移：意图齐备进预检，环境就绪进基线。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.tick()  # INIT → PREFLIGHT
        coordinator.tick()  # env.resolve
        coordinator.tick()  # env.preflight_check
        for _ in range(4):
            if coordinator.machine.phase == pm.BASELINE:
                break
            coordinator.tick()
        assert coordinator.machine.phase == pm.BASELINE
        transitions = [(h["from"], h["to"]) for h in coordinator.machine.state.history]
        assert (pm.INIT, pm.PREFLIGHT) in transitions
        assert (pm.PREFLIGHT, pm.BASELINE) in transitions
    finally:
        coordinator.close()


def test_loop_writes_intent_artifact(tmp_path):
    """意图须以磁盘产物存在：判定输入一律从产物冻结，离线重放不依赖数据库。"""
    coordinator = make_coordinator(tmp_path)
    try:
        path = coordinator.run_dir / "state" / "intent.json"
        assert path.is_file()
        assert json.loads(path.read_text(encoding="utf-8"))["mode"] == "full_loop"
    finally:
        coordinator.close()


def test_preflight_blocks_when_profiler_disabled(tmp_path):
    """PF-6：需采集的 run 若服务未带采集配置，在预检即阻塞。

    采集能力只能在服务启动时指定，放行会导致基线测完、服务已运行数分钟后才在
    起采那一刻失败。
    """
    without_profiler = {
        **RESOLVED,
        "serve_command": ["vllm", "serve", "/models/demo"],
    }
    coordinator = make_coordinator(
        tmp_path,
        scripts=FakeScripts(
            {"resolve_e2e_config.py": resolve_behavior(without_profiler)}
        ),
    )
    try:
        outcome = coordinator.run(max_ticks=8)
        assert outcome.stop_reason == "blocked"
        assert "PF-6" in outcome.detail
        assert "with_profiler_config" in outcome.detail
    finally:
        coordinator.close()


def test_operator_only_mode_does_not_require_profiler(tmp_path):
    """``operator_only`` 跳过基线与采集，故不受 PF-6 约束。"""
    without_profiler = {
        **RESOLVED,
        "serve_command": ["vllm", "serve", "/models/demo"],
    }
    coordinator = make_coordinator(
        tmp_path,
        scripts=FakeScripts(
            {"resolve_e2e_config.py": resolve_behavior(without_profiler)}
        ),
        params={
            "intent": {**INTENT, "mode": "operator_only"},
            "intent_mode": "operator_only",
        },
    )
    try:
        outcome = coordinator.run(max_ticks=8)
        assert outcome.stop_reason != "blocked" or "PF-6" not in outcome.detail
    finally:
        coordinator.close()


def test_loop_stops_at_handoff_phase(tmp_path):
    """推进到 G 派生入口即暂停：该阶段由 AI 会话承担，产物落回后再续跑。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.G_PLAN
        outcome = coordinator.run(max_ticks=2)
        assert outcome.stop_reason == "handoff"
        assert outcome.handoff_phase == pm.G_PLAN
        assert "resume" in outcome.detail
    finally:
        coordinator.close()


def test_loop_blocks_after_repeated_failures(tmp_path):
    """同一动作反复失败即判阻塞：规划器每 tick 会重派同一步，不设限会一直空转。"""
    coordinator = make_coordinator(tmp_path, service=FakeService(healthy=False))
    try:
        outcome = coordinator.run(max_ticks=20)
        assert outcome.stop_reason == "blocked"
        assert "service.start" in outcome.detail
        failures = [
            row
            for row in coordinator.store.tasks_by_state("failed")
            if row["kind"] == "service.start"
        ]
        assert len(failures) == MAX_KIND_FAILURES
        # 文案契约钉（S2 验收面发现）：停泊文案须携带真实失败文本。隐式拼接
        # 多段里丢 f 前缀会把 ``{result.error}`` 按字面渲染进停泊文案——
        # blocked 是 005059 停泊 run 的下一步要走的面，字面占位会把处置
        # 指引进静默里丢失。
        last_error = failures[-1]["error"]
        assert last_error and last_error in outcome.detail, (
            "熔断文案须携带触发它的真实失败文本"
        )
        assert "{result.error}" not in outcome.detail
    finally:
        coordinator.close()


def test_unblocked_retry_gets_a_fresh_failure_account(tmp_path):
    """解除后的重试拿新账：不被跨解除的旧失败当场再熔断（真机 r11 形，11-08 件1）。

    旧计数跨 --unblock 累计：熔断（3 败）→ 解除 → 重试一败即第 4 败当场再熔断，
    零 agent 会话——量具修复环（#51/#53 窗的停派递修法）结构性轮不到开。新账
    下重试要再烧满 ``MAX_KIND_FAILURES`` 才回阻塞，修复环有机会在两连败时接管。
    """
    coordinator = make_coordinator(tmp_path, service=FakeService(healthy=False))
    try:
        first = coordinator.run(max_ticks=20)
        assert first.stop_reason == "blocked"

        def _service_failures() -> int:
            return len(
                [
                    row
                    for row in coordinator.store.tasks_by_state("failed")
                    if row["kind"] == "service.start"
                ]
            )

        assert _service_failures() == MAX_KIND_FAILURES
        coordinator.unblock(detail="命令行解除")
        second = coordinator.run(max_ticks=20)
        assert second.stop_reason == "blocked", "病因未除（服务仍坏）最终仍须回人工"
        assert _service_failures() == 2 * MAX_KIND_FAILURES, (
            "解除后的重试按新账烧满才会再熔断，而不是一败即续旧账再熔断"
        )
        assert coordinator.store.events(event_type="run_unblocked")
    finally:
        coordinator.close()


def test_unblocked_boundary_tie_does_not_resurrect_old_account(tmp_path, monkeypatch):
    """解除分界与旧账 finished_at 等值（同一时钟步）不得把旧账数进新账。

    件1 时钟粒度补刀的确定性复现：本机 ``datetime.now`` 量化粗（300000 次紧
    循环读只有 ~300 个不同值，步长毫秒级），解除前最后一笔失败的 finished_at
    与 run_unblocked 事件 ts 落进同一时钟步时等值——时刻判法的严侧 ``>=`` 会把
    确定在解除前的旧账数进新账，修复窗被同一毫秒内的旧账吃掉
    （test_unblocked_retry_gets_a_fresh_failure_account 闪败两枪同根）。
    此处把 tie 注入成确定事实：unblock 时把事件 ts 钉在段1 末笔失败的
    finished_at 上，点名快照按行身份排除旧账，不看时刻。
    """
    from msagent.tuner_orchestrator.state import store as store_module

    coordinator = make_coordinator(tmp_path, service=FakeService(healthy=False))
    try:
        first = coordinator.run(max_ticks=20)
        assert first.stop_reason == "blocked"
        failures = coordinator.store.tasks_by_state("failed")
        assert len(failures) == MAX_KIND_FAILURES
        last_finished = failures[-1]["finished_at"]
        assert last_finished

        monkeypatch.setattr(store_module, "_now", lambda: last_finished)
        coordinator.unblock(detail="时钟 tie 注入")
        monkeypatch.undo()
        events = coordinator.store.events(event_type="run_unblocked")
        assert events and events[-1]["ts"] == last_finished, "tie 注入须先自证成立"

        second = coordinator.run(max_ticks=20)
        assert second.stop_reason == "blocked", "病因未除（服务仍坏）最终仍须回人工"
        total = len(
            [
                row
                for row in coordinator.store.tasks_by_state("failed")
                if row["kind"] == "service.start"
            ]
        )
        assert total == 2 * MAX_KIND_FAILURES, (
            "分界点与旧账 finished_at 等值时，点名快照须按行身份排除旧账"
        )
    finally:
        coordinator.close()


def test_unblocked_event_snapshots_stale_failure_ids(tmp_path):
    """run_unblocked 落点名快照：解除时刻已在账的失败行 id 全集进事件 payload。"""
    coordinator = make_coordinator(tmp_path, service=FakeService(healthy=False))
    try:
        first = coordinator.run(max_ticks=20)
        assert first.stop_reason == "blocked"
        before = {
            row["task_id"] for row in coordinator.store.tasks_by_state("failed")
        }
        assert before, "熔断后失败行必须在账"
        coordinator.unblock(detail="快照钉")
        events = coordinator.store.events(event_type="run_unblocked")
        assert events, "真解除必须落 run_unblocked 事件"
        stale = events[-1]["payload"].get("stale_task_ids")
        assert stale is not None, "新面事件必须带点名快照键"
        assert set(stale) == before, "快照须是解除时刻失败行 id 的全集"
    finally:
        coordinator.close()


def test_stale_ids_fall_back_to_timestamp_boundary_for_legacy_events(tmp_path):
    """b592e2e 时代老事件（无点名快照键）回退时刻判法：不翻版不炸老 run。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.store.append_event(
            "run_unblocked",
            {"detail": "老面事件", "phase": "OPERATOR_TUNING", "round_no": 1},
            phase="OPERATOR_TUNING",
            round_no=1,
        )
        assert (
            coordinator._unblock_stale_ids() is None  # noqa: SLF001
        ), "老事件无键＝None＝消费方回退时刻判法"
    finally:
        coordinator.close()


def test_loop_stalls_when_no_task_and_no_exit(tmp_path):
    """既无任务可派、出口条件也不满足时判停滞，而非无声空转耗尽预算。"""
    coordinator = make_coordinator(tmp_path, params={"intent": {"mode": "full_loop"}})
    try:
        outcome = coordinator.run(max_ticks=10)
        assert outcome.stop_reason == "stalled"
        assert outcome.phase == pm.INIT
        assert f"{MAX_IDLE_TICKS} 个 tick" in outcome.detail
    finally:
        coordinator.close()


def test_loop_respects_deadline(tmp_path):
    """超过时间预算即结束，并记入 run 的停止原因。"""
    coordinator = make_coordinator(tmp_path)
    try:
        outcome = coordinator.run(max_ticks=100, deadline=-1.0)
        assert outcome.stop_reason == "budget_exhausted"
        assert coordinator.store.get_run()["stop_reason"] == "budget_exhausted"
    finally:
        coordinator.close()


def test_phase_cursor_persists_for_resume(tmp_path):
    """阶段游标与轮号写回控制态：断点续跑据此接着上次继续，而非从头开始。"""
    coordinator = make_coordinator(tmp_path)
    run_dir = coordinator.run_dir
    try:
        coordinator.run(max_ticks=4)
        phase = coordinator.machine.phase
        assert coordinator.store.get_run()["current_phase"] == phase
    finally:
        coordinator.close()

    resumed = make_coordinator(tmp_path)
    try:
        assert resumed.machine.phase == phase
        assert resumed.run_dir == run_dir
    finally:
        resumed.close()


def test_tick_emits_phase_decision_events(tmp_path):
    """每次迁移写一条判定事件，且携带判定输入——离线重放据此重算。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.tick()
        events = [
            e for e in coordinator.store.events() if e["type"] == "phase_decision"
        ]
        assert events
        assert "predicate_inputs" in events[0]["payload"]
    finally:
        coordinator.close()


def test_reconciler_runs_every_tick(tmp_path):
    """每 tick 先校准：上次异常退出的残留须在新任务派发前清理。"""
    coordinator = make_coordinator(tmp_path)
    try:
        calls: list[int] = []
        original = coordinator.reconciler.run

        def _counted():
            calls.append(1)
            return original()

        coordinator.reconciler.run = _counted  # type: ignore[method-assign]
        coordinator.tick()
        coordinator.tick()
        assert len(calls) == 2
    finally:
        coordinator.close()


def test_tick_does_not_raise_on_illegal_transition(tmp_path):
    """非法迁移表现为阻塞结果而非异常，使循环不因单步错误而中断。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.CLOSE
        outcome = coordinator.tick()
        assert outcome.stop_reason in (None, "blocked", "stalled")
    finally:
        coordinator.close()


def test_task_metrics_are_queryable_after_execution(tmp_path):
    """任务指标随任务行存放：后续步骤需按任务读取前序结果。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.tick()
        coordinator.tick()  # env.resolve
        resolve_tasks = [
            row
            for row in coordinator.store.tasks_by_state("succeeded")
            if row["kind"] == "env.resolve"
        ]
        assert resolve_tasks
        metrics = coordinator.store.task_metrics(resolve_tasks[0]["task_id"])
        assert metrics["port"] == 8000
        assert metrics["profiler_enabled"] is True
    finally:
        coordinator.close()


def test_lease_reaping_is_wired_into_reconciler(tmp_path):
    """超时租约由校准环节回收：持有者异常退出后租约不会自行释放。"""
    coordinator = make_coordinator(tmp_path)
    try:
        import datetime as dt

        lease = coordinator.resources.acquire("ghost", ["service"], ttl_sec=60)
        lease.expires_at = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=1)
        report = coordinator.reconciler.run()
        assert lease.lease_id in report.reaped_leases
        assert coordinator.resources.is_available(["service"]) is True
    finally:
        coordinator.close()


@pytest.mark.parametrize("phase", sorted(pm.PHASES))
def test_every_phase_has_a_plan_decision(tmp_path, phase):
    """每个阶段都能被规划（有处理器或明确返回空），新增阶段不会静默无人管。"""
    context = make_plan_context(tmp_path, phase)
    planned = handlers.plan_tasks(context)
    context.store.close()
    assert isinstance(planned, list)


# ---------------------------------------------------------------- 环境事实预检


def test_preflight_check_writes_report_with_real_facts(tmp_path):
    """环境事实由 env.preflight_check 实际查明后落盘。

    模型路径是否存在、工具是否齐备、端口是否可用这三项无法从其他产物推导，而
    PF-2/PF-3/PF-5 门禁依赖它们；没有这一步，真机上预检必然阻塞。
    """
    from msagent.tuner_orchestrator.executors import env
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    resolved = {**RESOLVED, "model_path": str(model_dir), "port": 18991}
    deps = ExecutorDeps(run_dir=run_dir, scripts=FakeScripts())
    task = Task(
        task_id="t1",
        kind="env.preflight_check",
        params={"resolved": resolved, "tools": ["python"]},
    )
    result = env.preflight_check(
        RunnerContext(task=task, run_dir=run_dir, extra={}), deps
    )

    assert result.ok
    assert result.artifacts[0]["path"] == "baseline/preflight_report.json"
    report = json.loads(
        (run_dir / "baseline" / "preflight_report.json").read_text(encoding="utf-8")
    )
    assert report["model_path_exists"] is True
    assert report["port_available"] is True
    assert report["profiler_enabled"] is True


def test_preflight_check_reports_failures_as_success(tmp_path):
    """事实不成立仍按任务成功落盘：该报告是门禁的输入，判断归谓词。"""
    from msagent.tuner_orchestrator.executors import env
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    resolved = {**RESOLVED, "model_path": str(tmp_path / "缺失"), "port": 18992}
    deps = ExecutorDeps(run_dir=run_dir, scripts=FakeScripts())
    task = Task(
        task_id="t1",
        kind="env.preflight_check",
        params={"resolved": resolved, "tools": ["绝对不存在的工具"]},
    )
    result = env.preflight_check(
        RunnerContext(task=task, run_dir=run_dir, extra={}), deps
    )
    assert result.ok, "检查本身做成了，故任务成功"
    assert result.metrics["model_path_exists"] is False
    assert result.metrics["tools_available"] is False
    assert result.metrics["tools_missing"] == ["绝对不存在的工具"]


def test_preflight_check_detects_occupied_port(tmp_path):
    """端口占用以实际绑定判断：端口可能被其他用户的进程占用，进程表不一定可见。"""
    import socket

    from msagent.tuner_orchestrator.executors import env
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as held:
        held.bind(("127.0.0.1", 0))
        held.listen(1)
        port = held.getsockname()[1]
        task = Task(
            task_id="t1",
            kind="env.preflight_check",
            params={"resolved": {**RESOLVED, "port": port}, "tools": []},
        )
        result = env.preflight_check(
            RunnerContext(task=task, run_dir=run_dir, extra={}),
            ExecutorDeps(run_dir=run_dir, scripts=FakeScripts()),
        )
    assert result.metrics["port_available"] is False


def test_preflight_stays_before_checks_are_done(tmp_path):
    """环境事实尚未查明时停留本阶段，不判阻塞。

    BLOCKED 的含义是"需人工介入"，不是"还没做完"；混淆会使刚进入阶段、任务
    尚未派出就被判阻塞。
    """
    from msagent.tuner_orchestrator.phases.predicates import decide_next_phase

    assert decide_next_phase({"phase": pm.PREFLIGHT, "round_no": 1}) is None
    assert (
        decide_next_phase(
            {"phase": pm.PREFLIGHT, "round_no": 1, "resolved_present": True}
        )
        is None
    ), "已解析但尚未核对环境时同样停留"


def test_preflight_blocks_after_checks_fail(tmp_path):
    """环境事实已查明且不通过时才判阻塞，并列出未过的门禁编号。"""
    from msagent.tuner_orchestrator.phases.predicates import decide_next_phase

    decision = decide_next_phase(
        {
            "phase": pm.PREFLIGHT,
            "round_no": 1,
            "resolved_present": True,
            "resolved_has_serve_command": True,
            "preflight_checked": True,
            "aisbench_env_ok": True,
            "dataset_present": True,
            "model_path_exists": False,
            "tools_available": True,
            "port_available": True,
            "resolved_npu_devices": "0,1",
            "profiler_enabled": True,
        }
    )
    assert decision is not None
    assert decision.blocked_reason == "BLOCKED_ENV"
    assert "PF-2" in decision.detail


def test_loop_reaches_baseline_without_injected_facts(tmp_path):
    """不注入任何谓词覆盖项，循环也能靠实际查到的环境事实走到基线阶段。

    这是真机可跑通的最小证明：三项环境事实全部由 env.preflight_check 查明。
    """
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    resolved = {
        **RESOLVED,
        "model_path": str(model_dir),
        "port": 18993,
        "aisbench_args": {**RESOLVED["aisbench_args"], "port": 18993},
    }
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=FakeScripts({"resolve_e2e_config.py": resolve_behavior(resolved)}),
        services=FakeService(run_dir=run_dir),
        http_post=lambda url, timeout: 200,
    )
    dataset = tmp_path / "golden.jsonl"
    dataset.write_text('{"prompt": "hi"}\n', encoding="utf-8")
    coordinator = Coordinator(
        run_dir,
        "tuner-demo",
        params={
            "intent": INTENT,
            "intent_mode": "full_loop",
            "tools": ["python"],
            "custom_dataset_path": str(dataset),
            "health_timeout_sec": 0.01,
        },
        deps=deps,
    )
    try:
        coordinator.run(max_ticks=6)
        transitions = [(h["from"], h["to"]) for h in coordinator.machine.state.history]
        assert (pm.PREFLIGHT, pm.BASELINE) in transitions
        assert (run_dir / "baseline" / "preflight_report.json").is_file()
    finally:
        coordinator.close()


def test_preflight_check_reads_resolved_from_disk(tmp_path):
    """未传入已解析配置时从 baseline/resolved.json 读取，不要求调用方重复携带。"""
    from msagent.tuner_orchestrator.executors import env
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "baseline").mkdir(parents=True)
    (run_dir / "baseline" / "resolved.json").write_text(
        json.dumps({**RESOLVED, "port": 18994}, ensure_ascii=False), encoding="utf-8"
    )
    task = Task(task_id="t1", kind="env.preflight_check", params={"tools": []})
    result = env.preflight_check(
        RunnerContext(task=task, run_dir=run_dir, extra={}),
        ExecutorDeps(run_dir=run_dir, scripts=FakeScripts()),
    )
    assert result.ok and result.metrics["port"] == 18994


def test_preflight_check_fails_without_resolved(tmp_path):
    """配置既未传入也读不到时判契约失败，不以空配置继续核对。"""
    from msagent.tuner_orchestrator.executors import env
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    task = Task(task_id="t1", kind="env.preflight_check", params={})
    result = env.preflight_check(
        RunnerContext(task=task, run_dir=run_dir, extra={}),
        ExecutorDeps(run_dir=run_dir, scripts=FakeScripts()),
    )
    assert result.status == "failed" and result.error_class == "contract_violation"


# --------------------------------------------------------------- 交接回传契约


def _write_tuning_result(
    run_dir: Path, round_no: int = 1, *, threshold_pct: float = 5.0, **overrides: Any
) -> Path:
    """入：``run_dir`` run 目录、``round_no`` 轮号、``threshold_pct`` 门槛值
    （写进 resolved.json 与九字段契约，OT-7 撤门后已无判定方、纯落盘形态）、
    ``overrides`` 覆盖字段。出：写入的 ``tuning_result.json`` 路径（同时落一份
    comparison.md）。

    夹具按**真实落盘形态**构造：comparison.md 真实存在且非空，路径相对 run 目录。
    此前两次缺陷都源于夹具与真实形态不符，故此处不省略伴生文件。

    OT-7 净收益门已裁撤（10-29 用户）：大小区间不再过机器门槛，需要拒的用例
    显式给 ``critic_verdict="reject"``；``op_speedup_pct``/``gain_threshold_pct``
    照写（九字段契约与审计）。正负号路由（10-30 复装）判 ``op_speedup_pct``
    正负：≤0 的收口被谓词拦转次候选，要走到 REDEPLOY 的用例给正值。
    """
    tuning_dir = run_dir / f"round-{round_no}" / "tuning" / "demo_op"
    tuning_dir.mkdir(parents=True, exist_ok=True)
    (tuning_dir / "comparison.md").write_text("# delta\n", encoding="utf-8")
    baseline_dir = run_dir / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    (baseline_dir / "resolved.json").write_text(
        json.dumps({"tuning": {"op_gain_threshold_pct": threshold_pct}}),
        encoding="utf-8",
    )
    payload: dict[str, Any] = {
        "round": round_no,
        "op": "demo_op",
        "converged": True,
        "build_failed": False,
        "precision_pass": True,
        "declared_negative": False,
        "op_speedup_pct": 12.0,
        "gain_threshold_pct": threshold_pct,
        "critic_verdict": "approve",
        "comparison": f"round-{round_no}/tuning/demo_op/comparison.md",
    }
    payload.update(overrides)
    path = run_dir / f"round-{round_no}" / "tuning" / "tuning_result.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _write_critic(
    run_dir: Path,
    round_no: int = 1,
    *,
    op: str = "demo_op",
    verdict: str = "approve",
    edit_round: int | None = 1,
    rationale: str = "ok",
) -> Path:
    """入：``run_dir`` run 目录、``round_no`` 轮号、``op`` 算子名、``verdict``
    审查结论、``edit_round`` 键控轮（None＝不写该键，模拟无键控信息的旧件）、
    ``rationale`` 审查理由。出：写入的 ``critic.json`` 路径。

    真实形态＝critic 执行器落盘（覆盖写、verdict/rationale 全文、edit_round 键控）。
    第六案判据面归一（11-02）后 OT-8 只认这份键控版——tuning_result 里自写的
    critic_verdict 只落 declared_critic_verdict 留档、不顶门；要走到 REDEPLOY
    的用例须摆本件。
    """
    critic_dir = run_dir / f"round-{round_no}" / "tuning" / op
    critic_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"verdict": verdict, "rationale": rationale}
    if edit_round is not None:
        payload["edit_round"] = edit_round
    path = critic_dir / "critic.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _write_perf_stamp(
    run_dir: Path,
    round_no: int = 1,
    *,
    op: str = "demo_op",
    edit_round: int = 1,
    speedup_pct: float = 1.0,
) -> Path:
    """入：``run_dir`` run 目录、``round_no`` 轮号、``op`` 算子名、``edit_round``
    编辑轮、``speedup_pct`` 落章速度。出：写入的 ``perf.json`` 路径。

    收口侧守卫（11-04 批）后，烧候选（REJECT_CRITIC/REJECT_NON_POSITIVE）的
    判卷路径先过机器核账——``perf_measured``＝判卷背书读数有**同指纹**机器
    perf 章（freeze 的对账口径：``measured_diff_sha256`` 对上当前编辑指纹）。
    夹具按真实落盘形态造齐三章：patch.diff（指纹之源）＋edit.json＋perf.json
    抄同一指纹——真实测量链（run_test 落盘时抄当时指纹）的等价现场。要走到
    烧路径的收口用例必须带章（「测过且否决」才有资格烧）；无章收口走扣压
    （closure_withholds 的 C 面）。
    """
    round_dir = run_dir / f"round-{round_no}" / "tuning" / op / "rounds" / str(edit_round)
    round_dir.mkdir(parents=True, exist_ok=True)
    diff = "--- a/src/demo.py\n+++ b/src/demo.py\n@@\n"
    (round_dir / "patch.diff").write_text(diff, encoding="utf-8")
    (round_dir / "edit.json").write_text("{}", encoding="utf-8")
    fingerprint = om.edit_fingerprint(diff)
    path = round_dir / "perf.json"
    path.write_text(
        json.dumps({"measured_diff_sha256": fingerprint, "speedup_pct": speedup_pct}),
        encoding="utf-8",
    )
    return path


def _write_hotspots(
    run_dir: Path, round_no: int = 1, candidates: list[dict[str, Any]] | None = None
) -> Path:
    """入：``run_dir`` run 目录、``round_no`` 轮号、``candidates`` 候选池条目。
    出：写入的 ``hotspots.json`` 路径。

    缺省条目按真实落盘形状构造：一个 selected（已定位，带 shape）加一个
    pending（locate 补过 source_path）——#32 的结转要验的正是这两个身份的
    去向。schema 要求 selected 的 source/dsl 单值、shape 清单非空。
    """
    if candidates is None:
        candidates = [
            {
                "op": "demo_op",
                "source": "vllm-ascend",
                "dsl": "triton",
                "status": "selected",
                "score_pct": 13.3,
                "source_path": "/src/demo.py",
                "shapes_topn": [["8,157", "int64"]],
            },
            {
                "op": "other_op",
                "source": "vllm-ascend",
                "status": "pending",
                "score_pct": 9.1,
                "source_path": "/src/other.py",
                "shapes_topn": [["4,64", "int32"]],
            },
        ]
    path = run_dir / f"round-{round_no}" / "hotspots.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"round": round_no, "non_operator": False, "candidates": candidates},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def _write_redeploy_result(run_dir: Path, round_no: int = 1, **overrides: Any) -> Path:
    """入：``run_dir`` run 目录、``round_no`` 轮号、``overrides`` 覆盖字段。
    出：写入的 ``redeploy_result.json`` 路径（同时落一份 redeploy.log）。
    """
    round_dir = run_dir / f"round-{round_no}"
    round_dir.mkdir(parents=True, exist_ok=True)
    (round_dir / "redeploy.log").write_text("diff & verify\n", encoding="utf-8")
    payload: dict[str, Any] = {
        "round": round_no,
        "applied": True,
        "effective_verified": True,
        "source": "vllm-ascend",
        "rollback_path": "git checkout -- vllm_ascend/ops/triton/bincount.py",
        "repo": "/vllm-workspace/vllm-ascend",
        "commit": "c1",
        "verification": {
            "binary_mtime_ok": True,
            "maps_path_ok": True,
            "no_jit_fallback": True,
        },
    }
    payload.update(overrides)
    path = round_dir / "redeploy_result.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_operator_tuning_handoff_waits_without_result(tmp_path):
    """混合通道停泊说破子机器此刻在等什么，而非总给终局契约。

    契约摆在交接那一刻的输出里，这条原则不变；变的是给**哪份**契约。机器
    还停在 OP_BASELINE（连 plan 都没有）时，真实等待是基准命令的提案——
    此时打印 tuning_result 九字段等于把现场指向一个要靠整段调优才能填的
    产物（#48，真机 1.95 serial 21 停泊即此形）。终局契约在子机器走到
    ACCEPT/REJECT 的停泊里仍然给出（单源渲染自 handoff.required_fields）。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        outcome = coordinator.run(max_ticks=2)
        assert outcome.stop_reason == "handoff"
        assert "op.plan" in outcome.detail
        assert "benchmark_command" in outcome.detail
        assert "tuning_result" not in outcome.detail
    finally:
        coordinator.close()


def test_operator_tuning_handoff_advances_on_valid_result(tmp_path):
    """调优结论合规即放行到回灌阶段——交接出去的 run 回得来。

    此前 OT 组门禁的输入没有任何产出方，``op_converged`` 恒假，该阶段永远停在
    "子状态机仍在迭代"。OT-7 净收益门已裁撤（10-29 用户）：放行只看 OT-6/OT-8，
    收益不再过机器门槛。第六案判据面归一（11-02）：OT-8 只认 critic.json 键控版
    （审查器落盘），tuning_result 申报值不再顶门——合规＝独立审查真的 approve
    在案。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        _write_tuning_result(coordinator.run_dir)
        _write_critic(coordinator.run_dir)
        outcome = coordinator.run(max_ticks=2)
        assert outcome.phase == pm.REDEPLOY
        assert outcome.stop_reason == "handoff"
    finally:
        coordinator.close()


def test_operator_tuning_declared_verdict_alone_no_longer_gates(tmp_path):
    """第六案回归（真机 27B r002 serial 6，11-02）：tuning_result 自写
    critic_verdict="approve" 曾单方面顶过 OT-8 独立审查门——判据面归一后，
    申报值只落 declared_critic_verdict 留档，无 critic.json 键控版时不再放行：
    与 serial 6 同形（机器审查从未 approve）的收口被拦在 REJECT_CRITIC 转次候选，
    账面如实记 verdict 空、不再冒 accept。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        # tuning_result 缺省自写 critic_verdict="approve"；不摆 critic.json
        _write_tuning_result(coordinator.run_dir)
        # 收口侧守卫（11-04 批）后的处置变迁：declared-only＝审面从未开过
        # （键控版与历史版两键合缺）＝未受审——不再照烧转次候选，改扣压留
        # OPERATOR_TUNING（反馈环重调 agent 把审面真开）；第六案防回归点
        # 不变：申报永远不顶门，两路都不进 REDEPLOY
        outcome = coordinator.run(max_ticks=2)
        assert outcome.phase == pm.OPERATOR_TUNING
        assert outcome.stop_reason == "handoff"
        events = coordinator.store.events(event_type="closure_withheld")
        assert events, "扣压须留痕：离线复算分得清「轮次没走完」与「收口被扣」"
    finally:
        coordinator.close()


def test_operator_tuning_critic_keys_pass_whitelist_into_freeze(tmp_path):
    """第六案接线钉：键控版与历史事实键经 _OP_PLANNER_KEYS 并进阶段级冻结输入
    ——此前只有 present 别名在白名单、verdict 不在（漏接线），OT-8 自建成读的
    一直是申报面。并键后 OT-8 的事实源与子状态机同源（critic.json 键控版）；
    critic_latest_verdict 非键控、翻轮后收口形态下仍在（保底窗 D'-扩吃它）。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        _write_tuning_result(coordinator.run_dir)
        _write_critic(coordinator.run_dir)  # edit_round=1＝当前子状态轮 → 键控在
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        assert inputs["critic_verdict"] == "approve"
        assert inputs["critic_latest_verdict"] == "approve"
        assert inputs["declared_critic_verdict"] == "approve"
        # 翻轮后收口形态（serial 6 实锤）：critic.json 是旧轮 redirect、
        # 键控缺席——latest 仍在，门读不到键控版
        _write_critic(coordinator.run_dir, verdict="redirect", edit_round=2)
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        assert inputs.get("critic_verdict") is None
        assert inputs["critic_latest_verdict"] == "redirect"
        assert inputs["declared_critic_verdict"] == "approve"
    finally:
        coordinator.close()


def test_freeze_carries_dual_layer_cursor_identity(tmp_path):
    """S4a-8 分层键进冻结输入：``outer``/``inner`` 与 ``phase``/``round_no``
    同属游标身份面——重放可见性（S4a 期无判定消费；S4b 外层谓词读它们，
    届时词表换名只动 model.py 一处的代价在此预付）。四形态各咬一口：
    PRELUDE 内层/KERNEL 内层/域外层直驻/BLOCKED。"""
    coordinator = make_coordinator(tmp_path)
    try:
        for phase in (
            pm.PROFILE,
            pm.OPERATOR_TUNING,
            pm.DOMAIN_HYPERPARAM,
            pm.BLOCKED,
        ):
            inputs = coordinator._freeze(phase, 1)  # noqa: SLF001
            assert inputs["phase"] == phase
            assert inputs["outer"] == pm.outer_of(phase), phase
            assert inputs["inner"] == pm.inner_of(phase), phase
    finally:
        coordinator.close()


def test_closure_withhold_keys_pass_whitelist_into_freeze(tmp_path):
    """收口扣押面接线钉（11-04 批）：三键经 _OP_PLANNER_KEYS 并进阶段级冻结
    输入——不进白名单＝谓词只看得到 None＝三门恒放行（冻结侧算得出、派发
    侧用不上，:135 基线锚点键同一条死法）。``op_unresolved_contracts`` 由
    _op_facts 查 task_done 事件流落（B 面：契约拒后无同 kind 成功）；带欠
    账的收口判卷会被扣下——closure_withheld 审计事件同步留痕（键控签名
    去重，同一轮同形态一次）。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        _write_tuning_result(coordinator.run_dir)
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        # 三键都在白名单（缺一＝扣压门读到 None＝恒放行）。perf_measured 是
        # 条件键：freeze 侧有同章 perf 记录才落（无章＝不设键＝「该编辑
        # 未被测过」的留档语义），谓词 get 对「不在」与 None 同判
        assert "perf_measured" not in inputs  # 无章现场不落键
        assert "op_negative_result" in inputs
        assert inputs["op_negative_result"] is False
        assert inputs["op_unresolved_contracts"] == ()
        # 补同指纹 perf 章 → 条件键落进冻结输入（有章＝True）
        _write_perf_stamp(coordinator.run_dir)
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        assert inputs["perf_measured"] is True
        # 本轮落一笔契约拒（其后无同 kind 成功）→ 欠账进冻结输入
        coordinator.store.append_event(
            "task_done",
            {
                "task_id": "t-1",
                "kind": "op.edit",
                "status": "failed",
                "error_class": "contract_violation",
            },
            phase=pm.OPERATOR_TUNING,
            round_no=1,
        )
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        assert inputs["op_unresolved_contracts"] == ("op.edit",)
        # 收口产物在盘＋扣压事实在＝留痕。签名按三条布尔拼：形态变一次记
        # 一条（无章→有章→欠账＝三条，各自可辨）；**同一形态不重记**
        coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        events = coordinator.store.events(event_type="closure_withheld")
        assert len(events) == 3
        assert "B" in events[-1]["payload"]["reasons"][0]
        coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        assert (
            len(coordinator.store.events(event_type="closure_withheld")) == 3
        ), "同轮同形态只记一次（键控签名去重）"
    finally:
        coordinator.close()


def _seed_effectiveness_row(
    coordinator: Coordinator,
    task_id: str,
    *,
    state: str = "failed",
    kind: str = "op.perf",
    op: str = "demo_op",
    finished_at: str | None = None,
) -> None:
    """落一笔生效门判负形态的任务行（rebuild 判负的落库形态：metrics 带
    failure_stage=effectiveness、error_class=build_failed、拒文带期望件与
    加载账摘录）。"""
    coordinator.store.insert_task(
        {
            "task_id": task_id,
            "kind": kind,
            "phase": pm.OPERATOR_TUNING,
            "round_no": 1,
            "params": {"op": op, "edit_round": 1},
            "state": "queued",
            "idempotency_key": task_id,
        }
    )
    fields: dict[str, Any] = {
        "state": state,
        "error": (
            "生效门判负：编辑声明的生效件 'op_api/lib/libopapi_nn.so'（check="
            "path_suffix）未在测量进程加载账命中——实际加载账（前 1 条）："
            "/x/opp/vendors/custom_nn_demo/libopapi_nn.so"
        ),
    }
    if state == "failed":
        fields["error_class"] = "build_failed"
    if finished_at is not None:
        fields["finished_at"] = finished_at
    coordinator.store.update_task(task_id, **fields)
    if state == "failed":
        coordinator.store.record_task_metrics(
            task_id, {"measured": False, "failure_stage": "effectiveness"}
        )


def test_effectiveness_facts_pass_into_op_facts_and_clear_on_success(tmp_path):
    """生效门批件接线钉：判负任务行 → _op_facts 落 effectiveness_failed/
    detail——子状态机 _candidate_edit 据它直出 REJECT_ENV_OR_BUILD（不经白
    名单：_advance_op_state 吃 _op_facts 原样输出）。同 kind 后续成功行清账
    ——修环境重测过的编辑不背旧账，没病不占冻结面。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        _seed_effectiveness_row(coordinator, "eff-fail")
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["effectiveness_failed"] is True
        assert "libopapi_nn.so" in facts["effectiveness_detail"]
        # 同 kind 重测成功＝账清（显式给后到的完成时刻，排序确定性）
        coordinator.store.insert_task(
            {
                "task_id": "eff-ok",
                "kind": "op.perf",
                "phase": pm.OPERATOR_TUNING,
                "round_no": 1,
                "params": {"op": "demo_op", "edit_round": 1},
                "state": "queued",
                "idempotency_key": "eff-ok",
            }
        )
        coordinator.store.update_task(
            "eff-ok", state="succeeded", finished_at="2099-01-01T00:00:00"
        )
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert "effectiveness_failed" not in facts
        assert "effectiveness_detail" not in facts
    finally:
        coordinator.close()


def test_carried_reject_detail_prefers_effectiveness_reject_text(tmp_path):
    """结转注记的生效门优先面：判负拒文（期望件＋加载账摘录＝复活材料全文）
    优先于基准尾行——下一轮归因会话看到的「它为什么躺这儿」先是生效门材料，
    基准侧尾行作后备（没有判负行时行为不变）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        _write_tuning_result(coordinator.run_dir, critic_verdict="reject")
        # 收口侧守卫（11-04 批）：烧路径须给全「已测已审」机器事实
        _write_critic(coordinator.run_dir, verdict="reject")
        _write_perf_stamp(coordinator.run_dir)
        _seed_effectiveness_row(coordinator, "eff-fail")
        # 基线失败行也在（bench detail 有料）——优先级面要拒文压过尾行
        coordinator.store.insert_task(
            {
                "task_id": "bench-fail",
                "kind": "op.baseline",
                "phase": pm.OPERATOR_TUNING,
                "round_no": 1,
                "params": {"op": "demo_op"},
                "state": "queued",
                "idempotency_key": "bench-fail",
            }
        )
        coordinator.store.update_task(
            "bench-fail",
            state="failed",
            error="基准命令四连败：ERROR02007 段错误——修量具或环境",
            error_class="build_failed",
        )
        coordinator.tick()
        assert coordinator.machine.round_no == 2
        carried = json.loads(
            (coordinator.run_dir / "round-2" / "hotspots.json").read_text("utf-8")
        )
        [rejected] = [c for c in carried["candidates"] if c["op"] == "demo_op"]
        assert "生效门判负" in rejected["reject_detail"]
        assert "libopapi_nn.so" in rejected["reject_detail"]
        assert "ERROR02007" not in rejected["reject_detail"]
    finally:
        coordinator.close()


def test_operator_tuning_zero_gain_goes_to_next_candidate(tmp_path):
    """正负号路由：零收益收口不再进 REDEPLOY——「净收益 ≤ 0 本轮不合入、
    记 aborted(candidate)、转次候选、不进入 E2E 复测」。

    零/负收益收口不走大小区间门槛的豁免路，与 REJECT 同构转次候选。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        _write_tuning_result(coordinator.run_dir, op_speedup_pct=0.0)
        # 收口侧守卫：烧路径须给全「已测」机器事实（同指纹 perf 章
        # ——零收益本就是实测数）
        _write_perf_stamp(coordinator.run_dir, speedup_pct=0.0)
        outcome = coordinator.run(max_ticks=3)
        assert outcome.phase == pm.G_PLAN
        assert outcome.stop_reason == "handoff"
    finally:
        coordinator.close()


# ------------------------------------------- 换候选即换轮与对踢熔断


def test_ot_reject_opens_new_round_and_carries_candidates(tmp_path):
    """拒绝回流时换轮，并把候选账本结转进新轮。

    旧 tuning_result 顶着 OT 的门、selected 顶着归因的门时，两个阶段
    每 tick 互踢一次、零任务执行；同一次迁移递增轮号并结转候选池：
    选中者标 exhausted 附拒因，pending 原样照搬（locate 补过的定位结论
    一并带过去，次候选不必重定位），旧轮留档不动。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        _write_tuning_result(coordinator.run_dir, critic_verdict="reject")
        # 收口侧守卫（11-04 批）：烧路径须给全「已测已审」机器事实——键控审面
        # （critic.json；declared 申报不顶 A 面）＋同指纹 perf 章（perf_measured）
        _write_critic(coordinator.run_dir, verdict="reject")
        _write_perf_stamp(coordinator.run_dir)
        coordinator.tick()
        assert coordinator.machine.phase == pm.F_DISTILL
        assert coordinator.machine.round_no == 2
        # 结转后的新轮候选池：选中者已标 exhausted 并附"哪轮、为何"
        carried = json.loads(
            (coordinator.run_dir / "round-2" / "hotspots.json").read_text("utf-8")
        )
        [rejected] = [c for c in carried["candidates"] if c["op"] == "demo_op"]
        assert rejected["status"] == "exhausted"
        assert rejected["rejected_in_round"] == 1
        assert rejected["reject_reason"] == "reject_critic"
        [pending] = [c for c in carried["candidates"] if c["op"] == "other_op"]
        assert pending["status"] == "pending"
        assert pending["source_path"] == "/src/other.py"  # 定位结论随池结转
        assert carried["round"] == 2
        # 旧轮原样留档：结转是抄写不是搬走
        old = json.loads(
            (coordinator.run_dir / "round-1" / "hotspots.json").read_text("utf-8")
        )
        assert old["candidates"][0]["status"] == "selected"
        # 事件留痕：换轮与结转对人工复盘可见
        events = coordinator.store.events(event_type="candidates_carried")
        assert [e["payload"]["to_round"] for e in events] == [2]
        assert events[0]["payload"]["rejected"] == ["demo_op"]
        assert events[0]["payload"]["pending"] == 1
    finally:
        coordinator.close()


def test_carried_pool_does_not_reselect_the_rejected_candidate(tmp_path):
    """换轮后的下一 tick 不再立即 candidate_selected——乒乓的另一半也拆掉。

    新轮的池里没有 selected，G 派生判「仍在归因」停在交接点等会话，
    而不是读旧轮的池门禁全绿立刻回流 OT。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        _write_tuning_result(coordinator.run_dir, critic_verdict="reject")
        # 收口侧守卫：烧路径须给全「已测已审」机器事实——键控审面
        # （critic.json；declared 申报不顶 A 面）＋同指纹 perf 章（perf_measured）
        _write_critic(coordinator.run_dir, verdict="reject")
        _write_perf_stamp(coordinator.run_dir)
        coordinator.tick()  # 拒绝 → 换轮结转
        coordinator.tick()  # F 蒸馏过站转 G 派生
        outcome = coordinator.tick()  # G 判「仍在归因」停交接等会话
        assert coordinator.machine.phase == pm.G_PLAN
        assert coordinator.machine.round_no == 2
        assert outcome.stop_reason == "handoff"
    finally:
        coordinator.close()


def test_all_candidates_rejected_lets_g_plan_report_exhaustion(tmp_path):
    """结转后 pending=0：CANDIDATES_EXHAUSTED 直接交 DECIDE，不起会话等选。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(
            coordinator.run_dir,
            candidates=[
                {
                    "op": "demo_op",
                    "source": "vllm-ascend",
                    "dsl": "triton",
                    "status": "selected",
                    "score_pct": 13.3,
                    "source_path": "/src/demo.py",
                    "shapes_topn": [["8,157", "int64"]],
                }
            ],
        )
        _write_tuning_result(coordinator.run_dir, critic_verdict="reject")
        # 收口侧守卫（11-04 批）：烧路径须给全「已测已审」机器事实——键控审面
        # （critic.json；declared 申报不顶 A 面）＋同指纹 perf 章（perf_measured）
        _write_critic(coordinator.run_dir, verdict="reject")
        _write_perf_stamp(coordinator.run_dir)
        coordinator.tick()  # 拒绝 → 换轮结转（池里只剩 exhausted，pending=0）
        coordinator.tick()  # F 蒸馏过站转 G 派生
        coordinator.tick()  # G 判耗尽 → DECIDE
        assert coordinator.machine.phase == pm.DECIDE
        entry = coordinator.machine.state.history[-1]
        assert entry["reason"] == pm.ExitReason.CANDIDATES_EXHAUSTED
    finally:
        coordinator.close()


def test_non_positive_reject_carries_candidates_too(tmp_path):
    """正负号路由的拒也结转候选账本：REJECT_NON_POSITIVE 不在
    触发元组的话，拒后账本不落新轮，下轮 agent 从头归因可能重选刚被拒的
    候选、再测一轮负收益。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        _write_tuning_result(coordinator.run_dir, op_speedup_pct=-1.713)
        # 收口侧守卫：烧路径须给全「已测」机器事实（同指纹 perf 章
        # ——负收益本就是实测数）
        _write_perf_stamp(coordinator.run_dir, speedup_pct=-1.713)
        coordinator.tick()  # 净收益 ≤ 0 → 拒 → 换轮结转
        assert coordinator.machine.phase == pm.F_DISTILL
        assert coordinator.machine.round_no == 2
        carried = json.loads(
            (coordinator.run_dir / "round-2" / "hotspots.json").read_text("utf-8")
        )
        [rejected] = [c for c in carried["candidates"] if c["op"] == "demo_op"]
        assert rejected["status"] == "exhausted"
        assert rejected["rejected_in_round"] == 1
        assert rejected["reject_reason"] == "reject_non_positive"
        [pending] = [c for c in carried["candidates"] if c["op"] == "other_op"]
        assert pending["status"] == "pending"
    finally:
        coordinator.close()


def test_declared_negative_close_carries_candidates_too(tmp_path):
    """判弃即收口的拒也结转候选账本：REJECT_DECLARED_NEGATIVE 不在
    触发元组的话，⑥e 如实申报负收益被判弃的候选不落新轮，下轮 agent 从头
    归因可能重选刚判弃的候选、再测一轮负收益。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        # ⑥e 如实申报：declared_negative=true、负收益、终稿 converged=true
        # （申报与工作态两个字段各归其位）——子状态机已判弃（REJECT 终态）
        _write_tuning_result(
            coordinator.run_dir, declared_negative=True, op_speedup_pct=-0.034
        )
        state_dir = coordinator.run_dir / "state"
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / "op-r1.json").write_text(
            json.dumps(
                {"op_state": om.REJECT, "edit_round": 1, "profile_retries": 0}
            ),
            encoding="utf-8",
        )
        # 合规交卷已过登记：SUBMIT_RESULT 申报落事件流——present＝写盘∧登记，
        # ⑥e 收口的 _concluded 含登记维度，直写未登记＝仍在迭代不收口
        coordinator.store.append_event(
            "intent_product_submitted",
            {
                "intent_id": "i-r001-0001",
                "artifact_type": "tuning_result",
                "path": "round-1/tuning/tuning_result.json",
                "summary": "负收益如实申报（declared_negative=true）",
            },
            phase=pm.OPERATOR_TUNING,
            round_no=1,
        )
        coordinator.tick()  # 判弃即收口 → 拒 → 换轮结转
        assert coordinator.machine.phase == pm.F_DISTILL
        assert coordinator.machine.round_no == 2
        carried = json.loads(
            (coordinator.run_dir / "round-2" / "hotspots.json").read_text("utf-8")
        )
        [rejected] = [c for c in carried["candidates"] if c["op"] == "demo_op"]
        assert rejected["status"] == "exhausted"
        assert rejected["rejected_in_round"] == 1
        assert rejected["reject_reason"] == "reject_declared_negative"
        [pending] = [c for c in carried["candidates"] if c["op"] == "other_op"]
        assert pending["status"] == "pending"
    finally:
        coordinator.close()


def test_tuning_result_registration_reads_both_faces_and_matches_suffix(tmp_path):
    """写通道登记查询（A 案、serial 5 实锤）：登记唯一完备事实源＝事件流两面
    ——SUBMIT_RESULT 申报（intent_product_submitted）∪ 人工接受
    （artifact_accepted，保人工路径）；路径匹配＝以标准相对路径
    ``round-<轮号>/tuning/tuning_result.json`` 结尾——轮号在标准尾里带着，跨轮
    误认不可能；suffix 对齐容 agent 申报的绝对路径形态、不容「别的文件」。"""
    coordinator = make_coordinator(tmp_path)
    try:
        # 人工接受面单独在场也认：accept_artifacts 落的载荷形（path＋双 sha）
        coordinator.store.append_event(
            "artifact_accepted",
            {
                "path": "round-1/tuning/tuning_result.json",
                "old_sha256": "x",
                "new_sha256": "y",
            },
            phase=pm.OPERATOR_TUNING,
            round_no=1,
        )
        assert coordinator._tuning_result_registered(1) is True  # noqa: SLF001
        # 跨轮不误认：round-1 的登记对不上 round-2 的标准尾
        assert coordinator._tuning_result_registered(2) is False  # noqa: SLF001
        # agent 申报的绝对路径形态也认（尾部对齐容前缀形态）
        coordinator.store.append_event(
            "intent_product_submitted",
            {
                "intent_id": "i-r002-0001",
                "artifact_type": "tuning_result",
                "path": str(
                    coordinator.run_dir / "round-2" / "tuning" / "tuning_result.json"
                ),
                "summary": "绝对路径形态申报",
            },
            phase=pm.OPERATOR_TUNING,
            round_no=2,
        )
        assert coordinator._tuning_result_registered(2) is True  # noqa: SLF001
        # 同轮的别的文件不认：结尾必须落在标准相对路径上
        coordinator.store.append_event(
            "intent_product_submitted",
            {
                "intent_id": "i-r003-0001",
                "artifact_type": "tuning_result",
                "path": "round-3/tuning/other_file.json",
                "summary": "别的文件",
            },
            phase=pm.OPERATOR_TUNING,
            round_no=3,
        )
        assert coordinator._tuning_result_registered(3) is False  # noqa: SLF001
    finally:
        coordinator.close()


# ------------------------------------- ③ 准入禁令（10-30 晚拍板）


def test_critic_reject_archives_rejected_op(tmp_path):
    """拒证随结转落 run 级档案：state/rejected_ops.json 单点累积。

    池条目的拒因会被 agent 重新归因的整池重写覆盖、旧轮留档又是拒绝前的
    selected 形态——跨轮禁令（freeze 据此算 AT-4）只有这份档案可读，
    后拒覆盖前拒（同一候选再拒即更新轮次与拒因）。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        _write_tuning_result(coordinator.run_dir, critic_verdict="reject")
        # 收口侧守卫（11-04 批）：烧路径须给全「已测已审」机器事实——键控审面
        # （critic.json；declared 申报不顶 A 面）＋同指纹 perf 章（perf_measured）
        _write_critic(coordinator.run_dir, verdict="reject")
        _write_perf_stamp(coordinator.run_dir)
        coordinator.tick()  # 拒 → 换轮结转
        archive = json.loads(
            (coordinator.run_dir / "state" / "rejected_ops.json").read_text(
                "utf-8"
            )
        )
        assert archive == {"demo_op": {"round": 1, "reason": "reject_critic"}}
    finally:
        coordinator.close()


def test_readmission_ban_redirects_reselected_candidate(tmp_path):
    """禁令全链：critic 拒后 agent 把刚被拒的候选重新选成 selected →
    freeze 从拒证档案算出 AT-4 不过 → G 派生自环换候选（交接带命中名单），
    不进算子调优——非干涸邻轮重选不再烧一轮。

    池里 demo_op 明明标着 exhausted，agent 整池重写时把它捞回来——单靠
    池条目状态拦不住「重写覆盖」，故禁令判据在档案不在池。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        _write_tuning_result(coordinator.run_dir, critic_verdict="reject")
        # 收口侧守卫（11-04 批）：烧路径须给全「已测已审」机器事实——键控审面
        # （critic.json；declared 申报不顶 A 面）＋同指纹 perf 章（perf_measured）
        _write_critic(coordinator.run_dir, verdict="reject")
        _write_perf_stamp(coordinator.run_dir)
        coordinator.tick()  # 拒 → 换轮结转，demo_op 拒证入档
        assert coordinator.machine.phase == pm.F_DISTILL
        # agent 重新归因后把刚被拒的 demo_op 又选了回来（整池重写）。结转已把
        # round-2/hotspots.json 登记进产物账，合规重写须走登记面（SUBMIT_RESULT
        # 提交即刷新摘要）——盘上直写不刷登记正是 #31 越轨改写门的靶面
        coordinator.artifacts.write_json(
            "round-2/hotspots.json",
            {
                "round": 2,
                "non_operator": False,
                "candidates": [
                    {
                        "op": "demo_op",
                        "source": "vllm-ascend",
                        "dsl": "triton",
                        "status": "selected",
                        "score_pct": 13.3,
                        "source_path": "/src/demo.py",
                        "shapes_topn": [["8,157", "int64"]],
                    },
                    {
                        "op": "other_op",
                        "source": "vllm-ascend",
                        "status": "pending",
                        "score_pct": 9.1,
                        "source_path": "/src/other.py",
                        "shapes_topn": [["4,64", "int32"]],
                    },
                ],
            },
            type_="hotspots",
            round_no=2,
        )
        coordinator.tick()  # F 蒸馏过站转 G 派生
        outcome = coordinator.tick()
        # 禁令命中 → G 派生自环换候选，停回交接等新选择
        assert coordinator.machine.phase == pm.G_PLAN
        assert coordinator.machine.round_no == 2
        assert outcome.transition == "G_PLAN → G_PLAN"
        entry = coordinator.machine.state.history[-1]
        assert entry["reason"] == pm.ExitReason.NEXT_CANDIDATE
        frozen = coordinator._freeze(
            pm.G_PLAN, coordinator.machine.round_no
        )
        assert frozen["readmission_banned"] == ["demo_op"]
        assert frozen["readmission_ok"] is False
    finally:
        coordinator.close()


def test_readmission_env_or_build_rejection_can_be_reselected(tmp_path):
    """例外拒因全链：env_or_build 拒的是现场（环境/工程），现场修好后该候选
    该能复活——重选后 AT-4 放行，照常进算子调优。拒因在案机器可判。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        _write_tuning_result(coordinator.run_dir, build_failed=True)
        coordinator.tick()  # 环境拒 → 换轮结转，拒证入档
        archive = json.loads(
            (coordinator.run_dir / "state" / "rejected_ops.json").read_text(
                "utf-8"
            )
        )
        assert archive == {
            "demo_op": {"round": 1, "reason": "reject_env_or_build"}
        }
        # 现场修好后的正当复活：agent 重选 demo_op（重写走登记面，同上）
        coordinator.artifacts.write_json(
            "round-2/hotspots.json",
            {
                "round": 2,
                "non_operator": False,
                "candidates": [
                    {
                        "op": "demo_op",
                        "source": "vllm-ascend",
                        "dsl": "triton",
                        "status": "selected",
                        "score_pct": 13.3,
                        "source_path": "/src/demo.py",
                        "shapes_topn": [["8,157", "int64"]],
                    },
                    {
                        "op": "other_op",
                        "source": "vllm-ascend",
                        "status": "pending",
                        "score_pct": 9.1,
                        "source_path": "/src/other.py",
                        "shapes_topn": [["4,64", "int32"]],
                    },
                ],
            },
            type_="hotspots",
            round_no=2,
        )
        coordinator.tick()  # F 蒸馏过站转 G 派生
        outcome = coordinator.tick()  # 豁免拒因：重选放行 → 算子调优
        assert coordinator.machine.phase == pm.OPERATOR_TUNING
        assert coordinator.machine.round_no == 2
        assert outcome.transition == "G_PLAN → OPERATOR_TUNING"
    finally:
        coordinator.close()


# ------------------------------------- 2a 杠下不丢档


def _below_threshold_decision() -> pm.Decision:
    """出：会话申报的杠下拒形态判定——predicates 不产此 reason，
    它是 OT 会话「收益不达杠」的申报出口。"""
    return pm.Decision(
        target=pm.F_DISTILL,
        reason=pm.ExitReason.REJECT_BELOW_THRESHOLD,
        detail="实测收益低于门槛，转次候选",
    )


def _write_under_threshold_reading(
    run_dir: Path, op: str, edit_round: int = 2, speedup_pct: float = 10.318
) -> None:
    """落一笔杠下读数（``rounds/<i>/perf.json``，OT-6 同款 speedup 口径）
    与同子轮的 patch——serial 28 误杀案的读数形状（+10.318% vs 旧基线）。"""
    rounds_dir = run_dir / "round-1" / "tuning" / op / "rounds" / str(edit_round)
    rounds_dir.mkdir(parents=True, exist_ok=True)
    (rounds_dir / "perf.json").write_text(
        json.dumps(
            {
                "measured": True,
                "speedup_pct": speedup_pct,
                "baseline_us": 630.674,
                "after_us": 565.601,
            }
        ),
        encoding="utf-8",
    )
    (rounds_dir / "patch.diff").write_text(
        "diff --git a/demo.py b/demo.py\n", encoding="utf-8"
    )


def test_below_threshold_reject_demotes_with_reading_and_patch(tmp_path):
    """杠下降级＝不丢档：结转条目标 ``under_threshold``（非判死类 exhausted）
    且带 ``reject_facts``——杀它的那笔读数（OT-6 同款口径）与 patch 定位随
    条目留档，下一轮归因会话不必翻轮目录做考古。pending 照搬（#32）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        _write_under_threshold_reading(coordinator.run_dir, "demo_op")
        coordinator._apply_decision(  # noqa: SLF001
            TickOutcome(phase=pm.OPERATOR_TUNING, round_no=1),
            _below_threshold_decision(),
            pm.OPERATOR_TUNING,
        )
        carried = json.loads(
            (coordinator.run_dir / "round-2" / "hotspots.json").read_text(
                encoding="utf-8"
            )
        )
        entry = next(c for c in carried["candidates"] if c["op"] == "demo_op")
        assert entry["status"] == "under_threshold"
        assert entry["rejected_in_round"] == 1
        assert entry["reject_reason"] == "reject_below_threshold"
        assert entry["reject_facts"] == {
            "speedup_pct": 10.318,
            "baseline_us": 630.674,
            "after_us": 565.601,
            "edit_round": 2,
            "patch": "round-1/tuning/demo_op/rounds/2/patch.diff",
        }
        pending = next(c for c in carried["candidates"] if c["op"] == "other_op")
        assert pending["status"] == "pending"
        # 降级名单随事件分记：离线复算分得清「谁还留着复活面」
        carried_events = [
            e for e in coordinator.store.events() if e["type"] == "candidates_carried"
        ]
        assert carried_events[-1]["payload"]["under_threshold"] == ["demo_op"]
    finally:
        coordinator.close()


def test_under_threshold_facts_take_the_numeric_latest_round(tmp_path):
    """末笔判定按数值序：``rounds/10`` 不得被字典序压到 ``rounds/2`` 前
    （≥10 个编辑子轮的真机盘面形态，末笔取错＝归档读数对不上杀它的那笔）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _write_under_threshold_reading(coordinator.run_dir, "demo_op", edit_round=2)
        _write_under_threshold_reading(
            coordinator.run_dir, "demo_op", edit_round=10, speedup_pct=9.9
        )
        facts = coordinator._under_threshold_facts(1, "demo_op")  # noqa: SLF001
        assert facts["edit_round"] == 10
        assert facts["speedup_pct"] == 9.9
        assert facts["patch"] == "round-1/tuning/demo_op/rounds/10/patch.diff"
    finally:
        coordinator.close()


def test_below_threshold_reject_without_reading_still_demotes(tmp_path):
    """读数件缺失（异常盘面）时降级照做：状态与拒因先落，``reject_facts``
    空缺不阻塞结转——复活素材退到轮目录原档（``edit_round`` 兜底对账）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        coordinator._apply_decision(  # noqa: SLF001
            TickOutcome(phase=pm.OPERATOR_TUNING, round_no=1),
            _below_threshold_decision(),
            pm.OPERATOR_TUNING,
        )
        carried = json.loads(
            (coordinator.run_dir / "round-2" / "hotspots.json").read_text(
                encoding="utf-8"
            )
        )
        entry = next(c for c in carried["candidates"] if c["op"] == "demo_op")
        assert entry["status"] == "under_threshold"
        assert "reject_facts" not in entry
    finally:
        coordinator.close()


def test_below_threshold_archive_keeps_reading_facts(tmp_path):
    """杠下拒证入档案且带复活素材：池条目会被 agent 整池重写覆盖，跨轮存续
    面是 state/rejected_ops.json——读面（AT-4）只读 reason，多出的
    ``reject_facts`` 不干扰禁令计算。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        _write_under_threshold_reading(coordinator.run_dir, "demo_op")
        coordinator._apply_decision(  # noqa: SLF001
            TickOutcome(phase=pm.OPERATOR_TUNING, round_no=1),
            _below_threshold_decision(),
            pm.OPERATOR_TUNING,
        )
        archive = json.loads(
            (coordinator.run_dir / "state" / "rejected_ops.json").read_text(
                encoding="utf-8"
            )
        )
        assert archive == {
            "demo_op": {
                "round": 1,
                "reason": "reject_below_threshold",
                "reject_facts": {
                    "speedup_pct": 10.318,
                    "baseline_us": 630.674,
                    "after_us": 565.601,
                    "edit_round": 2,
                    "patch": "round-1/tuning/demo_op/rounds/2/patch.diff",
                },
            }
        }
    finally:
        coordinator.close()


def test_below_threshold_reject_can_be_reselected(tmp_path):
    """杠下复活全链：AT-4 读面豁免 below_threshold——重选不判
    NEXT_CANDIDATE，照常进算子调优（与 env_or_build 例外同格；critic/
    non_positive 判死类仍禁，见禁令用例）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        _write_under_threshold_reading(coordinator.run_dir, "demo_op")
        coordinator._apply_decision(  # noqa: SLF001
            TickOutcome(phase=pm.OPERATOR_TUNING, round_no=1),
            _below_threshold_decision(),
            pm.OPERATOR_TUNING,
        )
        assert coordinator.machine.phase == pm.F_DISTILL
        # 基线漂移后的正当复活：agent 重新归因把刚杠下的 demo_op 又选了
        # 回来（整池重写走登记面）
        coordinator.artifacts.write_json(
            "round-2/hotspots.json",
            {
                "round": 2,
                "non_operator": False,
                "candidates": [
                    {
                        "op": "demo_op",
                        "source": "vllm-ascend",
                        "dsl": "triton",
                        "status": "selected",
                        "score_pct": 13.3,
                        "source_path": "/src/demo.py",
                        "shapes_topn": [["8,157", "int64"]],
                    },
                    {
                        "op": "other_op",
                        "source": "vllm-ascend",
                        "status": "pending",
                        "score_pct": 9.1,
                        "source_path": "/src/other.py",
                        "shapes_topn": [["4,64", "int32"]],
                    },
                ],
            },
            type_="hotspots",
            round_no=2,
        )
        coordinator.tick()  # F 蒸馏过站转 G 派生
        outcome = coordinator.tick()  # 豁免拒因：重选放行 → 算子调优
        assert coordinator.machine.phase == pm.OPERATOR_TUNING
        assert coordinator.machine.round_no == 2
        assert outcome.transition == "G_PLAN → OPERATOR_TUNING"
    finally:
        coordinator.close()


def test_critic_reject_still_burns_when_below_threshold_exempt(tmp_path):
    """豁免面不外溢：同池里杠下候选降级可复活，critic 否决的照旧 exhausted
    ＋禁令——两类拒因的处置分开。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(coordinator.run_dir)
        _write_tuning_result(coordinator.run_dir, critic_verdict="reject")
        # 收口侧守卫（11-04 批）：烧路径须给全「已测已审」机器事实——键控审面
        # （critic.json；declared 申报不顶 A 面）＋同指纹 perf 章（perf_measured）
        _write_critic(coordinator.run_dir, verdict="reject")
        _write_perf_stamp(coordinator.run_dir)
        coordinator.tick()  # critic 拒 → 换轮结转，判死类档案在案
        archive = json.loads(
            (coordinator.run_dir / "state" / "rejected_ops.json").read_text(
                encoding="utf-8"
            )
        )
        assert archive["demo_op"]["reason"] == "reject_critic"
        carried = json.loads(
            (coordinator.run_dir / "round-2" / "hotspots.json").read_text(
                encoding="utf-8"
            )
        )
        entry = next(c for c in carried["candidates"] if c["op"] == "demo_op")
        assert entry["status"] == "exhausted"
        # critic 拒因不在豁免面：重选照判 NEXT_CANDIDATE（禁令读档案）
        coordinator.artifacts.write_json(
            "round-2/hotspots.json",
            {
                "round": 2,
                "non_operator": False,
                "candidates": [
                    {
                        "op": "demo_op",
                        "source": "vllm-ascend",
                        "dsl": "triton",
                        "status": "selected",
                        "score_pct": 13.3,
                        "source_path": "/src/demo.py",
                        "shapes_topn": [["8,157", "int64"]],
                    },
                ],
            },
            type_="hotspots",
            round_no=2,
        )
        coordinator.tick()  # F 蒸馏过站转 G 派生
        outcome = coordinator.tick()  # critic 判死不在豁免面：禁令照判
        assert coordinator.machine.phase == pm.G_PLAN
        assert outcome.transition == "G_PLAN → G_PLAN"
    finally:
        coordinator.close()


def test_decide_freeze_injects_exhausted_entry(tmp_path):
    """池耗尽入口从机器迁移历史注入 DECIDE 冻结面：弃选链不落 round-N.json，
    判定库无法从产物推导——运行期事实只能走 freeze 通道（候选池耗尽＝整体停）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(
            coordinator.run_dir,
            candidates=[
                {
                    "op": "demo_op",
                    "source": "vllm-ascend",
                    "dsl": "triton",
                    "status": "selected",
                    "score_pct": 13.3,
                    "source_path": "/src/demo.py",
                    "shapes_topn": [["8,157", "int64"]],
                }
            ],
        )
        _write_tuning_result(coordinator.run_dir, critic_verdict="reject")
        # 收口侧守卫（11-04 批）：烧路径须给全「已测已审」机器事实——键控审面
        # （critic.json；declared 申报不顶 A 面）＋同指纹 perf 章（perf_measured）
        _write_critic(coordinator.run_dir, verdict="reject")
        _write_perf_stamp(coordinator.run_dir)
        coordinator.tick()  # 拒 → 换轮结转，池里只剩 exhausted（pending=0）
        coordinator.tick()  # F 蒸馏过站转 G 派生
        coordinator.tick()  # G 判耗尽 → DECIDE
        assert coordinator.machine.phase == pm.DECIDE
        frozen = coordinator._freeze(pm.DECIDE, coordinator.machine.round_no)
        assert frozen["exhausted_entry"] is True
        # 正常 E2E 入口对照：measured 迁入不为真，判定照旧走产物侧判据
        coordinator.machine.state.history.append(
            {"from": pm.E2E_VALIDATE, "to": pm.DECIDE, "reason": pm.ExitReason.MEASURED}
        )
        frozen = coordinator._freeze(pm.DECIDE, coordinator.machine.round_no)
        assert frozen["exhausted_entry"] is False
    finally:
        coordinator.close()


def test_exhausted_entry_stops_the_run_cleanly(tmp_path):
    """池干 → DECIDE 判 stop_exhausted → CLOSE 正常收工。

    全弃选扫描＝零 E2E 轮＝零 round-N.json：若无耗尽入口，done 空只能
    blocked 误报「无任何已完成复测的轮」；整体停、stop_reason 落档，
    外层重新起 run。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _write_hotspots(
            coordinator.run_dir,
            candidates=[
                {
                    "op": "demo_op",
                    "source": "vllm-ascend",
                    "dsl": "triton",
                    "status": "selected",
                    "score_pct": 13.3,
                    "source_path": "/src/demo.py",
                    "shapes_topn": [["8,157", "int64"]],
                }
            ],
        )
        _write_tuning_result(coordinator.run_dir, critic_verdict="reject")
        # 收口侧守卫（11-04 批）：烧路径须给全「已测已审」机器事实——键控审面
        # （critic.json；declared 申报不顶 A 面）＋同指纹 perf 章（perf_measured）
        _write_critic(coordinator.run_dir, verdict="reject")
        _write_perf_stamp(coordinator.run_dir)
        coordinator.tick()  # 拒 → 换轮结转，pending=0
        coordinator.tick()  # F 蒸馏过站转 G 派生
        coordinator.tick()  # G 判耗尽 → DECIDE
        assert coordinator.machine.phase == pm.DECIDE
        # 判定库要对比锚点：干涸停也走基线完整性检查
        (coordinator.run_dir / "baseline").mkdir(exist_ok=True)
        (coordinator.run_dir / "baseline" / "baseline.json").write_text(
            json.dumps({"throughput_median": 100.0, "bench_lock": {"seed": 0}}),
            encoding="utf-8",
        )
        for _ in range(3):
            if coordinator.machine.phase == pm.CLOSE:
                break
            coordinator.tick()
        assert coordinator.machine.phase == pm.CLOSE
        assert coordinator.machine.state.stop_reason == pm.ExitReason.STOP_EXHAUSTED
    finally:
        coordinator.close()


def _seed_decide_on_one_done_round(coordinator: Coordinator) -> None:
    """入：``coordinator`` 协调器。出：无（置 DECIDE 并落收口锚盘面）。

    stop_max_rounds 收口锚（0.5B 案）的盘面：一件 baseline、一轮已回填 keep 的
    round-1.json。action 已回填＝历史轮，round_directive 为 None，不经
    keep.execute 直接路由 CLOSE——锚的是收口分支本身，不掺树转正的变量。
    """
    run_dir = coordinator.run_dir
    (run_dir / "baseline").mkdir(parents=True, exist_ok=True)
    (run_dir / "baseline" / "baseline.json").write_text(
        json.dumps({"throughput_median": 100.0, "bench_lock": {"seed": 0}}),
        encoding="utf-8",
    )
    (run_dir / "round-1").mkdir(parents=True, exist_ok=True)
    (run_dir / "round-1" / "round-1.json").write_text(
        json.dumps(
            {
                "round": 1,
                "status": "active",
                "action": "keep",
                "candidates_remaining": 2,
                "e2e": {
                    "throughput_median": 101.0,
                    "gain_vs_baseline_pct": 1.0,
                    "gain_vs_last_effective_pct": 1.0,
                    "precision_pass": True,
                    "service_stable": True,
                    "comparable": True,
                },
            }
        ),
        encoding="utf-8",
    )
    coordinator.machine.state.phase = pm.DECIDE


def test_stop_max_rounds_close_writes_final_report_and_stops_service(tmp_path):
    """stop_max_rounds 收口（0.5B 案为锚）：CLOSE 当刻终报落盘＋停服走通。

    修前断链两处：CLOSE 分支只置位即返回，而终报是死条目（report.final 有目录
    有执行器、无角色承接 CLOSE，无人能提案）——收口后协调器零事件、终报从未
    生成、服务占着共享集群的卡直到人工发现。修后终报由收口代码内联拼装（纯
    计算零 LLM）、停服随收口同步（run_stopped / service_released 落账）。
    """
    service = FakeService(run_dir=tmp_path / "tuner-demo")
    coordinator = make_coordinator(tmp_path, service=service, params={"max_rounds": 1})
    try:
        _seed_decide_on_one_done_round(coordinator)
        service.start(["vllm", "serve", "demo"], port=8000)
        outcome = None
        for _ in range(3):
            if coordinator.machine.phase == pm.CLOSE:
                break
            outcome = coordinator.tick()
        assert coordinator.machine.phase == pm.CLOSE
        assert coordinator.machine.state.stop_reason == pm.ExitReason.STOP_MAX_ROUNDS
        assert outcome is not None and outcome.stop_reason == "closed"

        # 终报在盘且三键对：stop_reason＝判定结论、based_on_round＝收口依据轮、
        # cumulative_gain_pct＝判定 derived_state 的累计收益（纯计算取盘上事实）
        text = (coordinator.run_dir / "final_report.md").read_text(encoding="utf-8")
        assert "stop_reason: stop_max_rounds" in text
        assert "based_on_round: 1" in text
        assert "cumulative_gain_pct: 1.0" in text
        assert "100.0" in text and "101.0" in text  # 基线与轮读数都取自盘面
        assert "round-1/round-1.json" in text  # 产物索引

        # 停服在收口路径上有执行记录：服务真停、事件落账；run 行按结果类记
        # closed（与 blocked/budget_exhausted 同约定），具体原因在 machine 状态
        # 与事件 detail 里
        assert service.stop_count == 1 and not service.running
        stopped = coordinator.store.events(event_type="run_stopped")
        assert stopped and stopped[-1]["payload"]["reason"] == "closed"
        assert stopped[-1]["payload"]["detail"] == "stop_max_rounds"
        released = coordinator.store.events(event_type="service_released")
        assert released and released[-1]["payload"]["stopped"] is True
        assert coordinator.store.get_run()["stop_reason"] == "closed"
    finally:
        coordinator.close()


def test_stop_close_auto_retires_the_run(tmp_path):
    """closed 终态当刻自动退役清理（retire 自动化面、170606 事故根治步）。

    跨 run 遗留的温床正是「收了口、忘了清」——170606 退役 run 的 csrc 编辑
    与产物跨 run 躺在共享树上，直到堵死下一个 run 的净树门才被发现；而
    人工清理时的「残余＝run 产物」误判又 rm -rf 断了出厂标配（run B 三连
    崩）。本钩子让「清」不再等人：closed 当刻自动按账盘点（不带 purge
    ——产物删除留显式）。本次 run 无账可清＝noop 清，run_retired 事件
    即自动触发的证据；停泊面不触发见 blocked 用例、失败不拦收口见
    fail-soft 用例。
    """
    coordinator = make_coordinator(tmp_path, params={"max_rounds": 1})
    try:
        _seed_decide_on_one_done_round(coordinator)
        for _ in range(3):
            if coordinator.machine.phase == pm.CLOSE:
                break
            coordinator.tick()
        assert coordinator.machine.phase == pm.CLOSE
        retired = coordinator.store.events(event_type="run_retired")
        assert retired, "closed 当刻自动落 run_retired（无账＝noop 清也要留证）"
        assert retired[-1]["payload"]["purged"] is False, "自动面不带 purge"
        assert not coordinator.store.events(event_type="auto_retire_failed")
    finally:
        coordinator.close()


def test_record_stop_blocked_does_not_retire(tmp_path):
    """停泊面不触发自动退役：``blocked``（resume 还要续跑）只落 run_stopped
    ——清了就把停泊 run 的工作毁了；``closed`` 是唯一触发词。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator._record_stop("blocked", "circuit_breaker")
        stopped = coordinator.store.events(event_type="run_stopped")
        assert stopped and stopped[-1]["payload"]["reason"] == "blocked"
        assert not coordinator.store.events(event_type="run_retired")
        assert not coordinator.store.events(event_type="auto_retire_failed")
    finally:
        coordinator.close()


def test_stop_close_retire_failure_is_soft(tmp_path, monkeypatch):
    """清理异常不拦收口（fail-soft）：收口是判定结论、清理是善后——retire
    抛异常时 closed 照走，失败落 auto_retire_failed 事件留痕，人工补跑
    ``msagent tuner retire`` 即可。"""
    from msagent.tuner_orchestrator import retire as retire_mod

    def _boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("注入的退役失败")

    monkeypatch.setattr(retire_mod, "retire_run", _boom)
    coordinator = make_coordinator(tmp_path, params={"max_rounds": 1})
    try:
        _seed_decide_on_one_done_round(coordinator)
        for _ in range(3):
            if coordinator.machine.phase == pm.CLOSE:
                break
            coordinator.tick()
        assert coordinator.machine.phase == pm.CLOSE
        assert coordinator.store.get_run()["stop_reason"] == "closed"
        failed = coordinator.store.events(event_type="auto_retire_failed")
        assert failed and "注入的退役失败" in failed[-1]["payload"]["error"]
        assert not coordinator.store.events(event_type="run_retired")
    finally:
        coordinator.close()


def test_close_survives_final_report_failure(tmp_path, monkeypatch):
    """终报生成失败不拦收口（fail-soft）：照常 closed，失败记入 detail 留痕。

    终报缺失不该让 run 收不了口——收口是判定结论，报告是快照；快照写不出时
    收口照走，失败原因进 tick detail 与事件流可查。
    """
    from msagent.tuner_orchestrator.executors import report as report_exec

    coordinator = make_coordinator(tmp_path, params={"max_rounds": 1})
    try:
        _seed_decide_on_one_done_round(coordinator)
        monkeypatch.setattr(
            report_exec,
            "write_final_report",
            lambda *args, **kwargs: (False, "注入的落盘失败"),
        )
        outcome = None
        for _ in range(3):
            if coordinator.machine.phase == pm.CLOSE:
                break
            outcome = coordinator.tick()
        assert coordinator.machine.phase == pm.CLOSE
        assert outcome is not None and outcome.stop_reason == "closed"
        assert "终报生成失败" in outcome.detail
        assert "注入的落盘失败" in outcome.detail
        assert not (coordinator.run_dir / "final_report.md").exists()
        # 收口本体不受牵连：run 行照记 closed，事件照落
        assert coordinator.store.get_run()["stop_reason"] == "closed"
        stopped = coordinator.store.events(event_type="run_stopped")
        assert stopped and stopped[-1]["payload"]["reason"] == "closed"
    finally:
        coordinator.close()


def test_pingpong_fuse_blocks_the_third_same_form_transition(tmp_path):
    """对踢熔断：同形态且轮号未动的第 3 次迁移拦下交人工。

    历史尾部已有两次 OT↔F 蒸馏的同形态来回（轮号从未动过），本次第 3 次
    ——两边的门禁各自成立却互相触发，机器无法自行脱身，转 BLOCKED 人工
    对账，而不是烧到 tick 上限。迁移史为机制测试合成的两相交替，本用例
    只测计数判据不测边合法性。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        state = coordinator.machine.state
        state.phase = pm.OPERATOR_TUNING
        for _ in range(2):
            state.history.append(
                {
                    "from": pm.OPERATOR_TUNING,
                    "to": pm.F_DISTILL,
                    "reason": "reject_critic",
                    "round_no": 1,
                }
            )
            state.history.append(
                {
                    "from": pm.F_DISTILL,
                    "to": pm.OPERATOR_TUNING,
                    "reason": "candidate_selected",
                    "round_no": 1,
                }
            )
        _write_tuning_result(coordinator.run_dir, critic_verdict="reject")
        # 收口侧守卫（11-04 批）：烧路径须给全「已测已审」机器事实——键控审面
        # （critic.json；declared 申报不顶 A 面）＋同指纹 perf 章（perf_measured）。
        # hotspots 得在场：selected 在案 freeze 的 tuning_dir 才落在 demo_op 子
        # 目录，章与审面才读得到（真机形本就有 selected）
        _write_hotspots(coordinator.run_dir)
        _write_critic(coordinator.run_dir, verdict="reject")
        _write_perf_stamp(coordinator.run_dir)
        outcome = coordinator.tick()
        assert coordinator.machine.is_blocked
        assert coordinator.machine.state.blocked_reason == "BLOCKED_RECONCILE"
        assert outcome.stop_reason == "blocked"
        assert "熔断" in outcome.detail
        # 拦在 advance 之前：轮号未动、也没有结转发生
        assert coordinator.machine.round_no == 1
        assert not (coordinator.run_dir / "round-2" / "hotspots.json").exists()
    finally:
        coordinator.close()


def test_handoff_reports_schema_errors_of_tuning_result(tmp_path):
    """产物已落回但不合规时列出错误并写事件，而非只说"仍在等你"。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        # 字段名写错的常见形态：op 写成 name
        _write_tuning_result(coordinator.run_dir)
        path = coordinator.run_dir / "round-1" / "tuning" / "tuning_result.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["name"] = data.pop("op")
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

        outcome = coordinator.run(max_ticks=2)
        assert outcome.stop_reason == "handoff"
        assert "校验未通过" in outcome.detail and "op" in outcome.detail
        rejected = coordinator.store.events(event_type="handoff_product_rejected")
        assert rejected and rejected[-1]["payload"]["errors"]
    finally:
        coordinator.close()


def test_redeploy_handoff_records_effective_state(tmp_path):
    """回灌结论合规时吸收为生效态记录，并放行到整网复验。

    ``state/effective_state.json`` 是控制面自己的账，由控制面从 AI 回传的
    ``redeploy_result.json`` 转录——此前无任何产出方，RD-6 恒假。
    """
    service = FakeService(run_dir=tmp_path / "tuner-demo")
    service.running = True  # RD-4：回灌后服务须在运行中
    coordinator = make_coordinator(tmp_path, service=service)
    try:
        coordinator.machine.state.phase = pm.REDEPLOY
        _write_redeploy_result(coordinator.run_dir)
        outcome = coordinator.tick()
        state_path = coordinator.run_dir / "state" / "effective_state.json"
        assert state_path.is_file()
        recorded = json.loads(state_path.read_text(encoding="utf-8"))
        assert recorded["source"]["commit"] == "c1"
        assert outcome.transition == f"{pm.REDEPLOY} → {pm.E2E_VALIDATE}"
    finally:
        coordinator.close()


def test_redeploy_absorption_is_idempotent(tmp_path):
    """重复吸收同一结论不重复写事件——交接阶段每 tick 都会走这一步。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.REDEPLOY
        _write_redeploy_result(coordinator.run_dir)
        coordinator._absorb_handoff(pm.REDEPLOY, 1)  # noqa: SLF001
        coordinator._absorb_handoff(pm.REDEPLOY, 1)  # noqa: SLF001
        events = coordinator.store.events(event_type="effective_state_recorded")
        assert len(events) == 1
    finally:
        coordinator.close()


def test_redeploy_absorption_rejects_unverified_result(tmp_path):
    """三层验证未全过的回灌结论不被吸收，且走回退而非放行。

    把未经校验的代码态转录进控制面的账，会使后续所有对账建立在未知状态上。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.REDEPLOY
        _write_redeploy_result(
            coordinator.run_dir,
            effective_verified=False,
            verification={
                "binary_mtime_ok": True,
                "maps_path_ok": True,
                "no_jit_fallback": False,
            },
        )
        outcome = coordinator.tick()
        assert not (coordinator.run_dir / "state" / "effective_state.json").exists()
        assert outcome.transition == f"{pm.REDEPLOY} → {pm.ROLLBACK}"
    finally:
        coordinator.close()


def test_handoff_required_fields_cover_every_handoff_phase(tmp_path):
    """每个交接阶段都须声明必填字段清单——缺了就没有契约可报给 AI 会话。"""
    from msagent.tuner_orchestrator.phases import handoff

    assert handlers.HANDOFF_PHASES <= set(handoff.HANDOFF_REQUIRED_FIELDS)


# ------------------------------------------- E2E_VALIDATE 的判定字段来源


def _write_golden_index(
    run_dir: Path, scope: str, *, repeat: int | None = None
) -> None:
    """出：无（在给定范围下落一份 golden 清单，形态与 bench.golden 一致）。

    ``repeat=None`` 落单发时代固定名 ``golden.json``（旧 run 兼容位）；否则落
    ``golden.r{repeat}.json``（golden×3 的序号化落点，关联项 3）。
    """
    name = "golden.json" if repeat is None else f"golden.r{repeat}.json"
    path = run_dir / scope / "e2e" / "accuracy" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"mode": "golden", "predictions": ["p0.jsonl"]}, ensure_ascii=False),
        encoding="utf-8",
    )


def test_e2e_validate_plans_golden_compare_when_baseline_has_one(tmp_path):
    """基线侧有 golden 清单时必须规划精度比对。

    此前比对分支由 run 级参数 `golden_baseline_index` 把门，而那个参数没有产出方，
    于是比对**永远不会被规划**——连带使 EV-2（本轮 golden 产物存在）恒假，
    E2E_VALIDATE 过不去。清单路径由 bench.golden 固定落点推算即可。
    """
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
    ]
    context = make_plan_context(tmp_path, pm.E2E_VALIDATE, done=done)
    _write_golden_index(context.store.run_dir, "baseline")
    planned = kinds_of(handlers.plan_tasks(context))
    context.store.close()
    assert planned == ["report.golden_compare"]


def test_e2e_validate_runs_round_golden_before_comparing(tmp_path):
    """给了数据集时先跑本轮 golden，再比对——比对需要两侧产物。"""
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
    ]
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        done=done,
        params={"custom_dataset_path": "/data/golden.jsonl"},
    )
    _write_golden_index(context.store.run_dir, "baseline")
    planned = kinds_of(handlers.plan_tasks(context))
    context.store.close()
    assert planned == ["bench.golden"]


def test_e2e_validate_skips_golden_compare_without_baseline_golden(tmp_path):
    """基线侧没有 golden 清单时不比对——两侧对称，单侧比对无意义。

    并断言跳过之后接着组装轮次摘要，不让"一条都没派"蒙过去。
    """
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
    ]
    context = make_plan_context(tmp_path, pm.E2E_VALIDATE, done=done)
    planned = kinds_of(handlers.plan_tasks(context))
    context.store.close()
    assert "report.golden_compare" not in planned
    assert planned == ["report.round_summary"]


def _golden_index_paths(run_dir: Path, scope: str, count: int) -> list[str]:
    """出：给定范围下前 ``count`` 份序号化清单的绝对路径（派发参数形态）。"""
    return [
        str(run_dir / scope / "e2e" / "accuracy" / f"golden.r{n}.json")
        for n in range(1, count + 1)
    ]


def test_e2e_validate_retests_once_below_floor(tmp_path):
    """底座法判负且本轮只有一份采样时，自动加采样复测一次（处置 (a)，已呈
    用户可否决）——不得据单次判否：再采一份，两份 optimized 配对全集中位数
    再定论。"""
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
        ("bench.golden", 1),
    ]
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        done=done,
        params={"custom_dataset_path": "/data/golden.jsonl"},
    )
    run_dir = context.store.run_dir
    for repeat in (1, 2, 3):
        _write_golden_index(run_dir, "baseline", repeat=repeat)
    _write_golden_index(run_dir, "round-1", repeat=1)
    store = context.store
    _record_succeeded(
        store,
        "r001-gc",
        "report.golden_compare",
        pm.E2E_VALIDATE,
        1,
        {
            "round_no": 1,
            "baseline": _golden_index_paths(run_dir, "baseline", 3),
            "optimized": _golden_index_paths(run_dir, "round-1", 1),
        },
    )
    store.record_task_metrics(
        "r001-gc", {"precision_pass": False, "mismatch_count": 3}
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "bench.golden"
    assert task.params["repeat"] == 2


def test_e2e_validate_retest_compare_carries_both_samples(tmp_path):
    """复测采样落盘后，比对按新清单集重派：两份 optimized 一起进判读端（配对
    全集中位数），旧比对行（单份集）顶不住新集的派发门。"""
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
        ("bench.golden", 2),
    ]
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        done=done,
        params={"custom_dataset_path": "/data/golden.jsonl"},
    )
    run_dir = context.store.run_dir
    for repeat in (1, 2, 3):
        _write_golden_index(run_dir, "baseline", repeat=repeat)
    for repeat in (1, 2):
        _write_golden_index(run_dir, "round-1", repeat=repeat)
    _record_succeeded(
        context.store,
        "r001-gc",
        "report.golden_compare",
        pm.E2E_VALIDATE,
        1,
        {
            "round_no": 1,
            "baseline": _golden_index_paths(run_dir, "baseline", 3),
            "optimized": _golden_index_paths(run_dir, "round-1", 1),
        },
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "report.golden_compare"
    assert task.params["baseline"] == _golden_index_paths(run_dir, "baseline", 3)
    assert task.params["optimized"] == _golden_index_paths(run_dir, "round-1", 2)


def test_e2e_validate_retest_limited_to_one_resample(tmp_path):
    """复测恰一次：两份采样在账后再低于底座也不加采——仍低于才判否。此时
    推进轮次摘要（正断言防「零派发」蒙混），精度结论如实带 False。"""
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
        ("bench.golden", 2),
    ]
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        done=done,
        params={"custom_dataset_path": "/data/golden.jsonl"},
    )
    run_dir = context.store.run_dir
    for repeat in (1, 2, 3):
        _write_golden_index(run_dir, "baseline", repeat=repeat)
    for repeat in (1, 2):
        _write_golden_index(run_dir, "round-1", repeat=repeat)
    store = context.store
    _record_succeeded(
        store,
        "r001-gc",
        "report.golden_compare",
        pm.E2E_VALIDATE,
        1,
        {
            "round_no": 1,
            "baseline": _golden_index_paths(run_dir, "baseline", 3),
            "optimized": _golden_index_paths(run_dir, "round-1", 2),
        },
    )
    store.record_task_metrics(
        "r001-gc", {"precision_pass": False, "mismatch_count": 3}
    )
    planned = kinds_of(handlers.plan_tasks(context))
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert "bench.golden" not in planned
    assert planned == ["report.round_summary"]
    assert task.params["precision_pass"] is False


def test_e2e_validate_no_retest_in_single_pair_mode(tmp_path):
    """单基线（单配对模式）不触发复测：没有底座可低于，判定语义照旧——复测
    路由只属于底座法。旧 run 单发 golden.json 目录兼容不炸。"""
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
        ("bench.golden", 1),
    ]
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        done=done,
        params={"custom_dataset_path": "/data/golden.jsonl"},
    )
    run_dir = context.store.run_dir
    _write_golden_index(run_dir, "baseline")
    _write_golden_index(run_dir, "round-1")
    store = context.store
    _record_succeeded(
        store,
        "r001-gc",
        "report.golden_compare",
        pm.E2E_VALIDATE,
        1,
        {
            "round_no": 1,
            "baseline": [str(run_dir / "baseline" / "e2e" / "accuracy" / "golden.json")],
            "optimized": [str(run_dir / "round-1" / "e2e" / "accuracy" / "golden.json")],
        },
    )
    store.record_task_metrics(
        "r001-gc", {"precision_pass": False, "mismatch_count": 1}
    )
    planned = kinds_of(handlers.plan_tasks(context))
    context.store.close()
    assert "bench.golden" not in planned
    assert planned == ["report.round_summary"]


# ----------------------------- E2E_VALIDATE 的算子级 MFU 链（缺口 C 接线）


def _seed_mfu_facts(run_dir: Path, round_no: int = 1, loads: int = 2) -> None:
    """入：``run_dir`` run 目录、``round_no`` 轮号、``loads`` 计划负载数。
    出：无（落 MFU 链的启动事实——hotspots 选中态、采集计划、G 侧原始数据目录）。

    G 侧 raw 目录留空壳：派发只核目录在场（解析产物由执行器面用例钉）。
    """
    round_dir = run_dir / f"round-{round_no}"
    plan = {
        "loads": [
            {"name": name, "input_len": in_len, "output_len": 128, "window_seconds": 1}
            for name, in_len in (
                ("decode_128", 128),
                ("prefill_2048", 2048),
            )[:loads]
        ]
    }
    profiling_dir = round_dir / "profiling"
    profiling_dir.mkdir(parents=True, exist_ok=True)
    (profiling_dir / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False), encoding="utf-8"
    )
    for load in plan["loads"]:
        (profiling_dir / str(load["name"]) / "raw").mkdir(parents=True, exist_ok=True)
    (round_dir / "hotspots.json").write_text(
        json.dumps({"candidates": [{"op": "MatMulV2", "status": "selected"}]}),
        encoding="utf-8",
    )


def _record_succeeded(
    store: Any, task_id: str, kind: str, phase: str, round_no: int, params: dict
) -> None:
    """入：任务五要素。出：无（落一条带参数的成功行——``done_with`` 按参比对）。"""
    store.insert_task(
        {
            "task_id": task_id,
            "kind": kind,
            "phase": phase,
            "round_no": round_no,
            "params": params,
            "state": "queued",
            "idempotency_key": task_id,
        }
    )
    store.update_task(task_id, state="succeeded")


def test_e2e_mfu_waits_for_golden_then_collects_candidate_side(tmp_path):
    """MFU 链排在精度比对之后、折算报告之前；Q 轮采集带 ``archive_scope=e2e``。

    采集打在推理服务上且要占 NPU——资源声明与 G 侧采集同款（派发层的字面量
    由目录契约测试静态钉住，此处钉运行时值）。
    """
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
    ]
    context = make_plan_context(tmp_path, pm.E2E_VALIDATE, done=done)
    _seed_mfu_facts(context.store.run_dir)
    _write_golden_index(context.store.run_dir, "baseline")
    # 精度比对未完成时 MFU 不插队——链的入口在 golden 之后
    planned = kinds_of(handlers.plan_tasks(context))
    assert planned == ["report.golden_compare"]

    store = context.store
    _record_succeeded(
        store,
        "r001-gc",
        "report.golden_compare",
        pm.E2E_VALIDATE,
        1,
        {
            "round_no": 1,
            "baseline": [str(store.run_dir / "baseline/e2e/accuracy/golden.json")],
            "optimized": None,
        },
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "profile.collect"
    assert task.params["archive_scope"] == "e2e"
    assert task.params["load"]["name"] == "decode_128"
    assert task.params["round_no"] == 1
    assert task.requires_resources == ["service", "npu"]


def test_e2e_mfu_chain_walks_collect_parse_then_both_sides(tmp_path):
    """链序＝Q 轮采集 → 逐目录解析 → 前侧聚合 → 后侧聚合 → 折算报告。

    前侧吃 G 侧归因采集的现成目录（优化前服务态），后侧吃 Q 轮复采目录
    （候选态）——两侧产物落 round-N/e2e/ 喂 ``--op-mfu`` 两参。
    """
    run_dir = tmp_path / "tuner-demo"
    _seed_mfu_facts(run_dir, loads=1)
    q_raw = run_dir / "round-1" / "e2e" / "profiling" / "decode_128" / "raw"
    g_raw = run_dir / "round-1" / "profiling" / "decode_128" / "raw"
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
        ("profile.collect", 1),
        ("profile.parse", 1),
    ]
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        done=done,
        metrics={"profile.collect": {"raw_dir": str(q_raw)}},
    )
    store = context.store

    task = handlers.plan_tasks(context)[0]
    assert task.kind == "profile.op_mfu"
    assert task.params["side"] == "baseline"
    assert task.params["op"] == "MatMulV2"
    assert task.params["raw_dirs"] == [str(g_raw)], "前侧＝G 侧归因采集的目录"
    assert Path(task.params["output"]).as_posix().endswith(
        "round-1/e2e/op_mfu_baseline.json"
    )

    # 前侧做完（带参成功行）→ 后侧；后侧吃 Q 轮采集目录
    _record_succeeded(
        store,
        "r001-mfub",
        "profile.op_mfu",
        pm.E2E_VALIDATE,
        1,
        {"side": "baseline"},
    )
    task = handlers.plan_tasks(context)[0]
    assert task.kind == "profile.op_mfu"
    assert task.params["side"] == "optimized"
    assert task.params["raw_dirs"] == [str(q_raw)], "后侧＝Q 轮复采的目录"
    assert Path(task.params["output"]).as_posix().endswith(
        "round-1/e2e/op_mfu_optimized.json"
    )

    # 两侧都做完 → 链空，让位折算报告（本夹具无五参事实 → 落到轮次摘要）
    _record_succeeded(
        store,
        "r001-mfuo",
        "profile.op_mfu",
        pm.E2E_VALIDATE,
        1,
        {"side": "optimized"},
    )
    planned = kinds_of(handlers.plan_tasks(context))
    context.store.close()
    assert planned == ["report.round_summary"]


def test_e2e_mfu_counts_only_e2e_phase_collections(tmp_path):
    """G 侧采集行（PROFILE 阶段）不顶 Q 轮的进度门，也不混进 Q 侧目录列表。

    两阶段同轮同 kind：计数与 ``raw_dir`` 回取都按阶段过滤，否则 Q 轮会拿
    G 侧的目录当自己的复采结果去聚合——前后侧就成了一份数据比自身。
    每段换新 context：``done_counts`` 在 context 上有缓存，同 context 追加行
    不会反映到计数。
    """
    run_dir = tmp_path / "tuner-demo"
    _seed_mfu_facts(run_dir, loads=1)
    q_raw = run_dir / "round-1" / "e2e" / "profiling" / "decode_128" / "raw"
    base_done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
    ]

    # 段一：只有 G 侧行（PROFILE 阶段、同一轮）在库——Q 轮进度门不动
    context = make_plan_context(tmp_path, pm.E2E_VALIDATE, done=base_done)
    store = context.store
    _record_succeeded(store, "r001-gc1", "profile.collect", pm.PROFILE, 1, {})
    store.record_task_metrics("r001-gc1", {"raw_dir": str(run_dir / "nope")})
    _record_succeeded(store, "r001-gp1", "profile.parse", pm.PROFILE, 1, {})
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "profile.collect", "G 侧的采集行不顶 Q 轮进度门"

    # 段二：Q 轮自己的采集/解析/前侧聚合落账——后侧只认 Q 轮目录
    context = make_plan_context(tmp_path, pm.E2E_VALIDATE, done=base_done)
    store = context.store
    _record_succeeded(store, "r001-qc1", "profile.collect", pm.E2E_VALIDATE, 1, {})
    store.record_task_metrics("r001-qc1", {"raw_dir": str(q_raw)})
    _record_succeeded(store, "r001-qp1", "profile.parse", pm.E2E_VALIDATE, 1, {})
    _record_succeeded(
        store, "r001-mfub", "profile.op_mfu", pm.E2E_VALIDATE, 1, {"side": "baseline"}
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "profile.op_mfu"
    assert task.params["side"] == "optimized"
    assert task.params["raw_dirs"] == [str(q_raw)], "只含 Q 轮自己采的目录"


def test_e2e_mfu_chain_gated_off_by_param(tmp_path):
    """``e2e_mfu`` 关＝整链不派（成本红线出口），直落既有链路。"""
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        done=[
            ("env.snapshot", 1),
            ("bench.perf", handlers.PERF_ROUNDS),
            ("bench.aggregate", 1),
        ],
        params={"e2e_mfu": False},
    )
    _seed_mfu_facts(context.store.run_dir)
    planned = kinds_of(handlers.plan_tasks(context))
    context.store.close()
    assert planned == ["report.round_summary"]


def test_e2e_mfu_skipped_without_selected_candidate(tmp_path):
    """无 selected 候选＝无目标算子可过滤，链不派——缺行降级不挡其余链。"""
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        done=[
            ("env.snapshot", 1),
            ("bench.perf", handlers.PERF_ROUNDS),
            ("bench.aggregate", 1),
        ],
    )
    _seed_mfu_facts(context.store.run_dir)
    (context.store.run_dir / "round-1" / "hotspots.json").unlink()
    planned = kinds_of(handlers.plan_tasks(context))
    context.store.close()
    assert planned == ["report.round_summary"]


def test_projection_params_carry_optional_mfu_artifacts(tmp_path):
    """折算推算带可选 MFU 两件：在场才带（绝对路径），不在场不带占位值。

    可选件缺席不触发「半套＝None」——那是必需五参的语义；MFU 行缺席走
    报告脚本自己的缺行降级。
    """
    run_dir = tmp_path / "tuner-demo"
    _seed_projection_facts(
        run_dir,
        1,
        op="matmul",
        baseline_us=100.0,
        optimized_us=80.0,
        baseline_board="baseline_board_20261102T080814Z.json",
        optimized_board="round1_board_20261102T082143Z.json",
        baseline_rounds=[10.0, 20.0, 30.0],
        optimized_rounds=[21.0, 22.0, 23.0],
    )
    context = make_plan_context(
        tmp_path, pm.E2E_VALIDATE, round_no=1, done=_E2E_DONE
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "report.projection"
    assert "op_mfu_baseline" not in task.params
    assert "op_mfu_optimized" not in task.params

    for name in ("op_mfu_baseline.json", "op_mfu_optimized.json"):
        mfu = run_dir / "round-1" / "e2e" / name
        mfu.parent.mkdir(parents=True, exist_ok=True)
        mfu.write_text(json.dumps({"op": "matmul", "mfu": 0.4, "samples": 2}), encoding="utf-8")
    context = make_plan_context(
        tmp_path, pm.E2E_VALIDATE, round_no=1, done=_E2E_DONE
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "report.projection"
    assert task.params["op_mfu_baseline"].endswith("op_mfu_baseline.json")
    assert Path(task.params["op_mfu_baseline"]).is_absolute()
    assert task.params["op_mfu_optimized"].endswith("op_mfu_optimized.json")


def test_round_summary_takes_precision_from_the_compare_task(tmp_path):
    """精度结论取自精度比对任务的指标，不取自 run 级参数。

    `precision_pass` 由 `report.golden_compare` 算出；而它此前从 run 级参数读，
    参数无人回写，`bool(None)` 恒为假——于是每轮都被记成精度回归，而"精度回归"
    是三条回退触发之一，**每轮都会被判回退**。
    """
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
        ("report.golden_compare", 1),
    ]
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        done=done,
        metrics={
            "report.golden_compare": {"precision_pass": True},
            "bench.perf": {"failed_requests": 0},
        },
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "report.round_summary"
    assert task.params["precision_pass"] is True


def test_round_summary_marks_service_unstable_on_failed_requests(tmp_path):
    """任一轮 perf 有失败请求即判服务不稳。"""
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
        ("report.golden_compare", 1),
    ]
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        done=done,
        metrics={"bench.perf": {"failed_requests": 3}},
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.params["service_stable"] is False


def test_round_summary_treats_missing_stability_metric_as_unstable(tmp_path):
    """缺稳定性指标时判不稳，不假定稳定。

    "没测到失败"与"测到没有失败"是两件事；把前者当后者会让服务抖动的那轮照样
    进入判定。
    """
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
        ("report.golden_compare", 1),
    ]
    context = make_plan_context(tmp_path, pm.E2E_VALIDATE, done=done)
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.params["service_stable"] is False


def test_round_summary_takes_comparability_from_frozen_inputs(tmp_path):
    """口径是否可比取自冻结输入的逐字段比对结果（与 EV-1 同源）。"""
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
        ("report.golden_compare", 1),
    ]
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        done=done,
        inputs={"bench_lock_match": False},
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.params["comparable"] is False


def test_round_summary_takes_candidates_remaining_from_hotspots(tmp_path):
    """剩余候选数取自本轮候选池，不取自 run 级参数。

    取不到时写 0 会立刻触发"候选耗尽"，整个 run 在第一轮就收尾。
    """
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
        ("report.golden_compare", 1),
    ]
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        done=done,
        inputs={"candidates_pending": 7},
    )
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.params["candidates_remaining"] == 7


def test_round_summary_passes_resolved_for_bench_lock(tmp_path):
    """轮次摘要须拿到已解析配置才能写本轮度量口径（EV-1 的比对对象）。"""
    done = [
        ("env.snapshot", 1),
        ("bench.perf", handlers.PERF_ROUNDS),
        ("bench.aggregate", 1),
        ("report.golden_compare", 1),
    ]
    context = make_plan_context(tmp_path, pm.E2E_VALIDATE, done=done)
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.params["resolved"] == RESOLVED


def test_plan_context_metric_reads_latest_succeeded_task(tmp_path):
    """前序结论从任务指标读取，多次执行取最后一次。"""
    context = make_plan_context(
        tmp_path,
        pm.E2E_VALIDATE,
        done=[("bench.perf", 2)],
        metrics={"bench.perf": {"failed_requests": 0}},
    )
    assert context.metric("bench.perf", "failed_requests") == 0
    assert len(context.metrics_all("bench.perf")) == 2
    assert context.metric("bench.perf", "nope", "fallback") == "fallback"
    context.store.close()


# --------------------------------------------- 交接阶段的自动调起（P2 批次 4a）


class FakeRunner:
    """假 agent runner：记录调起、按预设经通道提交 intent。

    **按真实形态构造**：它经 ``request.channel`` 提交，与真实 agent 走同一条写入
    路径——若让它直接造 Task，就会掩盖"提案须过门禁"这件事（夹具不保真那一类）。
    """

    def __init__(self, submissions=None, ok: bool = True, raises: bool = False) -> None:
        self.submissions = submissions or []
        self.ok = ok
        self.raises = raises
        self.requests: list[Any] = []
        # 结束语。默认空串——绝大多数用例不关心它，而默认给内容会让"没记"也看起来对
        self.last_message = ""

    def __call__(self, request):
        from msagent.tuner_orchestrator.agents import registry as reg

        self.requests.append(request)
        if self.raises:
            raise RuntimeError("网关炸了")
        accepted = denied = 0
        for intent_type, payload, evidence in self.submissions:
            answer = request.channel.emit(intent_type, payload, evidence)
            if answer["accepted"]:
                accepted += 1
            else:
                denied += 1
        return reg.AgentOutcome(
            ok=self.ok,
            turns=1,
            intents=len(self.submissions),
            accepted=accepted,
            denied=denied,
            error="" if self.ok else "假失败",
            last_message=self.last_message,
        )


def agent_coordinator(tmp_path, runner, *, auto: bool = True, **extra):
    """出：开了（或没开）自动调起的协调器，停在 G 派生（判断座；测 F 蒸馏
    tick 头的用例自行置位 F_DISTILL）。"""
    params = {"auto_agent": auto, "agent_runner": runner, **extra}
    coordinator = make_coordinator(tmp_path, params=params)
    coordinator.machine.state.phase = pm.G_PLAN
    return coordinator


def test_auto_agent_is_off_by_default(tmp_path):
    """不给开关就不起 agent——默认行为与此前的人工交接完全一致。"""
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner, auto=False)
    try:
        outcome = coordinator.run(max_ticks=2)
        assert outcome.stop_reason == "handoff"
        assert runner.requests == []
    finally:
        coordinator.close()


def test_auto_agent_needs_both_switch_and_runner(tmp_path):
    """开了开关但没注入 runner 同样不起——两个条件而非一个。

    这样"忘了关开关"和"忘了注入 runner"都不会意外起会话。
    """
    coordinator = make_coordinator(tmp_path, params={"auto_agent": True})
    coordinator.machine.state.phase = pm.G_PLAN
    try:
        assert coordinator.run(max_ticks=2).stop_reason == "handoff"
    finally:
        coordinator.close()


def test_manual_redeploy_does_not_wake_the_agent(tmp_path):
    """manual/dry-run 回灌不调会话——交接给 AI 的活它没有工具干。

    cann_builtin 等来源的回灌是六步人工活（编译、装包、重启、三验全是 shell
    物理活）；执行器已判 dry_run/manual_required（不写 redeploy_result.json，
    metrics 里记 ``dry_run``），而 AI 会话的工具面没有 shell/装包/服务通道——
    产物三验（全真才 effective_verified=true）超出口头推理可得，调起只会空转
    到步限。manual 语义的「人工」指真人：闸拦下调起，直接停泊人工接管。
    """
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.machine.state.phase = pm.REDEPLOY
        coordinator.store.insert_task(
            {
                "task_id": "t1",
                "kind": "redeploy.execute",
                "phase": pm.REDEPLOY,
                "round_no": 1,
                "state": "succeeded",
                "idempotency_key": "t1",
            }
        )
        coordinator.store.record_task_metrics(
            "t1", {"dry_run": True, "manual_required": True}
        )
        outcome = coordinator.tick()
        assert runner.requests == []  # 闸生效：没烧那一发
        assert outcome.stop_reason == "handoff"  # 停泊人工接管，不判阻塞
        assert "不自动调起" in (outcome.detail or "")
        assert "redeploy_result.json" in (outcome.detail or "")
    finally:
        coordinator.close()


def test_agent_gets_the_role_prompt_for_the_phase(tmp_path):
    """调起时喂的是按阶段渲染的角色提示词，位置由控制面给定。"""
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.tick()
        assert runner.requests
        request = runner.requests[0]
        assert request.role == "analyst" and request.phase == pm.G_PLAN
        assert "G_PLAN" in request.prompt
    finally:
        coordinator.close()


# ------------------------------------- E′ 共享先验的 tick 头维持


def _seed_profile_material(coordinator) -> None:
    """出：协调器 run 的 round-1 摆一份可蒸馏的采集原料（最简形态）。"""
    output = (
        coordinator.run_dir
        / "round-1"
        / "profiling"
        / "decode_128"
        / "raw"
        / "rank0_1_ascend_pt"
        / "ASCEND_PROFILER_OUTPUT"
    )
    output.mkdir(parents=True)
    (output / "op_shape_topn.csv").write_text(
        "Name,Input Shapes,Count,Device Total Duration(us),Share(%),"
        "Avg Duration(us)\n"
        "GroupedMatmul,2x4096,1000,400000,40.000,400\n",
        encoding="utf-8",
    )


def test_f_distill_tick_maintains_the_neutral_prior(tmp_path):
    """F 蒸馏 tick 头维持 E′ 中性文件——先于 absorb/decide/过站，首 tick
    落件＋记账（rel/mode/top_n 数），G 会话的提示词带先验节；同指纹
    重入零重蒸、不刷事件流（幂等 tick 不刷账）。"""
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        _seed_profile_material(coordinator)
        coordinator.machine.state.phase = pm.F_DISTILL
        coordinator.tick()  # F tick 头维持中性文件，过站转 G 派生
        coordinator.tick()  # G 派生停交接、调起会话

        neutral = coordinator.run_dir / "hotspots_neutral.json"
        assert neutral.is_file(), "tick 头落件——G 会话调起前先验已在盘"
        events = coordinator.store.events(event_type="hotspots_neutral_distilled")
        assert len(events) == 1
        assert events[0]["payload"]["mode"] == "lightweight"
        assert events[0]["payload"]["top_n"] == 1
        assert events[0]["payload"]["rel"] == "hotspots_neutral.json", "共享位"
        assert events[0]["payload"]["site"] == "profile_tail", "座名记账"

        # G 会话提示词带先验节：读数与「不是选型结论」的框同场
        assert runner.requests
        prompt = runner.requests[0].prompt
        assert "E′ 共享先验" in prompt
        assert "GroupedMatmul" in prompt

        # 幂等：回 F 座同指纹重入不重蒸、不刷事件流
        coordinator.machine.state.phase = pm.F_DISTILL
        coordinator.tick()
        assert len(coordinator.store.events(event_type="hotspots_neutral_distilled")) == 1
    finally:
        coordinator.close()


def test_f_distill_tick_without_material_stays_inert(tmp_path):
    """降级契约：无采集材料的 run，E′ 维持动作零产物零事件、G 派生交接
    行为照常——缺席行仍进提示词（说缺席不静默）。"""
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.machine.state.phase = pm.F_DISTILL
        coordinator.tick()  # 无材料：维持动作零产物零事件，过站转 G 派生
        outcome = coordinator.tick()  # G 派生停交接、调起会话
        assert outcome.stop_reason == "handoff"
        assert not (coordinator.run_dir / "hotspots_neutral.json").exists()
        assert not coordinator.store.events(event_type="hotspots_neutral_distilled")
        assert "E′ 共享先验" in runner.requests[0].prompt
        assert "无中性热点先验" in runner.requests[0].prompt
    finally:
        coordinator.close()


def test_neutral_prior_failure_does_not_block_the_transition(tmp_path, monkeypatch):
    """fail-soft：E′ 维持动作抛异常只落 ``hotspots_neutral_failed`` 事件交
    人工，不拦 F 蒸馏过站与 G 派生交接——先验是共享先验不是前置门，G 步
    照走原料。"""
    from msagent.tuner_orchestrator.executors import distill

    def _boom(*args, **kwargs):
        raise RuntimeError("词表门拒了蒸馏产物")

    monkeypatch.setattr(distill, "refresh_neutral_detailed", _boom)
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.machine.state.phase = pm.F_DISTILL
        coordinator.tick()  # 维持失败：落失败事件，过站照走
        outcome = coordinator.tick()  # G 派生停交接、调起会话
        assert outcome.stop_reason == "handoff", "维持失败不拦相位"
        failed = coordinator.store.events(event_type="hotspots_neutral_failed")
        assert len(failed) == 1
        assert "词表门" in failed[0]["payload"]["error"]
        assert failed[0]["payload"]["site"] == "profile_tail", "失败账也带座名"
        assert not coordinator.store.events(event_type="hotspots_neutral_distilled")
    finally:
        coordinator.close()


# ----------------------------------- 入场谓词升全量档（E′ 端到端）


def _seed_timeline_only_material(coordinator) -> None:
    """出：round-1 摆一份轻量档解析不出的原料（时间线级形态：rank 目录
    在场、无算子级 CSV）——distill_light 产 mode=lightweight 且 top_n 空，
    入场谓词据此升全量档。"""
    output = (
        coordinator.run_dir
        / "round-1"
        / "profiling"
        / "decode_128"
        / "raw"
        / "rank0_1_ascend_pt"
        / "ASCEND_PROFILER_OUTPUT"
    )
    output.mkdir(parents=True)


class EprimeDistillRunner(FakeRunner):
    """首次调起（E′ 段）经通道提案蒸馏，后续调起（G 段）零提交。

    FakeRunner 对每次调起重放同一份 submissions——升档场景里同一提案会被
    G 段再放一遍（第二次执行同一蒸馏），账面就分不清哪段烧的。剧本按调起
    序给，段与账才对得上。
    """

    def __call__(self, request):
        from msagent.tuner_orchestrator.agents import registry as reg

        if self.requests:
            # 第二发起＝G 段：零提交（本用例只验 E′ 段的产出链）
            self.requests.append(request)
            return reg.AgentOutcome(
                ok=True, turns=1, intents=0, accepted=0, denied=0, error="", last_message=""
            )
        answer = request.channel.emit(
            "PROPOSE_ACTION",
            {
                "action_name": "attribution.distill",
                "args": {
                    "top_n": [
                        {
                            "name": "GroupedMatmul",
                            "score_pct": 39.42,
                            "evidence": [
                                "decode_128·rank0_1_ascend_pt: "
                                "trace_view.json 时间线聚合 39.42%"
                            ],
                        }
                    ],
                    "notes": [
                        "方法：时间线级判读 trace_view.json，跨负载聚合",
                        "分母＝整步墙钟；无算子级 CSV 的形态没读到",
                    ],
                },
            },
            ["profile_manifest"],
        )
        self.requests.append(request)
        return reg.AgentOutcome(
            ok=True,
            turns=1,
            intents=1,
            accepted=1 if answer["accepted"] else 0,
            denied=0 if answer["accepted"] else 1,
            error="",
            last_message="",
        )


def test_light_empty_escalates_to_the_eprime_consultation(tmp_path):
    """入场谓词＋E′ 端到端：轻量档解析不出算子级摘要
    （mode=lightweight 且 top_n 空）→ F tick 头起 E′ 段 analyst 会话 →
    经通道提案 ``attribution.distill`` → 派发执行落盘 mode=full 中性文件
    （过词表门）→ 过站后 G 段在同一份先验上判读。"""
    from msagent.tuner_orchestrator.state import schema

    runner = EprimeDistillRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        _seed_timeline_only_material(coordinator)
        coordinator.machine.state.phase = pm.F_DISTILL
        coordinator.tick()  # F tick 头维持：轻量零摘要起 E′ 段，过站转 G 派生
        coordinator.tick()  # G 段停交接、在同一份先验上判读

        # 事件面：两段各一发、段键分家（E′ 先于 G——先验先于判断）
        invoked = coordinator.store.events(event_type="agent_invoked")
        assert [event["payload"]["segment"] for event in invoked] == [
            "eprime",
            "plan",
        ]
        assert invoked[0]["payload"]["role"] == "analyst", "E′ 段同角色"

        # E′ 段提示词是蒸馏面：任务句蒸证据、经 attribution.distill 落盘
        eprime_prompt = runner.requests[0].prompt
        assert "结构判读蒸馏" in eprime_prompt
        assert "attribution.distill" in eprime_prompt
        assert "skill 参考（G 段微流程，本段不按它执行）" in eprime_prompt

        # 提案被接纳并派发执行：中性文件翻 mode=full、过词表门（共享位）
        neutral = coordinator.run_dir / "hotspots_neutral.json"
        assert neutral.is_file()
        stored = json.loads(neutral.read_text(encoding="utf-8"))
        assert stored["mode"] == "full"
        assert stored["top_n"][0]["name"] == "GroupedMatmul"
        assert schema.validate_hotspots_neutral(
            stored, path="hotspots_neutral.json"
        ) == []
        rows = coordinator.store.tasks_by_round(1)
        assert any(row["kind"] == "attribution.distill" for row in rows)

        # 记账：轻量档蒸馏事件在场（top_n 0——升档的事实基础）
        distilled = coordinator.store.events(event_type="hotspots_neutral_distilled")
        assert distilled and distilled[0]["payload"]["top_n"] == 0

        # G 段提示词带同一份先验：读数在场、判断在其上
        g_prompt = runner.requests[1].prompt
        assert "E′ 共享先验" in g_prompt
        assert "GroupedMatmul" in g_prompt
        assert "轻量程序档已跑过" not in g_prompt, "G 段是判断句不是蒸馏句"
    finally:
        coordinator.close()


def test_parseable_material_skips_the_eprime_session(tmp_path):
    """轻量档解析得出算子级摘要（top_n 非空）→ 不升全量档：程序档够用
    就不烧 analyst 那一发。"""
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        _seed_profile_material(coordinator)
        coordinator.machine.state.phase = pm.F_DISTILL
        coordinator.tick()  # F tick 头维持：轻量档解析得出摘要，零升档零 E′
        coordinator.tick()  # G 派生停交接、调起会话
        invoked = coordinator.store.events(event_type="agent_invoked")
        assert [event["payload"]["segment"] for event in invoked] == ["plan"]
    finally:
        coordinator.close()


def test_full_tier_prior_needs_no_reconsultation(tmp_path):
    """新鲜 mode=full 先验 → 谓词不再起 E′：指纹幂等跨两档——同一栈上
    全量档已给过意见就不再重咨询（reuse 不记账）。"""
    from msagent.tuner_orchestrator.executors import distill

    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        _seed_profile_material(coordinator)
        distill.write_neutral(
            coordinator.run_dir,
            1,
            {
                "mode": "full",
                "top_n": [
                    {
                        "name": "GroupedMatmul",
                        "score_pct": 40.0,
                        "evidence": [
                            "decode_128·rank0_1_ascend_pt: op_shape_topn.csv 40%"
                        ],
                    }
                ],
                "notes": ["方法：时间线级判读"],
            },
        )
        coordinator.machine.state.phase = pm.F_DISTILL
        coordinator.tick()  # F tick 头维持：全量档先验指纹命中＝reuse，零重蒸零 E′
        coordinator.tick()  # G 派生停交接、调起会话
        invoked = coordinator.store.events(event_type="agent_invoked")
        assert [event["payload"]["segment"] for event in invoked] == ["plan"]
        assert coordinator.store.events(event_type="hotspots_neutral_distilled") == []
        assert "GroupedMatmul" in runner.requests[0].prompt, "G 在全量档先验上判读"
    finally:
        coordinator.close()


def test_failed_consultation_retries_next_resume(tmp_path):
    """E′ 会话没产出去（零 intent）→ 轻量档空产物维持在场、下一 resume
    谓词再起 E′——与 G 会话的重试节奏同拍（resume 之间有人看交接面）。"""
    from msagent.tuner_orchestrator.executors import distill

    runner = FakeRunner()  # 零提交：两段都空手
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        _seed_timeline_only_material(coordinator)
        coordinator.machine.state.phase = pm.F_DISTILL
        coordinator.tick()  # F tick 头维持：轻量零摘要起 E′（空手），过站转 G
        coordinator.tick()  # G 派生停交接、调起会话（空手）
        coordinator.machine.state.phase = pm.F_DISTILL  # 会话零产出：再走一轮
        coordinator.tick()
        coordinator.tick()
        invoked = coordinator.store.events(event_type="agent_invoked")
        assert [event["payload"]["segment"] for event in invoked] == [
            "eprime",
            "plan",
            "eprime",
            "plan",
        ]
        # 全量档从未落件：轻量档空产物是唯一在场证据（在场与可读分家）
        stored = distill.read_neutral(coordinator.run_dir, 1)
        assert stored is not None
        assert stored["mode"] == "lightweight"
        assert stored["top_n"] == []
    finally:
        coordinator.close()


# ----------------- 挂点：KEEP 后／轮转移前


def _seed_keep_verdict(coordinator) -> None:
    """出：DECIDE 判 keep 的盘面——``state/verdict-1.json`` 裁 keep，且
    decide.evaluate 已由当前代码完成（store 成功行）。_decide 由此派
    keep.execute（派发条件 test_keep.py 已钉；此处钉的是 tick 内的挂点）。"""
    state = coordinator.run_dir / "state"
    state.mkdir(parents=True, exist_ok=True)
    (state / "verdict-1.json").write_text(
        json.dumps(
            {"action": "keep", "round_directive": {"directive": "keep"}}
        ),
        encoding="utf-8",
    )
    coordinator.store.insert_task(
        {
            "task_id": "decide-eval-done",
            "kind": "decide.evaluate",
            "phase": pm.DECIDE,
            "round_no": 1,
            "state": "succeeded",
            "idempotency_key": "decide-eval-done",
        }
    )


def test_post_keep_hook_maintains_the_neutral_prior(tmp_path):
    """post_keep 挂点：keep 物化当 tick 刷新中性先验——事件带
    site=post_keep／phase=DECIDE。挂点语义＝「keep 刚物化」而非「每个 DECIDE
    tick」：keep 已物化后的纯判定 tick（零派活）hook 不重入，同指纹零重蒸
    账不重落。keep 的 git 机械不在此验（test_keep.py 自有全链的面）——本钉
    锚挂点接线，keep.execute 按假的成功收口。"""
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.machine.state.phase = pm.DECIDE
        _seed_profile_material(coordinator)
        _seed_keep_verdict(coordinator)
        coordinator.registry.register(
            "keep.execute", lambda ctx: {"status": "succeeded"}
        )

        outcome = coordinator.tick()
        assert outcome.tasks, "keep.execute 本 tick 派发执行"
        distilled = coordinator.store.events(event_type="hotspots_neutral_distilled")
        assert distilled, "树转正＝材料边界，挂点刷了中性先验"
        assert distilled[-1]["payload"]["site"] == "post_keep"
        assert distilled[-1]["phase"] == pm.DECIDE

        # 「keep 刚物化」不是「每个 DECIDE tick」：判定面无活可派
        #（decide.evaluate／keep.execute 都已由当前代码完成）→ hook 不重入；
        # 指纹门幂等，账面不重落
        coordinator.tick()
        assert len(coordinator.store.events(event_type="hotspots_neutral_distilled")) == 1
    finally:
        coordinator.close()


def test_post_keep_hook_never_escalates(tmp_path):
    """升档权只在 F 蒸馏座：post_keep 刷出轻量零摘要（mode=lightweight
    且 top_n 空——同形态在 F 蒸馏座会起 E′ 会话）也零调起——边界
    座只刷先验，升档由下一个 E′ 座接手，analyst 会话不进程序相位。"""
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.machine.state.phase = pm.DECIDE
        _seed_timeline_only_material(coordinator)
        _seed_keep_verdict(coordinator)
        coordinator.registry.register(
            "keep.execute", lambda ctx: {"status": "succeeded"}
        )
        coordinator.tick()
        distilled = coordinator.store.events(event_type="hotspots_neutral_distilled")
        assert distilled and distilled[-1]["payload"]["top_n"] == 0
        assert distilled[-1]["payload"]["site"] == "post_keep"
        assert runner.requests == [], "零摘要也不起 E′——边界座无升档权"
    finally:
        coordinator.close()


def test_post_keep_hook_stays_inert_until_keep_materializes(tmp_path):
    """挂点判据的另一半：keep.execute 没落成功行（树没转正）的 DECIDE tick
    派了活也不蒸——材料边界没到，维持动作不被派活噪声触发。"""
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.machine.state.phase = pm.DECIDE
        _seed_profile_material(coordinator)
        _seed_keep_verdict(coordinator)
        coordinator.registry.register(
            "keep.execute", lambda ctx: {"status": "failed", "error": "树未转正"}
        )
        outcome = coordinator.tick()
        assert outcome.tasks, "派发了、但 keep 没物化"
        assert not coordinator.store.events(event_type="hotspots_neutral_distilled")
    finally:
        coordinator.close()


def test_pre_round_shift_hook_maintains_the_old_round_prior(tmp_path):
    """pre_round_shift 挂点：换轮边推进前维持**旧轮**先验——事件
    site=pre_round_shift、rel 落旧轮位置，迁移照走、轮号翻页。换候选边
    （OT→F 蒸馏）的新轮不走 E′ 重测与 PROFILE，共享先验是它唯一的结构先验
    来源。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _seed_profile_material(coordinator)
        coordinator.artifacts.write_json(
            "round-1/hotspots.json",
            _hotspots_with_selected(),
            type_="hotspots",
            round_no=1,
        )
        outcome = coordinator._apply_decision(  # noqa: SLF001
            TickOutcome(phase=pm.OPERATOR_TUNING, round_no=1),
            pm.Decision(
                target=pm.F_DISTILL,
                reason=pm.ExitReason.REJECT_BELOW_THRESHOLD,
            ),
            pm.OPERATOR_TUNING,
        )
        assert outcome.transition == f"{pm.OPERATOR_TUNING} → {pm.F_DISTILL}"
        assert coordinator.machine.round_no == 2, "换轮边：轮号已翻页"
        distilled = coordinator.store.events(event_type="hotspots_neutral_distilled")
        assert distilled, "推进前刷了中性先验"
        assert distilled[-1]["payload"]["site"] == "pre_round_shift"
        assert distilled[-1]["payload"]["rel"] == "hotspots_neutral.json", "共享位"
        assert distilled[-1]["phase"] == pm.OPERATOR_TUNING
    finally:
        coordinator.close()


def test_round_shift_writes_both_ledgers_consistently(tmp_path):
    """同一次换轮迁移两条账本并行落、分名并存互不替代——候选账本 carry
    进新轮轮私有位（round-2/hotspots.json，既有消费者零改动）、中性先验进
    run 级共享位（hotspots_neutral.json，蒸自**旧轮**材料）；旧轮两件原样
    留档。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _seed_profile_material(coordinator)
        coordinator.artifacts.write_json(
            "round-1/hotspots.json",
            _hotspots_with_selected("GroupedMatmul"),
            type_="hotspots",
            round_no=1,
        )
        before_old = (
            coordinator.run_dir / "round-1" / "hotspots.json"
        ).read_bytes()
        outcome = coordinator._apply_decision(  # noqa: SLF001
            TickOutcome(phase=pm.OPERATOR_TUNING, round_no=1),
            pm.Decision(
                target=pm.F_DISTILL,
                reason=pm.ExitReason.REJECT_BELOW_THRESHOLD,
            ),
            pm.OPERATOR_TUNING,
        )
        assert outcome.transition
        assert coordinator.machine.round_no == 2
        # 账本面：carry 进新轮轮私有位（杠下拒＝under_threshold 非判死、
        # pending 原样照搬——既有消费者零改动）
        new_ledger = json.loads(
            (coordinator.run_dir / "round-2" / "hotspots.json").read_text(
                encoding="utf-8"
            )
        )
        by_op = {item["op"]: item for item in new_ledger["candidates"]}
        assert by_op["GroupedMatmul"]["status"] == "under_threshold"
        assert by_op["other.op"]["status"] == "pending"
        assert (
            coordinator.run_dir / "round-1" / "hotspots.json"
        ).read_bytes() == before_old, "旧轮账本原样留档"
        # 先验面：run 级共享位在场、蒸自旧轮（指纹记旧轮）、不占轮私有名
        neutral = coordinator.run_dir / "hotspots_neutral.json"
        assert neutral.is_file(), "共享位与轮私有账本分名并存"
        stored = json.loads(neutral.read_text(encoding="utf-8"))
        assert stored["stack_fingerprint"]["round_no"] == 1, "先验蒸自旧轮材料"
        assert not (
            coordinator.run_dir / "round-2" / "hotspots_neutral.json"
        ).exists(), "写侧只写共享位，不落轮私有旧位"
    finally:
        coordinator.close()


def test_non_rolling_edges_do_not_maintain(tmp_path):
    """第 3 处的判据＝换轮边（machine.rolls_round 单源）：非换轮迁移不刷——
    轮号不动的边界没有「新轮无先验」问题。OT→REDEPLOY 的保底回桌迁移不碰
    判据材料（predicate_inputs 缺席＝迁移照走、处置只记账），正适合当阴性
    对照：同一相位、同样材料在场，只是边不换轮。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _seed_profile_material(coordinator)
        outcome = coordinator._apply_decision(  # noqa: SLF001
            TickOutcome(phase=pm.OPERATOR_TUNING, round_no=1),
            pm.Decision(
                target=pm.REDEPLOY,
                reason=pm.ExitReason.ESCORT_FINAL_REVIEW,
            ),
            pm.OPERATOR_TUNING,
        )
        assert outcome.transition, "非换轮迁移照走"
        assert coordinator.machine.round_no == 1, "轮号不动"
        assert not coordinator.store.events(event_type="hotspots_neutral_distilled")
    finally:
        coordinator.close()


def test_decide_continue_edge_maintains_before_the_shift(tmp_path):
    """DECIDE 判卷 continue（→E′ 重测、宏循环边）挂轮转移前 hook——挂点在
    advance 之前＝事件账取旧轮、材料基线旧轮、迁移后轮号翻页。本钉守该
    行为不回退（谓词改道单源 hangs_pre_round_shift）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.DECIDE
        _seed_profile_material(coordinator)
        outcome = coordinator._apply_decision(  # noqa: SLF001
            TickOutcome(phase=pm.DECIDE, round_no=1),
            pm.Decision(
                target=pm.E_PRIME_REPROFILE, reason=pm.ExitReason.KEEP_CONTINUE
            ),
            pm.DECIDE,
        )
        assert outcome.transition == f"{pm.DECIDE} → {pm.E_PRIME_REPROFILE}"
        assert coordinator.machine.round_no == 2, "continue 边：宏循环翻页"
        distilled = coordinator.store.events(event_type="hotspots_neutral_distilled")
        assert distilled, "判卷完成推进前刷了中性先验"
        assert distilled[-1]["payload"]["site"] == "pre_round_shift"
        assert distilled[-1]["payload"]["rel"] == "hotspots_neutral.json", "共享位"
        assert distilled[-1]["phase"] == pm.DECIDE
        assert distilled[-1]["round_no"] == 1, "材料基线取旧轮（转移前语义）"
    finally:
        coordinator.close()


def test_decide_rollback_edge_maintains_without_rolling(tmp_path):
    """DECIDE 判卷判回退（→ROLLBACK）挂 hook——
    ROLLBACK 轮的 OT op-bench 材料是三面唯一覆盖者之一（无 keep 则 post_keep
    不点火、回退轮之后才轮到 ROLLBACK→DECIDE 重判）。回退边不翻轮号，「旧轮」
    语义天然成立；无 qualified_snapshot.json 即非 ESCORT 轮，护送终审处置
    （_finalize_escort_rejection）不该被触发。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.DECIDE
        _seed_profile_material(coordinator)
        outcome = coordinator._apply_decision(  # noqa: SLF001
            TickOutcome(phase=pm.DECIDE, round_no=1),
            pm.Decision(
                target=pm.ROLLBACK, reason=pm.ExitReason.ROLLBACK_CONTINUE
            ),
            pm.DECIDE,
        )
        assert outcome.transition == f"{pm.DECIDE} → {pm.ROLLBACK}"
        assert coordinator.machine.round_no == 1, "回退边不翻页"
        distilled = coordinator.store.events(event_type="hotspots_neutral_distilled")
        assert distilled, "回退边推进前刷了中性先验"
        assert distilled[-1]["payload"]["site"] == "pre_round_shift"
        assert distilled[-1]["phase"] == pm.DECIDE
    finally:
        coordinator.close()


def test_decide_close_edge_maintains_the_final_round(tmp_path):
    """DECIDE 判卷终局（→CLOSE）挂 hook——终局轮
    末批材料没有下一个 profile_tail 接手，不在此刷就永久搁浅（本挂点是其
    唯一覆盖者）。挂点在 advance 与收口动作（终报/停服/auto retire）之前，
    维持失败不拦收口（fail-soft 已保）。收口照走＝stop_reason=closed。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.DECIDE
        _seed_profile_material(coordinator)
        outcome = coordinator._apply_decision(  # noqa: SLF001
            TickOutcome(phase=pm.DECIDE, round_no=1),
            pm.Decision(
                target=pm.CLOSE, reason=pm.ExitReason.STOP_MAX_ROUNDS
            ),
            pm.DECIDE,
        )
        assert outcome.stop_reason == "closed", "维持不拦收口"
        assert coordinator.machine.is_terminal
        assert coordinator.machine.round_no == 1, "终局边不翻页"
        distilled = coordinator.store.events(event_type="hotspots_neutral_distilled")
        assert distilled, "终局轮末批材料推进前刷了中性先验"
        assert distilled[-1]["payload"]["site"] == "pre_round_shift"
        assert distilled[-1]["phase"] == pm.DECIDE
        assert distilled[-1]["round_no"] == 1, "终局轮＝最后一个旧轮"
    finally:
        coordinator.close()


def test_decide_blocked_edge_does_not_maintain(tmp_path):
    """拓宽的另一半阴性对照：DECIDE→BLOCKED 不挂——停车态归 resume 机制，
    解除回流程相位后 hook 自会接管，挂了只会在 resume 时白蒸一次再被指纹门
    重用（钉位原文照录）。停车照走＝stop_reason=blocked。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.DECIDE
        _seed_profile_material(coordinator)
        outcome = coordinator._apply_decision(  # noqa: SLF001
            TickOutcome(phase=pm.DECIDE, round_no=1),
            pm.Decision(
                target=pm.BLOCKED,
                reason="needs_review",
                blocked_reason="BLOCKED_RECONCILE",
            ),
            pm.DECIDE,
        )
        assert outcome.stop_reason == "blocked", "停车照走"
        assert coordinator.machine.is_blocked
        assert not coordinator.store.events(event_type="hotspots_neutral_distilled"), (
            "BLOCKED 出边不挂 hook——resume 解除后由流程相位挂点接管"
        )
    finally:
        coordinator.close()


def test_agent_proposals_go_through_the_gate(tmp_path):
    """提案经门禁：不可提案的动作被软拒绝，不会变成任务。

    提案方唯一的特权是"能决定做什么"，不是"能绕过派发层"。
    """
    runner = FakeRunner(
        submissions=[("PROPOSE_ACTION", {"action_name": "bench.perf"}, [])]
    )
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.tick()
        assert coordinator.store.tasks_by_round(1) == []
        denials = coordinator.store.events(event_type="policy_denial")
        assert denials and denials[0]["payload"]["rule"] == "coordinator_managed_action"
    finally:
        coordinator.close()


def test_accepted_proposal_is_dispatched_like_any_other_task(tmp_path):
    """接纳的提案走同一条派发路径——同样记事件、同样受约束。"""
    runner = FakeRunner(
        submissions=[
            (
                "PROPOSE_ACTION",
                {
                    "action_name": "attribution.analyze",
                    "args": {
                        "scope": "rank0 decode",
                        "candidates": [
                            {
                                "op": "demo_op",
                                "source": "vllm-ascend",
                                "score_pct": 13.3,
                            }
                        ],
                        "non_operator": False,
                        "rationale": "瓶颈在算子面，demo 候选占首",
                        "expected_leverage_pct": 5.0,
                        "facts": ["op_shape_topn.csv 排行"],
                    },
                },
                ["profile_manifest"],
            ),
        ]
    )
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        outcome = coordinator.tick()
        assert outcome.tasks  # 已派发
        rows = coordinator.store.tasks_by_round(1)
        assert rows and rows[0]["kind"] == "attribution.analyze"
    finally:
        coordinator.close()


def test_one_invocation_per_run(tmp_path):
    """一次 run 最多调起一次：agent 跑完仍不放行就停在交接点，下次 resume 才再起。

    这是唯一会烧 token 的动作——在一次 run 里连起到上限，最坏情况是无人看着烧掉三轮；
    而每次 resume 之间有人看一眼交接提示（里面带着上一轮的被拒理由）。
    """
    runner = FakeRunner(
        submissions=[("PROPOSE_ACTION", {"action_name": "bench.perf"}, [])]
    )
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        outcome = coordinator.run(max_ticks=10)
        assert outcome.stop_reason == "handoff"
        assert len(coordinator.store.events(event_type="agent_invoked")) == 1
    finally:
        coordinator.close()


def test_agent_invocations_are_capped_across_resumes(tmp_path, monkeypatch):
    """跨 resume 的累计调起次数有上限，到顶不再自动调起。

    **软拒绝不计入失败**，故失败计数那条护栏管不住一个反复提案被拒的 agent——
    反复 resume 而每次都产不出合规产物时，就靠这条上限止损。
    默认 None 不设上限（11-05 用户直令一次跑到底），本用例设回 3 钉机制；
    默认行为由 test_agent_invocations_uncapped_by_default 双向对照。
    """
    monkeypatch.setattr(
        "msagent.tuner_orchestrator.coordinator.MAX_AGENT_INVOCATIONS", 3
    )
    runner = FakeRunner(
        submissions=[("PROPOSE_ACTION", {"action_name": "bench.perf"}, [])]
    )
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        for _ in range(3 + 2):  # 模拟多次 resume
            coordinator.tick()
        invoked = coordinator.store.events(event_type="agent_invoked")
        assert len(invoked) == 3
        assert "不再自动调起" in coordinator.tick().detail
    finally:
        coordinator.close()


def test_agent_invocations_uncapped_by_default(tmp_path):
    """默认 MAX_AGENT_INVOCATIONS=None：调起不设次数上限，一次跑到底。

    11-05 用户直令：额度护栏当年防编排器 bug 期空烧额度，bug 收敛后取消。
    与 capped 用例同一场景对照：None 下烧过旧上限（3 发）后第 4、5 次仍照常起，
    且不因次数退回人工。
    """
    from msagent.tuner_orchestrator import coordinator as coordinator_mod

    assert coordinator_mod.MAX_AGENT_INVOCATIONS is None, "默认必须是不设上限"
    runner = FakeRunner(
        submissions=[("PROPOSE_ACTION", {"action_name": "bench.perf"}, [])]
    )
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        for _ in range(5):
            outcome = coordinator.tick()
            assert "不再自动调起" not in (outcome.detail or "")
        assert len(coordinator.store.events(event_type="agent_invoked")) == 5
    finally:
        coordinator.close()


def test_runner_failure_falls_back_to_handoff(tmp_path):
    """调起失败退回交接提示，不判阻塞、不重试。

    网关抖动与预算耗尽都属常态；判成阻塞会让一次抖动需要人工解除。
    """
    runner = FakeRunner(ok=False)
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        outcome = coordinator.tick()
        assert outcome.stop_reason == "handoff"
        assert "调起失败" in outcome.detail
    finally:
        coordinator.close()


# ------------------------------------------- 自环重入防转（1.95 r2 空转实锤）
#
# 真机形态：agent 收工后把上一轮判死的算子留在 selected 位，AT-4 门每 tick
# 拦下转 next_candidate 自环——自环不写任何盘面产物，冻结重出同一份输入、再出
# 同一条决策，1.1s/tick 数百连转零任务（pingpong 熔断对自环豁免、idle 视迁移
# 为进展、max-ticks 拦在千位之后）。护网语义：首次自环照常 apply 落历史（审计
# 有痕），第二次同形态重入＝盘面未变＝转起会话换产物；起不了或换不动＝停交接
# 点，决策明细（禁令名单）并入交接提示。


def _at4_self_loop_overrides() -> dict:
    """出：把 G 派生冻结输入钉成「AT-4 禁令自环」形态的最小覆盖集。

    AT-1/2/3/5/6/7 全真、AT-4 假 → decide 走 next_candidate 自环分支。
    """
    return {
        "hotspots_present": True,
        "hotspots_schema_ok": True,
        "non_operator_bottleneck": False,
        "candidates_selected": ["demo_op"],
        "readmission_banned": ["demo_op"],
        "readmission_ok": False,
        "readmission_ban_enabled": True,
        "selected_has_source_path": True,
        "selected_shapes_count": 1,
        "selected_source": "vllm-ascend",
        "selected_needs_external_source": False,
        "candidates_pending": 3,
    }


def test_repeated_self_loop_parks_at_handoff_instead_of_spinning(tmp_path):
    """未开自动调起时：自环重入不再 apply、停交接点——决策明细并入提示。"""
    coordinator = make_coordinator(
        tmp_path, params={"predicate_overrides": _at4_self_loop_overrides()}
    )
    coordinator.machine.state.phase = pm.G_PLAN
    try:
        first = coordinator.tick()
        # 首次自环照常执行：阶段留在原位、历史落一条（审计有痕）
        assert first.phase == pm.G_PLAN
        second = coordinator.tick()
        assert second.stop_reason == "handoff"
        assert "准入禁令" in (second.detail or "")
        # 只此一条自环历史：第二次重入没有再 apply（空转被掐断在第二步）
        loops = [
            e
            for e in coordinator.machine.state.history
            if e["from"] == pm.G_PLAN and e["to"] == pm.G_PLAN
        ]
        assert len(loops) == 1
    finally:
        coordinator.close()


def test_repeated_self_loop_asks_the_agent_to_reselect_and_advances(tmp_path):
    """开了自动调起时：重入唤起会话换产物——select 落新 selected 后判进算子调优。

    全真文件链（非 override 钉值）：禁令档案拦 demo_op、池里 other_op 可换选，
    FakeRunner 经通道提案 attribution.select(other_op)——通道任务在调起内同步
    执行（_dispatch_agent_tasks），落盘后重冻读到新 selected，AT-4 解除。
    """
    from test_predicates import _write_rejected_archive, _write_selected_pool

    runner = FakeRunner(
        submissions=[
            (
                "PROPOSE_ACTION",
                {
                    "action_name": "attribution.select",
                    "args": {"op": "other_op", "dsl": "triton"},
                },
                ["score_pct", "shapes_topn", "capability"],
            )
        ]
    )
    coordinator = agent_coordinator(tmp_path, runner)
    _write_selected_pool(coordinator.run_dir)
    _write_rejected_archive(
        coordinator.run_dir,
        {"demo_op": {"round": 1, "reason": "reject_declared_negative"}},
    )
    try:
        first = coordinator.tick()
        assert first.phase == pm.G_PLAN  # 首次自环：apply 落账
        second = coordinator.tick()
        assert len(runner.requests) == 1  # 重入唤起了会话（不是直接 apply）
        # TickOutcome.phase 是 tick 起点快照（_apply_decision 只写 transition
        # /progressed 不回写 phase），迁移面看 transition 串
        assert second.transition == f"{pm.G_PLAN} → {pm.OPERATOR_TUNING}"
        assert second.progressed is True  # 换选后判进算子调优
        # 池面真换了：other_op 是唯一 selected
        pool = json.loads(
            (coordinator.run_dir / "round-1" / "hotspots.json").read_text(
                encoding="utf-8"
            )
        )
        selected = [c["op"] for c in pool["candidates"] if c["status"] == "selected"]
        assert selected == ["other_op"]
    finally:
        coordinator.close()


# --------------------------------- 会话窗口的越轨写入恢复

# 本节用的已登记产物。放 round-1/attribution/ 下，与交接阶段的真实产物同构。
DIRTY_REL = "round-1/attribution/comparison.md"


class OutOfChannelRunner(FakeRunner):
    """会话期间用文件工具直接改写已登记产物——真机 #31 a31'' 的形状。

    FakeRunner 只经通道提交；本类补"绕过通道直接落盘"这一手。真机上 agent 有
    框架文件工具（edit_file 等），这条路真实存在，且不经过任何 intent。
    """

    def __init__(self, rel_path: str, content: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.rel_path = rel_path
        self.dirty_content = content

    def __call__(self, request):
        (Path(request.run_dir) / self.rel_path).write_text(
            self.dirty_content, encoding="utf-8"
        )
        return super().__call__(request)


def test_out_of_channel_write_is_quarantined_and_restored(tmp_path):
    """会话窗口内的越轨写入：改动版隔离留证、登记版从副本恢复，run 不停。

    真机 #31 的形状：op_converged=true 被自己的证据文件卡死在出口前——事后门
    拦得下，但拦下即死锁。会话结束的差集恢复让判定依据回到登记内容，同 tick
    的冻结判定照常进行。
    """
    runner = OutOfChannelRunner(DIRTY_REL, "原始对照 + 越轨扩写（含对 stop_state 的勘误）")
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.artifacts.write_text(DIRTY_REL, "原始对照", round_no=1)
        outcome = coordinator.tick()
        # 登记版已恢复，同 tick 冻结判定不再被绊
        assert (coordinator.run_dir / DIRTY_REL).read_text(encoding="utf-8") == "原始对照"
        ok, _ = coordinator.artifacts.verify(DIRTY_REL)
        assert ok is True
        assert coordinator.machine.is_blocked is False
        # 改动版留证：隔离件内容是越轨版，事件带登记/实测摘要与隔离位置
        events = coordinator.store.events(event_type="artifact_restored")
        assert len(events) == 1
        payload = events[0]["payload"]
        assert payload["path"] == DIRTY_REL and payload["restored"] is True
        quarantined = coordinator.run_dir / str(payload["quarantined_rel"])
        assert "越轨扩写" in quarantined.read_text(encoding="utf-8")
        assert str(payload["quarantined_rel"]).endswith(payload["observed_sha256"][:12])
        # 给人看的一面：tick 详情要说得清发生了什么
        assert "越轨写入" in (outcome.detail or "")
    finally:
        coordinator.close()


def test_preexisting_dirt_hits_the_gate_before_any_session(tmp_path):
    """会话开始前就脏的产物由门禁拦下——恢复机制不得替人抹掉外部篡改。

    交接分支在 tick 顶部冻结判定（tamper 先于一切阶段谓词），预先存在的脏会让
    tick 直接 BLOCKED，会话根本不起。若恢复机制在这里"顺手恢复"，外部篡改就被
    静默洗白成正常产物了——差集归因只认本会话窗口内出现的脏。
    """
    runner = FakeRunner()  # 就算起了会话也是干净的
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.artifacts.write_text(DIRTY_REL, "原始对照", round_no=1)
        (coordinator.run_dir / DIRTY_REL).write_text("会话之前就被改了", encoding="utf-8")
        coordinator.tick()
        assert coordinator.machine.is_blocked
        assert "ROUND_ARTIFACT" in str(coordinator.machine.state.blocked_reason)
        # 门禁拦下，会话未起，无恢复事件，文件保持脏（人去看）
        assert runner.requests == []
        assert coordinator.store.events(event_type="artifact_restored") == []
        assert coordinator.store.events(event_type="artifact_out_of_channel") == []
        assert "会话之前就被改了" in (coordinator.run_dir / DIRTY_REL).read_text(
            encoding="utf-8"
        )
    finally:
        coordinator.close()


def test_unrecoverable_write_is_recorded_and_left_for_the_gate(tmp_path):
    """无副本（存量 run、留底失败）时恢复不了：记事件说明，判定留给门禁。

    与没有恢复机制时的行为一致，不更糟——退路是既有的人工通道
    （resume --accept-artifact）。
    """
    runner = OutOfChannelRunner(DIRTY_REL, "无副本也拦不住我")
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.artifacts.write_text(DIRTY_REL, "原始对照", round_no=1)
        # 模拟存量 run：登记发生在留底机制之前，没有副本
        (coordinator.run_dir / "state/artifact-backup" / DIRTY_REL).unlink()
        coordinator.tick()
        events = coordinator.store.events(event_type="artifact_out_of_channel")
        assert len(events) == 1
        assert events[0]["payload"]["error"] == "无登记副本"
        assert "无副本也拦不住我" in (coordinator.run_dir / DIRTY_REL).read_text(
            encoding="utf-8"
        )
        assert coordinator.machine.is_blocked
    finally:
        coordinator.close()


def test_cross_round_write_is_swept_too(tmp_path):
    """会话改**旧轮**登记产物同样是越轨：全轮扫描把它拦下并恢复。

    emit 守卫与冻结门都按当前轮圈定（每条提交/每 tick 一查，全量撑不起），跨轮
    改写只靠会话结束的这次全量清点——差集逻辑与同轮完全一致。
    """
    old_rel = "round-0/attribution/comparison.md"  # 会话在 round-1，产物属 round-0
    runner = OutOfChannelRunner(old_rel, "旧轮产物 + 本会话的越轨扩写")
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.artifacts.write_text(old_rel, "旧轮登记版", round_no=0)
        coordinator.tick()
        assert (coordinator.run_dir / old_rel).read_text(encoding="utf-8") == "旧轮登记版"
        events = coordinator.store.events(event_type="artifact_restored")
        assert len(events) == 1
        assert events[0]["payload"]["path"] == old_rel
        assert coordinator.machine.is_blocked is False
    finally:
        coordinator.close()


def test_runner_exception_is_contained(tmp_path):
    """runner 违约抛异常时 tick 不崩——契约要求不抛，但不能指望它守约。"""
    runner = FakeRunner(raises=True)
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        outcome = coordinator.tick()
        assert outcome.stop_reason == "handoff"
        finished = coordinator.store.events(event_type="agent_finished")
        assert finished and finished[-1]["payload"]["ok"] is False
    finally:
        coordinator.close()


def test_agent_run_is_recorded_for_audit(tmp_path):
    """调起与结束各记一条事件，含提交/接纳/被拒计数。

    没有这两条，事后无从知道"这一轮 agent 做了什么、花了多少"。
    """
    runner = FakeRunner(
        submissions=[
            (
                "PROPOSE_ACTION",
                {
                    "action_name": "attribution.analyze",
                    "args": {
                        "scope": "rank0 decode",
                        "candidates": [
                            {
                                "op": "demo_op",
                                "source": "vllm-ascend",
                                "score_pct": 13.3,
                            }
                        ],
                        "non_operator": False,
                        "rationale": "瓶颈在算子面，demo 候选占首",
                        "expected_leverage_pct": 5.0,
                        "facts": ["op_shape_topn.csv 排行"],
                    },
                },
                ["profile_manifest"],
            ),
            ("PROPOSE_ACTION", {"action_name": "bench.perf"}, []),
        ]
    )
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.tick()
        payload = coordinator.store.events(event_type="agent_finished")[-1]["payload"]
        assert payload["intents"] == 2
        assert payload["accepted"] == 1 and payload["denied"] == 1
        assert payload["dispatched"] == 1
    finally:
        coordinator.close()


def test_agent_cannot_self_report_its_phase(tmp_path):
    """agent 在 payload 里自报阶段无效——阶段由控制面绑定。

    否则它声明"我在 OPERATOR_TUNING"就绕过了阶段 scope 检查。
    """
    runner = FakeRunner(
        submissions=[
            (
                "PROPOSE_ACTION",
                {"action_name": "op.edit", "phase": pm.OPERATOR_TUNING},
                ["bound_verdict"],
            ),
        ]
    )
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.tick()
        assert coordinator.store.tasks_by_round(1) == []
        rules = [
            e["payload"]["rule"]
            for e in coordinator.store.events(event_type="policy_denial")
        ]
        assert "action_not_in_phase" in rules
    finally:
        coordinator.close()


def test_agent_detail_does_not_clobber_the_reconcile_message(tmp_path):
    """调起相关的说明追加而非覆盖——校准处置那条不能被静默丢掉。

    本 tick 开头 reconcile 若处置过残留，说明写在同一个 detail 里；用赋值会把它冲掉，
    而"算出了诊断又扔掉"正是交接边界丢弃 27 条校验错误的同一类错误。
    """
    runner = FakeRunner(ok=False)
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        outcome = TickOutcome(phase=pm.G_PLAN, round_no=1)
        outcome.detail = "校准处置 1 个孤儿服务回收"
        coordinator._invoke_agent(outcome, pm.G_PLAN, 1)  # noqa: SLF001
        assert "校准处置" in outcome.detail
        assert "调起失败" in outcome.detail
    finally:
        coordinator.close()


def test_cap_message_keeps_the_reconcile_message(tmp_path, monkeypatch):
    """到达调起上限时同样追加，不冲掉前面的说明（默认不设上限，本用例设回 3）。"""
    monkeypatch.setattr(
        "msagent.tuner_orchestrator.coordinator.MAX_AGENT_INVOCATIONS", 3
    )
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        for _ in range(3):
            coordinator.tick()
        outcome = TickOutcome(phase=pm.G_PLAN, round_no=1)
        outcome.detail = "校准处置 1 个过期租约释放"
        coordinator._invoke_agent(outcome, pm.G_PLAN, 1)  # noqa: SLF001
        assert "校准处置" in outcome.detail
        assert "不再自动调起" in outcome.detail
    finally:
        coordinator.close()


def test_cap_message_names_the_count(tmp_path, monkeypatch):
    """上限文案要说清"已调起几次"，不能只剩"次仍未产出"。

    部署侧 grep 时看到的行首像被截掉一截，实测是 grep 的问题而非文案缺字；此用例把
    完整形态钉住，以后真缺字会变红。默认不设上限，本用例设回 3。
    """
    monkeypatch.setattr(
        "msagent.tuner_orchestrator.coordinator.MAX_AGENT_INVOCATIONS", 3
    )
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        for _ in range(3):
            coordinator.tick()
        detail = coordinator.tick().detail
        assert "已调起 agent 3 次仍未产出合规产物" in detail
        assert detail.lstrip().startswith(pm.G_PLAN)
    finally:
        coordinator.close()


def test_the_cap_counts_per_phase_and_round(tmp_path, monkeypatch):
    """上限按「阶段×轮」计数：换轮或换阶段都重新起算（本用例设回 3）。

    防的是"同一阶段同一轮里反复 resume 烧 token 而无进展"；轮次推进或阶段
    迁移本身就是进展——进展了就不该被旧账挡住。计数的过滤面与失败计数同形
    （phase+round_no 双键），旧轮的调起不顶新轮的账。默认不设上限，
    机制保留供设回。
    """
    monkeypatch.setattr(
        "msagent.tuner_orchestrator.coordinator.MAX_AGENT_INVOCATIONS", 3
    )
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        # 同阶段同轮：烧满三发
        for _ in range(3):
            assert coordinator._invoke_agent(  # noqa: SLF001
                TickOutcome(phase=pm.G_PLAN, round_no=1), pm.G_PLAN, 1
            )
        assert not coordinator._invoke_agent(  # noqa: SLF001
            TickOutcome(phase=pm.G_PLAN, round_no=1), pm.G_PLAN, 1
        )
        # 换轮：新轮新账，照常起
        assert coordinator._invoke_agent(  # noqa: SLF001
            TickOutcome(phase=pm.G_PLAN, round_no=2), pm.G_PLAN, 2
        )
        # 换阶段：同样重新计数
        assert coordinator._invoke_agent(  # noqa: SLF001
            TickOutcome(phase=pm.OPERATOR_TUNING, round_no=2), pm.OPERATOR_TUNING, 2
        )
    finally:
        coordinator.close()


# ------------------------------------------------- 失败计数按代码版本分段


def _seed_failed(store: Any, kind: str, phase: str, stamps: list[str]) -> None:
    """入：``store`` 控制态、``kind`` 动作、``phase`` 阶段、``stamps`` 完成时刻。
    出：无（直接写失败任务行）。

    绕过派发层直接插行：这里要造的是**上一份代码留下的历史账**，而那份代码在本
    进程里已经不存在了，没法用正常路径产生。
    """
    for index, stamp in enumerate(stamps):
        store._conn.execute(
            "INSERT INTO tasks (task_id, run_id, phase, round_no, kind, state,"
            " created_at, finished_at) VALUES (?,?,?,?,?,'failed',?,?)",
            (f"seed-{kind}-{index}-{stamp}", store.run_id, phase, 1, kind, stamp, stamp),
        )
    store._conn.commit()


def test_old_failures_are_not_counted_after_code_change(tmp_path):
    """换了代码，旧账不再算在新代码头上。

    这是真机那次完整白跑的直接产物：四个 `op.baseline` 由不含防护的旧代码派出、
    必然失败，而修好之后那 4 次仍压在计数里，使新代码第一次失败就立刻阻塞。
    阈值要拦的是"再试多少次结果都一样"，**而这句话只在代码没变时为真**。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_failed(
            coordinator.store,
            "op.baseline",
            pm.OPERATOR_TUNING,
            [
                "2026-10-22T04:16:35+00:00",
                "2026-10-22T04:16:36+00:00",
                "2026-10-22T04:16:37+00:00",
                "2026-10-22T04:25:21+00:00",
            ],
        )
        # 本进程构造时已落下分界点（该 run 此前没有身份记录 → 判为代码换过）
        assert coordinator._code["changed"] is True
        assert coordinator._code["since"]
        counted = coordinator._repeated_failures(pm.OPERATOR_TUNING, 1, "op.baseline")
        assert counted == 0, "分界点之前的失败应被赦免"
    finally:
        coordinator.close()


def test_failures_after_the_boundary_still_count(tmp_path):
    """赦免只针对分界点之前：之后的失败照常累积，护栏不被掏空。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_failed(
            coordinator.store,
            "op.baseline",
            pm.OPERATOR_TUNING,
            ["2026-10-22T04:16:35+00:00", "2099-01-01T00:00:00+00:00"],
        )
        counted = coordinator._repeated_failures(pm.OPERATOR_TUNING, 1, "op.baseline")
        assert counted == 1
    finally:
        coordinator.close()


def test_failures_all_count_when_identity_unchanged(tmp_path):
    """身份没变时全部历史照算——代码没换就没有赦免的理由。"""
    from msagent.tuner_orchestrator.state import codeid

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir(exist_ok=True)
    (run_dir / "state").mkdir(parents=True, exist_ok=True)
    codeid.state_path(run_dir).write_text(
        json.dumps({**codeid.compute(), "since": ""}), encoding="utf-8"
    )
    coordinator = make_coordinator(tmp_path)
    try:
        assert coordinator._code["changed"] is False
        _seed_failed(
            coordinator.store,
            "op.baseline",
            pm.OPERATOR_TUNING,
            ["2026-10-22T04:16:35+00:00", "2026-10-22T04:16:36+00:00"],
        )
        counted = coordinator._repeated_failures(pm.OPERATOR_TUNING, 1, "op.baseline")
        assert counted == 2
    finally:
        coordinator.close()


def test_code_change_is_recorded_as_an_event(tmp_path):
    """代码变化落事件——否则"这个 run 期间换过代码"这件事只能靠回忆。

    真机那次排查之所以要三轮，正是因为"派任务的是哪份代码"在账上没有记录。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        events = coordinator.store.events(event_type="code_change")
        assert len(events) == 1
        payload = events[0]["payload"]
        assert payload["code_id"] != "unknown"
        assert payload["failures_counted_since"]
    finally:
        coordinator.close()


# ------------------------------------------------- 失败计数按解除阻塞分段


def _seed_unblocked(store: Any, ts: str) -> None:
    """入：``store`` 控制态、``ts`` 解除时刻。出：无（直插 ``run_unblocked`` 事件行）。

    绕过 ``coordinator.unblock`` 直插：这里要造的是**解除时点之后的账**，分界
    语义只关心事件 ts，不必先搭一个阻塞现场。
    """
    store._conn.execute(
        "INSERT INTO events (run_id, ts, type, phase, round_no, payload_json)"
        " VALUES (?,?,?,?,1,'{}')",
        (store.run_id, ts, "run_unblocked", ""),
    )
    store._conn.commit()


def test_old_failures_are_not_counted_after_unblock(tmp_path):
    """解除阻塞即失败账分界点：之前的旧失败不压在重试头上。

    真机 r11 实锤（11-08 件1）：DT_DOUBLE 量具病熔断（计数 3）后 --unblock
    恢复，原样重试一次即第 4 败当场再熔断、零 agent 会话——量具修复环
    （#51/#53 窗的停派递修法）被旧计数结构性挡在门外。解除后计数重起，
    重试的失败才进新账。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_failed(
            coordinator.store,
            "op.baseline",
            pm.OPERATOR_TUNING,
            ["2099-01-01T00:00:00+00:00", "2099-01-02T00:00:00+00:00"],
        )
        assert (
            coordinator._repeated_failures(pm.OPERATOR_TUNING, 1, "op.baseline") == 2
        ), "分界点尚未存在时照常计数"
        _seed_unblocked(coordinator.store, "2099-06-01T00:00:00+00:00")
        counted = coordinator._repeated_failures(pm.OPERATOR_TUNING, 1, "op.baseline")
        assert counted == 0, "解除时刻之前的失败应被赦免"
        _seed_failed(
            coordinator.store,
            "op.baseline",
            pm.OPERATOR_TUNING,
            ["2099-07-01T00:00:00+00:00"],
        )
        counted = coordinator._repeated_failures(pm.OPERATOR_TUNING, 1, "op.baseline")
        assert counted == 1, "解除之后的失败照常进新账——兜底不被掏空"
    finally:
        coordinator.close()


def test_unblock_boundary_yields_to_a_later_code_boundary(tmp_path):
    """两条分界取较晚者：解除之后又换了代码，代码分界接管起算。

    解除断点不该把边界**回退**到更早——代码分界赦免的旧账不能被一个更早的
    解除时刻重新拉回计数。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        # 解除时刻（2020）早于本进程的代码分界（构造时落下的 now）：边界应仍由
        # 代码分界说了算
        _seed_unblocked(coordinator.store, "2020-01-01T00:00:00+00:00")
        _seed_failed(
            coordinator.store,
            "op.baseline",
            pm.OPERATOR_TUNING,
            ["2020-06-01T00:00:00+00:00"],
        )
        counted = coordinator._repeated_failures(pm.OPERATOR_TUNING, 1, "op.baseline")
        assert counted == 0, "更晚的代码分界继续赦免旧账，解除断点不回退边界"
    finally:
        coordinator.close()


def test_unblock_records_the_boundary_event(tmp_path):
    """真解除落 ``run_unblocked`` 事件——分界点的审计锚，排障时答「何时解的」。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.advance(
            pm.Decision(
                target=pm.BLOCKED,
                reason="blocked_test",
                blocked_reason="BLOCKED_RECONCILE",
                detail="测试阻塞",
            )
        )
        assert coordinator.machine.is_blocked
        coordinator.unblock(detail="命令行解除")
        events = coordinator.store.events(event_type="run_unblocked")
        assert len(events) == 1
        assert events[0]["payload"]["detail"] == "命令行解除"
        assert events[0]["ts"], "分界点靠事件 ts 起算，空 ts 等于没有分界"
    finally:
        coordinator.close()


def test_unblock_without_a_real_block_writes_no_boundary(tmp_path):
    """非阻塞态的 unblock 是幂等空操作——不落分界点。

    否则任何一次顺手调用都能把失败账清零，熔断护栏形同虚设。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        assert not coordinator.machine.is_blocked
        coordinator.unblock(detail="空操作")
        assert coordinator.store.events(event_type="run_unblocked") == []
    finally:
        coordinator.close()


def test_agent_finished_records_the_closing_message(tmp_path):
    """agent 的结束语要落进 ``agent_finished`` 事件。

    收工面（`ok: true`、无 error）与干净收工在事件流上长得一样，"它为什么
    认为自己做完了"只能从结束语回答——消息列表不能只被用来数长度。计数
    说得出做了多少，说不出它在想什么，而早停是个想法问题。
    """
    runner = FakeRunner()
    runner.last_message = "我已取得状态，没有需要我做的事。"
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.tick()
        events = coordinator.store.events(event_type="agent_finished")
        assert events, "没有调起记录"
        assert events[-1]["payload"]["last_message"] == runner.last_message
    finally:
        coordinator.close()


def test_agent_finished_records_unresolved_contract_debt(tmp_path):
    """收口扣押·清点维度：带未清 contract_violation 收工的形态可审计。

    ok:true 收工在事件流上与干净收工长得一样（先测后提被拒、恢复指令明确
    可执行，agent 未走 in-error 恢复即收工——机器事实零核对直进 reject）。
    判据源＝task_done 事件流（error_class 精确匹配，blocked/needs_intervention
    不入账），按 (phase, round) 判定域取数入账；同 kind 后续成功即清
    （良性对照＝op.plan 首提形式拒、重提过门）。
    """
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        # 本会话收工前，该 (phase, round) 域内已有一笔契约拒、其后无同 kind 成功
        coordinator.store.append_event(
            "task_done",
            {
                "task_id": "t-1",
                "kind": "op.edit",
                "status": "failed",
                "error_class": "contract_violation",
            },
            phase=pm.G_PLAN,
            round_no=1,
        )
        coordinator.tick()
        events = coordinator.store.events(event_type="agent_finished")
        assert events, "没有调起记录"
        assert events[-1]["payload"]["unresolved_contracts"] == ["op.edit"]
        # 越域不串：别的 (phase, round) 的契约拒不入本会话的账
        coordinator.store.append_event(
            "task_done",
            {
                "task_id": "t-2",
                "kind": "op.plan",
                "status": "failed",
                "error_class": "contract_violation",
            },
            phase=pm.G_PLAN,
            round_no=2,
        )
        coordinator.tick()
        payload = coordinator.store.events(event_type="agent_finished")[-1]["payload"]
        assert payload["unresolved_contracts"] == ["op.edit"]
    finally:
        coordinator.close()


def test_closing_message_is_truncated_from_the_tail(tmp_path):
    """超长结束语截断后入账，且取**尾部**——收手的理由在最后一段，不在开头。"""
    from msagent.tuner_orchestrator.coordinator import AGENT_MESSAGE_CHARS

    runner = FakeRunner()
    runner.last_message = "开头" + "x" * (AGENT_MESSAGE_CHARS * 2) + "结尾在这里"
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.tick()
        recorded = coordinator.store.events(event_type="agent_finished")[-1]["payload"][
            "last_message"
        ]
        assert len(recorded) == AGENT_MESSAGE_CHARS
        assert recorded.endswith("结尾在这里")
        assert "开头" not in recorded
    finally:
        coordinator.close()


def test_auto_agent_without_a_runner_says_so(tmp_path):
    """开了自动调起而没注入 runner 时要说出来，不能静默跳过。

    此前这条路径一个字都不写，于是"传了 --auto-agent 而没起 agent"在命令行上与
    "根本没开自动调起"长得一样，排查它要去读代码。**静默忽略一个显式传入的开关是
    最难发现的那一类缺陷**。
    """
    coordinator = make_coordinator(tmp_path, params={"auto_agent": True})
    coordinator.machine.state.phase = pm.G_PLAN
    try:
        outcome = coordinator.run(max_ticks=2)
        assert outcome.stop_reason == "handoff"
        assert "agent_runner" in outcome.detail
    finally:
        coordinator.close()


def test_invocation_cap_explains_itself_and_points_at_the_prompt(tmp_path, monkeypatch):
    """到达调起上限时说清是上限、说清计数会按代码版本重算、给出自己驱动的办法。

    不说的后果：修完缺陷之后上限已满，resume 打出的只是一份人工交接契约——
    **那道闸恰好挡住了唯一能证明修对了的那次运行，且挡的时候不说是因为上限**。
    默认不设上限，本用例设回 3 钉机制语义。
    """
    monkeypatch.setattr(
        "msagent.tuner_orchestrator.coordinator.MAX_AGENT_INVOCATIONS", 3
    )
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        for _ in range(3):
            coordinator.store.append_event(
                "agent_invoked",
                {"role": "analyst"},
                phase=pm.G_PLAN,
                round_no=1,
            )
        outcome = coordinator.run(max_ticks=2)
        assert outcome.stop_reason == "handoff"
        assert "3 次" in outcome.detail
        assert "按代码版本分段" in outcome.detail
        assert "handoff-prompt" in outcome.detail
        assert runner.requests == [], "到达上限后不该再起"
    finally:
        coordinator.close()


def test_invocation_cap_is_scoped_to_the_code_version(tmp_path, monkeypatch):
    """换过代码后旧的调起不计入上限——否则修了缺陷也跑不起来。

    这与失败计数是同一条分界语义：上限要防的是"同一份代码反复调起而毫无进展"，
    不是"代码改过之后仍按旧账计数"。默认不设上限，本用例设回 3。
    """
    monkeypatch.setattr(
        "msagent.tuner_orchestrator.coordinator.MAX_AGENT_INVOCATIONS", 3
    )
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        # 分界点之前的调起：直接写一条早于本进程身份分界点的事件
        for _ in range(3 + 2):
            coordinator.store._conn.execute(
                "INSERT INTO events (run_id, ts, type, phase, round_no, payload_json)"
                " VALUES (?,?,?,?,?,?)",
                (
                    coordinator.run_id,
                    "2026-10-22T04:16:35+00:00",
                    "agent_invoked",
                    pm.G_PLAN,
                    1,
                    "{}",
                ),
            )
        coordinator.store._conn.commit()
        assert coordinator._agent_invocations(pm.G_PLAN, 1) == 0
        coordinator.tick()
        assert runner.requests, "旧账被赦免后应当真的起得来"
    finally:
        coordinator.close()


def test_prompt_and_coordinator_agree_on_the_invocation_count(tmp_path):
    """**同一个数只能有一个答案。**

    协调器按代码版本分段算出 `attempt: 1`，而提示词若按全部历史渲染就会给出
    "第 5 次、还剩 0 次"——于是 agent 收到"这是最后一次、不要再做准备工作"，
    而它实际还有两次额度。这个数会直接改变它的行为（放弃准备去硬提一条提案），
    所以不是显示问题。

    这条用例把两处钉在一起：协调器用来定 attempt 的那个计数，必须等于提示词渲染
    用的那个。
    """
    from msagent.tuner_orchestrator.agents.projection import project

    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        # 分界点之前的旧账：协调器与提示词都该忽略它们
        for _ in range(5):
            coordinator.store._conn.execute(
                "INSERT INTO events (run_id, ts, type, phase, round_no, payload_json)"
                " VALUES (?,?,?,?,?,?)",
                (
                    coordinator.run_id,
                    "2026-10-22T04:16:35+00:00",
                    "agent_invoked",
                    pm.G_PLAN,
                    1,
                    "{}",
                ),
            )
        coordinator.store._conn.commit()

        projected = project(
            coordinator.run_dir,
            phase=pm.G_PLAN,
            round_no=1,
            store=coordinator.store,
        )
        assert projected.invocations_used == coordinator._agent_invocations(
            pm.G_PLAN, 1
        )
        assert projected.invocations_used == 0
    finally:
        coordinator.close()


def test_the_previous_note_survives_a_code_change(tmp_path):
    """额度按代码版本重算，但上次留下的工作计划不随之消失——这处不对称是有意的。

    额度是一道防"同一份代码反复调起而毫无进展"的护栏；而 agent 上次写出来的脚本与
    它的计划不会因为控制面升级而失效。按分界点过滤它等于每次升级都让它从头再来，
    而那恰好是这一节要消除的事。
    """
    from msagent.tuner_orchestrator.agents.projection import project

    coordinator = agent_coordinator(tmp_path, FakeRunner())
    try:
        coordinator.store._conn.execute(
            "INSERT INTO events (run_id, ts, type, phase, round_no, payload_json)"
            " VALUES (?,?,?,?,?,?)",
            (
                coordinator.run_id,
                "2026-10-22T04:16:35+00:00",
                "agent_finished",
                pm.G_PLAN,
                1,
                json.dumps({"last_message": "驱动脚本已落盘，下次自验后提案"}),
            ),
        )
        coordinator.store._conn.commit()
        projected = project(
            coordinator.run_dir,
            phase=pm.G_PLAN,
            round_no=1,
            store=coordinator.store,
        )
        assert projected.invocations_used == 0, "额度应已重算"
        assert "驱动脚本已落盘" in projected.last_note, "工作计划不该被一起清掉"
    finally:
        coordinator.close()


def test_session_ids_never_reuse_after_a_code_change(tmp_path):
    """**会话序号不随额度重置**——否则新版的第一调起恢复旧版的会话。

    额度按代码版本分段（重装后重新起算），而会话标识用的是同一个 attempt 数
    ——于是新代码的 attempt:1 撞上旧代码 attempt:1 的线程，调起带着前一天的
    历史开场，而按设计每次调起都该是新会话（"工具不存在"那类陈旧事实正是要从
    跨调起历史里隔离掉的东西）。
    """
    runner = FakeRunner()
    coordinator = agent_coordinator(tmp_path, runner)
    try:
        coordinator.tick()
        first = runner.requests[0].attempt
        coordinator.tick()
        second = runner.requests[1].attempt
        assert second == first + 1, "同版本内序号递增"

        # 分界点之前的旧账：额度该被赦免，但会话序号不该回头
        for _ in range(3):
            coordinator.store._conn.execute(
                "INSERT INTO events (run_id, ts, type, phase, round_no, payload_json)"
                " VALUES (?,?,?,?,?,?)",
                (
                    coordinator.run_id,
                    "2026-10-22T04:16:35+00:00",
                    "agent_invoked",
                    pm.G_PLAN,
                    1,
                    "{}",
                ),
            )
        coordinator.store._conn.commit()
        assert coordinator._agent_invocations(pm.G_PLAN, 1) == 2, "额度按分界点算"
        serial = coordinator._invocation_serial(pm.G_PLAN, 1)
        assert serial == 6, "会话序号数全部历史：两次真实调起 + 三条旧账 + 1"
    finally:
        coordinator.close()


# ------------------------------------------------- 人工接受产物当前内容


def test_accept_artifacts_reregisters_and_silences_the_gate(tmp_path):
    """人工接受产物当前内容：摘要刷新、元信息沿用、事件留痕、门禁转静。

    真机 round-1 的存量现场：op.plan 修正候选池时漏了声明（通道本身已另修），
    登记停留在旧摘要，门禁把有据修正判成篡改。控制面不替人猜"改动是否授权"——
    替人猜就是删门禁——但人看过了就得有把手：接受动作机械地刷新摘要，旧→新
    对照进事件流，事后对账查得到是谁在何时接受的。
    """
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    coordinator = Coordinator(
        run_dir, run_dir.name, params={"intent": {"mode": "full_loop"}}
    )
    try:
        # 候选池登记（旧摘要）后被改——模拟"修正落盘但没走声明"的现场
        coordinator.artifacts.write_json(
            "round-1/hotspots.json",
            {"candidates": [{"op": "demo", "shapes_topn": [["8,157", "bfloat16"]]}]},
            type_="hotspots",
            round_no=1,
        )
        pool = run_dir / "round-1" / "hotspots.json"
        pool.write_text(
            json.dumps(
                {"candidates": [{"op": "demo", "shapes_topn": [["8,157", "int64"]]}]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tampered, _ = coordinator._verify_round_artifacts(1)  # noqa: SLF001
        assert tampered and "hotspots.json" in tampered[0]

        rows = coordinator.accept_artifacts(["round-1/hotspots.json"])
        assert not rows[0].get("error")
        assert rows[0]["old"] != rows[0]["new"], "摘要应刷新为当前内容"

        tampered, _ = coordinator._verify_round_artifacts(1)  # noqa: SLF001
        assert tampered == (), "接受后门禁应转静"

        # 沿用最近一次登记的元信息：产物属于哪一轮、是什么类型不由接受改写
        record = coordinator.store.get_artifact("round-1/hotspots.json")
        assert record["round_no"] == 1
        assert record["type"] == "hotspots"
        assert record["produced_by_task"] == "cli:accept_artifact"
        events = coordinator.store.events(event_type="artifact_accepted")
        assert events and events[-1]["payload"]["path"] == "round-1/hotspots.json"
        assert events[-1]["payload"]["old_sha256"] == rows[0]["old"]
    finally:
        coordinator.close()


def test_accept_artifacts_reports_missing_paths(tmp_path):
    """不存在的产物逐项报错而不崩溃——接受动作只接受看得到的东西。"""
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    coordinator = Coordinator(
        run_dir, run_dir.name, params={"intent": {"mode": "full_loop"}}
    )
    try:
        rows = coordinator.accept_artifacts(["round-1/不存在.json"])
        assert rows[0]["error"] == "产物不存在"
    finally:
        coordinator.close()


# ---------------------------------------------------------------- 暂停（协作式停泊）


def _write_pause_request(coordinator: Coordinator, pid: int) -> Path:
    """入：``pid`` 请求归属的进程号。出：已落盘的请求文件路径。"""
    path = coordinator.run_dir / process.PAUSE_REQUEST_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pid": pid}), encoding="utf-8")
    return path


def test_pause_request_stops_the_loop_at_the_entry_boundary(tmp_path):
    """归属本进程的暂停请求：入口边界即停泊（stop_reason=paused），请求被消费。

    消费即删除：停泊的事实落在控制态（stop_reason + run_stopped 事件），
    文件留着只会绊住下一次 resume。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        path = _write_pause_request(coordinator, os.getpid())
        outcome = coordinator.run(max_ticks=0)
        assert outcome.stop_reason == "paused"
        assert "不重跑" in outcome.detail
        assert not path.exists()
        assert coordinator.store.get_run().get("stop_reason") == "paused"
    finally:
        coordinator.close()


def test_stale_pause_request_is_reaped_not_honored(tmp_path):
    """归属别的 pid 的请求（持有进程已死）：收尸删除、不拦循环。

    竞态窗口：CLI 探活后进程恰好死亡，请求文件遗留——resume 起的新进程 pid
    对不上，若不收尸它会在入口被旧请求绊住，刚起跑就"停泊"。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        path = _write_pause_request(coordinator, 999999)
        outcome = coordinator.run(max_ticks=0)
        assert outcome.stop_reason == "tick_limit"
        assert not path.exists()
    finally:
        coordinator.close()


def test_pause_takes_effect_between_ticks(tmp_path, monkeypatch):
    """tick 执行期间到达的请求：下一个 tick 边界停泊——不是只在入口看一眼。"""
    coordinator = make_coordinator(tmp_path)
    try:
        real_tick = coordinator.tick

        def _tick_then_request():
            result = real_tick()
            process.request_pause(coordinator.run_dir, os.getpid())
            return result

        monkeypatch.setattr(coordinator, "tick", _tick_then_request)
        outcome = coordinator.run(max_ticks=5)
        assert outcome.stop_reason == "paused"
        assert outcome.ticks == 1, "第 1 个 tick 完成后、第 2 个开始前停泊"
    finally:
        coordinator.close()


# ------------------------------------------------------------- ① 保底回桌
#
# redirect 链走到头而有实测达标记录的候选不烧：标「曾达标待裁」送 E2E 复测
# 终审（ESCORT_FINAL_REVIEW），判伪正式毙（REJECT_E2E_FINAL）。伴生处置挂
# _apply_decision 的迁移面——用例直调该方法并预置阶段游标，不走全 tick：挂点
# 逻辑恰好是靶，盘面构造最小。
# （shutil 曾在此处就近导入供 git skipif 装饰期使用；钉 3 也用它，已上移
# 顶部 import，装饰期照常满足）


def _hotspots_with_selected(op: str = "demo.op") -> dict[str, Any]:
    return {
        "round": 1,
        "candidates": [
            {"op": op, "source": "vllm-ascend", "status": "selected"},
            {"op": "other.op", "source": "vllm-ascend", "status": "pending"},
        ],
    }


def _escort_decision(op: str = "demo.op") -> pm.Decision:
    """出：谓词会产出的 ESCORT 形态判定（处置侧只信 predicate_inputs）。"""
    return pm.Decision(
        target=pm.REDEPLOY,
        reason=pm.ExitReason.ESCORT_FINAL_REVIEW,
        detail="redirect 链走到头而轮 2 实测达标",
        predicate_inputs={
            "op_selected": {"op": op, "source": "vllm-ascend", "status": "selected"},
            "op_edit_round": 3,
            "op_iteration_state": {
                "operator": op,
                "goal": {
                    "metric": "kernel_avg_us",
                    "direction": "lower",
                    "goal_pct": None,
                    "noise_band_pct": 5.0,
                },
                "rounds": [
                    {
                        "round": 2,
                        "mechanism": "tile",
                        "precision": "pass",
                        "delta_pct": -8.5,
                        "speedup_pct": 8.5,
                    }
                ],
            },
        },
    )


def test_escort_marks_candidate_and_drops_snapshot(tmp_path, monkeypatch):
    """ESCORT 迁移的伴生处置三件齐做：恢复达标版、候选标态、凭证快照。

    恢复参数与判据同源（达标轮 2、链尾 3）；**不结转**——不进 carry 触发元组，
    结转会把 selected 标成 exhausted 抄去新轮，与「待裁」语义顶牛，且终审
    驳回后靠这份池面定位毙谁。pending 候选不动：它不是被裁的对象。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        coordinator.artifacts.write_json(
            "round-1/hotspots.json",
            _hotspots_with_selected(),
            type_="hotspots",
            round_no=1,
        )
        restored: list[tuple[int, int]] = []
        monkeypatch.setattr(
            coordinator,
            "_restore_qualified_tree",
            lambda tuning_dir, *, qualified_round, edit_round: restored.append(
                (qualified_round, edit_round)
            )
            or (True, "已恢复", []),
        )
        outcome = coordinator._apply_decision(  # noqa: SLF001
            TickOutcome(phase=pm.OPERATOR_TUNING, round_no=1),
            _escort_decision(),
            pm.OPERATOR_TUNING,
        )
        assert outcome.transition == f"{pm.OPERATOR_TUNING} → {pm.REDEPLOY}"
        assert restored == [(2, 3)]
        hotspots = json.loads(
            (coordinator.run_dir / "round-1" / "hotspots.json").read_text(encoding="utf-8")
        )
        marked = hotspots["candidates"][0]
        assert marked["status"] == "qualified_pending_review"
        assert marked["qualified_round"] == 2
        assert marked["qualified_speedup_pct"] == 8.5
        assert hotspots["candidates"][1]["status"] == "pending"
        snapshot = json.loads(
            (coordinator.run_dir / "round-1" / "tuning" / "qualified_snapshot.json").read_text(
                encoding="utf-8"
            )
        )
        assert snapshot["op"] == "demo.op"
        assert snapshot["qualified_round"] == 2
        assert snapshot["restored"] is True
        assert snapshot["patch"].endswith("rounds/2/patch.diff")
        events = coordinator.store.events(event_type="qualified_escort")
        assert events and events[-1]["payload"]["qualified_round"] == 2
        # 不结转：没有新轮的池面拷贝
        assert not (coordinator.run_dir / "round-2" / "hotspots.json").exists()
    finally:
        coordinator.close()


def test_escort_records_missing_material_without_restoring(tmp_path, monkeypatch):
    """判据材料在处置时缺失（判定与迁移之间盘面被外力动过）：如实记事件、
    不落快照、不动池——树恢复不了由 REDEPLOY 侧的树门自然拦，挡迁移只会
    把「送审版本错」升级成「阶段卡死」。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        coordinator.artifacts.write_json(
            "round-1/hotspots.json",
            _hotspots_with_selected(),
            type_="hotspots",
            round_no=1,
        )
        monkeypatch.setattr(
            coordinator,
            "_restore_qualified_tree",
            lambda *a, **kw: pytest.fail("材料缺失时不得碰树"),
        )
        decision = _escort_decision()
        decision.predicate_inputs["op_selected"] = None  # 材料没了
        outcome = coordinator._apply_decision(  # noqa: SLF001
            TickOutcome(phase=pm.OPERATOR_TUNING, round_no=1), decision, pm.OPERATOR_TUNING
        )
        assert outcome.transition, "迁移照走：拦下来只会升级成阶段卡死"
        events = coordinator.store.events(event_type="qualified_escort")
        assert events and events[-1]["payload"]["restored"] is False
        assert not (
            coordinator.run_dir / "round-1" / "tuning" / "qualified_snapshot.json"
        ).exists()
        hotspots = json.loads(
            (coordinator.run_dir / "round-1" / "hotspots.json").read_text(encoding="utf-8")
        )
        assert hotspots["candidates"][0]["status"] == "selected"
    finally:
        coordinator.close()


def test_escort_rejection_kills_the_candidate(tmp_path):
    """判伪终局：E2E 复测否决（DECIDE→ROLLBACK）——曾达标候选正式毙：
    标 exhausted ＋落 rejected_ops 档案（AT-4 据此禁复活）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.DECIDE
        hotspots = _hotspots_with_selected()
        hotspots["candidates"][0]["status"] = "qualified_pending_review"
        coordinator.artifacts.write_json(
            "round-1/hotspots.json", hotspots, type_="hotspots", round_no=1
        )
        coordinator.artifacts.write_json(
            "round-1/tuning/qualified_snapshot.json",
            {"op": "demo.op", "qualified_round": 2},
            type_="qualified_snapshot",
            round_no=1,
        )
        outcome = coordinator._apply_decision(  # noqa: SLF001
            TickOutcome(phase=pm.DECIDE, round_no=1),
            pm.Decision(target=pm.ROLLBACK, reason=pm.ExitReason.ROLLBACK_CONTINUE),
            pm.DECIDE,
        )
        assert outcome.transition == f"{pm.DECIDE} → {pm.ROLLBACK}"
        hotspots = json.loads(
            (coordinator.run_dir / "round-1" / "hotspots.json").read_text(encoding="utf-8")
        )
        killed = hotspots["candidates"][0]
        assert killed["status"] == "exhausted"
        assert killed["rejected_in_round"] == 1
        assert killed["reject_reason"] == pm.ExitReason.REJECT_E2E_FINAL
        archive = json.loads(
            (coordinator.run_dir / "state" / "rejected_ops.json").read_text(encoding="utf-8")
        )
        assert archive["demo.op"]["reason"] == pm.ExitReason.REJECT_E2E_FINAL
        events = coordinator.store.events(event_type="qualified_rejected")
        assert events and events[-1]["payload"]["rejected"] == ["demo.op"]
    finally:
        coordinator.close()


def test_escort_rejection_requires_the_snapshot(tmp_path):
    """挂点判据＝凭证快照在场：非 ESCORT 轮的普通回退不走正式毙——判伪只对
    「送去过终审」的候选成立，普通轮的回退另有各轮自己的语义。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.DECIDE
        coordinator.artifacts.write_json(
            "round-1/hotspots.json",
            _hotspots_with_selected(),  # selected 形态：从未送审
            type_="hotspots",
            round_no=1,
        )
        coordinator._apply_decision(  # noqa: SLF001
            TickOutcome(phase=pm.DECIDE, round_no=1),
            pm.Decision(target=pm.ROLLBACK, reason=pm.ExitReason.ROLLBACK_CONTINUE),
            pm.DECIDE,
        )
        hotspots = json.loads(
            (coordinator.run_dir / "round-1" / "hotspots.json").read_text(encoding="utf-8")
        )
        assert hotspots["candidates"][0]["status"] == "selected"
        assert not (coordinator.run_dir / "state" / "rejected_ops.json").exists()
        assert not list(coordinator.store.events(event_type="qualified_rejected"))
    finally:
        coordinator.close()


class _GitScripts(FakeScripts):
    """run 假、run_command 真：树恢复用例走真 git（apply/revert 的实际行为），
    skill 脚本仍按预设假跑。"""

    def _executor(self, command, *, cwd, env, timeout):
        import subprocess

        proc = subprocess.run(command, capture_output=True, text=True)
        return proc.returncode, proc.stdout, proc.stderr


@pytest.mark.skipif(shutil.which("git") is None, reason="本机没有 git，验不了真树恢复")
def test_restore_qualified_tree_round_trips(tmp_path):
    """恢复语义＝精确到达标轮实测形态：patch.diff 是全树累计差（实测的就是
    这棵树），回退整链后应用单份即回到 q 轮；新建文件不在 diff 里（主树不动
    索引），抢救进内存再写回；抢不到的如实报缺。"""
    import subprocess as sp

    def _git(cwd, *args):
        sp.run(
            [
                "git",
                "-c",
                "user.email=t@example.com",
                "-c",
                "user.name=t",
                "-c",
                "commit.gpgsign=false",
                *args,
            ],
            cwd=cwd,
            check=True,
            capture_output=True,
        )

    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    # 钉死换行策略：apply/revert 要按字节往返，别让全局 autocrlf 把内容改了
    _git(repo, "config", "core.autocrlf", "false")
    (repo / "kernel.py").write_bytes(b"def f():\n    return 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")

    coordinator = make_coordinator(
        tmp_path, scripts=_GitScripts({"resolve_e2e_config.py": resolve_behavior()})
    )
    try:
        tuning_dir = coordinator.run_dir / "round-1" / "tuning" / "demo.op"
        rounds = tuning_dir / "rounds"

        # 轮 1（达标版）：改已跟踪文件＋新建一个不进 diff 的未跟踪文件
        (repo / "kernel.py").write_bytes(b"def f():\n    return 2\n")
        (repo / "new_file.py").write_bytes(b"NEW\n")
        r1 = rounds / "1"
        r1.mkdir(parents=True)
        (r1 / "patch.diff").write_bytes(
            sp.run(
                ["git", "-C", str(repo), "diff", "--no-color"],
                capture_output=True,
                check=True,
            ).stdout
        )
        (r1 / "edit.json").write_text(
            json.dumps(
                {"tree": str(repo), "untracked_not_in_diff": ["new_file.py", "gone.py"]}
            ),
            encoding="utf-8",
        )
        # 轮 3（链尾）：从干净基线再改一版——恢复的对象要能区分出来
        _git(repo, "checkout", "--", ".")
        (repo / "kernel.py").write_bytes(b"def f():\n    return 999\n")
        r3 = rounds / "3"
        r3.mkdir()
        (r3 / "patch.diff").write_bytes(
            sp.run(
                ["git", "-C", str(repo), "diff", "--no-color"],
                capture_output=True,
                check=True,
            ).stdout
        )
        (r3 / "edit.json").write_text(json.dumps({"tree": str(repo)}), encoding="utf-8")

        # gone.py 抢不到（树上从来没有）：恢复后仍在缺件名单
        ok, detail, missing = coordinator._restore_qualified_tree(  # noqa: SLF001
            tuning_dir, qualified_round=1, edit_round=3
        )
        assert ok, detail
        assert (repo / "kernel.py").read_bytes() == b"def f():\n    return 2\n"
        assert (repo / "new_file.py").read_bytes() == b"NEW\n"
        assert missing == ["gone.py"]
    finally:
        coordinator.close()


# ------------------------------------------------- retest（BLOCKED_ENV 原生重测）


def _seed_retest_row(
    store: StateStore, kind: str, phase: str, round_no: int, *, seq: int
) -> str:
    """入：任务四元组与全局序号。出：task_id（行落库为 succeeded）。

    序号由调用方统一发（跨阶段递增），task_id 唯一即可；idempotency_key 用
    可复算的固定串——钉 2 拿它验「作废后复用查询查不到」。
    """
    task_id = f"r{round_no:03d}-{kind}-{seq:04d}"
    store.insert_task(
        {
            "task_id": task_id,
            "kind": kind,
            "phase": phase,
            "round_no": round_no,
            "state": "queued",
            "idempotency_key": f"{kind}:retest-seed-{seq}",
        }
    )
    store.update_task(task_id, state="succeeded")
    return task_id


def _park_blocked_env(
    coordinator: Coordinator, *, round_no: int = 3, blocked_reason: str = "BLOCKED_ENV"
) -> None:
    """把协调器停进停泊态并落盘（判定层 BLOCKED 的机器面原样走）。

    轮号直接置位——真实来路是逐轮递增，与本处断言面无关；
    阶段链走真实迁移表，blocked_from 由此落在 DECIDE。
    """
    coordinator.machine.state.round_no = round_no
    for target in (
        pm.PREFLIGHT,
        pm.BASELINE,
        pm.PROFILE,
        pm.E_PRIME_REPROFILE,
        pm.F_DISTILL,
        pm.G_PLAN,
        pm.OPERATOR_TUNING,
        pm.REDEPLOY,
        pm.E2E_VALIDATE,
        pm.DECIDE,
    ):
        coordinator.machine.advance(pm.Decision(target=target, reason="walk"))
    coordinator.machine.advance(
        pm.Decision(
            target=pm.BLOCKED,
            reason="needs_review",
            blocked_reason=blocked_reason,
            detail=f"round-{round_no} 口径不可比，本轮读数整体不作数",
        )
    )
    coordinator._persist_phase_state()  # noqa: SLF001 - 播种的就是持久化停泊态
    coordinator.store.update_run(stop_reason="blocked")


def _seed_retest_scene(coordinator: Coordinator, *, round_no: int = 3) -> dict[str, str]:
    """入：``coordinator``、``round_no`` 停泊轮号。出：task_id 按语义命名的字典。

    27B resume25 停泊形态的任务史与盘面（真机事实照录）：基线侧 r1 全套（含
    豁免件 service.start / bench.golden）、历史轮 r2 压测、r3 的 PROFILE / OT /
    REDEPLOY / E2E / DECIDE 全链，重贴产物与轮摘要、needs_review 判定件在盘。
    """
    store = coordinator.store
    seeded: dict[str, str] = {}
    seq = 0

    def row(key: str, kind: str, phase: str, rno: int) -> None:
        nonlocal seq
        seq += 1
        seeded[key] = _seed_retest_row(store, kind, phase, rno, seq=seq)

    # 基线侧（round 1；service.start / bench.golden 是设计内豁免件）
    row("start", "service.start", pm.BASELINE, 1)
    row("golden", "bench.golden", pm.BASELINE, 1)
    row("snap", "env.snapshot", pm.BASELINE, 1)
    for i in range(3):
        row(f"perf{i}", "bench.perf", pm.BASELINE, 1)
    row("agg", "bench.aggregate", pm.BASELINE, 1)
    row("summary", "report.baseline_summary", pm.BASELINE, 1)
    # 历史轮（r2）压测：轮号不同＝不同参数域，evaluate 收全轮账还要读它
    for i in range(3):
        row(f"r2perf{i}", "bench.perf", pm.E2E_VALIDATE, 2)
    # r3 全链（PROFILE / OT 前推过门靠的就是这些行还在）
    row("cleanup", "profile.cleanup", pm.PROFILE, round_no)
    row("plan", "profile.plan", pm.PROFILE, round_no)
    row("collect", "profile.collect", pm.PROFILE, round_no)
    row("parse", "profile.parse", pm.PROFILE, round_no)
    row("opbase", "op.baseline", pm.OPERATOR_TUNING, round_no)
    row("oprun", "op.run_test", pm.OPERATOR_TUNING, round_no)
    row("opedit", "op.edit", pm.OPERATOR_TUNING, round_no)
    row("redeploy", "redeploy.execute", pm.REDEPLOY, round_no)
    # E2E 侧（bench.golden 同为豁免件：精度底座不随宿主负载漂移）
    row("r3snap", "env.snapshot", pm.E2E_VALIDATE, round_no)
    for i in range(3):
        row(f"r3perf{i}", "bench.perf", pm.E2E_VALIDATE, round_no)
    row("r3agg", "bench.aggregate", pm.E2E_VALIDATE, round_no)
    row("r3golden", "bench.golden", pm.E2E_VALIDATE, round_no)
    row("r3gcompare", "report.golden_compare", pm.E2E_VALIDATE, round_no)
    row("r3proj", "report.projection", pm.E2E_VALIDATE, round_no)
    row("r3summary", "report.round_summary", pm.E2E_VALIDATE, round_no)
    row("evaluate", "decide.evaluate", pm.DECIDE, round_no)

    # 盘面：重贴产物（双产出方守卫盯的就是它）＋轮摘要＋needs_review 判定件
    round_dir = coordinator.run_dir / f"round-{round_no}"
    round_dir.mkdir(parents=True, exist_ok=True)
    (round_dir / "redeploy_result.json").write_text(
        json.dumps({"applied": True, "producer": "executor"}), encoding="utf-8"
    )
    (round_dir / f"round-{round_no}.json").write_text(
        json.dumps(
            {
                "round": round_no,
                "e2e": {"comparable": False, "gain_vs_last_effective_pct": 113.7},
                "producer": {
                    "code_id": "9c4a85fcc0be7759",
                    "task_id": "r003-report.round_summary-0043",
                },
            }
        ),
        encoding="utf-8",
    )
    state_dir = coordinator.run_dir / "state"
    state_dir.mkdir(exist_ok=True)
    (state_dir / f"verdict-{round_no}.json").write_text(
        json.dumps(
            {
                "action": "blocked",
                "reason": "round-3 口径不可比，本轮读数整体不作数",
                "round_directive": {"directive": "needs_review"},
            }
        ),
        encoding="utf-8",
    )
    # 盘面：基线侧门面三件族（BL 判据面纯盘上 glob，基线三轮逐值照录真机——
    # 污染窗形态离散 14 倍）＋服面/预检件（不动面①）＋非门面件
    # （perf_summary/raw）——刀7 退役白名单恰取三个门面，其余必须原位
    baseline_dir = coordinator.run_dir / "baseline"
    (baseline_dir / "e2e" / "perf").mkdir(parents=True, exist_ok=True)
    for i, throughput in enumerate((4.7117, 32.8856, 68.1096), start=1):
        (baseline_dir / "e2e" / "perf" / f"r{i}.json").write_text(
            json.dumps({"output_throughput": throughput}), encoding="utf-8"
        )
    (baseline_dir / "e2e" / "perf" / "raw").mkdir(exist_ok=True)
    (baseline_dir / "e2e" / "perf" / "raw" / "step-1.jsonl").write_text(
        "{}\n", encoding="utf-8"
    )
    (baseline_dir / "e2e" / "accuracy").mkdir(parents=True, exist_ok=True)
    (baseline_dir / "e2e" / "accuracy" / "golden.json").write_text(
        json.dumps({"consistency": 1.0, "files": ["pred-001.json"]}),
        encoding="utf-8",
    )
    (baseline_dir / "e2e" / "accuracy" / "raw").mkdir(exist_ok=True)
    (baseline_dir / "e2e" / "accuracy" / "raw" / "pred-001.json").write_text(
        "[]", encoding="utf-8"
    )
    (baseline_dir / "e2e" / "perf_summary.json").write_text(
        json.dumps({"throughput_median": 32.8856}), encoding="utf-8"
    )
    (baseline_dir / "baseline.json").write_text(
        json.dumps(
            {"throughput_median": 32.8856, "measured_at": "2026-10-31T09:07:31Z"}
        ),
        encoding="utf-8",
    )
    (baseline_dir / "serve.pid").write_text("204101\n", encoding="utf-8")
    (baseline_dir / "service_lease.json").write_text(
        json.dumps({"pid": 204101, "port": 8000}), encoding="utf-8"
    )
    (baseline_dir / "preflight_report.json").write_text(
        json.dumps({"model_path_exists": True}), encoding="utf-8"
    )
    _park_blocked_env(coordinator, round_no=round_no)
    return seeded


# 作废面的期望清单（钉 2/钉 7 共用）：(kind, phase, round) 的多重集
_RETEST_EXPECT_INVALIDATED: list[tuple[str, str, int]] = [
    # 基线侧全轮（复用面不分轮）；bench.golden 刀7 入集——判据件退役抽掉
    # 刀6 豁免的前提「件在场」，件与行必须同去（17 裁定 A）
    ("bench.perf", pm.BASELINE, 1),
    ("bench.perf", pm.BASELINE, 1),
    ("bench.perf", pm.BASELINE, 1),
    ("bench.golden", pm.BASELINE, 1),
    ("env.snapshot", pm.BASELINE, 1),
    ("bench.aggregate", pm.BASELINE, 1),
    ("report.baseline_summary", pm.BASELINE, 1),
    # 停泊轮侧（规划门＋复用面）
    ("env.snapshot", pm.E2E_VALIDATE, 3),
    ("bench.perf", pm.E2E_VALIDATE, 3),
    ("bench.perf", pm.E2E_VALIDATE, 3),
    ("bench.perf", pm.E2E_VALIDATE, 3),
    ("bench.aggregate", pm.E2E_VALIDATE, 3),
    ("report.golden_compare", pm.E2E_VALIDATE, 3),
    ("report.projection", pm.E2E_VALIDATE, 3),
    ("report.round_summary", pm.E2E_VALIDATE, 3),
    ("redeploy.execute", pm.REDEPLOY, 3),
    ("decide.evaluate", pm.DECIDE, 3),
]

# 设计内存活面（钉 2/钉 7 共用）：这些行必须仍是 succeeded
_RETEST_EXPECT_SURVIVORS = (
    "start",
    "r2perf0",
    "r2perf1",
    "r2perf2",
    "cleanup",
    "plan",
    "collect",
    "parse",
    "opbase",
    "oprun",
    "opedit",
    # round 侧 bench.golden：盘上件不退役（producer 门管），行在即键控
    # 跳过——件行同在自洽
    "r3golden",
)


def test_retest_refuses_non_parked_wrong_reason_and_live_process(tmp_path, monkeypatch):
    """钉 1（状态合法性）：非 BLOCKED 态、BLOCKED 非 BLOCKED_ENV 族、run 进程
    活着——三种形态一律拒绝并指路，机器态与任务行零改动。

    retest 是显式作废入口，合法态收窄到「BLOCKED_ENV 族停泊」：别的原因的
    阻塞各有各的处置（产物类走 --unblock / --accept-artifact），retest 混进去
    作废的就是别人的账。运行中的 run 由并发写控制态一票否决。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        # 形态一：正常运行态（INIT）——拒绝，机器不动
        report = coordinator.retest()
        assert report["ok"] is False
        assert "INIT" in report["reason"]
        assert coordinator.machine.phase == pm.INIT
        assert coordinator.store.events(event_type="run_retest") == []

        # 形态二：BLOCKED 但原因非 BLOCKED_ENV（真机 resume24 形态）——拒绝并
        # 指路 --unblock，不得作废别人的账
        _park_blocked_env(coordinator, blocked_reason="BLOCKED_ROUND_ARTIFACT")
        report = coordinator.retest()
        assert report["ok"] is False
        assert "BLOCKED_ROUND_ARTIFACT" in report["reason"]
        assert "resume --unblock" in report["hint"]
        assert coordinator.machine.phase == pm.BLOCKED
        assert coordinator.store.events(event_type="run_retest") == []

        # 形态三：BLOCKED_ENV 但 run 进程活着——拒绝（不与它并发改控制态）。
        # 机器已在 BLOCKED（形态二拒绝后未动），原地改阻塞码即得本形态
        monkeypatch.setattr(process, "run_process_alive", lambda run_dir: True)
        coordinator.machine.state.blocked_reason = "BLOCKED_ENV"
        report = coordinator.retest()
        assert report["ok"] is False
        assert "进程" in report["reason"]
        assert coordinator.machine.phase == pm.BLOCKED
        assert coordinator.store.events(event_type="run_retest") == []
    finally:
        coordinator.close()


def test_retest_invalidates_both_sides_and_spares_the_exemptions(tmp_path):
    """钉 2（作废集两侧同窗＋豁免面）：基线侧全轮×停泊轮侧全链作废恰 17 行；
    service.start / op.* / profile.* / 历史轮 / round 侧 bench.golden 全部存活；
    作废后复用查询（find_task_by_idempotency）与规划门双双查不到。

    甲案 7 组是起点，刀6 按键控逐行核验后补齐四类（基线侧 aggregate /
    baseline_summary 与轮侧 aggregate / golden_compare / projection /
    round_summary）；刀7 基线侧 bench.golden 入集——判据件退役抽掉豁免前提
    「件在场」，件与行必须同去（17 裁定 A）。豁免件各有各的理由，见
    _seed_retest_scene 的行内注释。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        seeded = _seed_retest_scene(coordinator)
        invalidated_ids = set(coordinator.retest()["invalidated"])

        # 作废面恰 17 行，(kind, phase, round) 多重集逐位对上
        rows = [
            (coordinator.store.get_task(tid) or {}) for tid in invalidated_ids
        ]
        assert len(rows) == 17
        assert sorted((r["kind"], r["phase"], int(r["round_no"])) for r in rows) == (
            sorted(_RETEST_EXPECT_INVALIDATED)
        )
        for row in rows:
            assert row["state"] == "invalidated"

        # 存活面逐个点名：op.baseline（算子级基线＝另一把尺）、profile.*（前推
        # 过门）、历史轮 r2（evaluate 的全轮账）、round 侧 bench.golden（件行
        # 同在自洽）、service.start（启动额度按当前代码记账）
        for key in _RETEST_EXPECT_SURVIVORS:
            row = coordinator.store.get_task(seeded[key])
            assert row is not None and row["state"] == "succeeded", key

        # 复用面已断：作废前这些查询能顶回旧行（参数哈希不分轮），作废后查不到
        # ——golden 同款死证是刀7 主路径的钉点（件退役后行必须不再可复用）
        assert (
            coordinator.store.find_task_by_idempotency("bench.perf:retest-seed-4")
            is None
        )
        assert (
            coordinator.store.find_task_by_idempotency("bench.golden:retest-seed-2")
            is None
        )
        # 规划门已断：停泊轮的 E2E 第一步重新可派（作废前 six 键控全顶住）
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.E2E_VALIDATE,
            round_no=3,
            inputs={"service_healthy": True, "serve_pid_present": True},
            resolved=RESOLVED,
            params={"custom_dataset_path": str(tmp_path / "golden.jsonl")},
        )
        assert kinds_of(handlers.plan_tasks(context)) == ["env.snapshot"]
    finally:
        coordinator.close()


def test_retest_records_the_audit_event_on_both_channels(tmp_path):
    """钉 3（事件账）：run_retest 事件落 SQLite 与 events.jsonl 双通道，载有
    authority、作废集审计面（task_id/kind/phase/round_no 逐行）、两侧退役清单
    （重贴产物＋基线侧判据件）与 ops 前置声明——事后对账查得到谁在何时作废了
    什么，不靠倒推。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_retest_scene(coordinator)
        coordinator.retest(authority="17")

        events = coordinator.store.events(event_type="run_retest")
        assert len(events) == 1
        payload = events[0]["payload"]
        assert payload["authority"] == "17"
        assert payload["blocked_reason"] == "BLOCKED_ENV"
        assert payload["round_no"] == 3
        assert sorted(
            (item["kind"], item["phase"], item["round_no"])
            for item in payload["invalidated"]
        ) == sorted(_RETEST_EXPECT_INVALIDATED)
        assert set(payload["invalidated"][0]) == {
            "task_id",
            "kind",
            "phase",
            "round_no",
        }
        assert payload["retired"] == ["round-3/redeploy_result.json"]
        assert payload["baseline_retired"] == [
            "baseline/baseline.json",
            "baseline/e2e/perf/r1.json",
            "baseline/e2e/perf/r2.json",
            "baseline/e2e/perf/r3.json",
            "baseline/e2e/accuracy/golden.json",
        ]
        assert "回退" in payload["ops_precondition"]
        assert "REDEPLOY" in payload["ops_precondition"]

        # 双通道：events.jsonl 里同一事件在盘（append_event 的双写面）
        jsonl = coordinator.run_dir / "events" / "events.jsonl"
        lines = [
            json.loads(line)
            for line in jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        retest_lines = [e for e in lines if e.get("type") == "run_retest"]
        assert len(retest_lines) == 1
        assert retest_lines[0]["payload"]["authority"] == "17"
        assert len(retest_lines[0]["payload"]["invalidated"]) == 17
        assert len(retest_lines[0]["payload"]["baseline_retired"]) == 5
        # 事件里的 task_id 与实际作废的行逐位对上
        invalidated_on_disk = {
            row["task_id"] for row in coordinator.store.tasks_by_state("invalidated")
        }
        assert {item["task_id"] for item in payload["invalidated"]} == invalidated_on_disk
    finally:
        coordinator.close()


def test_retest_invalidates_baseline_floor_compare_row(tmp_path):
    """关联项 3：基线侧底座互比行随作废集同去——判据件 golden_base_compare.json
    随 accuracy glob 退役，行不入集即刀7「件行同去」死锁形态复生：行幸存顶住
    done_by_current_code 派发门，互比永不真跑，BL-4 读到的还是退役前的旧下沿。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_retest_scene(coordinator)
        store = coordinator.store
        store.insert_task(
            {
                "task_id": "r001-bfloor",
                "kind": "report.golden_compare",
                "phase": pm.BASELINE,
                "round_no": 1,
                "params": {
                    "scope": "baseline",
                    "baseline": [
                        str(
                            coordinator.run_dir
                            / "baseline"
                            / "e2e"
                            / "accuracy"
                            / "golden.json"
                        )
                    ],
                },
                "state": "queued",
                "idempotency_key": "r001-bfloor",
            }
        )
        store.update_task("r001-bfloor", state="succeeded")
        compare_file = (
            coordinator.run_dir
            / "baseline"
            / "e2e"
            / "accuracy"
            / "golden_base_compare.json"
        )
        compare_file.write_text(
            json.dumps({"baseline_pairwise": []}), encoding="utf-8"
        )
        report = coordinator.retest()
        assert report["ok"] is True
        assert "r001-bfloor" in report["invalidated"]
        assert not compare_file.exists(), "判据件应随作废集退役（留证不销毁）"
    finally:
        coordinator.close()


def test_retest_routes_to_baseline_and_persists_all_three_channels(tmp_path):
    """钉 4（路由＋三通道落盘）：BLOCKED→BASELINE 走 advance（合法迁移、清
    blocked_* 三键、落 phase_decision 事件），phase.json / runs 表 / phases 表
    与 unblock 同款立即落盘——还原不落盘即是粘性地雷（BLOCKED 每次 resume 都
    读到、都得再处理）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_retest_scene(coordinator)
        report = coordinator.retest()

        assert report["ok"] is True
        assert report["routed_to"] == pm.BASELINE
        assert coordinator.machine.phase == pm.BASELINE
        assert coordinator.machine.round_no == 3  # 重走同一轮：轮号是隔离边界
        assert coordinator.machine.state.blocked_reason is None
        assert coordinator.machine.state.blocked_from is None

        # 迁移事件在账（advance 经 on_emit 落 phase_decision）
        routed = [
            e
            for e in coordinator.store.events(event_type="phase_decision")
            if e["payload"].get("reason") == "retest"
        ]
        assert len(routed) == 1
        assert routed[0]["payload"]["from"] == pm.BLOCKED
        assert routed[0]["payload"]["to"] == pm.BASELINE

        # 三通道：phase.json（快照）＋ runs 行（游标与 stop_reason）＋ phases 表
        snapshot = json.loads(
            (coordinator.run_dir / "state" / "phase.json").read_text(encoding="utf-8")
        )
        assert snapshot["phase"] == pm.BASELINE
        assert not snapshot.get("blocked_reason")
        run = coordinator.store.get_run()
        assert run["current_phase"] == pm.BASELINE
        assert run["stop_reason"] is None
        assert coordinator.store.phase_history()[-1]["phase"] == pm.BASELINE
    finally:
        coordinator.close()


def test_retest_twice_refuses_the_second_time(tmp_path):
    """钉 5（幂等双跑）：retest 执行后阶段已是 BASELINE，第二次调用被合法性
    门拒绝——不重复作废、不重复退役、不重复记账。后续再次合法停泊时允许一次
    新的 retest（作废集按新停泊轮重算，本钉不重复验）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_retest_scene(coordinator)
        assert coordinator.retest()["ok"] is True
        retired = coordinator.run_dir / "state" / "retest-retired"
        before = sorted(p.name for p in retired.iterdir())

        second = coordinator.retest()
        assert second["ok"] is False
        assert "BASELINE" in second["reason"]
        # 账面零动：事件仍一次、退役件仍一份、作废行不增
        assert len(coordinator.store.events(event_type="run_retest")) == 1
        assert sorted(p.name for p in retired.iterdir()) == before
        assert len(coordinator.store.tasks_by_state("invalidated")) == 17
    finally:
        coordinator.close()


def test_retest_closes_the_decide_reflux_gap(tmp_path):
    """钉 6（新发现二闭合）：停泊时 DECIDE 规划器对 evaluate 无事可派（旧成功
    行经 done_by_current_code 顶门）——这正是「BLOCKED_ENV 后 --unblock 回流
    无效」的病根；retest 作废 evaluate 行后，同一上下文重派 decide.evaluate。
    非交接阶段 tick 先规划派发后判定：新 verdict 覆写旧文件之后，路由才读它。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_retest_scene(coordinator)

        def decide_plan() -> list[str]:
            context = handlers.PlanContext(
                coordinator.store,
                phase=pm.DECIDE,
                round_no=3,
                inputs={},
                resolved=RESOLVED,
                params={"max_rounds": 20},
            )
            return kinds_of(handlers.plan_tasks(context))

        # 作废前：evaluate 的成功行顶门（回流一圈读到的还是旧 verdict）
        assert decide_plan() == []
        assert coordinator.retest()["ok"] is True
        # 作废后：evaluate 重新可派——重走 DECIDE 的 tick 会先派它再判定
        assert decide_plan() == ["decide.evaluate"]
    finally:
        coordinator.close()


def test_retest_replicates_the_27b_round3_park(tmp_path):
    """钉 7（27B 现场复刻·resume25 停泊形态全链）：基线三轮 4.7117/32.8856/
    68.1096 的污染基线×round-3 侧 70.2911 不可比读数×producer 戳 9c4a85fcc0be
    7759（真机取证件逐位）——retest 后作废恰 17 行、重贴产物与基线侧判据件
    退役留证、四个重走面的规划器全部重新开派（BASELINE 起服 / REDEPLOY 重贴
    / E2E 快照 / DECIDE 重判），豁免件原样、服面件原位。

    这是「两侧同窗重测」的机器面：BASELINE 量的回基线码（ops 先回退）、
    REDEPLOY 重贴（ops 补丁回树后执行器重编＋重启）、E2E 与 evaluate 全部
    重跑重判——处方承诺的重测自此有机制承载。刀7 起 DB 层作废传导到盘上
    门面（三层记账第二层），基线真重测而非旧件放行连穿。"""
    coordinator = make_coordinator(tmp_path)
    try:
        seeded = _seed_retest_scene(coordinator)

        report = coordinator.retest()

        # 作废账：恰 17 行、基线 7＋停泊轮 10、逐位对上期望清单
        assert report["ok"] is True
        assert (report["baseline_count"], report["round_count"]) == (7, 10)
        assert len(report["invalidated"]) == 17
        for key in _RETEST_EXPECT_SURVIVORS:
            row = coordinator.store.get_task(seeded[key])
            assert row is not None and row["state"] == "succeeded", key

        # 重贴产物退役留证：原位不在、留证件内容逐字保留
        assert not (coordinator.run_dir / "round-3" / "redeploy_result.json").exists()
        retired = coordinator.run_dir / "state" / "retest-retired"
        retired_entries = sorted(p.name for p in retired.iterdir())
        assert retired_entries == ["baseline", "round-003-redeploy_result.1.json"]
        assert json.loads(
            (retired / "round-003-redeploy_result.1.json").read_text(encoding="utf-8")
        ) == {"applied": True, "producer": "executor"}

        # 基线侧判据件退役留证：三门面原位不在、retired/baseline/ 保相对结构
        # 且逐字保全（基线三轮逐值＝真机污染窗形态）
        baseline_dir = coordinator.run_dir / "baseline"
        assert not (baseline_dir / "baseline.json").exists()
        assert not any((baseline_dir / "e2e" / "perf").glob("*.json"))
        assert not any((baseline_dir / "e2e" / "accuracy").glob("*.json"))
        retired_base = retired / "baseline"
        assert json.loads(
            (retired_base / "baseline.json").read_text(encoding="utf-8")
        ) == {"throughput_median": 32.8856, "measured_at": "2026-10-31T09:07:31Z"}
        for i, throughput in enumerate((4.7117, 32.8856, 68.1096), start=1):
            assert json.loads(
                (retired_base / "e2e" / "perf" / f"r{i}.json").read_text(
                    encoding="utf-8"
                )
            ) == {"output_throughput": throughput}
        assert json.loads(
            (retired_base / "e2e" / "accuracy" / "golden.json").read_text(
                encoding="utf-8"
            )
        ) == {"consistency": 1.0, "files": ["pred-001.json"]}

        # 不动面：服面件与预检件原位原内容（服在跑非测量，生命周期走既有面）
        assert (baseline_dir / "serve.pid").read_text(encoding="utf-8") == "204101\n"
        assert json.loads(
            (baseline_dir / "service_lease.json").read_text(encoding="utf-8")
        ) == {"pid": 204101, "port": 8000}
        assert (baseline_dir / "preflight_report.json").exists()

        # 盘面不动：轮摘要与判定件留给重走覆写（retest 不抢写产物）
        assert (coordinator.run_dir / "round-3" / "round-3.json").exists()
        assert (coordinator.run_dir / "state" / "verdict-3.json").exists()

        # 四个重走面的规划器全部重新开派
        def plan(phase: str, inputs: dict[str, Any]) -> list[str]:
            context = handlers.PlanContext(
                coordinator.store,
                phase=phase,
                round_no=3,
                inputs=inputs,
                resolved=RESOLVED,
                params={"custom_dataset_path": str(tmp_path / "golden.jsonl")},
            )
            return kinds_of(handlers.plan_tasks(context))

        # BASELINE：停泊释放了服务（真机 8007 CLOSED），按存活度重新起服
        assert plan(pm.BASELINE, {"service_healthy": False, "serve_pid_present": False}) == ["service.start"]
        # REDEPLOY：产物已退役（文件门关）＋执行行已作废 → 重贴可派
        assert plan(pm.REDEPLOY, {"redeploy_result_present": False}) == ["redeploy.execute"]
        # E2E：六键全作废 → 从环境快照起重测优化侧
        assert plan(pm.E2E_VALIDATE, {"service_healthy": True, "serve_pid_present": True}) == ["env.snapshot"]
        # DECIDE：evaluate 行作废 → 重判可派（新发现二闭合的重走面）
        assert plan(pm.DECIDE, {}) == ["decide.evaluate"]

        # 基线侧重测的复用面也断了：三轮 perf 与 golden 的旧成功行不再可复用
        for i in range(3):
            assert (
                coordinator.store.find_task_by_idempotency(
                    f"bench.perf:retest-seed-{4 + i}"
                )
                is None
            )
        assert (
            coordinator.store.find_task_by_idempotency("bench.golden:retest-seed-2")
            is None
        )
    finally:
        coordinator.close()


def test_retest_retires_baseline_gate_faces_and_spares_the_rest(tmp_path):
    """钉 8（判据件退役面·刀7 核心）：门面三件族原位不在、
    state/retest-retired/baseline/ 保相对结构且内容逐字保全；判据门全关
    （freeze_predicate_inputs 亲证 baseline_present=False / perf_rounds=0 /
    golden_present=False——刀6 真机「10-31 旧件放行零测量连穿」的反面钉死）；
    服面件（serve.pid / service_lease.json）、预检件、perf_summary.json 与
    raw/ 子目录（内含 .json 亦非门面——glob 只取顶层）原位不动。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_retest_scene(coordinator)
        report = coordinator.retest()

        # 退役清单恰五件、序＝门面（baseline.json）→perf（排序）→accuracy
        assert report["baseline_retired"] == [
            "baseline/baseline.json",
            "baseline/e2e/perf/r1.json",
            "baseline/e2e/perf/r2.json",
            "baseline/e2e/perf/r3.json",
            "baseline/e2e/accuracy/golden.json",
        ]
        for rel in report["baseline_retired"]:
            assert not (coordinator.run_dir / rel).exists(), rel

        # 留证面：retired/baseline/ 保相对结构、内容逐字
        retired = coordinator.run_dir / "state" / "retest-retired" / "baseline"
        assert json.loads((retired / "baseline.json").read_text(encoding="utf-8")) == {
            "throughput_median": 32.8856,
            "measured_at": "2026-10-31T09:07:31Z",
        }
        for i, throughput in enumerate((4.7117, 32.8856, 68.1096), start=1):
            assert json.loads(
                (retired / "e2e" / "perf" / f"r{i}.json").read_text(encoding="utf-8")
            ) == {"output_throughput": throughput}
        assert json.loads(
            (retired / "e2e" / "accuracy" / "golden.json").read_text(encoding="utf-8")
        ) == {"consistency": 1.0, "files": ["pred-001.json"]}

        # 判据门全关：三件族不在场＝三个 glob 门零命中
        inputs = predicates.freeze_predicate_inputs(
            coordinator.run_dir, pm.BASELINE, 3
        )
        assert inputs["baseline_present"] is False
        assert inputs["baseline_perf_rounds"] == 0
        assert inputs["baseline_golden_present"] is False

        # 不动面：服面件、预检件、组装产物、raw/（含 .json！非门面）原位原内容
        baseline_dir = coordinator.run_dir / "baseline"
        assert (baseline_dir / "serve.pid").read_text(encoding="utf-8") == "204101\n"
        assert json.loads(
            (baseline_dir / "service_lease.json").read_text(encoding="utf-8")
        ) == {"pid": 204101, "port": 8000}
        assert json.loads(
            (baseline_dir / "preflight_report.json").read_text(encoding="utf-8")
        ) == {"model_path_exists": True}
        assert json.loads(
            (baseline_dir / "e2e" / "perf_summary.json").read_text(encoding="utf-8")
        ) == {"throughput_median": 32.8856}
        assert (baseline_dir / "e2e" / "perf" / "raw" / "step-1.jsonl").exists()
        assert (baseline_dir / "e2e" / "accuracy" / "raw" / "pred-001.json").exists()
    finally:
        coordinator.close()


def test_retest_rewalks_golden_without_code_change(tmp_path):
    """钉 9（同码主路径·17 裁定③）：golden 行作废→重派真跑→件再生→门开，
    全程无换码巧合兜底。同码形态＝旧 golden 行本就是「当前代码下的成功」
    （finished 在 code 分界之后，code_boundary 无从救场）——行在则派发层
    幂等复用拦住重跑（死锁半边先证）、行作废则复用查询查无此行（复用死）；
    规划面在起服落账后第一派恰是 golden（门面件已退役，门关着等它）；
    模拟执行器再生产出后三门俱开。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_retest_scene(coordinator)
        # 死锁半边：作废前这条查询顶得回旧行（参数哈希不分轮）——若不作废，
        # 重派会被它拦成「复用不执行」，accuracy 件零再生、门永不开
        assert (
            coordinator.store.find_task_by_idempotency("bench.golden:retest-seed-2")
            is not None
        )
        # 起服首 tick 已落账（reuse_running 起服的 round-3 行），下一 tick
        # 的规划面才会走到 golden
        _seed_retest_row(coordinator.store, "service.start", pm.BASELINE, 3, seq=99)

        coordinator.retest()

        # 复用死：作废后同一查询查无此行——同码下也拦不住重跑了
        assert (
            coordinator.store.find_task_by_idempotency("bench.golden:retest-seed-2")
            is None
        )
        # 规划必派：服务存活态下 BASELINE 的下一件恰是 golden
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.BASELINE,
            round_no=3,
            inputs={"service_healthy": True, "serve_pid_present": True},
            resolved=RESOLVED,
            params={"custom_dataset_path": str(tmp_path / "golden.jsonl")},
        )
        assert kinds_of(handlers.plan_tasks(context)) == ["bench.golden"]

        # 件再生→门开（模拟执行器产出——重走由 resume 驱动的机器面终点）
        baseline_dir = coordinator.run_dir / "baseline"
        (baseline_dir / "e2e" / "accuracy").mkdir(parents=True, exist_ok=True)
        (baseline_dir / "e2e" / "accuracy" / "golden.json").write_text(
            json.dumps({"consistency": 1.0}), encoding="utf-8"
        )
        (baseline_dir / "e2e" / "perf").mkdir(parents=True, exist_ok=True)
        for i in range(1, 4):
            (baseline_dir / "e2e" / "perf" / f"r{i}.json").write_text(
                json.dumps({"output_throughput": 68.0}), encoding="utf-8"
            )
        (baseline_dir / "baseline.json").write_text(
            json.dumps(
                {"throughput_median": 68.0, "measured_at": "2026-11-03T12:00:00Z"}
            ),
            encoding="utf-8",
        )
        inputs = predicates.freeze_predicate_inputs(
            coordinator.run_dir, pm.BASELINE, 3
        )
        assert inputs["baseline_present"] is True
        assert inputs["baseline_perf_rounds"] == 3
        assert inputs["baseline_golden_present"] is True
    finally:
        coordinator.close()


def test_baseline_retirement_name_conflicts_take_first_free_seq(tmp_path):
    """钉 10（幂等冲突面）：跨次 retest 的同名退役件走 first-free-seq（刀6
    先例）——旧退役件保全在 r1.json、新退役件另起 r1.1.json，两代内容并存
    可回溯，不覆盖不销毁。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_retest_scene(coordinator)
        coordinator.retest()

        # 重走产出新 r1（真机形态：净窗重测的新读数），再次退役（新停泊后的
        # 新 retest 的退役面）
        perf = coordinator.run_dir / "baseline" / "e2e" / "perf"
        perf.mkdir(parents=True, exist_ok=True)
        (perf / "r1.json").write_text(
            json.dumps({"output_throughput": 68.1096}), encoding="utf-8"
        )
        retired = coordinator._retire_baseline_artifacts()  # noqa: SLF001
        assert retired == ["baseline/e2e/perf/r1.json"]

        base = (
            coordinator.run_dir / "state" / "retest-retired" / "baseline" / "e2e" / "perf"
        )
        # 两代并存：旧（污染窗 r1）与新（净窗重测 r1）各自保全
        assert json.loads((base / "r1.json").read_text(encoding="utf-8")) == {
            "output_throughput": 4.7117
        }
        assert json.loads((base / "r1.1.json").read_text(encoding="utf-8")) == {
            "output_throughput": 68.1096
        }
    finally:
        coordinator.close()
