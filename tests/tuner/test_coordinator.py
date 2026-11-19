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
from pathlib import Path
from typing import Any

import pytest

from tuner.coordinator import (
    MAX_IDLE_TICKS,
    MAX_KIND_FAILURES,
    Coordinator,
)
from tuner import process
from tuner.executors.base import ExecutorDeps
from tuner.executors.script import ScriptResult
from tuner.phases import handlers
from tuner.phases import model as pm
from tuner.resources.service import ServiceHandle
from tuner.state.store import StateStore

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


def test_baseline_summary_carries_the_run_level_goal_declaration(tmp_path):
    """run 级目标声明随基线摘要落盘（声明链的落盘端）。

    此前 baseline.json 的 user_goal 段**无生产者**：brief 装配与 objective
    快通道都只认那一段，于是 --goal／延迟 SLO 全程落空（目标声明看着设了、
    实际判式永远回落「打过基线读数」）。本腿钉派发期把 run 级参数翻成
    声明段，未声明的键不写（「段在场而键缺席」与「没声明」在读侧同义）。
    """
    context = make_plan_context(
        tmp_path,
        pm.BASELINE,
        done=[
            ("service.start", 1),
            ("env.snapshot", 1),
            ("bench.perf", handlers.PERF_ROUNDS),
            ("bench.aggregate", 1),
        ],
        params={
            "target_gain_pct": 8.0,
            "ttft_limit_ms": 2500.0,
            "tpot_limit_ms": None,  # 未声明＝不写键
        },
    )
    _write_golden_index(context.store.run_dir, "baseline")
    task = handlers.plan_tasks(context)[0]
    context.store.close()
    assert task.kind == "report.baseline_summary"
    assert task.params["user_goal"] == {
        "goal_throughput_pct": 8.0,
        "ttft_limit_ms": 2500.0,
    }


def test_baseline_summary_goal_declaration_is_empty_without_run_params(tmp_path):
    """零声明＝空段（不塞 null 污染声明面；读侧 fail-closed 同义于未声明）。"""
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
    assert task.params["user_goal"] == {}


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


def _write_golden_index(
    run_dir: Path, scope: str, *, repeat: int | None = None
) -> None:
    """Write the golden manifest used by baseline planning."""
    name = "golden.json" if repeat is None else f"golden.r{repeat}.json"
    path = run_dir / scope / "e2e" / "accuracy" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"mode": "golden", "predictions": ["p0.jsonl"]}),
        encoding="utf-8",
    )


def _golden_index_paths(run_dir: Path, scope: str, count: int) -> list[str]:
    """Return baseline golden manifest paths in repeat order."""
    return [
        str(run_dir / scope / "e2e" / "accuracy" / f"golden.r{n}.json")
        for n in range(1, count + 1)
    ]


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
    from tuner.state import store as store_module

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


def test_retired_phase_in_live_wal_is_rejected_before_migration(tmp_path):
    """旧阶段只在未落主库的 WAL 中也不能被过时的主库快照放行。"""
    from tuner.state.store import StateStore

    run_dir = tmp_path / "wal-old-run"
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    store._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    store.update_run(current_phase="OPERATOR_TUNING", round_no=3)
    (run_dir / "state" / "format_version.json").unlink()
    assert (run_dir / "state" / "coordinator.db-wal").exists()
    try:
        with pytest.raises(ValueError, match="不得用新代码续跑旧流程"):
            Coordinator(run_dir, run_dir.name)
        assert not (run_dir / "state" / "format_version.json").exists()
    finally:
        store.close()


def test_retired_phase_refuses_resume_before_format_migration(tmp_path):
    """旧 run 即使缺格式戳，也不能在拒绝续跑之前触发写盘迁移。"""
    from tuner.state.store import StateStore

    run_dir = tmp_path / "old-run"
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    store.update_run(current_phase="OPERATOR_TUNING", round_no=3)
    store.close()
    stamp = run_dir / "state" / "format_version.json"
    stamp.unlink()
    before = {path.relative_to(run_dir): path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}

    with pytest.raises(ValueError, match="不得用新代码续跑旧流程"):
        Coordinator(run_dir, run_dir.name)

    after = {path.relative_to(run_dir): path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}
    assert before == after


def test_blocked_old_phase_refuses_resume_before_format_migration(tmp_path):
    """阻塞态的旧来源相位同样必须在任何迁移写盘前拒绝。"""
    from tuner.state.store import StateStore

    run_dir = tmp_path / "blocked-old-run"
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    store.update_run(current_phase="BLOCKED", round_no=3)
    store.close()
    snapshot = run_dir / "state" / "phase.json"
    snapshot.write_text(json.dumps({"phase": "BLOCKED", "blocked_from": "OPERATOR_TUNING"}), encoding="utf-8")
    (run_dir / "state" / "format_version.json").unlink()
    before = {path.relative_to(run_dir): path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}

    with pytest.raises(ValueError, match="不得用新代码续跑旧流程"):
        Coordinator(run_dir, run_dir.name)

    after = {path.relative_to(run_dir): path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}
    assert before == after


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


def test_retired_phase_refuses_resume_without_changing_the_run(tmp_path):
    """旧流程 run 留在原地，新代码不得尝试续跑或清理其记录。"""
    from tuner.state.store import StateStore

    run_dir = tmp_path / "tuner-demo"
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    store.update_run(current_phase="OPERATOR_TUNING", round_no=3)
    store.close()
    before = (run_dir / "events" / "events.jsonl").read_bytes() if (run_dir / "events" / "events.jsonl").exists() else b""

    with pytest.raises(ValueError, match="不得用新代码续跑旧流程"):
        Coordinator(run_dir, run_dir.name)

    after = (run_dir / "events" / "events.jsonl").read_bytes() if (run_dir / "events" / "events.jsonl").exists() else b""
    assert after == before
    store = StateStore(run_dir, run_dir.name)
    try:
        assert store.get_run()["current_phase"] == "OPERATOR_TUNING"
    finally:
        store.close()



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
    from tuner.executors import env
    from tuner.tasks.model import RunnerContext, Task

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
    from tuner.executors import env
    from tuner.tasks.model import RunnerContext, Task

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

    from tuner.executors import env
    from tuner.tasks.model import RunnerContext, Task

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
    from tuner.phases.predicates import decide_next_phase

    assert decide_next_phase({"phase": pm.PREFLIGHT, "round_no": 1}) is None
    assert (
        decide_next_phase(
            {"phase": pm.PREFLIGHT, "round_no": 1, "resolved_present": True}
        )
        is None
    ), "已解析但尚未核对环境时同样停留"


def test_preflight_blocks_after_checks_fail(tmp_path):
    """环境事实已查明且不通过时才判阻塞，并列出未过的门禁编号。"""
    from tuner.phases.predicates import decide_next_phase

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
    from tuner.executors import env
    from tuner.tasks.model import RunnerContext, Task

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
    from tuner.executors import env
    from tuner.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    task = Task(task_id="t1", kind="env.preflight_check", params={})
    result = env.preflight_check(
        RunnerContext(task=task, run_dir=run_dir, extra={}),
        ExecutorDeps(run_dir=run_dir, scripts=FakeScripts()),
    )
    assert result.status == "failed" and result.error_class == "contract_violation"


# --------------------------------------------------------------- 交接回传契约




# --------------------------------------------- 交接阶段的自动调起（P2 批次 4a）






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


def _blocked_with_injected_metrics(tmp_path, *, human_required):
    """同一条真失败（服务起不来）跑两遍，只差执行器回执里有没有人工类判据。"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    coordinator = make_coordinator(tmp_path, service=FakeService(healthy=False))
    original = coordinator.dispatcher.execute

    def execute(task, extra=None):
        result = original(task, extra=extra)
        if task.kind == "service.start" and human_required and not result.ok:
            result.metrics["human_required"] = "驱动缺失——重试换不出结果"
        return result

    coordinator.dispatcher.execute = execute
    try:
        outcome = coordinator.run(max_ticks=20)
        failures = [
            row
            for row in coordinator.store.tasks_by_state("failed")
            if row["kind"] == "service.start"
        ]
        return outcome, failures
    finally:
        coordinator.close()


def test_human_required_failure_blocks_on_the_first_failure(tmp_path):
    """①：执行器判「重试换不出结果」时一败即停，不烧满 L4 熔断账。

    双向对照同一条真失败：带判据＝1 败即 blocked（省下两次完整调起——算子
    优化的每次调起吃一个整租约窗）；不带判据＝原样烧满 ``MAX_KIND_FAILURES``
    才停（偶发失败仍该自动重试）。停泊文案须带判据与真实失败文本——blocked
    是人接手的入口，判据不在文案里人就不知道机器为什么只试了一次。
    """
    once, once_failures = _blocked_with_injected_metrics(tmp_path / "once", human_required=True)
    assert once.stop_reason == "blocked"
    assert len(once_failures) == 1
    assert "一败即停" in once.detail
    assert "驱动缺失——重试换不出结果" in once.detail
    assert once_failures[-1]["error"] in once.detail
    assert "{result.error}" not in once.detail

    burned, burned_failures = _blocked_with_injected_metrics(
        tmp_path / "burned", human_required=False
    )
    assert burned.stop_reason == "blocked"
    assert len(burned_failures) == MAX_KIND_FAILURES
    assert "一败即停" not in burned.detail
    assert "L4 熔断账" in burned.detail


def test_kernel_attempt_events_land_for_interruption_and_resume(tmp_path):
    """③事件面：kernel 的中断与续跑此前在事件流里不存在。

    失败任务不落事件（只有 task_submitted），停泊前整段自动重试对盯守面是
    静音的。两条事件按回执落账，且**不改任何判定**——纯取证面。对照三件：
    成功且无续跑事实的回执不落、带 kernel_exit 的成功回执（租约到期诊断面）
    不落中断、续跑事件带接点轮号。
    """
    from tuner.tasks.model import Task, TaskResult
    from test_kernel_agent import _enter_kernel_as_agent

    coordinator, _ = _enter_kernel_as_agent(tmp_path)
    phase = coordinator.machine.phase
    round_no = coordinator.machine.round_no
    try:
        task = Task(
            task_id="k1",
            kind="domain.collect",
            params={"slot": "kernel", "spawn_attempt": 2},
            phase=phase,
            round_no=round_no,
        )
        coordinator._emit_kernel_attempt_event(  # noqa: SLF001 - 事件面即断言面
            task,
            TaskResult(
                status="failed",
                error="算子优化 agent 第 2 次尝试中断：内存/显存耗尽",
                error_class="script_failed",
                metrics={
                    "spawn_attempt": 2,
                    "human_required": "续跑后死因与上一尝试逐键一致——换不出路",
                    "kernel_exit": {
                        "state": "failed",
                        "reason": "oom",
                        "last_completed_round": 3,
                    },
                },
            ),
        )
        spawn = Task(
            task_id="k2",
            kind="domain.spawn",
            params={"slot": "kernel", "spawn_attempt": 3},
            phase=phase,
            round_no=round_no,
        )
        coordinator._emit_kernel_attempt_event(  # noqa: SLF001
            spawn,
            TaskResult(
                metrics={"spawn_attempt": 3, "kernel_resumed": True,
                         "resumed_from_round": 3, "pid": 4242},
            ),
        )
        coordinator._emit_kernel_attempt_event(  # noqa: SLF001
            spawn, TaskResult(metrics={"spawn_attempt": 3, "pid": 4242})
        )
        coordinator._emit_kernel_attempt_event(  # noqa: SLF001
            task, TaskResult(metrics={"kernel_exit": {"state": "failed", "reason": "signal"}})
        )

        interrupted = coordinator.store.events(event_type="kernel_attempt_interrupted")
        assert len(interrupted) == 1
        assert interrupted[0]["phase"] == pm.DOMAIN_KERNEL
        assert interrupted[0]["round_no"] == round_no
        payload = interrupted[0]["payload"]
        assert payload["reason"] == "oom"
        assert payload["spawn_attempt"] == 2
        assert payload["last_completed_round"] == 3
        assert "换不出路" in payload["human_required"]
        resumed = coordinator.store.events(event_type="kernel_attempt_resumed")
        assert len(resumed) == 1, "无续跑事实的成功回执不该落续跑事件"
        assert resumed[0]["phase"] == pm.DOMAIN_KERNEL
        assert resumed[0]["round_no"] == round_no
        assert resumed[0]["payload"]["resumed_from_round"] == 3
    finally:
        coordinator.close()


def test_kernel_human_required_collect_can_rearm_once_after_unblock(tmp_path, monkeypatch):
    """人工暂停保留本轮；解锁换发车号，旧失败行不应再次触发重整装。"""
    from tuner.coordinator import TickOutcome
    from tuner.phases import domain_machine as dm
    from tuner.tasks.model import TaskResult
    from test_kernel_agent import _enter_kernel_as_agent, _seed_kernel_task

    coordinator, _ = _enter_kernel_as_agent(tmp_path)
    phase = pm.DOMAIN_KERNEL
    round_no = coordinator.machine.round_no

    def inputs():
        return coordinator._freeze(phase, round_no)

    def execute(task, *, extra):
        assert task.kind == "domain.collect"
        assert task.params["spawn_attempt"] == 2
        assert extra["inputs"]["spawn_attempts"] == 2
        result = TaskResult(
            status="failed",
            error="算子优化 agent 第 2 次尝试中断",
            error_class="script_failed",
            metrics={
                "human_required": "续跑不能生效，需人工处理环境",
                "kernel_exit": {"state": "failed", "reason": "invalid_state"},
            },
        )
        coordinator.store.update_task(
            task.task_id, state="failed", error=result.error, error_class=result.error_class
        )
        coordinator.store.record_task_metrics(task.task_id, result.metrics)
        return result

    try:
        _seed_kernel_task(coordinator, "domain.spawn", 1, "succeeded")
        coordinator._advance_domain_state(round_no, phase)
        _seed_kernel_task(coordinator, "domain.collect", 1, "failed")
        coordinator._advance_domain_state(round_no, phase)
        _seed_kernel_task(coordinator, "domain.spawn", 2, "succeeded")
        coordinator._advance_domain_state(round_no, phase)
        assert inputs()["domain_state"] == dm.DOMAIN_COLLECT

        monkeypatch.setattr(coordinator.dispatcher, "execute", execute)
        context = coordinator._plan_context(phase, round_no, inputs())
        outcome = TickOutcome(phase=phase, round_no=round_no)
        assert coordinator._dispatch_planned(outcome, context) == "yield"
        assert outcome.stop_reason == "blocked"
        assert "一败即停" in outcome.detail
        assert inputs()["domain_state"] == dm.DOMAIN_COLLECT
        assert inputs()["spawn_attempts"] == 2

        coordinator.unblock(detail="环境已修复")
        assert coordinator.machine.phase == phase
        assert inputs()["domain_state"] == dm.DOMAIN_YIELD
        assert inputs()["spawn_attempts"] == 3
        assert len(coordinator.store.events(event_type="domain_round_rearmed")) == 1

        coordinator._advance_domain_state(round_no, phase)
        _seed_kernel_task(coordinator, "domain.spawn", 3, "succeeded")
        coordinator._advance_domain_state(round_no, phase)
        assert inputs()["domain_state"] == dm.DOMAIN_COLLECT
        coordinator._record_stop("blocked", "等待另一项环境检查")
        coordinator.unblock(detail="检查通过")
        assert inputs()["domain_state"] == dm.DOMAIN_COLLECT
        assert inputs()["spawn_attempts"] == 3
        assert inputs()["collect_outcome"] is None
        assert len(coordinator.store.events(event_type="domain_round_rearmed")) == 1
    finally:
        coordinator.close()


def test_unhandled_tick_exception_closes_the_run_as_crashed(tmp_path):
    """tick 里漏网的异常在 run 边界收口为 crashed，而不是穿过去冒到 CLI。

    为什么（用户 11-19 指出）：run 的收尾是一整套记账——run_stopped 事件、
    runs 行 stop_reason、停服释放卡与端口。异常穿出去时这三件一件都不发生：
    盘上看这个 run 还「在跑」（stop_reason 空）、卡和端口还占着、事件流里
    没有任何交代，而进程已经没了——与挂死的现场特征一模一样，排查要先花
    时间区分这两种。判据＝三件照做＋原始死因进文案＋ticks 照报。
    """
    coordinator = make_coordinator(tmp_path, service=FakeService(healthy=True))
    try:
        boom = RuntimeError("tick 内部炸了")

        def explode():
            raise boom

        coordinator.tick = explode
        # 服务在跑着才验得到「崩溃也释放卡与端口」——服务没起时 _release_service
        # 本就空转，那种断言验不到东西
        coordinator.deps.services.running = True
        outcome = coordinator.run(max_ticks=5)

        assert outcome.stop_reason == "crashed"
        # 原始死因进 outcome 文案（排查第一手，不必去翻日志）
        assert "RuntimeError" in outcome.detail and "tick 内部炸了" in outcome.detail
        # 续跑指路：崩溃不是人工门禁，不需要 --unblock
        assert "--unblock" in outcome.detail and "无需" in outcome.detail

        # 三件记账照做：事件、run 行、停服
        stops = coordinator.store.events(event_type="run_stopped")
        assert stops and stops[-1]["payload"]["reason"] == "crashed"
        assert "RuntimeError" in stops[-1]["payload"]["detail"]
        assert (coordinator.store.get_run() or {}).get("stop_reason") == "crashed"
        service = coordinator.deps.services
        assert service.stop_count >= 1 and not service.running, (
            "崩溃收口必须停服释放卡与端口"
        )
    finally:
        coordinator.close()


def test_crash_bookkeeping_failure_does_not_mask_the_real_cause(tmp_path):
    """记账本身再炸时不许盖住原始死因——少一份档可以，拿不到真死因是排查死路。"""
    coordinator = make_coordinator(tmp_path)
    try:
        def explode():
            raise RuntimeError("原始死因")

        def record_explode(reason, detail=""):
            raise OSError("库坏了")

        coordinator.tick = explode
        coordinator._record_stop = record_explode  # noqa: SLF001 - 故障注入面
        outcome = coordinator.run(max_ticks=5)

        assert outcome.stop_reason == "crashed"
        assert "原始死因" in outcome.detail
        assert "库坏了" not in outcome.detail
    finally:
        coordinator.close()


def test_keyboard_interrupt_is_not_swallowed_as_a_crash(tmp_path):
    """Ctrl+C／SystemExit 不接：那是人或运行时要求立刻走人，按原样冒出去
    （对照半边——兜底只收 Exception，不收 BaseException）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        def interrupt():
            raise KeyboardInterrupt

        coordinator.tick = interrupt
        with pytest.raises(KeyboardInterrupt):
            coordinator.run(max_ticks=5)
        # 没被当成 crashed 记账
        assert (coordinator.store.get_run() or {}).get("stop_reason") != "crashed"
    finally:
        coordinator.close()
