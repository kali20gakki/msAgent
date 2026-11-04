"""包脚本的执行器：拼出的命令行，真实脚本认不认（回归用）。

**这条用例是探针的固化版本。** 探针（``replay/probe_script_args.py``）是手动跑的，
而它抓到的三处缺陷都属于"词表写在别人的代码里，而我按印象填"：

======================  =====================================================
``--mode event``        ``event`` 是 ``--timing-method`` 的取值，``--mode`` 只收 board|sim
``--timing-method``     默认值填了 ``npu_event``，而词表里是 ``event``
三个必填项缺失          ``--soc`` / ``--precision`` / ``--kernel-avg-us``
======================  =====================================================

这类错的共同点是：**单测桩掉脚本就看不见，而真机要花一次调起才撞上**。而它们全都
能在本机查出来——那四个脚本是纯 Python 的分析与落盘工具，不需要昇腾卡。

做法：用真实执行器代码走一遍拼参数的路径（只把"执行"换成记录），然后拿记下来的
argv **真的去调那个脚本**。查的是"真实脚本接不接受这条真实命令行"，而不是"我以为的
参数名对不对"——后者在我脑子里和在代码里一致，而那正是出错的地方。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import pytest

from msagent.tuner_orchestrator.executors import operator as op_exec
from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.executors.script import ScriptResult
from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

REPO_ROOT = Path(__file__).resolve().parents[3]
SKILL_SCRIPTS = REPO_ROOT / "skills" / "operator" / "ops-performance-tuning" / "scripts"
OP = "demo_op"

# 基准命令的输出：耗时要能被 timing_regex 读出来（result_saver 只记录不测量）
BENCH_STDOUT = "kernel_avg_us=336.6\n"

# "参数里没有这个键"与"键在值是 None"是两回事（后者正是派发侧 plan.get 的产物）
_UNSET = object()


@dataclass
class Recorder:
    """只记录执行器拼出的命令行，不真执行。

    ``ScriptResult`` 按**真实字段**构造。探针第一版在这里传了 ``ok=``（凭印象写的），
    而那个类没有这个字段——于是每个执行器都抛 TypeError，第二阶段整段没跑。
    讽刺的是这正是本用例要查的那类错。
    """

    calls: list[tuple[str, list[str]]] = field(default_factory=list)

    def run(self, skill, script, args, **kwargs):
        self.calls.append((script, [str(a) for a in args]))
        output_path = kwargs.get("output_path")
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_text("{}", encoding="utf-8")
        return ScriptResult(
            returncode=0, stdout="", stderr="", elapsed_sec=0.0, command=[], output={}
        )

    def _executor(self, argv, **kwargs):
        self.calls.append((str(argv[0]), [str(a) for a in argv[1:]]))
        return 0, BENCH_STDOUT, ""


def seed(run_dir: Path) -> Path:
    """出：摆好前置产物的算子目录。

    每份前置产物都按**真实产出方的形态**摆：result 文件名是
    ``{variant}_{mode}_{时间戳}.json``、Bound 初筛要的是 ``PipeUtilization.csv`` 且
    列名在 ``aic_*``/``aiv_*`` 两组里。摆错的话脚本会报"没有可用数据"，而那种失败
    会把真问题盖住——"这个输入在真实使用里会出现吗"要问的就是这个。
    """
    base = run_dir / "round-1" / "tuning" / OP
    (base / "msopprof").mkdir(parents=True)
    (base / "msopprof" / "PipeUtilization.csv").write_text(
        "aiv_mte3_ratio,aiv_scalar_ratio,aiv_vec_ratio\n0.82,0.11,0.07\n",
        encoding="utf-8",
    )
    (base / "scope.json").write_text(
        json.dumps(
            {
                "op": OP,
                "soc": "a2",
                "mode": "board",
                "shapes_topn": [["8,157", "int64"]],
                "timing": {"method": "event", "warmup": 5, "repeat": 20},
                "benchmark_command": ["python", "bench.py"],
                "timing_regex": r"kernel_avg_us=([0-9.]+)",
                "round_no": 1,
            }
        ),
        encoding="utf-8",
    )
    for variant, directory, us in (
        ("baseline", base / "baseline", 336.6),
        ("round1", base / "rounds" / "1", 268.4),
    ):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{variant}_board_20261022T010000Z.json").write_text(
            json.dumps(
                {
                    "op": OP,
                    "variant": variant,
                    "mode": "board",
                    "precision": "pass",
                    "kernel_avg_us": us,
                    "timing_method": "event",
                }
            ),
            encoding="utf-8",
        )
    return base


def params_for(kind: str, base: Path) -> dict:
    """出：该动作的参数（按动作目录的必填项给齐）。"""
    common = {"op": OP, "round_no": 1}
    bench = {
        "benchmark_command": ["python", "bench.py"],
        "timing_regex": r"kernel_avg_us=([0-9.]+)",
        "soc": "a2",
        "mode": "board",
    }
    return {
        "op.baseline": {
            **common,
            **bench,
            "dsl": "triton",
            "shapes_topn": [["8,157", "int64"]],
            # 自由文本计时方法（真机 a17 的 plan 原文）：plan schema 不收枚举，
            # agent 写说明性描述合法——真调探针因此永久覆盖"CLI 边界归一"这条路
            "timing_method": "op 级 device-event 分组计时（group=10×50 轮，20 warmup，生产 wrapper 入口）",
            "warmup": 5,
            "repeat": 20,
        },
        "op.perf": {**common, "edit_round": 1},  # 口径从 scope 读回
        "op.bound_analyze": common,
        "op.delta_report": {
            **common,
            "baseline_result": str(
                base / "baseline" / "baseline_board_20261022T010000Z.json"
            ),
            "after_result": str(
                base / "rounds" / "1" / "round1_board_20261022T010000Z.json"
            ),
        },
        "op.stop_eval": {
            **common,
            "state": {
                "operator": OP,
                "goal": {"direction": "lower", "noise_band_pct": 5},
                "rounds": [],
            },
        },
    }[kind]


HANDLERS = {
    "op.baseline": op_exec.baseline,
    "op.perf": op_exec.perf,
    "op.bound_analyze": op_exec.bound_analyze,
    "op.delta_report": op_exec.delta_report,
    "op.stop_eval": op_exec.stop_eval,
}


def argv_of(kind: str, tmp_path: Path) -> list[tuple[str, list[str]]]:
    """出：该执行器拼出的全部命令行 ``[(脚本, 参数)]``。"""
    run_dir = tmp_path / "tuner-probe"
    base = seed(run_dir)
    recorder = Recorder()
    deps = ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200)
    deps.scripts = recorder  # type: ignore[assignment]
    task = Task(task_id=kind, kind=kind, params=params_for(kind, base))
    HANDLERS[kind](RunnerContext(task=task, run_dir=run_dir), deps)
    return recorder.calls


@pytest.mark.parametrize("kind", sorted(HANDLERS))
def test_real_script_accepts_the_argv_the_executor_builds(kind, tmp_path):
    """每个包脚本的执行器拼出的命令行，真实脚本都必须接受。

    不是比对参数表，而是**真的调一次**：argparse 的 choices、required、互斥关系
    只有真调才会报出来。那四个脚本是纯 Python 的，不需要昇腾卡。
    """
    problems: list[str] = []
    for script, args in argv_of(kind, tmp_path):
        path = SKILL_SCRIPTS / script
        if not path.is_file():
            continue  # 非 skill 脚本（基准命令、msprof op）由真机核对
        completed = subprocess.run(
            [sys.executable, "-I", str(path), *args],
            capture_output=True,
            text=True,
            timeout=120,
            encoding="utf-8",
            errors="replace",
        )
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout or "").strip().splitlines()
            problems.append(
                f"{script} 拒收：{tail[-1] if tail else completed.returncode}\n"
                f"  argv: {' '.join(args)}"
            )
    assert not problems, "\n".join(problems)


def test_timing_method_stays_in_the_script_vocabulary():
    """落进 scope 的计时方法必须在脚本词表内。

    默认值此前是 ``npu_event``，而词表里是 ``event``——复测那一步才报错，而那时基线
    已经建完了。**在落 scope 时纠正**比在使用时报错好。
    """
    assert op_exec._timing_method(None) in op_exec.TIMING_METHODS  # noqa: SLF001
    assert op_exec._timing_method("npu_event") == "event"  # noqa: SLF001
    assert op_exec._timing_method("msprof") == "msprof"  # noqa: SLF001


def test_free_text_timing_method_is_normalized_at_the_cli_boundary(tmp_path):
    """plan 的 timing_method 是自由文本，result_saver 的 --timing-method 是枚举。

    真机 op.baseline-0056 死于此：agent 给的说明文字经映射表原文直传，argparse 报
    invalid choice，基线任务 script_failed——而同一文件里落 scope 那一侧早就走了
    ``_timing_method`` 归一（词表教训修了一半）。归一补在 ``_record_result`` 边界
    （与 --mode 同款），真调探针从此永久覆盖这条路。
    """
    run_dir = tmp_path / "tuner-probe"
    base = seed(run_dir)
    recorder = Recorder()
    deps = ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200)
    deps.scripts = recorder  # type: ignore[assignment]
    task = Task(
        task_id="op.baseline", kind="op.baseline", params=params_for("op.baseline", base)
    )
    result = op_exec.baseline(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    saver_calls = [args for script, args in recorder.calls if script == "result_saver.py"]
    assert any(
        args[args.index("--timing-method") + 1] == "event" for args in saver_calls
    ), "自由文本 timing_method 必须在 CLI 边界归一为词表值"


def test_run_mode_is_not_a_timing_method():
    """``--mode`` 与 ``--timing-method`` 是两件事，词表不得交叉。

    把 ``event`` 填进 ``--mode`` 是真机上算子调优第一个任务就会失败的原因。
    """
    assert "event" not in op_exec.RUN_MODES
    assert set(op_exec.RUN_MODES) == {"board", "sim"}


def test_missing_soc_is_refused_not_passed_as_empty(tmp_path):
    """缺芯片代际时拒收，不传空串。

    ``--soc`` 是必填项，而传 ``""`` 脚本收得下——然后把一条没有代际的结果记进档案，
    而代际决定了这些数字能和什么比。
    """
    run_dir = tmp_path / "tuner-probe"
    base = seed(run_dir)
    recorder = Recorder()
    deps = ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200)
    deps.scripts = recorder  # type: ignore[assignment]
    params = {k: v for k, v in params_for("op.baseline", base).items() if k != "soc"}
    task = Task(task_id="op.baseline", kind="op.baseline", params=params)
    result = op_exec.baseline(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False and "代际" in (result.error or "")


def test_model_string_soc_is_refused_before_any_measurement(tmp_path):
    """soc 词表外（型号串）在基准测量之前拒收。

    型号串（如 Ascend910B3）过得了必填门，然后静默记到错的代际名下——真机 27B 的
    attempt-3 提案给的正是它。词表与提案侧同一份（SOC_GENERATIONS）；时序也要
    钉住：拒在测量之前。真机上缺参的那个 attempt 是测完一轮基准（81.83s）才在
    落盘步被拒的，词表外若同样后置，烧的就不止测量。
    """
    run_dir = tmp_path / "tuner-probe"
    base = seed(run_dir)
    recorder = Recorder()
    deps = ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200)
    deps.scripts = recorder  # type: ignore[assignment]
    params = {**params_for("op.baseline", base), "soc": "Ascend910B3"}
    task = Task(task_id="op.baseline", kind="op.baseline", params=params)
    result = op_exec.baseline(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    assert "代际串" in (result.error or "")
    assert recorder.calls == [], "词表外 soc 必须拦在基准测量之前，而不是测完再拒"


# ------------------------------------------------- 收益方向传到对比报告


def test_delta_report_takes_the_direction_from_the_scope(tmp_path):
    """执行器从 scope 读方向传给脚本——口径（含方向）的唯一事实源是基线冻的 scope。

    调用方复述一份就有两个事实源，而不一致时不报错。
    """
    run_dir = tmp_path / "tuner-probe"
    base = seed(run_dir)
    scope = json.loads((base / "scope.json").read_text(encoding="utf-8"))
    scope["timing_direction"] = "higher"
    (base / "scope.json").write_text(json.dumps(scope), encoding="utf-8")

    recorder = Recorder()
    deps = ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200)
    deps.scripts = recorder  # type: ignore[assignment]
    task = Task(
        task_id="op.delta_report", kind="op.delta_report",
        params=params_for("op.delta_report", base),
    )
    op_exec.delta_report(RunnerContext(task=task, run_dir=run_dir), deps)
    delta_args = next(
        args for script, args in recorder.calls if script == "delta_report.py"
    )
    assert delta_args[delta_args.index("--direction") + 1] == "higher"


def test_delta_report_math_follows_the_direction(tmp_path):
    """higher 方向下"读数变大"判为提升——真跑脚本，不是比对参数表。

    lower 判读里 +20% 是劣化：真机那份 E2E 吞吐基线若走 lower 报告，收益与
    劣化正好对调。
    """
    base = tmp_path / "round-1" / "tuning" / OP
    paths = {}
    for variant, us in (("baseline", 100.0), ("round1", 120.0)):
        directory = base / ("baseline" if variant == "baseline" else "rounds/1")
        directory.mkdir(parents=True)
        path = directory / f"{variant}_board_20261022T010000Z.json"
        path.write_text(
            json.dumps(
                {
                    "op": OP,
                    "variant": variant,
                    "mode": "board",
                    "precision": "pass",
                    "kernel_avg_us": us,
                    "timing_method": "event",
                }
            ),
            encoding="utf-8",
        )
        paths[variant] = path
    output = base / "comparison.md"
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(SKILL_SCRIPTS / "delta_report.py"),
            "--baseline",
            str(paths["baseline"]),
            "--after",
            str(paths["round1"]),
            "--output",
            str(output),
            "--direction",
            "higher",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        encoding="utf-8",
        errors="replace",
    )
    assert completed.returncode == 0, completed.stderr
    report = output.read_text(encoding="utf-8")
    assert "性能提升" in report
    assert "1.20x" in report


# ------------------------------------------------- msopprof 的两道假成功闸

# ⑥c 按次隔离的子目录名：helper 里 patch 定死 strftime，预摆与断言都对准它
_BATCH = "20261029-000000"


def _msopprof_run(tmp_path, *, args, with_csv: bool, mode=_UNSET, recorder=None):
    """出：(执行结果, 命令记录)。``with_csv`` 预摆一份采集 CSV 模拟 msprof 产出；
    ``recorder`` 注入定制执行记录器（默认 Recorder）。

    ⑥c（10-29 用户）产物按次隔离：每次采集落 ``msopprof/<时间戳>/`` 子目录，
    预摆须对准执行器将选的子目录——helper 把时间戳 patch 定死。旧形态（平铺
    在 msopprof/ 下）留给「兼容读旧轮次」的读侧用例。
    """
    run_dir = tmp_path / "tuner-probe"
    run_dir.mkdir(parents=True, exist_ok=True)  # 用例可能已预摆旧批次在场
    if with_csv:
        collect = run_dir / "round-1" / "tuning" / OP / "msopprof" / _BATCH
        collect.mkdir(parents=True)
        (collect / "PipeUtilization.csv").write_text(
            "aiv_mte3_ratio,aiv_scalar_ratio\n0.82,0.11\n", encoding="utf-8"
        )
    recorder = recorder or Recorder()
    deps = ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200)
    deps.scripts = recorder  # type: ignore[assignment]
    params = {"op": OP, "round_no": 1, "args": args}
    if mode is not _UNSET:
        params["mode"] = mode
    task = Task(task_id="op.msopprof", kind="op.msopprof", params=params)
    with patch.object(op_exec.time, "strftime", lambda _fmt: _BATCH):
        result = op_exec.msopprof(RunnerContext(task=task, run_dir=run_dir), deps)
    return result, recorder


def test_msopprof_runs_a_dict_command_through_the_shell(tmp_path):
    """字典形态只取 command，经 bash -c 执行——那是提案的自然产出形态。

    真机两轮提案都自然产出"十来个说明键 + 一条整串命令行"的字典：唯一可执行
    的内容是 command（含 env 前缀与 &&，必须过 shell 解释，直接 execve 会把
    整串当程序名）。只认列表的那版拒收换来的不是更好的参数，只是多一轮往返。
    """
    command = (
        "ASCEND_RT_VISIBLE_DEVICES=2 msprof op --application=/app/bench.py"
        " --kernel-name=" + OP
    )
    result, recorder = _msopprof_run(
        tmp_path,
        args={
            "command": command,
            "kernel_name": OP,
            "说明": "采集窗口与指标按本机 --help 探测结果给",
        },
        with_csv=True,
    )
    assert result.ok, result.error
    assert recorder.calls == [("bash", ["-c", command])], "command 原样过 shell"
    assert result.metrics["csv_files"] >= 1


def test_msopprof_refuses_a_dict_without_a_command(tmp_path):
    """字典缺 command 就没有可执行的内容——执行前拒收，不猜着拼一条。"""
    result, recorder = _msopprof_run(
        tmp_path,
        args={"kernel_name": OP, "launch_count": 3, "warm_up": 1},
        with_csv=False,
    )
    assert result.ok is False
    assert "缺可执行的 command" in (result.error or "")
    assert recorder.calls == [], "拒收发生在执行前，不该有任何命令被拼出"


def test_pin_msopprof_output_rewrites_every_declared_form(tmp_path):
    """落点改写覆盖全部申报形态——与 msopprof_output_target 同一覆盖面。

    漏一种形态就是又一处口径漂：提取门认的形态改写面够不着，数据照落申报处、
    验收目录空（1.95 0037/0045/0052 三连败熔断的病灶）。列表两式、bash 串里
    的 =/空格分隔/单双引号各验一遍；同一串里出现多次也全数改写。
    """
    target = tmp_path / "acceptance"
    cases = [
        (["msprof", "op", "--output=/declared", "--kernel-name", OP],
         ["msprof", "op", f"--output={target}", "--kernel-name", OP]),
        (["msprof", "op", "--output", "/declared root"],
         ["msprof", "op", "--output", str(target)]),
        (["bash", "-c", "msprof op --output=/declared && echo ok"],
         ["bash", "-c", f"msprof op --output={target} && echo ok"]),
        (["bash", "-c", "msprof op --output '/declared' ; tail -3 log"],
         ["bash", "-c", f"msprof op --output={target} ; tail -3 log"]),
        (["bash", "-c", 'msprof op --output "/declared" | xargs ls'],
         ["bash", "-c", f"msprof op --output={target} | xargs ls"]),
        (["bash", "-c", "msprof --output=/a op --output=/b"],
         ["bash", "-c", f"msprof --output={target} op --output={target}"]),
    ]
    for argv, expected in cases:
        original = list(argv)
        assert op_exec.pin_msopprof_output(argv, target) == expected
        assert argv == original, "原 argv 不动——重写产新列表"


def test_pin_msopprof_output_leaves_commands_without_a_landing_spot_alone(tmp_path):
    """没有 --output 的命令不注入落点——backup 通道（服务 HTTP 端点采集）的
    command 不是 msprof CLI，凭空塞 --output 会改语义。空 argv 原样返回。"""
    target = tmp_path / "acceptance"
    argv = ["bash", "-c", "python profiler_endpoint.py --op " + OP]
    out = op_exec.pin_msopprof_output(argv, target)
    assert out == argv
    assert out is not argv, "仍产新列表——调用方可放心持有原 argv"
    assert op_exec.pin_msopprof_output([], target) == []


def test_msopprof_pins_output_to_the_acceptance_dir_at_execution_time(tmp_path):
    """--output 在执行瞬间钉到本次验收目录——1.95 三连败熔断的病灶切除。

    验收目录按次隔离是执行器跑时 ``strftime`` 的秒级时间戳子目录（⑥c），提案
    面不可能预知；msprof 又会在 ``--output`` 下自建 ``OPPROF_*`` 子层——
    0037/0045/0052 三轮提案无论把 --output 指到 msopprof 根还是自命名目录，
    落点都与验收约定差着层，三连败熔断。pin 后落点与验收同源（同一事实的
    两面）：申报值退化为提案面自洽校验，「数据实际落哪」由执行器单方定；
    msprof 自建的 OPPROF 子层由验收 rglob 递归覆盖。
    """
    declared = tmp_path / "msopprof_matmulv2_r1"
    command = f"msprof op --kernel-name={OP} --output={declared}"
    result, recorder = _msopprof_run(tmp_path, args={"command": command}, with_csv=True)
    assert result.ok, result.error
    acceptance = (
        tmp_path / "tuner-probe" / "round-1" / "tuning" / OP / "msopprof" / _BATCH
    )
    assert recorder.calls == [
        ("bash", ["-c", f"msprof op --kernel-name={OP} --output={acceptance}"])
    ], "命令里的 --output 已钉到本次验收目录，申报值不再承载落点"


def test_msopprof_refuses_shapes_neither_list_nor_command_dict(tmp_path):
    """列表与 command 字典之外的形态拒收，文案说清两种可接受的形态。"""
    result, recorder = _msopprof_run(
        tmp_path, args="msprof op --kernel-name=" + OP, with_csv=False
    )
    assert result.ok is False
    assert "或含 command 键的字典" in (result.error or "")
    assert recorder.calls == []


def test_msopprof_exit_zero_without_csv_is_a_failure(tmp_path):
    """退出码 0 但一个 CSV 都没有：按采集失败处理，不记假成功。

    msprof 对坏参数也退 0（真机验出）。假成功会被幂等复用——重收集的参数没变、
    键没变，三连"成功"复用同一份空结果，OT-3 只能一遍遍拒绝。
    """
    result, recorder = _msopprof_run(
        tmp_path, args=["--kernel-name", OP], with_csv=False
    )
    assert result.ok is False
    assert "退出码 0" in (result.error or "")
    assert recorder.calls, "命令确实执行过（msprof 退了 0），失败判在交付件上"


def test_empty_acceptance_renders_the_msprof_output_tail(tmp_path):
    """空交付件拒文带上 msprof 自身输出末尾——诊断证据要在渲染面（#52 真机 r003）。

    真机形态：plan 命令里 TRANSPOSE_DRIVER_DEVICE=3 裸指物理卡号（npu-smi 全机
    视图里的空闲卡），msprof 子进程可见域只有 run 分配（EE1003: Expected value
    [0, 2)），driver 崩溃而 msprof 吞掉照退 0——三连空交付件熔断后靠部署侧人工
    翻 msopprof.log 才钉死根因。旧拒文教「核对 msopprof.log」，把诊断寄望在
    agent 会主动翻文件上；EE1003 就打在 stderr，exit≠0 分支本就渲染尾行，空
    交付件同款补上——错误行直达任务错误与停泊 errors 清单，agent 下轮调起即可
    自诊。
    """

    class SwallowedCrash(Recorder):
        """msprof 吞子进程崩溃照退 0：stderr 带 EE1003，交付件零份。"""

        def _executor(self, argv, **kwargs):
            self.calls.append((str(argv[0]), [str(a) for a in argv[1:]]))
            return (
                0,
                "",
                "[ERROR] EE1003: userDevId=3 invalid, Expected value: [0, 2)\n",
            )

    result, recorder = _msopprof_run(
        tmp_path, args=["--kernel-name", OP], with_csv=False, recorder=SwallowedCrash()
    )
    assert result.ok is False
    error = result.error or ""
    assert "EE1003" in error, "msprof 的报错直达拒文——不用再翻 msopprof.log"
    assert "userDevId=3" in error
    assert recorder.calls, "命令确实执行过（msprof 退了 0），失败判在交付件上"


def test_empty_acceptance_reports_where_the_collection_actually_landed(tmp_path):
    """验收目录空时，拒文指出采集的实际落点——只认本次新落的 CSV。

    1.95 0052 的拒文把申报目录里的历史 CSV 算成本次落点，指着旧账教 agent 修
    一个已经不存在的问题，修复方向带偏两轮。mtime 过滤后只有本次执行开始后
    新落的 CSV 才算「落到了哪」的证据。此分支兜的是 pin 改写面够不着的形态：
    落点经结构化键申报、command 里没有 --output 可钉——拒文指路翻
    msopprof.log 核对实际命令行，不再教「经 op.plan 把 --output 指过去」（那
    条路在三连败里已被证伪）。
    """
    stray_root = tmp_path / "msopprof_matmulv2_r1"
    (stray_root / "OPPROF_x").mkdir(parents=True)
    stray_csv = stray_root / "OPPROF_x" / "PipeUtilization.csv"
    stray_csv.write_text("aiv_mte3_ratio\n0.82\n", encoding="utf-8")
    future = time.time() + 60
    os.utime(stray_csv, (future, future))
    result, _ = _msopprof_run(
        tmp_path,
        args={"--output": str(stray_root), "command": f"msprof op --kernel-name={OP}"},
        with_csv=False,
    )
    assert result.ok is False
    error = result.error or ""
    assert "msopprof_matmulv2_r1" in error, "落点仍要说出来——agent 下一轮不用再猜"
    assert "1 份 CSV" in error
    assert "没钉上" in error, "指路＝改写面缺口，而非再走一轮 op.plan"


def test_stray_landing_report_counts_only_csvs_from_this_run(tmp_path):
    """申报落点上的历史 CSV 不触发「落到了哪」——那是指着旧账教 agent 修
    已经不存在的问题（0052 拒文带偏两轮的形态）。旧账在盘时落空诊断改指
    本次采集日志。"""
    stray_root = tmp_path / "msopprof_matmulv2_r1"
    (stray_root / "OPPROF_x").mkdir(parents=True)
    stale_csv = stray_root / "OPPROF_x" / "PipeUtilization.csv"
    stale_csv.write_text("aiv_mte3_ratio\n0.82\n", encoding="utf-8")
    past = time.time() - 3600
    os.utime(stale_csv, (past, past))
    result, _ = _msopprof_run(
        tmp_path,
        args={"--output": str(stray_root), "command": f"msprof op --kernel-name={OP}"},
        with_csv=False,
    )
    assert result.ok is False
    error = result.error or ""
    assert "采集其实落到了" not in error, "上一轮的交付件不算本次落点"
    assert "核对本次采集日志" in error


def test_empty_acceptance_without_output_names_the_acceptance_dir(tmp_path):
    """没给 --output 的落空拒文直接报验收目录的绝对路径——重提有明确的靶子。"""
    result, _ = _msopprof_run(
        tmp_path, args=["--kernel-name", OP], with_csv=False
    )
    assert result.ok is False
    error = result.error or ""
    assert "参数里没给 --output" in error
    acceptance = str(
        tmp_path / "tuner-probe" / "round-1" / "tuning" / OP / "msopprof" / _BATCH
    )
    assert acceptance in error, "拒文给出重提时要指的绝对路径"


def test_msopprof_succeeds_when_csv_is_produced(tmp_path):
    """采到 CSV 才算成功——交付件的质量（列全不全）仍归 OT-3 判。"""
    result, _ = _msopprof_run(
        tmp_path, args=["--kernel-name", OP], with_csv=True
    )
    assert result.ok, result.error
    assert result.metrics["csv_files"] >= 1
    assert result.artifacts, "成功必须声明交付件"


def test_msopprof_declares_a_manifest_not_the_directory(tmp_path):
    """产物声明是清单文件，不是目录——store.register 只认文件。

    真机形状：400 份 CSV 明明采到了（92.56 秒真跑），任务却按 missing_artifact
    记败——与"零 CSV 判失败"两头堵，两条路都到不了成功。清单与成功判据出自
    同一份 glob，两处口径不会漂。
    """
    result, _ = _msopprof_run(
        tmp_path, args=["--kernel-name", OP], with_csv=True
    )
    assert result.ok, result.error
    collect = (
        tmp_path / "tuner-probe" / "round-1" / "tuning" / OP / "msopprof" / _BATCH
    )
    declared = result.artifacts[0]["path"]
    assert declared.endswith(
        f"msopprof/{_BATCH}/manifest.json"
    ), "声明的是清单文件"
    assert (tmp_path / "tuner-probe" / declared).is_file(), (
        "声明的路径必须是已存在的文件——目录会在这里被记成 missing_artifact"
    )
    manifest = json.loads((collect / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["csv_files"][0]["name"] == "PipeUtilization.csv"
    assert manifest["csv_files"][0]["bytes"] > 0


def test_msopprof_empty_delivery_is_not_masked_by_earlier_batches(tmp_path):
    """⑥c：本次采集落独立子目录——早前批次的 CSV 掩蔽不了本次空交付。

    #53 的掩蔽形态（真机拆账 1128＝1120＋8）：共享目录累计清点让「exit 0 零
    CSV」的空采集被旧 CSV 顶成 succeeded，幂等粘死、空交付窗结构性不可达。
    按次隔离后旧批次在隔壁子目录，本次验收数零即判失败。
    """
    stale = tmp_path / "tuner-probe" / "round-1" / "tuning" / OP / "msopprof" / (
        "20261001-000000"
    )
    stale.mkdir(parents=True)
    (stale / "PipeUtilization.csv").write_text(
        "aiv_mte3_ratio,aiv_scalar_ratio\n0.82,0.11\n", encoding="utf-8"
    )
    result, _ = _msopprof_run(
        tmp_path, args=["--kernel-name", OP], with_csv=False
    )
    assert result.ok is False
    assert "没有任何 CSV" in (result.error or "")


def test_msopprof_falls_back_to_device_when_the_plan_leaves_mode_none(tmp_path):
    """plan 没写 mode 时派发侧落的是显式 None——metrics 里不该出现 "None"。

    ``get`` 的缺省只在键缺席时触发，键在值空就漏过去；``str(None)`` 是 "None"，
    一个既非 device 也非 simulator 的词表外值。
    """
    result, _ = _msopprof_run(
        tmp_path, args=["--kernel-name", OP], with_csv=True, mode=None
    )
    assert result.ok, result.error
    assert result.metrics["mode"] == "device"


def test_bound_analyzer_finds_timestamped_piputilization_files(tmp_path):
    """分析器认 msprof 的真实文件名（带时间戳）并聚合多份——真跑脚本。

    真机形状：msprof 写 ``PipeUtilization_<时间戳>.csv``（MemoryDetail 每 launch
    一份，50 份），而分析器精确名匹配 ``PipeUtilization.csv``——名字永远对不上，
    bound_analyze 三连败。此前这脚本从未对过真实 msprof 输出。
    """
    msprof_dir = tmp_path / "msopprof"
    msprof_dir.mkdir()
    for index, stamp in enumerate(
        ("20261025T010101Z", "20261025T010102Z", "20261025T010103Z")
    ):
        (msprof_dir / f"PipeUtilization_{stamp}.csv").write_text(
            "aiv_mte3_ratio,aiv_scalar_ratio\n"
            "0.82,0.11\n"
            "0.80,0.10\n",
            encoding="utf-8",
        )
    output = tmp_path / "bound_report.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(SKILL_SCRIPTS / "bound_analyzer.py"),
            "--msprof-dir",
            str(msprof_dir),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        encoding="utf-8",
        errors="replace",
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert len(report["source_files"]) == 3, "三份全部聚合，不挑单份"
    assert report["row_count"] == 6, "3 份 × 2 个 block 行"
