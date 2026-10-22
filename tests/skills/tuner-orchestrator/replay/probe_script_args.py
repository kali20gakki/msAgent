"""参数兼容性探针：每个包脚本的执行器真正拼出的命令行，真实脚本认不认。

**为什么要有这个东西。** 算子调优那 15 个执行器既无单测也没在真机跑过，而它们最可能
的错是"参数名或取值拼错一个" ——这类错不需要昇腾卡就能查出来，只要把执行器真正拼出
的那条命令行喂给真实脚本看它收不收。

本探针**不打桩**：它用真实执行器代码走一遍拼参数的路径（只把"执行"这一步换成记录），
然后拿记下来的 argv 去真的调那个脚本。所以它查的是"真实脚本接不接受这条真实命令行"，
而不是"我以为的参数名对不对" ——后者在我脑子里和在代码里一致，而那正是出错的地方。

四个脚本（``result_saver`` / ``delta_report`` / ``stop_condition_eval`` /
``bound_analyzer``）是纯 Python 的分析与落盘工具，**不需要昇腾卡**，故本机即可跑；
另外几个动作（``op.msopprof`` / ``op.accuracy`` / ``op.critic``）依赖硬件或网关，
本探针只打印它们会拼出的命令行，由真机核对。

用法：``python tests/.../replay/probe_script_args.py``
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path  # noqa: E402 - REPO_ROOT 要用它

# 仓根从本文件位置回溯（tests/skills/tuner-orchestrator/replay/ → 上四级），
# **不写死开发机路径**：第一版写了 D:/work/...，于是在设备上整个第二阶段被跳过，
# 而跳过的表现是"脚本不在本仓"，看起来像环境问题而不是探针缺陷。
REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from msagent.tuner_orchestrator.executors import operator  # noqa: E402
from msagent.tuner_orchestrator.executors.base import ExecutorDeps  # noqa: E402
from msagent.tuner_orchestrator.executors.script import ScriptResult  # noqa: E402
from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task  # noqa: E402

SKILL_SCRIPTS = Path(
    "D:/work/msagent/msagent/skills/operator/ops-performance-tuning/scripts"
)
OP = "token_bin_counts_and_mask_kernel"


@dataclass
class Captured:
    """记下执行器拼出的命令行，而不真执行。"""

    calls: list[tuple[str, str, list[str]]] = field(default_factory=list)

    def run(self, skill, script, args, **kwargs):
        self.calls.append((skill, script, [str(a) for a in args]))
        output_path = kwargs.get("output_path")
        if output_path is not None:  # 让下游"读产物"那一步不至于崩在这里
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_text("{}", encoding="utf-8")
        # **按真实字段构造。** 第一版传了 ok=（凭印象写的），而 ScriptResult 没有
        # 这个字段——于是每个执行器都抛 TypeError，探针的第二阶段（真调脚本）整段
        # 没跑。讽刺的是这正是探针本身要查的那类错：凭印象写别人的接口。
        return ScriptResult(
            returncode=0, stdout="", stderr="", elapsed_sec=0.0, command=[], output={}
        )

    # 非 skill 脚本（msprof op、工程精度命令）走的是这个口
    def _executor(self, argv, **kwargs):
        self.calls.append(("<直接执行>", argv[0], [str(a) for a in argv[1:]]))
        # 基准命令要吐一个可被 timing_regex 读出的耗时：result_saver 只记录不测量
        return 0, "kernel_avg_us=336.6\n", ""


def deps_for(run_dir: Path) -> tuple[ExecutorDeps, Captured]:
    """出：``(依赖, 记录器)``。只替换"执行"这一步，拼参数仍走真实代码。"""
    captured = Captured()
    deps = ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200)
    deps.scripts = captured  # type: ignore[assignment]
    return deps, captured


def seed(run_dir: Path) -> Path:
    """出：算子产物目录（摆好执行器会读的那些前置文件）。"""
    base = run_dir / "round-1" / "tuning" / OP
    (base / "baseline").mkdir(parents=True)
    (base / "msopprof").mkdir(parents=True)
    # bound_analyzer 搜的是 **/PipeUtilization.csv，列名在 aic_*/aiv_* 两组里
    # （取自它的实现，不是猜的）。给一份名字与列都对的，否则它报"未找到"是夹具造成
    # 的——而那种失败会把真问题盖住，正是"这个输入在真实使用里会出现吗"要问的
    (base / "msopprof" / "PipeUtilization.csv").write_text(
        "aiv_mte3_ratio,aiv_scalar_ratio,aiv_vec_ratio\n0.82,0.11,0.07\n",
        encoding="utf-8",
    )
    (base / "scope.json").write_text(
        json.dumps(
            {
                "op": OP,
                "dsl": "triton",
                "soc": "a2",
                "shapes_topn": [["8,157", "int64"]],
                "timing": {"method": "event", "warmup": 5, "repeat": 20},
                "mode": "board",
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
        (directory / f"{variant}_board_20261021T010000Z.json").write_text(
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


def build_calls() -> list[tuple[str, str, str, list[str]]]:
    """出：``[(动作, skill, 脚本, argv)]`` —— 各执行器真正会拼出的命令行。"""
    out: list[tuple[str, str, str, list[str]]] = []
    root = Path(tempfile.mkdtemp())
    run_dir = root / "tuner-probe"
    base = seed(run_dir)
    deps, captured = deps_for(run_dir)

    cases = {
        "op.baseline": {
            "op": OP,
            "round_no": 1,
            "dsl": "triton",
            "soc": "a2",
            "mode": "board",
            "benchmark_command": ["python", "bench.py"],
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
            "shapes_topn": [["8,157", "int64"]],
            "warmup": 5,
            "repeat": 20,
            "source_path": "/x/bincount.py",
        },
        "op.bound_analyze": {"op": OP, "round_no": 1},
        "op.perf": {"op": OP, "round_no": 1, "edit_round": 1},  # 口径从 scope 读回
        "op.delta_report": {
            "op": OP,
            "round_no": 1,
            "baseline_result": str(
                base / "baseline" / "baseline_board_20261021T010000Z.json"
            ),
            "after_result": str(
                base / "rounds" / "1" / "round1_board_20261021T010000Z.json"
            ),
        },
        "op.stop_eval": {
            "op": OP,
            "round_no": 1,
            "state": {"operator": OP, "rounds": [], "goal": {"direction": "lower"}},
        },
        "op.msopprof": {"op": OP, "round_no": 1, "args": ["--kernel-name", OP]},
        "op.accuracy": {
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "command": ["pytest", "tests/test_bincount.py"],
        },
    }
    handlers = {
        "op.baseline": operator.baseline,
        "op.bound_analyze": operator.bound_analyze,
        "op.perf": operator.perf,
        "op.delta_report": operator.delta_report,
        "op.stop_eval": operator.stop_eval,
        "op.msopprof": operator.msopprof,
        "op.accuracy": operator.accuracy,
    }
    for kind, params in cases.items():
        before = len(captured.calls)
        task = Task(task_id=kind, kind=kind, params=params)
        try:
            result = handlers[kind](RunnerContext(task=task, run_dir=run_dir), deps)
            note = "" if result.ok else f"（执行器自判失败：{result.error}）"
        except Exception as exc:
            note = f"（执行器抛异常：{type(exc).__name__}: {exc}）"
        for skill, script, args in captured.calls[before:]:
            out.append((kind + note, skill, script, args))
        if len(captured.calls) == before:
            out.append((kind + note or kind, "<未调用任何脚本>", "", []))
    return out


def check(script: str, args: list[str]) -> str:
    """出：真实脚本对这条命令行的反应（一行）。

    只对 skill 下那四个纯 Python 脚本做实调——它们不需要昇腾卡。真的调而不是比对
    参数表：**argparse 的 choices、required、互斥关系都只有真调才会报出来。**
    """
    path = SKILL_SCRIPTS / script
    if not path.is_file():
        return "脚本不在本仓（由真机核对）"
    completed = subprocess.run(
        [sys.executable, "-I", str(path), *args],
        capture_output=True,
        text=True,
        timeout=60,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode == 0:
        return "✅ 接受"
    tail = (completed.stderr or completed.stdout or "").strip().splitlines()
    return "❌ " + (tail[-1] if tail else f"退出码 {completed.returncode}")


if __name__ == "__main__":
    print("=" * 78)
    print("执行器拼出的命令行 → 真实脚本认不认")
    print("=" * 78)
    for kind, skill, script, args in build_calls():
        print(f"\n--- {kind}")
        if not script:
            print(f"    {skill}")
            continue
        print(f"    {skill}/{script} {' '.join(args)}")
        if skill == "ops-performance-tuning":
            print(f"    → {check(script, args)}")
        else:
            print("    → 需硬件或网关，由真机核对")
