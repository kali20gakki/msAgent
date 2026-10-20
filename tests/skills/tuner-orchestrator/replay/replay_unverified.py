"""回放验证：在没有昇腾卡、没有网关、没有服务的机器上，经真实命令行跑六个场景。

**为什么回放值得做，而不是再写一条单测**：这六项的共同点是——输出是给人看的，或者
读的是别人（另一段代码、或一个 AI）写的文件。两者单测都盖不住：
单测断言"报错里含某个关键词"，而人读到的是整段话；单测里的文件是我自己造的，
而真机上写它的是别人。

每个场景都走 ``dispatch_legacy_command``，即 ``msagent tuner ...`` 的同一条路径。
"""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import mkdtemp

sys.path.insert(0, "D:/work/msagent/msagent/src")
# 控制面的输出带符号与中文；Windows 控制台默认 gbk 会在打印时抛，而那不是被验代码的问题
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from msagent.cli.bootstrap.legacy import (  # noqa: E402 - 须在 sys.path 设置之后
    create_legacy_parser,
    dispatch_legacy_command,
)
from msagent.tuner_orchestrator.phases import model as pm  # noqa: E402
from msagent.tuner_orchestrator.state.store import StateStore  # noqa: E402

# 103℃ 的 npu-smi 表格（硬上限 100℃）。只有这一段是"假的硬件"，其余全真。
NPU_SMI_HOT = """+------------------------------------------------------------------------------------------------+
| npu-smi 23.0.rc1                 Version: 23.0.rc1                                             |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B4               | OK            | 310.2       103               0    / 0             |
| 0                         | 0000:C1:00.0  | 98          0    / 0          60123 / 65536        |
+===========================+===============+====================================================+
"""

BENCH_LOCK = {
    "dataset": "qa.jsonl",
    "num_prompts": 16,
    "max_concurrency": 4,
    "input_len": 128,
    "output_len": 128,
}


def new_run(phase: str, round_no: int = 1) -> Path:
    """出：一个摆在指定阶段的 run 目录（与 resume 时磁盘上的样子一致）。"""
    root = Path(mkdtemp())
    run_dir = root / "tuner-replay-0001"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "baseline").mkdir(parents=True)
    (run_dir / f"round-{round_no}").mkdir(parents=True)

    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo", intent={"mode": "full_loop"})
    # **阶段要写进控制态**：加载器以库里的 current_phase 为准，phase.json 只补
    # 阻塞来源与历史。只写后者的话 resume 会从 INIT 开始——我第一次就是这么错的。
    store.enter_phase(phase, round_no)
    store.close()

    # 阶段游标：含阻塞来源与迁移历史，故 resume 回到的是这个阶段而不是 INIT
    (run_dir / "state" / "phase.json").write_text(
        json.dumps({"phase": phase, "round_no": round_no, "history": []}),
        encoding="utf-8",
    )
    (run_dir / "state" / "intent.json").write_text(
        json.dumps({"mode": "full_loop", "goal": "吞吐 +5%", "user_goal": {}}),
        encoding="utf-8",
    )
    return run_dir


def mark_done(
    run_dir: Path, phase: str, kinds: dict[str, int], round_no: int = 1
) -> None:
    """把若干任务记成已成功——"阶段工作已做完"在控制态里就是这个形态。

    谓词据 ``completed_kinds`` 区分"该步尚未执行"与"执行过但产物不合规"。不摆这份
    任务史，阶段会一直停在"还在干活"，门禁那条分支永远到不了——我第一次跑场景 A
    就是这么空转到 tick 上限的。
    """
    store = StateStore(run_dir, run_dir.name)
    for kind, count in kinds.items():
        for index in range(count):
            store.insert_task(
                {
                    "task_id": f"seed-{kind}-{index}",
                    "kind": kind,
                    "phase": phase,
                    "round_no": round_no,
                    "params": {},
                    "state": "succeeded",
                    "created_at": "t",
                }
            )
    store.close()


def dummy_service() -> subprocess.Popen:
    """起一个长睡的子进程充当"存活的服务"。

    **不能拿当前进程号当服务 PID**：BL-1 要服务存活才往下判，于是我第一次写了
    ``os.getpid()``——然后控制面在某条路径上"停服务"，把回放进程自己杀了（输出全丢、
    退出码 1、一个字都没打出来）。另一头也不能写虚构的 1234：校准会把它当孤儿清掉。
    所以要一个真实存活、且被杀掉也无妨的进程。
    """
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(600)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        payload
        if isinstance(payload, str)
        else json.dumps(payload, ensure_ascii=False, indent=2)
    )
    path.write_text(text, encoding="utf-8")


def cli(*argv: str) -> str:
    """跑一次真实命令行，出：它打印给人的全部内容。"""
    parser = create_legacy_parser()
    args = parser.parse_args(list(argv))
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        try:
            asyncio.run(dispatch_legacy_command(args))
        except SystemExit:
            pass
        except Exception as exc:  # 回放要看到崩溃，而不是被吞掉
            buffer.write(f"\n[EXCEPTION] {type(exc).__name__}: {exc}\n")
    return buffer.getvalue()


def banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# --------------------------------------------------------------- 场景 A / B


def scenario_bl4() -> None:
    """A：基线汇总字段写错时，BL-4 要逐条指出哪些字段错。

    真机只在归因那一处触发过同类回显（27 条字段名错误）；同一段代码用在基线这一处
    从未被触发。
    """
    banner("A. BL-4：baseline.json 字段不合规时的回显")
    run_dir = new_run(pm.BASELINE)
    mark_done(
        run_dir,
        pm.BASELINE,
        {
            "env.snapshot": 1,
            "service.start": 1,
            "bench.golden": 1,
            "bench.perf": 3,
            "bench.aggregate": 1,
            "report.baseline_summary": 1,
        },
    )
    # BL-1 要服务存活才会往下判（否则按"仍在启动中"停留）
    service = dummy_service()
    write(run_dir / "baseline" / "serve.pid", str(service.pid))
    write(
        run_dir / "baseline" / "service_lease.json",
        {"pid": service.pid, "port": 8005, "in_container": False},
    )
    # 故意写错：throughput_median 写成字符串、bench_lock 缺失、多给一个不认的字段
    write(
        run_dir / "baseline" / "baseline.json",
        {"throughput_median": "128.5 tok/s", "服务稳定": True},
    )
    print(cli("tuner", "resume", str(run_dir), "--max-ticks", "2"))
    service.kill()


def scenario_ev5() -> None:
    """B：轮次摘要字段写错时，EV-5 要逐条指出。"""
    banner("B. EV-5：round-N.json 字段不合规时的回显")
    run_dir = new_run(pm.E2E_VALIDATE)
    write(
        run_dir / "round-1" / "round-1.json",
        {
            "round": 1,
            "status": "active",
            "action": None,
            "e2e": {"throughput_median": "快了很多", "comparable": "yes"},
        },
    )
    print(cli("tuner", "resume", str(run_dir), "--max-ticks", "2"))


# --------------------------------------------------------------- 场景 C


def scenario_tuning_result() -> None:
    """C：算子调优回传产物的三种不合规，各自要给出能据以修正的说明。

    三项都在"真机未验"清单上：critic_verdict 缺失、精度未过却配 approve、
    comparison 指向不存在的文件。
    """
    banner("C. OPERATOR_TUNING 回传产物的三种不合规")
    cases = {
        "① critic_verdict 缺失": {
            "round": 1,
            "op": "demo_op",
            "converged": True,
            "build_failed": False,
            "precision_pass": True,
            "op_speedup_pct": 9.0,
            "gain_threshold_pct": 0.0,
            "comparison": "round-1/tuning/demo_op/comparison.md",
        },
        "② 精度未过却配 approve": {
            "round": 1,
            "op": "demo_op",
            "converged": True,
            "build_failed": False,
            "precision_pass": False,
            "op_speedup_pct": 9.0,
            "gain_threshold_pct": 0.0,
            "critic_verdict": "approve",
            "comparison": "round-1/tuning/demo_op/comparison.md",
        },
        "③ comparison 指向不存在的文件": {
            "round": 1,
            "op": "demo_op",
            "converged": True,
            "build_failed": False,
            "precision_pass": True,
            "op_speedup_pct": 9.0,
            "gain_threshold_pct": 0.0,
            "critic_verdict": "approve",
            "comparison": "round-1/tuning/demo_op/nowhere.md",
        },
    }
    for title, payload in cases.items():
        print(f"\n---- {title} ----")
        run_dir = new_run(pm.OPERATOR_TUNING)
        tuning = run_dir / "round-1" / "tuning"
        write(tuning / "tuning_result.json", payload)
        if "nowhere" not in str(payload.get("comparison")):
            write(tuning / "demo_op" / "comparison.md", "# delta\n")
        print(cli("tuner", "resume", str(run_dir), "--max-ticks", "2"))


# --------------------------------------------------------------- 场景 D


def scenario_redeploy() -> None:
    """D：合规的回灌回传产物 → 生效态真的被转录。

    ``EffectiveState.write()`` 至今一次没被调用过（在"真机未验"清单上）。
    这一项同时验两件事：读 AI 写的文件、以及那条写入路径真的能跑。
    """
    banner("D. REDEPLOY：合规回传 → state/effective_state.json 转录")
    run_dir = new_run(pm.REDEPLOY)
    write(
        run_dir / "round-1" / "redeploy_result.json",
        {
            # 字段名与词表取自真实契约。**我第一次是照自己的印象写的，六项全错**
            # ——而错的正是 AI 也会错的那几项（来源词表、回退路径、三项生效验证键名）。
            "round": 1,
            "applied": True,
            "source": "vllm-ascend",
            "rollback_path": "git -C /data/vllm-ascend checkout -- vllm_ascend/ops",
            "effective_verified": True,
            "verification": {
                "binary_mtime_ok": True,
                "maps_path_ok": True,
                "no_jit_fallback": True,
            },
            "effective_commit": "abc1234",
            "service_pid": 12345,
            "service_port": 8005,
        },
    )
    print(cli("tuner", "resume", str(run_dir), "--max-ticks", "2"))
    effective = run_dir / "state" / "effective_state.json"
    print(f"\neffective_state.json 存在：{effective.is_file()}")
    if effective.is_file():
        print(effective.read_text(encoding="utf-8")[:600])


# --------------------------------------------------------------- 场景 E


def scenario_decide() -> None:
    """E：真实 decide.evaluate 产出 verdict → DECIDE 真的路由。

    这是今天修的那处缺陷：verdict 此前没有产出方，DE-1 恒假，DECIDE 永远停着。
    **让真实执行器写那份文件**，而不是我手搭一份——我对文件形状的假设正是出错的地方。
    """
    banner("E. DECIDE：verdict 由真实执行器产出后，阶段是否真的路由")
    run_dir = new_run(pm.DECIDE)
    write(
        run_dir / "baseline" / "baseline.json",
        {
            "throughput_median": 100.0,
            "bench_lock": BENCH_LOCK,
            "base_commit": "base000",
            "user_goal": {"throughput_pct": 5.0},
        },
    )
    write(
        run_dir / "round-1" / "round-1.json",
        {
            "round": 1,
            "status": "active",
            "action": None,
            "candidates_remaining": 2,
            "bench_lock": BENCH_LOCK,
            "e2e": {
                "throughput_median": 112.0,
                "gain_vs_baseline_pct": 12.0,
                "gain_vs_last_effective_pct": 12.0,
                "precision_pass": True,
                "service_stable": True,
                "comparable": True,
            },
        },
    )
    print(cli("tuner", "resume", str(run_dir), "--max-ticks", "4"))
    verdict = run_dir / "state" / "verdict-1.json"
    print(f"\nverdict-1.json 存在：{verdict.is_file()}")
    if verdict.is_file():
        print(verdict.read_text(encoding="utf-8")[:500])
    print(cli("tuner", "status", str(run_dir)))


# --------------------------------------------------------------- 场景 F


def scenario_health_block() -> None:
    """F：健康采样的硬档 → 任意阶段阻塞，且说明要能据以处置。

    昨天那批把硬档接到了判定上，但真机未验。这里验"冻结读快照 → 门禁阻塞 → 说明
    打给人看"这整条链。
    """
    banner("F. 健康硬档：任意阶段阻塞与阻塞说明")
    # **手写 health.json 不管用**：校准每个 tick 都重新采样并覆盖它（这本身是对的
    # ——环境恢复后阻塞应自动解除）。所以只在硬件边界打桩：让 npu-smi 看起来存在、
    # 并返回一张 103℃ 的表。其余全走真实路径：采样 → 落盘 → 冻结 → 门禁 → 输出。
    from msagent.tuner_orchestrator.state import health

    hot = NPU_SMI_HOT
    health.shutil.which = lambda name: f"/usr/bin/{name}"  # type: ignore[assignment]
    health._run_command = lambda argv: (0, hot, "")  # type: ignore[assignment]

    run_dir = new_run(pm.PROFILE)
    mark_done(run_dir, pm.PROFILE, {"profile.plan": 1})
    print(cli("tuner", "resume", str(run_dir), "--max-ticks", "2"))
    snapshot = run_dir / "state" / "health.json"
    if snapshot.is_file():
        data = json.loads(snapshot.read_text(encoding="utf-8"))
        print("采样判出的硬档：", data["latest"]["hard"])
    print(cli("tuner", "status", str(run_dir)))


if __name__ == "__main__":
    scenario_bl4()
    scenario_ev5()
    scenario_tuning_result()
    scenario_redeploy()
    scenario_decide()
    scenario_health_block()
