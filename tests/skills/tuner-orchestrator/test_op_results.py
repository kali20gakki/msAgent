"""算子调优的结果读取与迭代状态组装（H 阶段五处断链的修复）。

开工前扫描 H 阶段时查出五处断链，形状全同——**读一个没人写的东西**：

1. ``deps.critic`` 全仓无注入方 → 审查永远 reject → OT-8 永不通过
2. ``op_baseline_result`` 无产出方 ┐ 两者一起门着 ``op.delta_report``，
3. ``op_after_result`` 无产出方   ┘ 于是 comparison.md 永不生成 → OT-6 永不通过
4. ``op_iteration_state`` 无产出方 → 停止准则脚本拿到空字典
5. ``perf.json`` 不写 ``speedup_pct``，而冻结读它 → ``round_speedup_pct`` 恒
   None，OT-7 时代的净收益门永不通过（门已裁撤 10-29，speedup 仍写：审计事实）

第 2–4 项躺在两条契约测试之间的缝里（一条扫谓词的 ``inputs.get``、一条扫规划器的
``context.params.get``，而它们是用 ``context.inputs.get`` 读的）；第 5 项是我自己
两个模块之间的产出方/消费方错配，与"转录器读 port 而契约写 service_port"同形。

本文件钉住修复后的行为，**并特别钉住符号口径**：收益的符号搞反不会报错，只会让
"有收益"与"无收益"的判定整体颠倒。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from msagent.tuner_orchestrator.phases import op_machine as om

from test_coordinator import FakeScripts

OP = "demo_op"


class RecordingBenchScripts(FakeScripts):
    """记录 ``_executor`` 收到的每次 argv，并回一行可读耗时。

    耗时无条件回：两个用例的回归力都在 argv 的精确断言上（字符串形态必须是
    ``bash -c`` 包裹、列表形态必须原样），不靠耗时缺席来报警。
    ``run``（result_saver 走它）沿用假件缺省：未预设即成功。
    """

    def __init__(self) -> None:
        super().__init__()
        self.argv: list[list[str]] = []

    def _executor(self, command, *, cwd, env, timeout):
        self.argv.append(list(command))
        return 0, "kernel_avg_us=42.5\n", ""


class CwdRecordingBenchScripts(FakeScripts):
    """记录 ``_executor`` 收到的每次 cwd——相对 work_dir 的归一要验的就是它。

    耗时与 :class:`RecordingBenchScripts` 同款（可读一行），保证测量路径走得通，
    断言力集中在 cwd 的精确取值上。
    """

    def __init__(self) -> None:
        super().__init__()
        self.cwds: list[str | None] = []

    def _executor(self, command, *, cwd, env, timeout):
        self.cwds.append(str(cwd) if cwd is not None else None)
        return 0, "kernel_avg_us=42.5\n", ""


class PresetBenchScripts(FakeScripts):
    """基准命令按构造时给定的 ``(退出码, stdout, stderr)`` 回话。

    分流用例（ERROR_BUILD vs ERROR_CONTRACT）要的正是退出码与输出内容的组合；
    基类 ``_executor`` 恒回成功，``RecordingBenchScripts`` 恒回可读耗时——
    都钉不住"命令跑了但读不出数"这类形态。
    """

    def __init__(self, returncode: int, stdout: str, stderr: str = "") -> None:
        super().__init__()
        self._reply = (returncode, stdout, stderr)

    def _executor(self, command, *, cwd, env, timeout):
        return self._reply


def result(path: Path, variant: str, us: float, *, precision: str = "pass") -> None:
    """写一份 ``result_saver`` 形态的结果文件。

    文件名与字段都取自那个脚本的实现（``{variant}_{mode}_{时间戳}.json``、
    计时字段 ``kernel_avg_us``）——它是产出方，形状由它定，不照印象写。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "op": OP,
                "variant": variant,
                "mode": "event",
                "status": "ok",
                "precision": precision,
                "kernel_avg_us": us,
                "timing_method": "npu_event",
                "timestamp": path.stem.split("_")[-1],
            }
        ),
        encoding="utf-8",
    )


def seed(tmp_path: Path, *, baseline_us: float | None = 100.0, rounds=()) -> Path:
    """出：本算子的产物目录。``rounds`` 为 ``(轮次, 计时, 精度)`` 列表。

    每轮摆的是**可归属产物集**（真机 #1 的口径）：patch+edit 定指纹、实测产物
    带同章——章由 ``om.round_edit_fingerprint`` 按刚落盘的 patch/edit 算，模拟
    执行器的盖章行为。缺章的产物在冻结与迭代状态里视同不在。
    """
    base = tmp_path / "round-1" / "tuning" / OP
    base.mkdir(parents=True)
    if baseline_us is not None:
        result(
            base / "baseline" / "baseline_event_20261021T010000Z.json",
            "baseline",
            baseline_us,
        )
    for index, us, precision in rounds:
        round_dir = base / "rounds" / str(index)
        result(
            round_dir / f"round{index}_event_20261021T02000{index}Z.json",
            f"round{index}",
            us,
        )
        round_dir.mkdir(parents=True, exist_ok=True)
        (round_dir / "patch.diff").write_text(
            f"diff --git a/ops/{OP}.py b/ops/{OP}.py\n", encoding="utf-8"
        )
        (round_dir / "edit.json").write_text(
            json.dumps({"variable": f"机制 {index}", "untracked_not_in_diff": []}),
            encoding="utf-8",
        )
        stamp = om.round_edit_fingerprint(round_dir)
        (round_dir / "accuracy.json").write_text(
            json.dumps(
                {
                    "pass": precision == "pass",
                    "exit_code": 0,
                    "measured_diff_sha256": stamp,
                }
            ),
            encoding="utf-8",
        )
        (round_dir / "perf.json").write_text(
            json.dumps({"measured": True, "measured_diff_sha256": stamp}),
            encoding="utf-8",
        )
    return base


# ------------------------------------------------- 结果路径


def test_latest_result_is_found_for_baseline_and_round(tmp_path):
    """前后两份 result 的路径都能取到——它们是对比报告的入参。"""
    base = seed(tmp_path, rounds=[(1, 80.0, "pass")])
    inputs = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=1)
    assert inputs["op_baseline_result"].endswith("baseline_event_20261021T010000Z.json")
    assert inputs["op_after_result"].endswith("round1_event_20261021T020001Z.json")


def test_latest_result_picks_the_newest_by_timestamp(tmp_path):
    """同一 variant 多次落盘时取最新一份——文件名里带 UTC 时间戳，字典序即时间序。"""
    base = seed(tmp_path, rounds=[(1, 80.0, "pass")])
    result(base / "baseline" / "baseline_event_20261021T030000Z.json", "baseline", 95.0)
    inputs = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=1)
    assert inputs["op_baseline_result"].endswith("20261021T030000Z.json")


def test_perf_marker_is_not_mistaken_for_a_result(tmp_path):
    """``perf.json`` 这个轻量标记不算 result——它没有计时字段。"""
    base = seed(tmp_path, rounds=[(1, 80.0, "pass")])
    (base / "rounds" / "1" / "perf.json").write_text(
        json.dumps({"measured": True}), encoding="utf-8"
    )
    inputs = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=1)
    assert "perf.json" not in inputs["op_after_result"]


def test_missing_results_leave_the_keys_absent(tmp_path):
    """结果缺失时不给键，而不是给空串。

    规划器的判据是 ``if baseline and after``，给空串与不给键在那里等效；但给一个
    空串会让"没测到"在日志与事件里看起来像"测到了一个空路径"。
    """
    base = seed(tmp_path, baseline_us=None)
    inputs = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=1)
    assert "op_baseline_result" not in inputs
    assert "op_after_result" not in inputs


# ------------------------------------------------- 符号口径（最容易错且不报错）


def test_speedup_is_positive_when_faster():
    """变快时 ``speedup_pct`` 为正——回灌门槛判的是这个。"""
    delta = om.timing_delta(100.0, 80.0)
    assert delta["speedup_pct"] == 20.0


def test_delta_is_negative_when_faster():
    """变快时 ``delta_pct`` 为负——停止准则脚本判的是这个。

    **这两个符号相反，而且脚本的文档示例与它自己的代码也相反**（示例写
    ``delta_pct: 32.6`` 表示收益，而代码里 ``direction=lower`` 的达标判据是
    ``d <= -threshold``）。以代码为准，因为代码才是会跑的那个。

    搞反的后果：真实收益被判成无收益并据此收手，而全程不报任何错。
    """
    delta = om.timing_delta(100.0, 80.0)
    assert delta["delta_pct"] == -20.0
    # 停止准则脚本的达标判据（direction=lower）：以 10% 为阈值时应判达标
    assert delta["delta_pct"] <= -10.0


def test_slower_flips_both_signs():
    """变慢时两者各自反号。"""
    delta = om.timing_delta(100.0, 130.0)
    assert delta["speedup_pct"] == -30.0 and delta["delta_pct"] == 30.0


def test_small_change_is_in_noise():
    """噪声带内的变化标记为 in_noise——带内既不算收益也不算劣化。"""
    assert om.timing_delta(100.0, 98.0)["in_noise"] is True
    assert om.timing_delta(100.0, 80.0)["in_noise"] is False


def test_missing_timing_yields_none_not_zero():
    """任一侧缺读数时三项皆为 None。

    给 0 会让"没测到"变成"零收益"，而后者是一个会被门禁当真的结论。
    """
    delta = om.timing_delta(100.0, None)
    assert delta == {"speedup_pct": None, "delta_pct": None, "in_noise": None}


# ------------------------------------------------- 收益方向（吞吐类不颠倒）


def test_higher_direction_flips_the_gain_signs():
    """higher（读数大为好）时符号翻转——吞吐涨 20% 是收益，不是劣化。

    真机翻的车：基线冻的是 E2E output_throughput（kernel_avg_us=257.39，越大
    越好），收益却按耗时（越小越好）判——涨了算亏、亏了算赚，每一步都不报错。
    """
    better = om.timing_delta(100.0, 120.0, "higher")
    assert better["speedup_pct"] == 20.0 and better["delta_pct"] == 20.0
    worse = om.timing_delta(100.0, 80.0, "higher")
    assert worse["speedup_pct"] == -20.0


def test_missing_readings_stay_none_in_either_direction():
    """缺读数时不猜——方向改变的是符号，不是"没有数也能算"。"""
    for direction in ("lower", "higher"):
        assert om.timing_delta(None, 80.0, direction) == {
            "speedup_pct": None,
            "delta_pct": None,
            "in_noise": None,
        }


def test_iteration_state_reads_the_direction_from_the_scope(tmp_path):
    """goal.direction 从 scope 读回，不再硬编码 lower。

    停止准则脚本的达标判据按方向走（higher 时要 ``d >= +threshold``）：硬编码
    lower 会让吞吐类基线的收益永远够不到阈值，收手判据全程判错而不报错。
    """
    base = seed(tmp_path, rounds=[(1, 120.0, "pass")])
    (base / "scope.json").write_text(
        json.dumps({"timing_direction": "higher"}), encoding="utf-8"
    )
    state = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=1)[
        "op_iteration_state"
    ]
    assert state["goal"]["direction"] == "higher"
    # 120 对 100：higher 方向下 +20% 是收益（lower 判读里它是劣化）
    assert state["rounds"][0]["delta_pct"] == 20.0


def test_round_timings_normalizes_the_gain_against_the_scope(tmp_path):
    """round_timings 的 speedup 也按 scope 的方向归一——回灌门槛读的是它。"""
    base = seed(tmp_path, rounds=[(1, 120.0, "pass")])
    (base / "scope.json").write_text(
        json.dumps({"timing_direction": "higher"}), encoding="utf-8"
    )
    timings = om.round_timings(base, 1)
    assert timings["speedup_pct"] == 20.0 and timings["delta_pct"] == 20.0


def test_nonpositive_timing_is_treated_as_unmeasured(tmp_path):
    """计时读数为 0 或负数视为未测到——它不是一个有效的耗时。"""
    path = tmp_path / "baseline_event_20261021T010000Z.json"
    result(path, "baseline", 0.0)
    assert om.read_timing(path) is None


# ------------------------------------------------- 迭代状态


def test_iteration_state_matches_the_script_schema(tmp_path):
    """组装出的状态含停止准则脚本要的全部顶层键。

    形状取自那个脚本的实现而非文档 —— 文档示例在符号上已经和代码不一致了，说明
    它不是可信的契约来源。
    """
    base = seed(tmp_path, rounds=[(1, 80.0, "pass")])
    state = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=1)[
        "op_iteration_state"
    ]
    assert set(state) >= {
        "operator",
        "goal",
        "rounds",
        "candidates",
        "budget",
    }
    assert state["operator"] == OP
    assert state["goal"]["direction"] == "lower"
    assert state["budget"]["max_rounds"] == om.MAX_EDIT_ROUNDS


def test_iteration_state_lists_every_round_so_far(tmp_path):
    """每一轮迭代各占一项，且带符号正确的 delta。

    脚本的"连续 N 轮无收益"规则要按轮次连续性判，只给最后一轮它永远不触发。
    """
    base = seed(tmp_path, rounds=[(1, 98.0, "pass"), (2, 70.0, "pass")])
    state = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=2)[
        "op_iteration_state"
    ]
    assert [r["round"] for r in state["rounds"]] == [1, 2]
    assert state["rounds"][0]["in_noise"] is True  # 2% 变化在噪声带内
    assert state["rounds"][1]["delta_pct"] == -30.0


def test_iteration_state_carries_absolute_readings_and_speedup(tmp_path):
    """每轮带绝对读数与方向化收益（真机 #28a）。

    只有 delta_pct 时，-6.4% 的劣化与"6.4% 的变化量"无法区分——agent 看不出
    该回退重试还是乘胜追击，真机上它把变慢 6.4% 当成变化量原样重提了同一份
    改动。speedup 恒为"正数=改善"，与方向无关。
    """
    base = seed(tmp_path, rounds=[(1, 120.0, "pass")])
    state = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=1)[
        "op_iteration_state"
    ]
    assert state["baseline_us"] == 100.0
    row = state["rounds"][0]
    assert row["after_us"] == 120.0
    assert row["delta_pct"] == 20.0
    assert row["speedup_pct"] == -20.0  # lower 方向：读数变大 20% 即劣化 20%


def test_unmeasured_precision_is_none_not_pass(tmp_path):
    """精度没测到时写 None，不写 pass。

    写 pass 等于替一个没跑过的测试宣布通过，而脚本对 None 的处置是"不计入硬门禁"
    ——两者的差别正是"没测"与"测过了"。
    """
    base = seed(tmp_path, rounds=[])
    (base / "rounds" / "1").mkdir(parents=True)
    state = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=1)[
        "op_iteration_state"
    ]
    assert state["rounds"][0]["precision"] is None


def test_failed_precision_is_reported_as_fail(tmp_path):
    """精度未通过时写 fail——脚本据它走硬门禁。"""
    base = seed(tmp_path, rounds=[(1, 80.0, "fail")])
    state = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=1)[
        "op_iteration_state"
    ]
    assert state["rounds"][0]["precision"] == "fail"


def test_suite_error_precision_is_none_not_fail(tmp_path):
    """撞声明码的旧 FAIL 在停止状态里按「未测到」入账（#50 第三个消费者）。

    r28 实锤形态：rounds/1 的 exit 3 FAIL 早于任何声明落盘，停止脚本的硬门禁对
    ``precision != "pass"`` 一票 rollback_and_stop——旧件以 "fail" 入账就是拿幻影
    精度失败烧掉整个候选，且烧的是历史轮，修好 harness 也无济于事。声明码从
    config 回退层来（plan 未声明），与门禁消费的是同一个合并口径。
    """
    base = seed(tmp_path, rounds=[(1, 80.0, "fail"), (2, 70.0, "pass")])
    accuracy = base / "rounds" / "1" / "accuracy.json"
    record = json.loads(accuracy.read_text(encoding="utf-8"))
    record["exit_code"] = 3
    accuracy.write_text(json.dumps(record), encoding="utf-8")
    (tmp_path / "baseline").mkdir(parents=True)
    (tmp_path / "baseline" / "resolved.json").write_text(
        json.dumps({"tuning": {"accuracy_suite_error_codes": [3]}}),
        encoding="utf-8",
    )
    state = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=2)[
        "op_iteration_state"
    ]
    assert state["rounds"][0]["precision"] is None
    assert state["rounds"][1]["precision"] == "pass"


def test_undeclared_codes_keep_the_failed_verdict_in_the_stop_state(tmp_path):
    """未声明时维持 #50 口径：旧 FAIL 仍按业务判据入账。

    宁可把套件自爆记成未通过被人看见，不可吞掉合法的未通过——config 层不配
    码时这里的 "fail" 与门禁的 accuracy_pass=false 是同一个结论。
    """
    base = seed(tmp_path, rounds=[(1, 80.0, "fail"), (2, 70.0, "pass")])
    accuracy = base / "rounds" / "1" / "accuracy.json"
    record = json.loads(accuracy.read_text(encoding="utf-8"))
    record["exit_code"] = 3
    accuracy.write_text(json.dumps(record), encoding="utf-8")
    state = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=2)[
        "op_iteration_state"
    ]
    assert state["rounds"][0]["precision"] == "fail"


def test_empty_mechanism_lists_do_not_trigger_exhaustion(tmp_path):
    """提案没声明剩余机制时，"候选耗尽"那条规则不该触发。

    脚本的判据是"剩余为空**且**已证伪非空"，故两者皆空时不触发——迭代上限由
    ``MAX_EDIT_ROUNDS`` 兜住，不靠这条规则。
    """
    base = seed(tmp_path, rounds=[(1, 80.0, "pass")])
    state = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=1)[
        "op_iteration_state"
    ]
    assert state["candidates"] == {"remaining": [], "exhausted": []}


def test_iteration_state_carries_the_explicit_goal_into_the_stop_state(tmp_path):
    """extra 带显式目标时进 state.goal.goal_pct——停止准则的达标线随用户目标走。

    真机账 #4：用户 --goal 从未进停止判据，脚本恒按噪声带判达标——目标 20% 的
    run 在一轮 6% 的改善上就够线收手（6% > 噪声带 5%），与"目标 20%"自相矛盾。
    """
    base = seed(tmp_path, rounds=[(1, 80.0, "pass")])
    state = om.freeze_op_inputs(
        base, op_state=om.CRITIC_GATE, edit_round=1, extra={"op_stop_goal_pct": 20.0}
    )["op_iteration_state"]
    assert state["goal"]["goal_pct"] == 20.0


@pytest.mark.parametrize("goal", [0, -3, "20", True, None])
def test_iteration_state_treats_nonpositive_or_nonnumeric_goal_as_unset(tmp_path, goal):
    """非正数/非数的目标按未配置处理——宁可漏传不可传 0。

    0 是各处缺省门槛的形状（真机账 #4）：透传会让脚本把达标线判成 0，一轮微量
    改善且精度通过即 goal_reached——噪声带就是防这个的。字符串与布尔同样不收：
    目标是数值配置，不是可以顺手传的任意值。
    """
    base = seed(tmp_path, rounds=[(1, 80.0, "pass")])
    state = om.freeze_op_inputs(
        base, op_state=om.CRITIC_GATE, edit_round=1, extra={"op_stop_goal_pct": goal}
    )["op_iteration_state"]
    assert state["goal"]["goal_pct"] is None


# ------------------------------------------------- 编辑指纹对账（真机 #1）
#
# r22 round 2 的实形：a26 落盘并被实测（劣化 6326%），随后 a27/a28/a29 依次
# 落盘覆盖 patch——冻结时 mechanism 取最后落盘者、数字取唯一一次实测，出生即
# 错配；同一陷阱先后坑了 iteration_state 组装、a29、a31'' 与验证方的首发证据
# 包（四个读者在不同时间各自把 -6326% 配给了当时最新的编辑描述）。修法是
# 编辑指纹绑定：patch+edit 定指纹，实测产物落盘时抄章，组装与门禁按章对账。


def test_edit_fingerprint_binds_the_diff_and_its_untracked_files():
    """指纹绑定 diff 全文与未跟踪文件名——两者任一不同即不同次编辑。"""
    base = om.edit_fingerprint("diff a\n", [])
    assert base == om.edit_fingerprint("diff a\n", None)  # 缺省与空表同指纹
    # 顺序无关：参与指纹前先排序，agent 报文件名的次序不影响判定
    assert om.edit_fingerprint("diff a\n", ["x.py", "a.py"]) == om.edit_fingerprint(
        "diff a\n", ["a.py", "x.py"]
    )
    assert base != om.edit_fingerprint("diff b\n", [])
    # untracked 参与指纹：diff 不含新增文件，只差新增文件的两份编辑在工程仓里
    # 不是同一份改动，实测结论不能互换
    assert base != om.edit_fingerprint("diff a\n", ["x.py"])


def test_round_edit_fingerprint_reads_the_rounds_current_edit(tmp_path):
    """章从盘上 patch+edit 算：patch 不在为 None；untracked 变了章也变。"""
    rd = tmp_path / "rounds" / "1"
    rd.mkdir(parents=True)
    assert om.round_edit_fingerprint(rd) is None  # 无从归属，按未测处理
    (rd / "patch.diff").write_text("diff a\n", encoding="utf-8")
    bare = om.round_edit_fingerprint(rd)  # edit.json 不在：untracked 按"无"算
    assert bare == om.edit_fingerprint("diff a\n")
    (rd / "edit.json").write_text(
        json.dumps({"untracked_not_in_diff": ["new.py"]}), encoding="utf-8"
    )
    stamped = om.round_edit_fingerprint(rd)
    assert stamped == om.edit_fingerprint("diff a\n", ["new.py"])
    assert stamped != bare


def test_a_relanded_edit_orphans_the_rounds_earlier_measurement(tmp_path):
    """同轮再次落盘编辑后，早先的实测不再入账（真机 #1 的 r22 形态）。

    冻结时数字取最新 result、mechanism 取最后落盘的 edit.json——修前这就是
    错配本身；指纹对账后：数字与精度按"未测到"处理，mechanism 仍如实记当前
    编辑。门禁侧同义：两键缺席即派发门重开，重派实测自愈。
    """
    base = seed(tmp_path, rounds=[(1, 120.0, "pass")])
    round1 = base / "rounds" / "1"
    # 同轮再次落盘：patch 与 edit 换成另一份编辑（后来者赢），实测产物原样留在盘上
    (round1 / "patch.diff").write_text("diff --git a/y b/y\n", encoding="utf-8")
    (round1 / "edit.json").write_text(
        json.dumps({"variable": "后来的机制", "untracked_not_in_diff": []}),
        encoding="utf-8",
    )
    inputs = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=1)
    # 扁平事实：章对不上即视同"该编辑未被测过"——键缺席，门禁走重派分支
    assert "accuracy_pass" not in inputs
    assert "perf_measured" not in inputs
    assert "round_speedup_pct" not in inputs
    row = inputs["op_iteration_state"]["rounds"][0]
    assert row["after_us"] is None and row["precision"] is None
    assert row["speedup_pct"] is None
    assert row["mechanism"] == "后来的机制"


def test_an_unstamped_measurement_from_an_older_build_is_not_trusted(tmp_path):
    """升级前的旧产物无章——不可归属的实测不顶门（每算子重派一次实测自愈）。"""
    base = seed(tmp_path, rounds=[(1, 80.0, "pass")])
    round1 = base / "rounds" / "1"
    # 抹掉两份实测产物的章，模拟升级前的落盘形态
    (round1 / "accuracy.json").write_text(
        json.dumps({"pass": True, "exit_code": 0}), encoding="utf-8"
    )
    (round1 / "perf.json").write_text(json.dumps({"measured": True}), encoding="utf-8")
    inputs = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=1)
    assert "accuracy_pass" not in inputs and "perf_measured" not in inputs


# ------------------------------------------------- 精度命令必须说明覆盖范围


def plan_task(tmp_path: Path, **params):
    """出：跑一次 ``op.plan`` 的结果。"""
    from msagent.tuner_orchestrator.executors import proposal
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    # exist_ok：同用例二次调用（门的错拒+对收两半）不再撞已建目录
    (run_dir / "state").mkdir(parents=True, exist_ok=True)
    # --output 门（采集件落点＝验收目录）的缺省补齐：列表形态且未显式给
    # --output 的用例统一指到验收目录；测门本身的用例在调用处自带（含错误值）
    if isinstance(params.get("msopprof_args"), list) and "--output" not in [
        str(item) for item in params["msopprof_args"]
    ]:
        params["msopprof_args"] = [
            *params["msopprof_args"],
            "--output",
            str(run_dir / "round-1" / "tuning" / OP / "msopprof"),
        ]
    task = Task(task_id="p1", kind="op.plan", params={"op": OP, **params})
    deps = ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200)
    return proposal.plan(RunnerContext(task=task, run_dir=run_dir), deps), run_dir


def test_accuracy_command_without_coverage_evidence_is_refused(tmp_path):
    """给了精度命令但没说明它覆盖被改实现时拒收。

    **"工程有精度测试"与"那个测试测到了你改的代码"是两件事。** 真机上就是这个形态：
    候选的源码是 ``ops/triton/bincount.py`` 的一个符号，而工程自带的测试 import 的是
    ``worker.v2.sample.penalties`` 里的另一个符号——两者是否同一实现没人确认过。
    若不是，测试照样全绿而改动根本没被测到：那个 ``precision: pass`` 与本轮改动无关，
    是虚假的安全感，比没有测试更危险。
    """
    result, _ = plan_task(tmp_path, accuracy_command=["pytest", "tests/test_x.py"])
    assert result.ok is False
    assert "覆盖" in (result.error or "")


def test_accuracy_command_with_coverage_evidence_is_accepted(tmp_path):
    """给了调用链依据后收下，并记进产物供审查者核。"""
    result, run_dir = plan_task(
        tmp_path,
        accuracy_command=["pytest", "tests/test_bincount.py"],
        accuracy_covers=(
            "test_bincount.py 导入 worker.v2.sample.penalties._bincount_kernel，"
            "后者转调 ops/triton/bincount.py::token_bin_counts_and_mask_kernel"
        ),
    )
    assert result.ok and result.metrics["has_coverage_evidence"] is True
    payload = json.loads(
        (run_dir / "round-1" / "tuning" / OP / "plan.json").read_text(encoding="utf-8")
    )
    assert "token_bin_counts_and_mask_kernel" in payload["accuracy_covers"]


def test_plan_without_accuracy_command_is_still_accepted(tmp_path):
    """不给精度命令时照常收下——此时是 ``op.accuracy`` 那一步自己拦，不在这里重复拦。

    钉住上面那条不是靠"一律要求 accuracy_covers"实现的：没有命令就没有覆盖范围可谈。
    """
    result, _ = plan_task(tmp_path, msopprof_args=["--kernel-name", OP])
    assert result.ok and result.metrics["has_accuracy_command"] is False


def test_plan_refuses_a_card_pin_in_the_benchmark_command(tmp_path):
    """op.plan 提交门钉卡号契约——0029 真机形态前移到会话内即拒即改。

    真机那次是门放行、执行器才拦：op.baseline 一笔即败转 run-block，改掉
    前缀要隔一次 resume。门查让同一处错误在 agent 会话内闭环——提案本来
    就不该带卡号（控制面按 run 配置注入），门侧不做外卡比对，见即拒。
    """
    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT

    result, _ = plan_task(
        tmp_path,
        benchmark_command=(
            "ASCEND_RT_VISIBLE_DEVICES=4 /usr/local/bin/python3 bench.py"
        ),
        timing_regex=r"kernel_avg_us=([0-9.]+)",
    )
    assert result.ok is False
    assert result.error_class == ERROR_CONTRACT
    assert "复述了卡号" in (result.error or "")
    assert "ASCEND_RT_VISIBLE_DEVICES=4" in (result.error or "")


def test_plan_refuses_a_card_pin_in_the_msopprof_command(tmp_path):
    """采集命令同一条卡号纪律——bash -c 整串里的 env 前缀见即拒。"""
    run_dir = tmp_path / "tuner-demo"
    result, _ = plan_task(
        tmp_path,
        msopprof_args={
            "command": (
                "ASCEND_RT_VISIBLE_DEVICES=4 msprof op --output "
                + str(run_dir / "round-1" / "tuning" / OP / "msopprof")
            )
        },
    )
    assert result.ok is False
    assert "复述了卡号" in (result.error or "")
    assert "去掉该前缀" in (result.error or "")


def test_plan_refuses_a_work_dir_that_does_not_exist(tmp_path):
    """work_dir 须指现场已存在的目录——相对形态先锚 run 目录再核。"""
    result, _ = plan_task(tmp_path, work_dir="round-1/nothere")
    assert result.ok is False
    assert "work_dir 须是现场已存在的目录" in (result.error or "")
    assert "round-1/nothere" in (result.error or "")


def test_plan_refuses_a_future_clone_target_as_the_work_dir(tmp_path):
    """27B 0032-0038 真机形态：work_dir 绝对路径指「克隆之后才会有」的落点。

    agent 按「克隆将发生在此」提前引用未来路径——门放行的代价是五连败死
    循环（FileNotFoundError 落派发层 crash 兜转，三条路全死：不走
    op_plan_refused、进不了量具连败账、kind 桶烧三笔熔断停泊）。现在落盘
    前就拒，拒因说破克隆落点是 op.edit 执行期的事并指路现存目录。
    """
    run_dir = tmp_path / "tuner-demo"
    result, _ = plan_task(tmp_path, work_dir=str(run_dir / "cann-ops-nn"))
    assert result.ok is False
    assert "克隆之后才会有" in (result.error or "")
    assert "cann-ops-nn" in (result.error or "")


def test_plan_accepts_an_existing_work_dir(tmp_path):
    """现存目录照常收下——0.5B 六轮先例形态（round-N/tuning）。"""
    (tmp_path / "tuner-demo" / "round-1" / "tuning").mkdir(parents=True)
    result, run_dir = plan_task(tmp_path, work_dir="round-1/tuning")
    assert result.ok, result.error
    payload = json.loads(
        (run_dir / "round-1" / "tuning" / OP / "plan.json").read_text(encoding="utf-8")
    )
    assert payload["work_dir"] == "round-1/tuning"


def test_plan_refuses_an_accuracy_regex_without_a_command(tmp_path):
    """孤立的 accuracy_regex 拒收：读法挂在精度命令的输出上，没有命令就没有可判读的对象。"""
    result, _ = plan_task(tmp_path, accuracy_regex="accuracy.*=\\s*([0-9.]+)")
    assert result.ok is False
    assert "accuracy_command" in (result.error or "")


def test_plan_refuses_an_uncompilable_accuracy_regex(tmp_path):
    """编译不了的正则在门上拒——留到执行器侧才炸，损失的是一整轮调起。"""
    result, _ = plan_task(
        tmp_path,
        accuracy_command=["pytest", "tests/test_x.py"],
        accuracy_covers="test_x.py 直接导入被改符号",
        accuracy_regex="([unclosed",
    )
    assert result.ok is False
    assert "可用的正则" in (result.error or "")


def test_plan_accepts_a_wellformed_accuracy_regex(tmp_path):
    """成对的命令+读法+覆盖依据照常收下，regex 记进产物供执行器取用。"""
    result, run_dir = plan_task(
        tmp_path,
        accuracy_command=["aisbench", "--port", "8003"],
        accuracy_covers="aisbench 全集打在推理服务上，覆盖被改算子的调用路径",
        accuracy_regex="acc_avg.*=\\s*([0-9.]+)",
    )
    assert result.ok, result.error
    payload = json.loads(
        (run_dir / "round-1" / "tuning" / OP / "plan.json").read_text(encoding="utf-8")
    )
    assert payload["accuracy_regex"] == "acc_avg.*=\\s*([0-9.]+)"


def test_plan_refuses_an_overescaped_accuracy_regex(tmp_path):
    """真机 27B run A 定谳形态：plan 把正则多包了一层转义——提交时即拒。

    写成 "accuracy":\\\\s*"pass"（反斜杠双写）：编译完全合法、编译预检
    拦不住；运行时它要求输出中真有字面反斜杠，JSON 精度行永远没有，于是
    exit 0 三连 contract_violation 熔断（run A 的 op.accuracy-0023/0024/
    0025 三行 params 逐字同参、DB 直读定谳）。读数正则里「字面反斜杠后跟
    s/d/w/b/n」没有合法用例——宁可拦紧（误拦的代价是改写一轮重提），把
    「跑三次才死」提前到「提交时就死」。
    """
    result, _ = plan_task(
        tmp_path,
        accuracy_command=["aisbench", "--port", "8003"],
        accuracy_covers="aisbench 全集打在推理服务上，覆盖被改算子的调用路径",
        accuracy_regex='"accuracy":\\\\s*"pass"',
    )
    assert result.ok is False
    assert "多包了一层转义" in (result.error or "")
    assert "单层转义" in (result.error or "")


def test_plan_refuses_suite_error_codes_without_an_accuracy_command(tmp_path):
    """孤立的 accuracy_suite_error_codes 拒收——错误码语义挂在精度命令的套件上。

    与 accuracy_regex 的孤立拒收同形：没有命令就没有可判读的对象。真机上
    「套件自爆码」只可能来自某个具体套件的 exit 编码约定（1.95 的
    apply_penalties 套件是 1=异常/2=断言失败/3=套件错误，pytest 另一套），
    悬空的清单是抄来的口径，控制面替它找对象就是猜。
    """
    result, _ = plan_task(tmp_path, accuracy_suite_error_codes=[3])
    assert result.ok is False
    assert "accuracy_command" in (result.error or "")
    assert "错误码" in (result.error or "")


def test_plan_refuses_malformed_suite_error_codes(tmp_path):
    """非「非空整数清单」的形态拒收——非整数项无法与命令退出码比对。

    ``True`` 须显式排除（bool 是 int 子类，会混进 ``returncode in codes``
    的比对——退出码 1 撞上 ``[True]`` 就是把套件错误猜成了测量）。
    """
    malformed = [True, "3"]  # bool 混进整数清单的实证形态
    result, _ = plan_task(
        tmp_path,
        accuracy_command=["python", "accuracy_apply_penalties.py"],
        accuracy_covers="该套件 ref_chain 直接转调被改实现",
        accuracy_suite_error_codes=malformed,
    )
    assert result.ok is False
    assert "非空整数清单" in (result.error or "")

    result, _ = plan_task(
        tmp_path,
        accuracy_command=["python", "accuracy_apply_penalties.py"],
        accuracy_covers="该套件 ref_chain 直接转调被改实现",
        accuracy_suite_error_codes=[],
    )
    assert result.ok is False
    assert "非空整数清单" in (result.error or "")


def test_plan_accepts_declared_suite_error_codes(tmp_path):
    """合法声明收下并记进产物——执行器与判定层同源消费这一份。

    真机恢复弧的现成形态：agent 重提 op.plan 只加 ``accuracy_suite_error_
    codes=[3]``（不动 benchmark_command/timing/方向 → 不触发口径重置），
    装机后旧 accuracy.json 的 exit 3 记录即按「测量无效」解锁重派。
    """
    result, run_dir = plan_task(
        tmp_path,
        accuracy_command=["python", "accuracy_apply_penalties.py"],
        accuracy_covers="该套件 ref_chain 直接转调被改实现",
        accuracy_suite_error_codes=[3],
    )
    assert result.ok, result.error
    payload = json.loads(
        (run_dir / "round-1" / "tuning" / OP / "plan.json").read_text(encoding="utf-8")
    )
    assert payload["accuracy_suite_error_codes"] == [3]


def test_plan_refuses_malformed_benchmark_files(tmp_path):
    """benchmark_files 须为字符串路径清单——非字符串项进不了量具指纹的拼合。

    量具身份＝plan 摘要＋benchmark_files 各文件内容指纹（#51）：混进数字/
    空串或整串字符串的"清单"在指纹层没有定义（拼出不可复算的身份），落盘
    前拦下。空清单不拒——它就是"未声明"，与缺键同语义（修脚本不清账，
    开窗文案自会说破）。
    """
    result, _ = plan_task(
        tmp_path,
        benchmark_command=["python", "bench.py"],
        timing_regex=r"kernel_avg_us=([0-9.]+)",
        benchmark_files=["bench/allreduce_bench.py", 3],
    )
    assert result.ok is False
    assert "字符串路径清单" in (result.error or "")

    # 整串字符串不是清单（真机提案的常见形态是"一条路径"）
    result, _ = plan_task(
        tmp_path,
        benchmark_command=["python", "bench.py"],
        timing_regex=r"kernel_avg_us=([0-9.]+)",
        benchmark_files="bench/allreduce_bench.py",
    )
    assert result.ok is False
    assert "字符串路径清单" in (result.error or "")


def test_plan_accepts_and_records_declared_benchmark_files(tmp_path):
    """合法声明收下并记进 plan——量具身份的文件指纹读这一份（#51）。

    真机恢复配方的落点（kDouble 现场的抽象）：重提 op.plan 加声明
    benchmark_files，之后修脚本文件即换量具身份、连败账自动清，不必再动
    plan。
    """
    result, run_dir = plan_task(
        tmp_path,
        benchmark_command=["python", "bench.py"],
        timing_regex=r"kernel_avg_us=([0-9.]+)",
        benchmark_files=["bench/allreduce_bench.py"],
    )
    assert result.ok, result.error
    payload = json.loads(
        (run_dir / "round-1" / "tuning" / OP / "plan.json").read_text(encoding="utf-8")
    )
    assert payload["benchmark_files"] == ["bench/allreduce_bench.py"]


def test_plan_refuses_a_dict_without_a_command(tmp_path):
    """msopprof_args 给了字典但缺 command 时在落盘前拒收——没有可执行的内容。

    真机第五次阻塞：op.plan 落了结构化字典，op.msopprof 迭代它产出**键名**，
    msprof 对着键名报"application to be profiled is not exist"却退出 0，任务
    假成功后被 OT-3 拒、重收集又因幂等键不变而复用空结果。在提案这里拦下，
    agent 当场能改；执行器同型再拦一次（防不经提案的其他写盘路径）。
    """
    result, _ = plan_task(
        tmp_path,
        msopprof_args={
            "kernel_name": OP,
            "launch_count": 3,
            "warm_up": 1,
        },
    )
    assert result.ok is False
    assert "缺可执行的 command" in (result.error or "")


def test_plan_accepts_the_command_dict_the_agent_naturally_produces(tmp_path):
    """含 command 键的字典照常收下——那是提案的自然产出形态，别逼它翻译。

    真机两轮提案都是"说明键 + 一条整串命令行"的字典，只认列表的那版把它拒了，
    换来的只是 agent 多一轮往返。收下后执行侧经 bash -c 跑 command，其余键
    原样落盘供审计。**判定与执行器同一份**（msopprof_argv），两处口径不会漂。
    """
    result, run_dir = plan_task(
        tmp_path,
        msopprof_args={
            "command": (
                "msprof op --application=/app/bench.py --kernel-name=" + OP
                + " --output "
                + str(tmp_path / "tuner-demo" / "round-1" / "tuning" / OP / "msopprof")
            ),
            "kernel_name": OP,
            "说明": "参数按本机 --help 探测结果给",
        },
    )
    assert result.ok, result.error
    payload = json.loads(
        (run_dir / "round-1" / "tuning" / OP / "plan.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["msopprof_args"]["command"].startswith("msprof op")


def test_plan_refuses_a_timing_direction_outside_the_vocab(tmp_path):
    """timing_direction 词表外拒收——它是符号口径，默认错了整场收益颠倒。

    基线执行器同款判定再拦一次（防不经提案的其他写盘路径），两处同一份词表。
    """
    result, _ = plan_task(
        tmp_path, msopprof_args=["--kernel-name", OP], timing_direction="up"
    )
    assert result.ok is False
    assert "timing_direction 只认" in (result.error or "")


def test_plan_refuses_higher_over_a_duration_semantic_reader(tmp_path):
    """真机 115 r6：读数字段名是耗时语义（kernel_avg_us）却声明 higher——
    劣化 9.5% 被折算成 +9.457% 收益过门。方向与读数语义相反时提案层直接拒收。
    """
    result, _ = plan_task(
        tmp_path,
        msopprof_args=["--kernel-name", OP],
        timing_direction="higher",
        timing_json_field="kernel_avg_us",
    )
    assert result.ok is False
    assert "耗时语义" in (result.error or "")
    assert "lower" in (result.error or "")

    # 吞吐语义字段配 higher 是正路，不得误伤
    ok, _ = plan_task(
        tmp_path,
        msopprof_args=["--kernel-name", OP],
        timing_direction="higher",
        timing_json_field="throughput",
    )
    assert ok.ok, ok.error

    # 耗时语义字段配 lower 也是正路（115 的正确形态）
    ok, _ = plan_task(
        tmp_path,
        msopprof_args=["--kernel-name", OP],
        timing_direction="lower",
        timing_json_field="kernel_avg_us",
    )
    assert ok.ok, ok.error


def test_plan_lands_the_timing_direction_for_the_baseline(tmp_path):
    """方向随 plan 落盘：基线派发参数与口径比对（plan 对 scope）都以它为准。"""
    result, run_dir = plan_task(
        tmp_path, msopprof_args=["--kernel-name", OP], timing_direction="higher"
    )
    assert result.ok, result.error
    payload = json.loads(
        (run_dir / "round-1" / "tuning" / OP / "plan.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["timing_direction"] == "higher"


# ------------------------------------------------- 芯片代际随提案落盘


def test_plan_lands_soc_with_its_basis_for_the_baseline(tmp_path):
    """soc/soc_basis 随 plan 落盘——op.baseline 的派发参数从 plan 取（双源之一）。

    真机 27B：agent 提案带了 soc，而 payload 白名单漏了这两个键，落盘即丢——
    op.baseline 双源皆空拒收又调 agent 重提（再丢），三个 attempt 会话全烧在
    这个环上。此测试钉住"提了就落"。
    """
    result, run_dir = plan_task(
        tmp_path,
        msopprof_args=["--kernel-name", OP],
        soc="a2",
        soc_basis="npu-smi 现读 8 卡 Ascend910B3，CANN 9.1.0——910B 系属 a2 代",
    )
    assert result.ok, result.error
    assert result.metrics["has_soc"] is True
    payload = json.loads(
        (run_dir / "round-1" / "tuning" / OP / "plan.json").read_text(encoding="utf-8")
    )
    assert payload["soc"] == "a2"
    assert "Ascend910B3" in payload["soc_basis"]


def test_plan_refuses_a_model_string_as_soc(tmp_path):
    """soc 只认代际串——型号串过得了必填门，然后静默记到错的代际名下。

    真机 27B 的 attempt-3 提案给的正是 Ascend910B3：若只补落库不拦词表，它会
    一路绿着进档案。基线执行器同款判定再拦一次（防不经提案的写盘路径），
    两处同一份词表（SOC_GENERATIONS）。
    """
    result, _ = plan_task(
        tmp_path,
        msopprof_args=["--kernel-name", OP],
        soc="Ascend910B3",
        soc_basis="现场型号即依据",
    )
    assert result.ok is False
    assert "代际串" in (result.error or "")
    assert "a2/a3/a5" in (result.error or "")


def test_plan_refuses_soc_without_a_basis(tmp_path):
    """给了 soc 但没给 soc_basis 拒收——无据的代际说不清出处。

    与 accuracy_command/accuracy_covers 同一条纪律：值决定结果记到哪，依据
    说明凭什么。缺 soc 的拒收文案里写的正是"由提案给出并说明依据"。
    """
    result, _ = plan_task(tmp_path, msopprof_args=["--kernel-name", OP], soc="a2")
    assert result.ok is False
    assert "soc_basis" in (result.error or "")


# ------------------------------------------------- 采集件落点＝验收目录


def test_plan_refuses_msopprof_output_pointing_elsewhere(tmp_path):
    """--output 指到验收目录之外拒收——msprof 采集成功了验收也是空的。

    真机 27B：plan 把 --output 指到 tuning 根的自命名目录，四件 CSV 采集完好、
    控制面在 ``tuning/<op>/msopprof/`` 验收为空，三次同败熔断（每次约 255s）。
    根因是验收目录约定从未在 agent 可见面声明——此门把约定钉成契约，拒文里
    带确切路径可照抄。
    """
    result, _ = plan_task(
        tmp_path,
        msopprof_args=[
            "--kernel-name",
            OP,
            "--output",
            str(
                tmp_path / "tuner-demo" / "round-1" / "tuning" / "msopprof_matmulv2_r1"
            ),
        ],
    )
    assert result.ok is False
    assert "验收" in (result.error or "")
    assert "msopprof_matmulv2_r1" in (result.error or "")


def test_plan_refuses_a_relative_msopprof_output(tmp_path):
    """相对 --output 拒收——msprof 的运行目录是工程仓，相对落点必错位。"""
    result, _ = plan_task(
        tmp_path, msopprof_args=["--kernel-name", OP, "--output", "round-1/tuning/x"]
    )
    assert result.ok is False
    assert "相对路径" in (result.error or "")


def test_plan_refuses_msopprof_args_without_an_output(tmp_path):
    """--output 缺席（字典形态的 command 里没有）拒收——交付件会落在工程仓里。"""
    result, _ = plan_task(
        tmp_path, msopprof_args={"command": f"msprof op --kernel-name={OP}"}
    )
    assert result.ok is False
    assert "--output" in (result.error or "")


def test_plan_gate_reads_the_output_from_the_command_form(tmp_path):
    """字典形态从 command 串里读 --output 同款判定——提取与执行器诊断一份。"""
    expected = tmp_path / "tuner-demo" / "round-1" / "tuning" / OP / "msopprof"
    result, _ = plan_task(
        tmp_path,
        msopprof_args={
            "command": f"msprof op --output=/tmp/elsewhere --kernel-name={OP}",
            "说明": "参数按本机 --help 探测结果给",
        },
    )
    assert result.ok is False
    # Path 把 POSIX 串按平台归一（Windows 上是反斜杠），断言只锚文件名段
    assert "elsewhere" in (result.error or "")
    result, _ = plan_task(
        tmp_path,
        msopprof_args={
            "command": f"msprof op --output {expected} --kernel-name={OP}",
            "说明": "参数按本机 --help 探测结果给",
        },
    )
    assert result.ok, result.error


def test_plan_accepts_the_output_at_the_acceptance_dir(tmp_path):
    """--output 给验收目录的绝对路径时照常收下，参数原样落盘。"""
    expected = tmp_path / "tuner-demo" / "round-1" / "tuning" / OP / "msopprof"
    result, run_dir = plan_task(
        tmp_path, msopprof_args=["--kernel-name", OP, "--output", str(expected)]
    )
    assert result.ok, result.error
    payload = json.loads(
        (run_dir / "round-1" / "tuning" / OP / "plan.json").read_text(encoding="utf-8")
    )
    assert str(expected) in [str(item) for item in payload["msopprof_args"]]


def test_plan_prefers_structured_output_key_over_command_text(tmp_path):
    """字典形态给了结构化 ``--output``/``output`` 键时直接采信，不扫 command。

    真机 27B round-2 r002-op.plan-0005（backup 通道，torch_npu profiler 经服务
    HTTP 端点采集、非 msprof CLI）：顶层 ``--output`` 键本身干净，而 command
    里一句纯装饰性的日志 marker（``MARKER='--output=<path>'; echo ...``，不
    参与任何真实采集/搬运逻辑）恰好含 ``--output=`` 子串，regex 裸词分支贪婪
    吃进了赋值闭合的单引号，判出一个带尾缀引号、永远对不上验收目录的路径，
    把本该通过的提案拒了。结构化键优先读，这条提案该直接过。
    """
    from msagent.tuner_orchestrator.executors import operator

    expected = tmp_path / "tuner-demo" / "round-1" / "tuning" / OP / "msopprof"
    marker_command = (
        f"ACC={expected}; mkdir -p \"$ACC\"; "
        f"MARKER='--output={expected}'; echo \"collect deliver dir: $MARKER\"; "
        'cp src.csv "$ACC/"'
    )
    # 提取函数本身先核：结构化键命中，不受 command 里那句装饰 marker 影响
    assert operator.msopprof_output_target(
        {"--output": str(expected), "command": marker_command}
    ) == expected

    result, _ = plan_task(
        tmp_path,
        msopprof_args={
            "--output": str(expected),
            "command": marker_command,
            "tool": "torch_npu profiler（backup 通道，非 msprof op CLI）",
        },
    )
    assert result.ok, result.error


def test_plan_falls_back_to_command_regex_without_structured_key(tmp_path):
    """没给结构化键时落回 command 里的 --output 子串提取（既有行为不变）。"""
    from msagent.tuner_orchestrator.executors import operator

    expected = tmp_path / "tuner-demo" / "round-1" / "tuning" / OP / "msopprof"
    assert (
        operator.msopprof_output_target(
            {"command": f"msprof op --output {expected} --kernel-name={OP}"}
        )
        == expected
    )


# ------------------------------------------------- bound 纪元（刀三）


def _bound_verdict_task(run_dir: Path, **params):
    """跑一次 ``op.bound_verdict``：判读落盘并盖当前采集纪元戳（⑥b）。

    ``params`` 透传任务参数（channel/basis 等）——辩点 4 的通道面用例
    在此补通道声明与依据。
    """
    from msagent.tuner_orchestrator.executors import proposal
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    task = Task(
        task_id="bv1",
        kind="op.bound_verdict",
        params={
            "op": OP,
            "bound": "memory_bound",
            "evidence": "PipeUtilization 读数：AI Core 利用率 12%、带宽 88%",
            "confidence": 0.8,
            **params,
        },
    )
    deps = ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200)
    return proposal.bound_verdict(RunnerContext(task=task, run_dir=run_dir), deps)


def test_a_procedural_replan_keeps_the_bound_verdict_current(tmp_path):
    """1.95 三撞的钉子（r004 op.edit-0011 同因）：提交门的门指引会要求
    op.edit 前重提 op.plan（机制收口等程序性重提），mtime 口径下重提即推进
    纪元——bound_verdict 刚落的判读被程序性动作作废，op.edit 按「verdict
    纪元≠当前采集纪元」拒收，门与门互相顶牛。修后：采集基准（参数＋工程树）
    未变的重提不推进纪元——判读盖的章与当前纪元始终对账，⑥b 纪元核放行。
    """
    result, run_dir = plan_task(tmp_path, msopprof_args=["--kernel-name", OP])
    assert result.ok, result.error
    verdict = _bound_verdict_task(run_dir)
    assert verdict.ok, verdict.error
    tuning = run_dir / "round-1" / "tuning" / OP
    recorded = json.loads((tuning / "bound.json").read_text(encoding="utf-8"))[
        "prof_epoch"
    ]

    # 程序性重提：机制/rationale 换了说法，采集参数与工程树原样
    result, run_dir = plan_task(
        tmp_path,
        msopprof_args=["--kernel-name", OP],
        mechanism="改为调整流水级数",
        rationale="机制收口重提",
    )
    assert result.ok, result.error
    # 提交门 ⑥b 比对的就是这两个数：相等＝判读不作废
    assert recorded == om.plan_epoch(tuning)


def test_a_collect_args_change_stales_the_bound_verdict(tmp_path):
    """真换采集参数（115 round 2 修通道语义）：重提改 msopprof_args 后纪元
    照旧推进——旧判读失配，提交门 ⑥b 拒收指路在新采集上重判。"""
    result, run_dir = plan_task(tmp_path, msopprof_args=["--kernel-name", OP])
    assert result.ok, result.error
    verdict = _bound_verdict_task(run_dir)
    assert verdict.ok, verdict.error
    tuning = run_dir / "round-1" / "tuning" / OP
    recorded = json.loads((tuning / "bound.json").read_text(encoding="utf-8"))[
        "prof_epoch"
    ]

    result, run_dir = plan_task(
        tmp_path,
        msopprof_args=[
            "--kernel-name", OP, "--aic-metrics", "PipeUtilization",
            "--output", str(
                run_dir / "round-1" / "tuning" / OP / "msopprof"
            ),
        ],
    )
    assert result.ok, result.error
    assert recorded != om.plan_epoch(tuning)


# ------------------------------------------------- 判读通道面（辩点 4 拍板）
#
# 真机 1.95 hcom_allReduce：11.5% 头名是通信算子，torch_npu profiler 通道
# 无 PipeUtilization*.csv——op.bound_analyze 只认 msopprof CLI 形态，3 连败
# 烧尽 BOUND_ANALYZE_BUDGET 后 blocked「一直挂」。skill 原有的弹性分支（无
# CSV 走 diagnose-* 参考判读）在编排下变成硬通道＝能力面静默收窄。拍板＝放宽
# 弹性＋保留可审计：backup 通道放开，通道选择与判读依据必须落盘可回放。


def test_a_backup_channel_verdict_lands_with_its_basis_on_disk(tmp_path):
    """辩点 4 验收②（审计回放面）：backup 弹性判读落盘时通道选择与判读
    依据随判读一起在 bound.json 上——事后读盘就能对出「这条结论是从哪条
    通道、凭哪份依据来的」，审计面不丢。"""
    result, run_dir = plan_task(tmp_path, msopprof_args=["--kernel-name", OP])
    assert result.ok, result.error
    verdict = _bound_verdict_task(
        run_dir,
        channel="backup",
        basis=(
            "torch_npu profiler 交付件：hcom_allReduce 跨卡通信占比 62%；"
            "diagnose-bandwidth.md「通信算子」节"
        ),
    )
    assert verdict.ok, verdict.error
    assert verdict.metrics["channel"] == "backup"
    tuning = run_dir / "round-1" / "tuning" / OP
    recorded = json.loads((tuning / "bound.json").read_text(encoding="utf-8"))
    # 审计回放三件：结论、通道、依据——与纪元章一起在同一份盘上
    assert recorded["bound"] == "memory_bound"
    assert recorded["channel"] == "backup"
    assert "hcom_allReduce" in recorded["basis"]
    assert recorded["prof_epoch"] == om.plan_epoch(tuning)


def test_a_backup_verdict_without_a_basis_is_refused(tmp_path):
    """只借弹性不留审计面＝拒收：backup 通道必须带 basis（引用的交付件或
    diagnose-* 文档哪一节）——没有依据的弹性判读回到「没人能反驳的结论」，
    正是四要素纪律要拦的形态。"""
    result, run_dir = plan_task(tmp_path, msopprof_args=["--kernel-name", OP])
    assert result.ok, result.error
    verdict = _bound_verdict_task(run_dir, channel="backup")
    assert verdict.ok is False
    assert "basis" in (verdict.error or "")


def test_a_channel_outside_the_vocabulary_is_refused(tmp_path):
    """通道取封闭词表而非自由字符串：词表外的值说明提案方在自造通道名，
    落盘了审计面也读不懂——拒收并指回词表。"""
    result, run_dir = plan_task(tmp_path, msopprof_args=["--kernel-name", OP])
    assert result.ok, result.error
    verdict = _bound_verdict_task(run_dir, channel="凭感觉")
    assert verdict.ok is False
    assert "词表" in (verdict.error or "")


def test_a_verdict_without_a_channel_defaults_to_msopprof(tmp_path):
    """不带 channel 的判读按 msopprof 正路落账——旧形态调用与旧盘兼容，
    落盘补记缺省通道，审计面照样读得出通道。"""
    result, run_dir = plan_task(tmp_path, msopprof_args=["--kernel-name", OP])
    assert result.ok, result.error
    verdict = _bound_verdict_task(run_dir)
    assert verdict.ok, verdict.error
    recorded = json.loads(
        (run_dir / "round-1" / "tuning" / OP / "bound.json").read_text(encoding="utf-8")
    )
    assert recorded["channel"] == "msopprof"


def test_plan_carries_the_epoch_when_the_collect_basis_is_unchanged(tmp_path):
    """重提而采集基准未变（机制收口、rationale 换说法）沿旧纪元——身份键
    随 prof_epoch 一并入 payload，离线复算读 plan.json 就能对出「判读为何
    还顶账」。"""
    result, run_dir = plan_task(tmp_path, msopprof_args=["--kernel-name", OP])
    assert result.ok, result.error
    plan_path = run_dir / "round-1" / "tuning" / OP / "plan.json"
    first = json.loads(plan_path.read_text(encoding="utf-8"))
    assert isinstance(first["prof_epoch"], float)
    assert first["prof_fingerprint"] == om.collect_args_signature(
        first["msopprof_args"], first.get("work_dir")
    )

    result, run_dir = plan_task(
        tmp_path, msopprof_args=["--kernel-name", OP], mechanism="换机制方向"
    )
    assert result.ok, result.error
    second = json.loads(plan_path.read_text(encoding="utf-8"))
    assert second["prof_epoch"] == first["prof_epoch"]
    assert second["prof_fingerprint"] == first["prof_fingerprint"]


def test_plan_advances_the_epoch_when_the_collect_basis_changes(tmp_path):
    """换树与换口径同基准（caller_scan 的「换了工程树或口径必真跑」由同一
    身份兜住）：msopprof_args 或 work_dir 任一变化即推进纪元。work_dir 是
    现场目录（提交门契约：须真实存在），换树即换到另一棵现存的树。"""
    other_tree = tmp_path / "other-tree"
    other_tree.mkdir()
    result, run_dir = plan_task(tmp_path, msopprof_args=["--kernel-name", OP])
    assert result.ok, result.error
    plan_path = run_dir / "round-1" / "tuning" / OP / "plan.json"
    first = json.loads(plan_path.read_text(encoding="utf-8"))

    result, run_dir = plan_task(
        tmp_path, msopprof_args=["--kernel-name", OP], work_dir=str(other_tree)
    )
    assert result.ok, result.error
    second = json.loads(plan_path.read_text(encoding="utf-8"))
    assert second["prof_epoch"] != first["prof_epoch"]
    assert second["prof_fingerprint"] != first["prof_fingerprint"]

    result, run_dir = plan_task(
        tmp_path,
        msopprof_args=["--kernel-name", OP, "--aic-metrics", "PipeUtilization"],
        work_dir=str(other_tree),
    )
    assert result.ok, result.error
    third = json.loads(plan_path.read_text(encoding="utf-8"))
    assert third["prof_epoch"] != second["prof_epoch"]


def test_plan_carries_a_legacy_plans_mtime_as_the_epoch(tmp_path):
    """旧盘（升级前落盘、无 prof_epoch 键）重提而基准未变：纪元沿旧盘的
    mtime——升级前盖的判读（章＝当时 mtime）装新包后照旧对账，不逼在跑的
    run 重判。"""
    tuning = tmp_path / "tuner-demo" / "round-1" / "tuning" / OP
    tuning.mkdir(parents=True)
    args = ["--kernel-name", OP, "--output", str(tuning / "msopprof")]
    (tuning / "plan.json").write_text(
        json.dumps({"op": OP, "msopprof_args": args}), encoding="utf-8"
    )
    legacy_epoch = om.plan_epoch(tuning)  # 旧盘回落口径＝mtime

    result, run_dir = plan_task(tmp_path, msopprof_args=args)
    assert result.ok, result.error
    payload = json.loads((tuning / "plan.json").read_text(encoding="utf-8"))
    assert payload["prof_epoch"] == legacy_epoch


def test_plan_without_collect_args_stamps_a_stable_epoch(tmp_path):
    """无采集参数的 plan 也有稳定基准身份（None↔None）：程序性重提不推进
    纪元；补上采集参数（None→args）＝换基准，推进。"""
    result, run_dir = plan_task(tmp_path)
    assert result.ok, result.error
    plan_path = run_dir / "round-1" / "tuning" / OP / "plan.json"
    first = json.loads(plan_path.read_text(encoding="utf-8"))

    result, run_dir = plan_task(tmp_path, rationale="程序性重提")
    assert result.ok, result.error
    second = json.loads(plan_path.read_text(encoding="utf-8"))
    assert second["prof_epoch"] == first["prof_epoch"]

    result, run_dir = plan_task(tmp_path, msopprof_args=["--kernel-name", OP])
    assert result.ok, result.error
    third = json.loads(plan_path.read_text(encoding="utf-8"))
    assert third["prof_epoch"] != first["prof_epoch"]


def test_mechanism_lists_reach_the_stop_criterion_state(tmp_path):
    """提案声明的剩余/已证伪机制能被停止准则读到。

    这两项是"候选耗尽"规则的输入；此前 ``plan.json`` 不记它们，故那条规则恒不触发。
    """
    _, run_dir = plan_task(
        tmp_path,
        remaining_mechanisms=["prelude 裁剪"],
        exhausted_mechanisms=["扩核"],
    )
    base = run_dir / "round-1" / "tuning" / OP
    (base / "baseline").mkdir(parents=True, exist_ok=True)
    state = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=1)[
        "op_iteration_state"
    ]
    assert state["candidates"] == {
        "remaining": ["prelude 裁剪"],
        "exhausted": ["扩核"],
    }


def test_plan_refuses_a_bare_hardware_limit_assertion(tmp_path):
    """hardware_limit_evidence 只收非空字符串——裸 true 不收。

    这个键是停止规则④的输入，会被原样记进判读 detail 供人事后核查。收一句
    "我认为到硬件上限了"等于让提案一句话终止整场调优——停止准则刻意留给
    脚本按 run 级配置采信，不由提案自证收手。
    """
    result, _ = plan_task(tmp_path, hardware_limit_evidence=True)
    assert result.ok is False
    assert "非空字符串" in (result.error or "")
    assert "证据" in (result.error or "")


def test_hardware_limit_evidence_reaches_the_stop_criterion_state(tmp_path):
    """证据陈述随 plan 落盘、经 iteration_state 进停止准则的 state——通道打通。

    此前 payload 白名单不收这个键（agent 给了也被丢），规则④永远哑火。钉住
    全链：plan.json → iteration_state → stop_eval 的 state。
    """
    evidence = (
        "msopprof：aicore 利用率 95.2%、HBM 带宽占实测峰值 93%"
        "（出处 round-1/tuning/demo/msopprof.json）"
    )
    _, run_dir = plan_task(tmp_path, hardware_limit_evidence=evidence)
    base = run_dir / "round-1" / "tuning" / OP
    (base / "baseline").mkdir(parents=True, exist_ok=True)
    state = om.freeze_op_inputs(base, op_state=om.CRITIC_GATE, edit_round=1)[
        "op_iteration_state"
    ]
    assert state["hardware_limit_evidence"] == evidence


# ------------------------------------------------- 归因三步递进（真机查出的断链）


def attribution_run(tmp_path: Path):
    """出：``(run_dir, deps)``——干净起点，没有 hotspots.json。

    **干净起点才是真实流程的起点**：第一轮进 ATTRIBUTION 时候选池当然不存在。
    真机前四次尝试都没验到这一步，第四次还因为投了一份残缺产物把"候选池不可读"
    这条路径绕过去了——夹具不保真不只浪费一次调起，它还能掩盖缺陷一整轮。
    """
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "round-1").mkdir(parents=True)
    return run_dir, ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200)


def run_proposal(func, run_dir, deps, params):
    """出：执行一次提案动作的结果。"""
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    task = Task(task_id="t", kind="x", params={"round_no": 1, **params})
    return func(RunnerContext(task=task, run_dir=run_dir), deps)


# G 步判断记录三面（v7 S3c）：analyze 契约的必填判断字段——缺一整提案拒收
# （判断不给理由等于没判断）。本节归因用例验的是池子写读，不是判断面本身，
# 合并一份共享值即可。
JUDGMENT = {
    "rationale": "瓶颈在算子面，demo 候选占首",
    "expected_leverage_pct": 5.0,
    "facts": ["op_shape_topn.csv 排行"],
}


def test_analyze_creates_the_candidate_pool_from_nothing(tmp_path):
    """``analyze`` 要能从零建出候选池——此前它只写审计用的 plan，池子没有产出方。

    真机表现：``analyze`` 成功，而 ``locate``/``select`` 双双报"候选池不可读"，
    ATTRIBUTION 在真实起点上走不通。
    """
    from msagent.tuner_orchestrator.executors import proposal

    run_dir, deps = attribution_run(tmp_path)
    result = run_proposal(
        proposal.analyze,
        run_dir,
        deps,
        {
            **JUDGMENT,
            "scope": "rank0 decode",
            "non_operator": False,
            "candidates": [
                {"op": "a_kernel", "source": "vllm-ascend", "score_pct": 13.3},
                {"op": "b_kernel", "source": "vllm", "score_pct": 4.1},
            ],
        },
    )
    assert result.ok, result.error
    pool = json.loads(
        (run_dir / "round-1" / "hotspots.json").read_text(encoding="utf-8")
    )
    assert pool["round"] == 1 and pool["non_operator"] is False
    assert [c["op"] for c in pool["candidates"]] == ["a_kernel", "b_kernel"]
    assert all(c["status"] == "pending" for c in pool["candidates"])


def test_three_steps_compose_into_a_gate_passing_pool(tmp_path):
    """analyze → locate → select 三步递进后，候选池满足 AT-1/AT-5/AT-6。

    这条是真机验不到的那一段的本机版本：**三个动作各写一部分，合起来才合规**
    （``source_path`` 与 ``shapes_topn`` 只对选中候选必填，故分步是契约允许的）。
    """
    from msagent.tuner_orchestrator.executors import proposal
    from msagent.tuner_orchestrator.phases.predicates import freeze_predicate_inputs
    from msagent.tuner_orchestrator.phases import model as pm

    run_dir, deps = attribution_run(tmp_path)
    assert run_proposal(
        proposal.analyze,
        run_dir,
        deps,
        {
            **JUDGMENT,
            "scope": "rank0 decode",
            "non_operator": False,
            "candidates": [{"op": OP, "source": "vllm-ascend", "score_pct": 13.3}],
        },
    ).ok
    assert run_proposal(
        proposal.locate,
        run_dir,
        deps,
        {
            "op": OP,
            "source_path": "/src/bincount.py",
            "shapes_topn": [["8,157", "int64"]],
            # shape/dtype 要给来源：三处同用这组值，写错不报错而三处一起错
            "shapes_source": "kernel_details.csv；dtype 由 bincount.py:110 确认",
        },
    ).ok
    # 选中要带 dsl：选中即承诺用哪条工具链
    assert run_proposal(proposal.select, run_dir, deps, {"op": OP, "dsl": "triton"}).ok

    inputs = freeze_predicate_inputs(run_dir, pm.ATTRIBUTION, 1)
    assert inputs["hotspots_present"] and inputs["hotspots_schema_ok"]
    assert inputs["candidates_selected"]
    assert inputs["selected_has_source_path"]
    assert inputs["selected_shapes_count"] == 1


def test_analyze_merge_does_not_clobber_later_steps(tmp_path):
    """重复提案 ``analyze`` 不得清掉 ``locate``/``select`` 已做的工作。

    覆盖写会让一次重复提案把定位与选中结果抹掉，**而抹掉不报错**——下一步只会
    发现"选中候选没有 shape"，而真因在上一步。
    """
    from msagent.tuner_orchestrator.executors import proposal

    run_dir, deps = attribution_run(tmp_path)
    base = {
        **JUDGMENT,
        "scope": "rank0 decode",
        "non_operator": False,
        "candidates": [{"op": OP, "source": "vllm-ascend", "score_pct": 13.3}],
    }
    assert run_proposal(proposal.analyze, run_dir, deps, base).ok
    assert run_proposal(
        proposal.locate,
        run_dir,
        deps,
        {
            "op": OP,
            "source_path": "/src/x.py",
            "shapes_topn": [["8,157", "int64"]],
            "shapes_source": "kernel_details.csv",
        },
    ).ok
    # 选中要带 dsl：选中即承诺用哪条工具链
    assert run_proposal(proposal.select, run_dir, deps, {"op": OP, "dsl": "triton"}).ok

    # 再提一次：占比更新了，但定位与选中要保住
    assert run_proposal(
        proposal.analyze,
        run_dir,
        deps,
        {
            **base,
            "candidates": [{"op": OP, "source": "vllm-ascend", "score_pct": 20.0}],
        },
    ).ok
    pool = json.loads(
        (run_dir / "round-1" / "hotspots.json").read_text(encoding="utf-8")
    )
    candidate = pool["candidates"][0]
    assert candidate["score_pct"] == 20.0
    assert candidate["status"] == "selected"
    assert candidate["source_path"] == "/src/x.py"
    assert candidate["shapes_topn"] == [["8,157", "int64"]]


def test_non_operator_bottleneck_needs_no_candidates(tmp_path):
    """瓶颈非算子类时给空候选 + ``non_operator=true``，AT-2 据它路由到收尾。"""
    from msagent.tuner_orchestrator.executors import proposal

    run_dir, deps = attribution_run(tmp_path)
    result = run_proposal(
        proposal.analyze,
        run_dir,
        deps,
        {**JUDGMENT, "scope": "通信", "candidates": [], "non_operator": True},
    )
    assert result.ok, result.error
    pool = json.loads(
        (run_dir / "round-1" / "hotspots.json").read_text(encoding="utf-8")
    )
    assert pool["non_operator"] is True and pool["candidates"] == []


def test_empty_candidates_without_the_flag_is_refused(tmp_path):
    """候选为空又不声明非算子瓶颈时拒收——两者必有其一。

    收下的后果是 AT-2 判"是算子瓶颈"而候选池为空，于是走到"候选耗尽"收尾，
    而真相可能只是提案漏了候选。
    """
    from msagent.tuner_orchestrator.executors import proposal

    run_dir, deps = attribution_run(tmp_path)
    result = run_proposal(
        proposal.analyze, run_dir, deps, {"scope": "x", "candidates": []}
    )
    assert result.ok is False and "non_operator" in (result.error or "")


def test_malformed_candidates_are_refused_with_field_errors(tmp_path):
    """不合规的候选不落盘，并把字段错误回给提案方。

    **写不进去比写进去再报错强**：不合规的池子会让 AT-1 恒假而看不出原因，而字段
    错误回给提案方它读了能改（与交接产物的回显同源）。
    """
    from msagent.tuner_orchestrator.executors import proposal

    run_dir, deps = attribution_run(tmp_path)
    result = run_proposal(
        proposal.analyze,
        run_dir,
        deps,
        {
            "scope": "x",
            "non_operator": False,
            # 缺 score_pct、source 用了词表外的值
            "candidates": [{"op": OP, "source": "nowhere"}],
        },
    )
    assert result.ok is False
    assert "score_pct" in (result.error or "") or "source" in (result.error or "")
    assert not (run_dir / "round-1" / "hotspots.json").exists()


def test_select_records_the_toolchain(tmp_path):
    """选中时必须定下工具链，且它真的落进候选池。

    schema 只要求"选中候选的 dsl 须单值"而**不要求它存在** —— 真机上选中的那条
    `dsl` 是 None：校验过了、AT 门禁也不查，而它一路流到 scope.json、折算报告与
    机制选择里都是空的。谁也不报错，只是后面每一步都少一个本该知道的事实。
    """
    from msagent.tuner_orchestrator.executors import proposal

    run_dir, deps = attribution_run(tmp_path)
    run_proposal(
        proposal.analyze,
        run_dir,
        deps,
        {
            **JUDGMENT,
            "scope": "x",
            "non_operator": False,
            "candidates": [{"op": OP, "source": "vllm-ascend", "score_pct": 13.3}],
        },
    )
    refused = run_proposal(proposal.select, run_dir, deps, {"op": OP})
    assert refused.ok is False and "dsl" in (refused.error or "")

    assert run_proposal(proposal.select, run_dir, deps, {"op": OP, "dsl": "triton"}).ok
    pool = json.loads(
        (run_dir / "round-1" / "hotspots.json").read_text(encoding="utf-8")
    )
    assert pool["candidates"][0]["dsl"] == "triton"


def _dual_source_pool(run_dir, deps):
    """出：建好一个双源候选的池（真实形态：同一热点在 vllm-ascend 与 cann
    两侧都有可改处，pending 候选带来源列表是 schema 允许的描述形态）。"""
    from msagent.tuner_orchestrator.executors import proposal

    assert run_proposal(
        proposal.analyze,
        run_dir,
        deps,
        {
            **JUDGMENT,
            "scope": "x",
            "non_operator": False,
            "candidates": [
                {"op": OP, "source": ["vllm-ascend", "cann"], "score_pct": 3.26}
            ],
        },
    ).ok
    assert run_proposal(
        proposal.locate,
        run_dir,
        deps,
        {
            "op": OP,
            "source_path": "/src/transpose.py",
            "shapes_topn": [["8,157", "bfloat16"]],
            "shapes_source": "kernel_details.csv",
        },
    ).ok


def test_select_consumes_the_source_decision_for_a_dual_source_candidate(tmp_path):
    """双源候选选中即定夺：提案给的单值 source 要真的落进候选池。

    真机 27B round-2 两连拒的病根（coordinator.db 亲读定谳）：agent 已在提案
    参数里带了单值 source，而 select 不消费它、落盘照抄池里的双源列表——交接
    门要求的事在 agent 唯一的写回通道里递不进去，两发 attempt 烧完。
    """
    from msagent.tuner_orchestrator.executors import proposal
    from msagent.tuner_orchestrator.state import schema

    run_dir, deps = attribution_run(tmp_path)
    _dual_source_pool(run_dir, deps)
    assert run_proposal(
        proposal.select,
        run_dir,
        deps,
        {"op": OP, "dsl": "triton", "source": "vllm-ascend"},
    ).ok
    pool = json.loads(
        (run_dir / "round-1" / "hotspots.json").read_text(encoding="utf-8")
    )
    assert pool["candidates"][0]["source"] == "vllm-ascend"
    # 修复的终点不是落盘，而是交接门放行：选中候选按 handoff 同源校验零错
    errors, _ = schema.validate_hotspots(
        pool, path="round-1/hotspots.json", round_no=1
    )
    assert errors == [], [str(e) for e in errors]


def test_select_without_source_decision_fails_before_the_handoff_gate(tmp_path):
    """候选仍是双源而提案没给 source：任务层拒绝并保池原状，不写盘后死在门上。

    attempt-1 的真实形态：select 成功、selected 候选带着来源列表落盘，一轮
    烧完才在 handoff 被拒。任务层拒绝把同一个错误提前到会话内可自纠的位置
    ——错误文案回给提案方，它读了就能在同一会话里带 source 重提。
    """
    from msagent.tuner_orchestrator.executors import proposal

    run_dir, deps = attribution_run(tmp_path)
    _dual_source_pool(run_dir, deps)
    refused = run_proposal(proposal.select, run_dir, deps, {"op": OP, "dsl": "triton"})
    assert refused.ok is False
    assert "source" in (refused.error or "")
    # 写不进去比写进去再报错强：池子没有 selected 条目，仍是干净的 pending
    pool = json.loads(
        (run_dir / "round-1" / "hotspots.json").read_text(encoding="utf-8")
    )
    assert pool["candidates"][0]["status"] == "pending"


def test_select_rejects_a_source_outside_the_vocabulary(tmp_path):
    """定夺通道只收词表内单值：列表或词表外的串写不进选中记录。"""
    from msagent.tuner_orchestrator.executors import proposal

    run_dir, deps = attribution_run(tmp_path)
    _dual_source_pool(run_dir, deps)
    for bad in (["vllm-ascend", "cann"], "nowhere"):
        refused = run_proposal(
            proposal.select, run_dir, deps, {"op": OP, "dsl": "triton", "source": bad}
        )
        assert refused.ok is False, bad
        assert "单值" in (refused.error or "") or "词表" in (refused.error or "")


def test_select_refuses_an_op_banned_by_the_readmission_archive(tmp_path):
    """AT-4 准入禁令的提案期镜像：判死算子写不进 selected。

    真机 1.95 ATTRIBUTION round-2 实锤：agent 重选了上一轮 reject_declared_negative
    判死的算子，select 写盘成功、任务 succeeded，随后被 phase 门拦下转
    next_candidate 自环——自环不写盘面、agent 已收工，状态机 1.1s/tick 空转
    数百下。写盘前拦下把整轮级空转换成会话内可自纠的失败（文案带拒因与换选
    指路）；豁免口径与 freeze 走同一个单源函数。
    """
    from msagent.tuner_orchestrator.executors import proposal

    run_dir, deps = attribution_run(tmp_path)
    assert run_proposal(
        proposal.analyze,
        run_dir,
        deps,
        {
            **JUDGMENT,
            "scope": "x",
            "non_operator": False,
            "candidates": [{"op": OP, "source": "vllm-ascend", "score_pct": 13.3}],
        },
    ).ok
    (run_dir / "state" / "rejected_ops.json").write_text(
        json.dumps({OP: {"round": 1, "reason": "reject_declared_negative"}}),
        encoding="utf-8",
    )
    refused = run_proposal(proposal.select, run_dir, deps, {"op": OP, "dsl": "triton"})
    assert refused.ok is False
    assert "AT-4" in (refused.error or "")
    assert "reject_declared_negative" in (refused.error or "")
    assert "换选" in (refused.error or "")
    # 写不进去比写进去再报错强：池子没有 selected 条目，仍是干净的 pending
    pool = json.loads(
        (run_dir / "round-1" / "hotspots.json").read_text(encoding="utf-8")
    )
    assert pool["candidates"][0]["status"] == "pending"


def test_select_allows_reselecting_an_exempted_rejection(tmp_path):
    """豁免拒因可复活：below_threshold 是「测过不达杠」非判死，重选放行——
    禁令口径与 freeze 单源（同一函数），两处永不漂移。"""
    from msagent.tuner_orchestrator.executors import proposal

    run_dir, deps = attribution_run(tmp_path)
    assert run_proposal(
        proposal.analyze,
        run_dir,
        deps,
        {
            **JUDGMENT,
            "scope": "x",
            "non_operator": False,
            "candidates": [{"op": OP, "source": "vllm-ascend", "score_pct": 13.3}],
        },
    ).ok
    (run_dir / "state" / "rejected_ops.json").write_text(
        json.dumps({OP: {"round": 1, "reason": "reject_below_threshold"}}),
        encoding="utf-8",
    )
    assert run_proposal(proposal.select, run_dir, deps, {"op": OP, "dsl": "triton"}).ok
    pool = json.loads(
        (run_dir / "round-1" / "hotspots.json").read_text(encoding="utf-8")
    )
    assert pool["candidates"][0]["status"] == "selected"


def test_scope_is_written_only_after_a_successful_measurement(tmp_path):
    """测量失败时不留 scope.json。

    **真机上那份残留害了两次。** 原先顺序是先写 scope 再测量，于是每次失败都留下
    一份字段半空的 scope（``benchmark_command`` 为 null）。两个后果：

    * ``op.perf`` 从 scope 读回口径，于是一次失败的基线会给复测喂一份残缺口径
    * 查"为什么 baseline 还在被派"时，那份残留看着像"已经提过案了"，多绕一圈
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    deps = ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200)
    task = Task(
        task_id="t",
        kind="op.baseline",
        # 不给基准命令：测量必然失败
        params={
            "op": OP,
            "round_no": 1,
            "shapes_topn": [["8,157", "int64"]],
            "soc": "a2",
        },
    )
    result = op_exec.baseline(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    assert not (run_dir / "round-1" / "tuning" / OP / "scope.json").exists()


def test_a_failed_result_saver_leaves_the_old_scope_intact(tmp_path):
    """读数落盘失败时不覆盖 scope——口径记录与基线读数必须同源。

    真机 op.baseline-0056：timing_method 自由文本一路传到 result_saver 的枚举参数，
    报 invalid choice 而任务失败。彼时写序是测量成功即写 scope——失败后盘上留下
    "新口径 scope + 旧口径基线读数 + 旧登记 sha"的拼盘：完整性校验按篡改拦下，
    口径比对 plan 又一致（stale 拨不回去），重派门也打不开，机器卡死在两道门之间。
    失败的任务不该留下口径记录：旧 scope 原样留着，对新提案自然 stale。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    tuning = run_dir / "round-1" / "tuning" / OP
    old_scope = {
        "op": OP,
        "benchmark_command": ["python", "e2e_bench.py"],
        "timing_regex": r"output throughput: ([0-9.]+)",
        "timing_direction": "higher",
    }
    tuning.mkdir(parents=True)
    (tuning / "scope.json").write_text(
        json.dumps(old_scope, ensure_ascii=False), encoding="utf-8"
    )

    scripts = RecordingBenchScripts()
    scripts.behaviors["result_saver.py"] = lambda args, output_path: (
        2,
        "",
        "invalid choice: 'op 级 device-event 分组计时'（choose from event/sim/msprof）",
    )
    deps = ExecutorDeps(
        run_dir=run_dir, scripts=scripts, http_post=lambda url, timeout: 200
    )
    task = Task(
        task_id="t",
        kind="op.baseline",
        params={
            "op": OP,
            "round_no": 1,
            "shapes_topn": [["8,157", "int64"]],
            "soc": "a2",
            "benchmark_command": ["python", "bincount_bench.py"],
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
        },
    )
    result = op_exec.baseline(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    # 旧口径的 scope 原样保留——失败的测量没有资格改写口径记录
    assert json.loads((tuning / "scope.json").read_text(encoding="utf-8")) == old_scope
    # 读数也没落：baseline/ 里没有新结果文件
    baseline_dir = tuning / "baseline"
    assert not (baseline_dir.exists() and list(baseline_dir.glob("*.json")))


def test_baseline_runs_a_string_command_through_the_shell(tmp_path):
    """字符串形态的基准命令过 shell 执行，不被逐字符拆开。

    真机第三次阻塞的根因：op.plan 提的 ``benchmark_command`` 天然是一条 shell
    命令行（含 ``&&`` 与 ``$VAR``），而 ``_measure`` 对它做 for 迭代——字符串迭代
    产出单个字符，argv 首项成了 ``'b'``，subprocess 报 ``FileNotFoundError: 'b'``、
    elapsed 0.0s 连崩三次转阻塞（异常在写日志前抛出，连 bench log 都不留）。
    命令串里的 shell 语法必须经 shell 解释，故走 ``bash -c``。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    scripts = RecordingBenchScripts()
    deps = ExecutorDeps(
        run_dir=run_dir, scripts=scripts, http_post=lambda url, timeout: 200
    )
    command = "PY=python && $PY bench.py && echo kernel_avg_us=42.5"
    task = Task(
        task_id="t",
        kind="op.baseline",
        params={
            "op": OP,
            "round_no": 1,
            "shapes_topn": [["8,157", "int64"]],
            "soc": "a2",
            "benchmark_command": command,
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
        },
    )
    result = op_exec.baseline(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    assert scripts.argv == [["bash", "-c", command]]
    assert result.metrics["kernel_avg_us"] == 42.5


def test_baseline_runs_a_list_command_as_is(tmp_path):
    """列表形态的基准命令是现成 argv，原样执行——修复不该顺手改变它。"""
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    scripts = RecordingBenchScripts()
    deps = ExecutorDeps(
        run_dir=run_dir, scripts=scripts, http_post=lambda url, timeout: 200
    )
    task = Task(
        task_id="t",
        kind="op.baseline",
        params={
            "op": OP,
            "round_no": 1,
            "shapes_topn": [["8,157", "int64"]],
            "soc": "a2",
            "benchmark_command": ["python", "bench.py"],
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
        },
    )
    result = op_exec.baseline(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    assert scripts.argv == [["python", "bench.py"]]


def test_a_broken_benchmark_command_is_classified_as_build_failure(tmp_path):
    """基准命令非零退出归 ERROR_BUILD——"候选起不来"的证据，不是读法问题。

    REJECT_ENV_OR_BUILD（连续两次换次候选）数的就是这类失败行；归错类它就
    永远数不到。此前一律 ERROR_CONTRACT：那个语义是"提案的口径/读法不对，
    重提可救"，而命令本身就跑不起来时重提救不了——该换候选。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import (
        ERROR_BUILD,
        ExecutorDeps,
    )
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    scripts = PresetBenchScripts(
        2, "", "ImportError: cannot import name 'npu_bins' from 'torch_npu'\n"
    )
    deps = ExecutorDeps(
        run_dir=run_dir, scripts=scripts, http_post=lambda url, timeout: 200
    )
    task = Task(
        task_id="t",
        kind="op.baseline",
        params={
            "op": OP,
            "round_no": 1,
            "shapes_topn": [["8,157", "int64"]],
            "soc": "a2",
            "benchmark_command": ["python", "bench.py"],
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
        },
    )
    result = op_exec.baseline(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    assert result.error_class == ERROR_BUILD
    # 失败说明里带原始报错尾部——换次候选的决定要能对上人看日志看到的东西
    assert "ImportError" in (result.error or "")
    # 失败的测量不留口径记录（与既有纪律同一条：先测量后落 scope）
    assert not (run_dir / "round-1" / "tuning" / OP / "scope.json").exists()


def test_an_unreadable_timing_stays_a_contract_failure(tmp_path):
    """命令跑完但读不出数仍是 ERROR_CONTRACT——读法问题重提可救，别跟着升级。

    分流的判据是 ``_measure`` 的固定文案前缀（``BENCH_EXIT_FAILED``），钉住
    两个类别的分界，防止文案漂移把契约失败悄悄划进换候选的账。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import (
        ERROR_CONTRACT,
        ExecutorDeps,
    )
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    # 命令成功，但输出里没有能被 timing_regex 命中的耗时
    scripts = PresetBenchScripts(0, "done, no timing\n")
    deps = ExecutorDeps(
        run_dir=run_dir, scripts=scripts, http_post=lambda url, timeout: 200
    )
    task = Task(
        task_id="t",
        kind="op.baseline",
        params={
            "op": OP,
            "round_no": 1,
            "shapes_topn": [["8,157", "int64"]],
            "soc": "a2",
            "benchmark_command": ["python", "bench.py"],
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
        },
    )
    result = op_exec.baseline(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    assert result.error_class == ERROR_CONTRACT


def test_accuracy_runs_a_string_command_through_the_shell(tmp_path):
    """字符串形态的精度命令过 shell 执行——含 env 前缀的整串不是程序名。

    真机 op.accuracy 三连败熔断的根因（该阶段首次真机执行）：命令串带
    ``ASCEND_RT_VISIBLE_DEVICES`` 前缀，整串被当成 argv[0]，
    ``FileNotFoundError: 'ASCEND_RT_VISIBLE_DEVICES=2 /usr/local/…/python3 …'``。
    ``_measure`` 同文件早写过这条教训，这里补上同一半。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    scripts = RecordingBenchScripts()
    deps = ExecutorDeps(
        run_dir=run_dir, scripts=scripts, http_post=lambda url, timeout: 200
    )
    command = "PY=python3 && $PY accuracy_token_bincounts.py && echo done"
    task = Task(
        task_id="t",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "command": command,
        },
    )
    result = op_exec.accuracy(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    assert scripts.argv == [["bash", "-c", command]]
    assert result.metrics["accuracy_pass"] is True


# ------------------------------------------------- 精度读法：退出码不是结论


class RegexBenchScripts(FakeScripts):
    """回退出码 0 与一段不含精度读数的输出——真机 27B 的服务未起形态。"""

    def __init__(self, stdout: str = "aisbench exited normally\n", stderr: str = "") -> None:
        super().__init__()
        self.stdout = stdout
        self.stderr = stderr

    def _executor(self, command, *, cwd, env, timeout):
        return 0, self.stdout, self.stderr


def test_accuracy_with_regex_fails_when_the_reading_is_absent(tmp_path):
    """真机 27B 直测：服务未起、外壳退出码 0、输出里没有读数——不落精度结论。

    退出码是外壳的不是结论的：那发 ``"pass": returncode == 0`` 把假阳性写进了
    events 档案（agent 认知层自己识破而执行层照记）。给了 ``accuracy_regex``
    的精度命令按「退出码 0 且输出命中读数」双重判据收账，不命中是"测试没跑成"
    ——failed、不落 accuracy.json，与 perf 解析不到耗时同款（ERROR_CONTRACT，
    该改的是读法或命令，重派同参数只是重烧）。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import (
        ERROR_CONTRACT,
        ExecutorDeps,
    )
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=RegexBenchScripts("connection refused on :8003\n"),
        http_post=lambda url, timeout: 200,
    )
    task = Task(
        task_id="t",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "command": ["aisbench", "--port", "8003"],
            "accuracy_regex": "acc_avg.*=\\s*([0-9.]+)",
        },
    )
    result = op_exec.accuracy(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    assert result.error_class == ERROR_CONTRACT
    assert "未见精度读数" in (result.error or "")
    # 不落精度结论：测都没测成，一份 pass 字段都没资格写
    assert not (run_dir / "round-1" / "tuning" / OP / "rounds" / "1" / "accuracy.json").exists()


def test_accuracy_regex_miss_persists_evidence_and_hints_the_overescape(tmp_path):
    """真机 27B run A 形态直测：判据写错（过转义永不命中）时证据与出路齐给。

    run A 的 op.accuracy 三死全在「exit 0＋regex 未命中」——失败行只有一句
    死文案：输出长什么样、正则被解析成什么，一概没留，agent 诊断不出
    「过转义」也改不了参数。现在失败行 metrics 带输出尾与判据原文、留档
    rounds/<i>/accuracy.invalid.json（与成功侧 accuracy.json 同目录对照）、
    拒文回显正则＋明示过转义疑点＋指「改参经 op.plan 重提即起新任务」的路
    （幂等键含参数指纹：参数变即新键新任务，本行失败不拦路）。
    """
    import json as _json

    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import (
        ERROR_CONTRACT,
        ExecutorDeps,
    )
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    bad_regex = '"accuracy":\\\\s*"pass"'
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=RegexBenchScripts('ACC_JSON {"accuracy": "pass"}\n'),
        http_post=lambda url, timeout: 200,
    )
    task = Task(
        task_id="t",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "command": ["aisbench", "--port", "8003"],
            "accuracy_regex": bad_regex,
        },
    )
    result = op_exec.accuracy(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    assert result.error_class == ERROR_CONTRACT
    # 证据三件套进失败行 metrics（dispatcher 持久化非空 metrics）
    assert result.metrics["accuracy_invalid_reason"] == "exit0_regex_miss"
    assert result.metrics["accuracy_regex"] == bad_regex
    assert '{"accuracy": "pass"}' in result.metrics["stdout_tail"]
    rel = result.metrics["evidence_path"]
    assert rel.endswith("accuracy.invalid.json")
    # 档案件在盘、与成功侧 accuracy.json 同目录可对照
    payload = _json.loads((run_dir / rel).read_text(encoding="utf-8"))
    assert payload["reason"] == "exit0_regex_miss"
    assert payload["stdout_tail"]
    assert payload["accuracy_regex"] == bad_regex
    # 拒文：回显判据原文＋过转义明示＋改参重提出路＋留档路径
    assert repr(bad_regex) in (result.error or "")
    assert "多包了一层转义" in (result.error or "")
    assert "op.plan 重提" in (result.error or "")
    assert rel in (result.error or "")
    # 不落精度结论的纪律不变：pass 字段没资格写
    assert not (run_dir / "round-1" / "tuning" / OP / "rounds" / "1" / "accuracy.json").exists()


def test_accuracy_regex_miss_persists_evidence_without_the_overescape_hint(tmp_path):
    """判据没过转义、单纯没命中（读数确实没打出来）——证据照留、疑点不说。

    过转义明示只在签名在场时给，不冤枉写法；其余证据与出路同款。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import (
        ERROR_CONTRACT,
        ExecutorDeps,
    )
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=RegexBenchScripts("connection refused on :8003\n"),
        http_post=lambda url, timeout: 200,
    )
    task = Task(
        task_id="t",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "command": ["aisbench", "--port", "8003"],
            "accuracy_regex": "acc_avg.*=\\s*([0-9.]+)",
        },
    )
    result = op_exec.accuracy(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    assert result.error_class == ERROR_CONTRACT
    assert result.metrics["accuracy_invalid_reason"] == "exit0_regex_miss"
    assert result.metrics["evidence_path"].endswith("accuracy.invalid.json")
    assert "多包了一层转义" not in (result.error or "")
    assert "op.plan 重提" in (result.error or "")


def test_accuracy_with_regex_passes_when_the_reading_matches(tmp_path):
    """退出码 0 且读数命中 → pass，产物记双重判据口径。"""
    import json as _json

    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=RegexBenchScripts("acc_avg = 0.9876  (token-level)\n"),
        http_post=lambda url, timeout: 200,
    )
    task = Task(
        task_id="t",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "command": ["aisbench", "--port", "8003"],
            "accuracy_regex": "acc_avg.*=\\s*([0-9.]+)",
        },
    )
    result = op_exec.accuracy(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    assert result.metrics["accuracy_pass"] is True
    assert result.metrics["verdict_basis"] == "exit_code+accuracy_regex"
    payload = _json.loads(
        (run_dir / "round-1" / "tuning" / OP / "rounds" / "1" / "accuracy.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["verdict_basis"] == "exit_code+accuracy_regex"


def test_accuracy_regex_matches_the_reading_on_stderr(tmp_path):
    """读数在 stderr 也命中——判读器不猜命令把输出写进哪条流。

    真机 27B 装机后实测（97f8007 版只搜 stdout 的后果）：gen_aisbench_cmd.py
    的 stdout 只有固定三行无成败区分，ais_bench 的读数/Traceback/进度条全走
    stderr——只搜 stdout 的话真成功也永远 failed，比假 pass 更糟（假 pass 还
    能靠 report 层兜底，锁死没有任何兜底）。pytest 汇总行在 stdout、aisbench
    完成标记在 stderr，regex 在两条流上任一命中即测到读数。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=RegexBenchScripts(
            stdout="[exec] ais_bench --port 8003\n",
            stderr="INFO ... 10 requests done\nInference tasks completed\n",
        ),
        http_post=lambda url, timeout: 200,
    )
    task = Task(
        task_id="t",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "command": ["python", "gen_aisbench_cmd.py"],
            "accuracy_regex": "Inference tasks completed",
        },
    )
    result = op_exec.accuracy(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    assert result.metrics["accuracy_pass"] is True


def test_accuracy_fail_signature_beats_the_green_verdict(tmp_path):
    """失败签名一票否决：退出码 0、regex 命中、签名在场 → failed 不落精度结论。

    真机 27B 第二次假 pass 逐字复刻：warmup 全灭（AISBenchRuntimeError +
    ERR99999，Traceback 走 stderr、错误行走 stdout——golden.out 两流都捞
    到过），外壳退出码 0，收尾总结行 "Inference tasks completed" 照打——
    plan 冻结的 accuracy_regex 若取了那条总结行，双判据被同一个两态都打
    的标记击穿。退出码与 regex 说的都是外壳的，签名说的是结论的：三态
    并存时听签名的。须对不带 regex 的判据同样生效（退出码判据同骗）。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import (
        ERROR_CONTRACT,
        ExecutorDeps,
    )
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=RegexBenchScripts(
            stdout="[ERROR] ERR99999 UNKNOWN applicaiton exception\n"
            "Inference tasks completed\n",
            stderr="AISBenchRuntimeError: [TINFER-RUNTIME-001] warmup failed.\n"
            "ClientConnectorError: Cannot connect to host 127.0.0.1:8003\n",
        ),
        http_post=lambda url, timeout: 200,
    )
    task = Task(
        task_id="t",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "command": ["python", "gen_aisbench_cmd.py"],
            "accuracy_regex": "Inference tasks completed",
        },
    )
    result = op_exec.accuracy(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    assert result.error_class == ERROR_CONTRACT
    assert "失败签名" in (result.error or "")
    # 失败行同样留证据（run A 教训：死文案排障只能靠猜）——输出尾与判据
    # 原文进 metrics 与 rounds/<i>/accuracy.invalid.json，路径进拒文
    assert result.metrics["accuracy_invalid_reason"] == "fail_signature"
    assert result.metrics["evidence_path"].endswith("accuracy.invalid.json")
    assert result.metrics["evidence_path"] in (result.error or "")
    # 不落精度结论：测都没测成，一份 pass 字段都没资格写
    assert not (run_dir / "round-1" / "tuning" / OP / "rounds" / "1" / "accuracy.json").exists()


def test_accuracy_fail_signature_guards_the_exit_code_verdict_too(tmp_path):
    """没给读法的精度命令同样被签名拦下——退出码判据对空转外壳同骗。"""
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import (
        ERROR_CONTRACT,
        ExecutorDeps,
    )
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=RegexBenchScripts(
            stderr="AISBenchRuntimeError: warmup failed. Exit task\n"
            "Inference tasks completed\n",
        ),
        http_post=lambda url, timeout: 200,
    )
    task = Task(
        task_id="t",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "command": ["python", "gen_aisbench_cmd.py"],
        },
    )
    result = op_exec.accuracy(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    assert result.error_class == ERROR_CONTRACT
    assert not (run_dir / "round-1" / "tuning" / OP / "rounds" / "1" / "accuracy.json").exists()


def test_accuracy_without_regex_keeps_the_exit_code_verdict(tmp_path):
    """没给读法的精度命令维持退出码判据——工程测试集形态（pytest 汇总行自证）。

    控制面静态分不出命令打不打服务（0.5B 线 pytest 不打、27B 线 aisbench 打），
    故读法可选；两类结论靠 ``verdict_basis`` 在档案里可辨。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=RegexBenchScripts("3 passed in 0.5s\n"),
        http_post=lambda url, timeout: 200,
    )
    task = Task(
        task_id="t",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "command": ["pytest", "tests/test_bincount.py"],
        },
    )
    result = op_exec.accuracy(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    assert result.metrics["accuracy_pass"] is True
    assert result.metrics["verdict_basis"] == "exit_code"


class ExitingBenchScripts(RegexBenchScripts):
    """``RegexBenchScripts`` 的可变退出码变体——套件自爆用例只差这一格。"""

    def __init__(self, returncode: int, stderr: str = "") -> None:
        super().__init__(stderr=stderr)
        self.returncode = returncode

    def _executor(self, command, *, cwd, env, timeout):
        return self.returncode, self.stdout, self.stderr


def test_a_declared_suite_error_code_is_an_unmeasured_run_not_a_verdict(tmp_path):
    """撞 plan 声明的套件错误码 → 测试没跑成：failed 不落精度结论。

    真机 1.95 r27 定案形态：apply_penalties 套件首跑第一用例即自爆
    （ref_chain 侧 torch.where 广播错，151936 vs 8），退出码 3——该套件
    约定的「套件自身错误」（1=异常、2=断言失败、3=套件错误，pytest 另
    一套）。旧口径把它记成 ``accuracy_pass=false`` 照走 ACCURACY_FAIL_
    RETRY：烧 edit_round、逼换机制，而九用例零跑成、机制从未被测过。
    撞码判任务失败（ERROR_ENVIRONMENT——套件的 bug 不是提案的错，与
    resolve_edit_tree 同位），白烧由既有失败计数兜住（连败即 blocked）。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import (
        ERROR_ENVIRONMENT,
        ExecutorDeps,
    )
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=ExitingBenchScripts(
            3,
            stderr=(
                "Traceback (most recent call last):\n"
                "RuntimeError: The size of tensor a (151936) must match the size"
                " of tensor b (8) at non-singleton dimension 1\n"
            ),
        ),
        http_post=lambda url, timeout: 200,
    )
    task = Task(
        task_id="t",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "command": ["python", "accuracy_apply_penalties.py"],
            "accuracy_suite_error_codes": [3],
        },
    )
    result = op_exec.accuracy(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    assert result.error_class == ERROR_ENVIRONMENT
    assert "套件自身错误" in (result.error or "")
    assert "重派" in (result.error or "")  # 说破修套件后的出路
    # 失败行同样留证据：输出尾与判据原文进 metrics 与留档件，路径进拒文
    assert result.metrics["accuracy_invalid_reason"] == "suite_self_error"
    assert result.metrics["evidence_path"].endswith("accuracy.invalid.json")
    assert result.metrics["evidence_path"] in (result.error or "")
    # 不落精度结论：测都没测成，一份 pass 字段都没资格写
    assert not (
        run_dir / "round-1" / "tuning" / OP / "rounds" / "1" / "accuracy.json"
    ).exists()


def test_an_undeclared_exit_code_stays_a_business_verdict(tmp_path):
    """同一退出码未声明时维持旧口径——宁可把自爆记成未通过被人看见。

    退出码语义只有套件作者知道：不声明时 3 就只是「命令以 3 退出」，按
    退出码判据收账（pass=false 落盘，verdict_basis 可辨），agent 在档案
    里看得见失败、还有机会补声明。反过来若控制面擅自猜「非零即套件错」，
    真跑出来的未通过会被吞成「测量无效」，门禁永远过不去且无人知道为什么
    ——吞真比记假更糟（记假至少还在档案里）。
    """
    import json as _json

    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=ExitingBenchScripts(3, stderr="RuntimeError: broadcast fail\n"),
        http_post=lambda url, timeout: 200,
    )
    task = Task(
        task_id="t",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "command": ["python", "accuracy_apply_penalties.py"],
        },
    )
    result = op_exec.accuracy(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    assert result.metrics["accuracy_pass"] is False
    assert result.metrics["verdict_basis"] == "exit_code"
    payload = _json.loads(
        (
            run_dir / "round-1" / "tuning" / OP / "rounds" / "1" / "accuracy.json"
        ).read_text(encoding="utf-8")
    )
    assert payload["pass"] is False
    assert payload["exit_code"] == 3


def test_accuracy_refuses_a_command_pinned_outside_the_run_cards(tmp_path):
    """精度命令把卡钉在 run 分配之外时拦下，不照跑也不改写。

    真机 plan 带的精度命令钉了卡 2（那张卡上有别人 18.6GB 的常驻服务），而本
    run 的 bench 走配置解析的卡 4。照跑挤的是别人的任务；静默改写把分歧藏
    起来，下一次提案还会带。拦下并说清：去掉前缀，卡由控制面注入。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    scripts = RecordingBenchScripts()
    deps = ExecutorDeps(
        run_dir=run_dir, scripts=scripts, http_post=lambda url, timeout: 200
    )
    task = Task(
        task_id="t",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "npu_devices": "4",
            "command": "ASCEND_RT_VISIBLE_DEVICES=2 /usr/local/bin/python3 acc.py",
        },
    )
    result = op_exec.accuracy(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    assert "ASCEND_RT_VISIBLE_DEVICES" in (result.error or "")
    assert "4" in (result.error or "")  # 说清本 run 分到的是哪张卡
    assert scripts.argv == [], "分配外的卡钉必须拦在执行之前"


def test_a_card_pin_within_the_allocation_runs(tmp_path):
    """钉在分配之内（多卡 run 里选一张）不拦——那是提案在范围内的选择。"""
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    scripts = RecordingBenchScripts()
    deps = ExecutorDeps(
        run_dir=run_dir, scripts=scripts, http_post=lambda url, timeout: 200
    )
    command = "ASCEND_RT_VISIBLE_DEVICES=2 /usr/local/bin/python3 acc.py"
    task = Task(
        task_id="t",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "npu_devices": "2,4",
            "command": command,
        },
    )
    result = op_exec.accuracy(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    assert scripts.argv == [["bash", "-c", command]]


def test_a_relative_work_dir_resolves_against_the_run_dir(tmp_path):
    """相对 work_dir 按 run 目录解析成绝对路径再进子进程。

    27B 真机 op.baseline 三连崩（r001-op.baseline-0024/25/26）的根因：
    ``plan.json`` 的 ``work_dir`` 按产物约定（``ARTIFACT_TYPES`` 同款）写相对
    run 目录（``'round-1/tuning'``），而 subprocess 的 cwd 只认绝对路径——
    相对路径被按 resume 进程的当前目录解析，``Errno 2`` 后 crash 转阻塞，
    unblock 后原样重派同参数必然再炸。归一放在消费边界（``_work_dir``）：
    相对路径约定是控制面自己定的口径，解析就是控制面的责任，不要求提案方
    改写，mid-run 的 run 不必重提案即解锁。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "round-1" / "tuning").mkdir(parents=True)
    scripts = CwdRecordingBenchScripts()
    deps = ExecutorDeps(run_dir=run_dir, scripts=scripts)
    task = Task(
        task_id="t",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "command": "pytest -q",
            # plan 的 work_dir 原话：相对 run 目录的产物路径
            "cwd": "round-1/tuning",
        },
    )
    result = op_exec.accuracy(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    assert scripts.cwds == [str(run_dir / "round-1" / "tuning")]


def test_a_missing_work_dir_fails_as_contract_not_a_crash(tmp_path):
    """归一后的目录不存在：契约失败并说清，拦在子进程之前，不当 crash。

    crash 类失败要重试三次才转阻塞，而路径错误不是重试可恢复的——27B 那次
    三连崩之后即 blocked↔unblock 死循环（unblock 后原样重派再炸）。契约失败
    一次到位、错误里带解析后的路径与原文，agent 与运维都能据以修正。
    """
    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    scripts = CwdRecordingBenchScripts()
    deps = ExecutorDeps(run_dir=run_dir, scripts=scripts)
    task = Task(
        task_id="t",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "command": "pytest -q",
            "cwd": "round-1/nothere",
        },
    )
    result = op_exec.accuracy(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    assert result.error_class == ERROR_CONTRACT
    assert "工作目录不存在" in (result.error or "")
    assert "round-1/nothere" in (result.error or "")
    assert scripts.cwds == [], "目录不存在必须拦在子进程之前"


def test_a_missing_absolute_work_dir_fails_as_contract_not_a_crash(tmp_path):
    """绝对路径的 cwd 不存在：同款契约失败——27B 0032-0038 五连败的形态。

    此前绝对路径原样交还、「由子进程自己的报错说话」：FileNotFoundError 落
    进派发层 crash 兜转，三条路全死（不走 op_plan_refused、进不了量具连败
    账、kind 桶烧三笔熔断停泊），resume 只重演「起服五分钟＋同参秒败」。
    现在消费边界与相对路径同责——有人话可读、agent 可自纠、一次到位。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import (
        ERROR_CONTRACT,
        ExecutorDeps,
    )
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    scripts = CwdRecordingBenchScripts()
    deps = ExecutorDeps(run_dir=run_dir, scripts=scripts)
    absent = str(run_dir / "cann-ops-nn")
    task = Task(
        task_id="t",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "command": "pytest -q",
            "cwd": absent,
        },
    )
    result = op_exec.accuracy(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    assert result.error_class == ERROR_CONTRACT
    assert "工作目录不存在" in (result.error or "")
    assert absent in (result.error or "")
    assert scripts.cwds == [], "目录不存在必须拦在子进程之前"

    # POSIX 形态（运行目标是 Linux；Windows 开发机上 Path('/work/…')
    # .is_absolute() 为假——归一器靠 startswith("/") 认它）同样拦下：
    # 此前它被当「调用方自陈的机器事实」原样放行、由子进程自己的报错说话，
    # 27B 五连败证伪的正是这条放行
    posix_scripts = CwdRecordingBenchScripts()
    posix_deps = ExecutorDeps(run_dir=run_dir, scripts=posix_scripts)
    posix_task = Task(
        task_id="t2",
        kind="op.accuracy",
        params={
            "op": OP,
            "round_no": 1,
            "edit_round": 1,
            "command": "pytest -q",
            "cwd": "/work/fictional",
        },
    )
    posix_result = op_exec.accuracy(
        RunnerContext(task=posix_task, run_dir=run_dir), posix_deps
    )
    assert posix_result.ok is False
    assert posix_result.error_class == ERROR_CONTRACT
    assert "工作目录不存在" in (posix_result.error or "")
    assert posix_scripts.cwds == []


def test_baseline_a_missing_absolute_work_dir_fails_with_its_own_direction(tmp_path):
    """baseline 的测量路径同款：绝对 cwd 不存在→契约失败，文案直出自带指路。

    此前这类失败会拼上「核对基准命令输出与读法（timing_regex…）」的尾巴
    ——对目录不存在是错向：读法还没轮到读。现在按 note 前缀识别直出，
    工作目录的指路独占。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import (
        ERROR_CONTRACT,
        ExecutorDeps,
    )
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "round-1" / "tuning").mkdir(parents=True)
    scripts = CwdRecordingBenchScripts()
    deps = ExecutorDeps(run_dir=run_dir, scripts=scripts)
    absent = str(run_dir / "cann-ops-nn")
    task = Task(
        task_id="t",
        kind="op.baseline",
        params={
            "op": OP,
            "round_no": 1,
            "shapes_topn": [["8,157", "int64"]],
            "soc": "a2",
            "benchmark_command": ["python", "bench.py"],
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
            "cwd": absent,
        },
    )
    result = op_exec.baseline(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    assert result.error_class == ERROR_CONTRACT
    assert "工作目录不存在" in (result.error or "")
    assert absent in (result.error or "")
    assert "timing_regex" not in (result.error or ""), "读法尾巴不得再错向"
    assert scripts.cwds == []


def test_baseline_measure_runs_with_a_relative_work_dir(tmp_path):
    """op.baseline 的测量路径吃同一归一——27B 报障的现场形状。

    真机那份 plan 正是两种口径混用：产物字段（work_dir）按约定写相对 run
    目录，命令写给机器执行用绝对路径（``bash /data1/…/bench_e2e.sh``——
    chdir 之后 bash 按绝对路径找脚本，不受 cwd 影响）。归一后测量跑得通；
    scope.json 仍记 plan 的原话（相对路径）：产物记提案说了什么，子进程拿
    控制面归一后的可执行形态——两本账各司其职。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "round-1" / "tuning").mkdir(parents=True)
    scripts = CwdRecordingBenchScripts()
    deps = ExecutorDeps(run_dir=run_dir, scripts=scripts)
    task = Task(
        task_id="t",
        kind="op.baseline",
        params={
            "op": OP,
            "round_no": 1,
            "shapes_topn": [["8,157", "int64"]],
            "soc": "a2",
            "benchmark_command": ["python", "bench.py"],
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
            "cwd": "round-1/tuning",
        },
    )
    result = op_exec.baseline(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    assert scripts.cwds == [str(run_dir / "round-1" / "tuning")]
    scope = json.loads(
        (run_dir / "round-1" / "tuning" / OP / "scope.json").read_text(
            encoding="utf-8"
        )
    )
    assert scope["cwd"] == "round-1/tuning", "scope 记 plan 原话，不记归一形态"


def test_a_benchmark_pinned_outside_the_run_cards_is_refused(tmp_path):
    """基准命令同款卡钉门——计时跑在别人的卡上，挤别人之外数字也不可信。"""
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    scripts = RecordingBenchScripts()
    deps = ExecutorDeps(
        run_dir=run_dir, scripts=scripts, http_post=lambda url, timeout: 200
    )
    task = Task(
        task_id="t",
        kind="op.baseline",
        params={
            "op": OP,
            "round_no": 1,
            "shapes_topn": [["8,157", "int64"]],
            "soc": "a2",
            "npu_devices": "4",
            "benchmark_command": (
                "ASCEND_RT_VISIBLE_DEVICES=2 /usr/local/bin/python3 bench.py"
            ),
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
        },
    )
    result = op_exec.baseline(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    assert "ASCEND_RT_VISIBLE_DEVICES" in (result.error or "")
    assert scripts.argv == [], "分配外的卡钉必须拦在执行之前"


def test_a_collection_command_pinned_outside_the_run_cards_is_refused(tmp_path):
    """字典形态的采集命令同款卡钉门——env 前缀同样会盖掉 run 的分配卡。"""
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    scripts = RecordingBenchScripts()
    deps = ExecutorDeps(
        run_dir=run_dir, scripts=scripts, http_post=lambda url, timeout: 200
    )
    task = Task(
        task_id="t",
        kind="op.msopprof",
        params={
            "op": OP,
            "round_no": 1,
            "npu_devices": "4",
            "args": {
                "command": (
                    "ASCEND_RT_VISIBLE_DEVICES=2 msprof op --output /tmp/x"
                    " --kernel-name demo"
                ),
                "说明": "真机提案的字典形态：说明键 + 一条整串命令行",
            },
        },
    )
    result = op_exec.msopprof(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok is False
    assert "ASCEND_RT_VISIBLE_DEVICES" in (result.error or "")
    assert scripts.argv == [], "分配外的卡钉必须拦在执行之前"


# ------------------------------------------------- 基线量前验树（脏树不量）


class GitAnsweringScripts(RecordingBenchScripts):
    """按 git 子命令回放的假件：``porcelain`` 控制 status 看到什么。

    回放成一棵主工作树（两个 git-dir 问询同指 ``<tree>/.git``）；import 探测
    解释器的命令回一个落在树内的模块路径，其余非 git 命令走假件缺省（成功 +
    一行可读耗时）。
    """

    def __init__(self, tree: Path, *, porcelain: str = "") -> None:
        super().__init__()
        self.tree = tree
        self.porcelain = porcelain

    def _executor(self, command, *, cwd, env, timeout):
        if command[:1] == ["git"]:
            args = command[3:]  # git -C <tree> 之后
            if "--is-inside-work-tree" in args:
                return 0, "true\n", ""
            if "--show-toplevel" in args:
                return 0, f"{self.tree}\n", ""
            if "rev-parse" in args:
                return 0, f"{self.tree}/.git\n", ""
            if "status" in args:
                return 0, self.porcelain, ""
            return 0, "", ""
        if command[:1] == ["/opt/fake/python"]:
            return 0, f"{self.tree}/vllm_ascend/__init__.py\n", ""
        return super()._executor(command, cwd=cwd, env=env, timeout=timeout)


def _dirty_tree_run(tmp_path, *, porcelain: str):
    """出：接好 git 回放假件的 op.baseline 执行结果、脚本假件与 run 目录。"""
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    tree = tmp_path / "repo"
    tree.mkdir()
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "baseline").mkdir()
    (run_dir / "baseline" / "resolved.json").write_text(
        json.dumps(
            {"vllm_ascend_root": str(tree), "torch_npu_python": "/opt/fake/python"}
        ),
        encoding="utf-8",
    )
    scripts = GitAnsweringScripts(tree, porcelain=porcelain)
    deps = ExecutorDeps(
        run_dir=run_dir, scripts=scripts, http_post=lambda url, timeout: 200
    )
    task = Task(
        task_id="t",
        kind="op.baseline",
        params={
            "op": OP,
            "round_no": 1,
            "shapes_topn": [["8,157", "int64"]],
            "soc": "a2",
            "benchmark_command": ["python", "bench.py"],
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
            "cwd": str(tree),
        },
    )
    return (
        op_exec.baseline(RunnerContext(task=task, run_dir=run_dir), deps),
        scripts,
        run_dir,
    )


class TwoTreeGitScripts(GitAnsweringScripts):
    """双树版 git 假件：按 ``-C`` 的目录分派主树与上游仓两套答案。

    editable_trees 验的树不止主树一棵，git 答案须随问的那棵走——否则上游树
    会拿到主树的状态，双树口径就验不出来。
    """

    def __init__(
        self, main: Path, upstream: Path, *, main_porcelain: str, upstream_porcelain: str
    ) -> None:
        super().__init__(main, porcelain=main_porcelain)
        self.upstream = upstream
        self.upstream_porcelain = upstream_porcelain

    def _executor(self, command, *, cwd, env, timeout):
        if command[:2] == ["git", "-C"] and len(command) > 2:
            try:
                asked = Path(str(command[2])).resolve()
            except OSError:
                asked = None
            if asked is not None and asked == Path(self.upstream).resolve():
                args = command[3:]
                if "--is-inside-work-tree" in args:
                    return 0, "true\n", ""
                if "--show-toplevel" in args:
                    return 0, f"{self.upstream}\n", ""
                if "rev-parse" in args:
                    return 0, f"{self.upstream}/.git\n", ""
                if "status" in args:
                    return 0, self.upstream_porcelain, ""
                return 0, "", ""
        return super()._executor(command, cwd=cwd, env=env, timeout=timeout)


def _two_tree_baseline_run(tmp_path, *, main_porcelain: str, upstream_porcelain: str):
    """出：接双树 git 假件的 op.baseline 执行结果、脚本假件与 run 目录。

    resolved.json 同时配主树与上游仓（``vllm_root``）——没配它时上游树根本
    不进验树清单，那是另一条用例的事。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    main = tmp_path / "main"
    main.mkdir()
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "baseline").mkdir()
    (run_dir / "baseline" / "resolved.json").write_text(
        json.dumps(
            {
                "vllm_ascend_root": str(main),
                "vllm_root": str(upstream),
                "torch_npu_python": "/opt/fake/python",
            }
        ),
        encoding="utf-8",
    )
    scripts = TwoTreeGitScripts(
        main, upstream, main_porcelain=main_porcelain, upstream_porcelain=upstream_porcelain
    )
    deps = ExecutorDeps(
        run_dir=run_dir, scripts=scripts, http_post=lambda url, timeout: 200
    )
    task = Task(
        task_id="t",
        kind="op.baseline",
        params={
            "op": OP,
            "round_no": 1,
            "shapes_topn": [["8,157", "int64"]],
            "soc": "a2",
            "benchmark_command": ["python", "bench.py"],
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
            "cwd": str(main),
        },
    )
    return (
        op_exec.baseline(RunnerContext(task=task, run_dir=run_dir), deps),
        scripts,
        run_dir,
    )


def test_a_baseline_refuses_to_measure_a_dirty_tree(tmp_path):
    """基线量的是未改动的实现——树上有已跟踪改动时拦下，不量出一把假尺。

    这颗雷在拨回链路上会自动复发：重提 plan 换口径 → 拨回重测基线，而上一轮
    的 edit 还在树上——edited vs edited，delta≈0，真能收的优化被判死（真机
    a15 即如此）。拨回时控制面会先按 patch 记录回退；这里拦的是回退没做成
    或现场另有来历的情形，故判 environment：重提救不了，须先把树收拾干净。
    """
    result, scripts, _ = _dirty_tree_run(
        tmp_path, porcelain=" M vllm_ascend/core.py\n M vllm_ascend/ops/x.py\n"
    )
    assert result.ok is False
    assert result.error_class == "environment"
    assert "已跟踪改动" in (result.error or "")
    assert scripts.argv == [], "脏树上不得开跑基准命令"
    # 拒收章（#57）：environment 类门拒绝此前只留文案，进不了任何窗——agent 环
    # 结构性不可达。章随失败行落 metrics，``om.gate_failure_state`` 读它开窗
    assert result.metrics["dirty_tree"] == str(tmp_path / "repo")
    assert result.metrics["dirty_modified"] == [
        "vllm_ascend/core.py",
        "vllm_ascend/ops/x.py",
    ]


def test_a_baseline_refuses_when_only_the_upstream_tree_is_dirty(tmp_path):
    """主树干净而上游 vllm 仓（``vllm_root``）有改动——同样拦，不量出一把假尺。

    编辑落上游时主树必然干净（真机 r25：kernel 真身在上游仓）：只验主树会把
    带改动的实现当基线量，之后每个优化都被判成无收益——比 op.edit 被误拦
    更隐蔽，静默假阴性没有任何门禁会觉得异常。
    """
    result, scripts, _ = _two_tree_baseline_run(
        tmp_path, main_porcelain="", upstream_porcelain=" M vllm/v1/worker/block_table.py\n"
    )
    assert result.ok is False
    assert result.error_class == "environment"
    assert "已跟踪改动" in (result.error or "")
    assert "block_table" in (result.error or "")
    assert scripts.argv == [], "上游树脏时同样不得开跑基准命令"
    # 章记的是拒收发生时验脏的那棵树（#57）——窗的实盘复核以此对树比对
    assert result.metrics["dirty_tree"] == str(tmp_path / "upstream")
    assert result.metrics["dirty_modified"] == ["vllm/v1/worker/block_table.py"]


def test_a_baseline_measures_when_both_trees_are_clean(tmp_path):
    """双树都干净时照测——配了 ``vllm_root`` 不收紧放行条件。"""
    result, scripts, _ = _two_tree_baseline_run(
        tmp_path, main_porcelain="", upstream_porcelain=""
    )
    assert result.ok, result.error
    assert scripts.argv, "双树干净时基准命令应该跑"


def test_a_baseline_measures_a_clean_tree(tmp_path):
    """树干净时照测——这个门的职责只是拦"量脏树"，不是拦测量。"""
    result, scripts, _ = _dirty_tree_run(tmp_path, porcelain="")
    assert result.ok, result.error
    assert scripts.argv, "干净树上基准命令应该跑"


def test_untracked_files_alone_do_not_block_the_baseline(tmp_path):
    """未跟踪文件不拦——与 ``revert_tree`` 对主工作树的纪律一致：不属于本轮的
    不碰、也不替现场做主。真拦的是已跟踪改动（那才是会被 import 到的编辑）。"""
    result, _, _ = _dirty_tree_run(tmp_path, porcelain="?? stray.log\n")
    assert result.ok, result.error


def _baseline_with(tmp_path: Path, name: str, **extra):
    """出：跑一次 op.baseline 的结果与 run 目录。``extra`` 并进任务参数。"""
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / name
    (run_dir / "state").mkdir(parents=True)
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=RecordingBenchScripts(),
        http_post=lambda url, timeout: 200,
    )
    task = Task(
        task_id="t",
        kind="op.baseline",
        params={
            "op": OP,
            "round_no": 1,
            "shapes_topn": [["8,157", "int64"]],
            "soc": "a2",
            "benchmark_command": ["python", "bench.py"],
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
            **extra,
        },
    )
    return (
        op_exec.baseline(RunnerContext(task=task, run_dir=run_dir), deps),
        run_dir,
    )


def test_baseline_freezes_the_direction_into_the_scope(tmp_path):
    """方向冻进 scope：缺省 lower（耗时类是常态），显式 higher 原样落盘。

    后续每一步（收益计算、停止准则、对比报告）的方向都从 scope 读回——它不落
    盘，整场就都按缺省判。
    """
    result, run_dir = _baseline_with(tmp_path, "default")
    assert result.ok, result.error
    scope = json.loads(
        (run_dir / "round-1" / "tuning" / OP / "scope.json").read_text(
            encoding="utf-8"
        )
    )
    assert scope["timing_direction"] == "lower"

    result, run_dir = _baseline_with(tmp_path, "higher", timing_direction="higher")
    assert result.ok, result.error
    scope = json.loads(
        (run_dir / "round-1" / "tuning" / OP / "scope.json").read_text(
            encoding="utf-8"
        )
    )
    assert scope["timing_direction"] == "higher"


def test_baseline_refuses_a_direction_outside_the_vocab(tmp_path):
    """词表外的方向在基线执行器再拦一次——防不经提案的其他派发路径。"""
    result, run_dir = _baseline_with(tmp_path, "bad", timing_direction="up")
    assert result.ok is False
    assert "timing_direction 只认" in (result.error or "")
    assert not (run_dir / "round-1" / "tuning" / OP / "scope.json").exists()


def test_read_timing_accepts_a_pretty_json_document():
    """完整 JSON 文档（多行 pretty）也能读出耗时字段——第四次阻塞的形状。

    真机上 parse_aisbench_result.py 落的是 indent=2 的 pretty JSON，基准命令把
    它 cat 到 stdout：字段在、值在，但没有一行是完整 JSON 文档，逐行扫描读不到
    （"cat 出来必须是单行"是一条只存在于消费方的隐含契约）。兜底按完整文档
    解析——不是猜数，仍只认按名字取到的数值字段；文档前后的杂音不碍事。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec

    output = (
        "progress: 12/48\n"
        "progress: 48/48\n"
        + json.dumps(
            {"output_throughput": 254.5035, "failed_requests": 0}, indent=2
        )
        + "\n[perf] normalized\n"
    )
    value, note = op_exec._read_timing(  # noqa: SLF001 - 单测直入纯函数
        output, {"timing_json_field": "output_throughput"}
    )
    assert value == 254.5035
    assert "JSON 文档" in note


def test_read_timing_json_fallback_takes_the_later_document():
    """兜底与逐行扫描同一语义：靠后的数据先赢。"""
    from msagent.tuner_orchestrator.executors import operator as op_exec

    first = json.dumps({"output_throughput": 100.0}, indent=2)
    second = json.dumps({"output_throughput": 200.0}, indent=2)
    value, _ = op_exec._read_timing(  # noqa: SLF001 - 单测直入纯函数
        f"{first}\n{second}\n", {"timing_json_field": "output_throughput"}
    )
    assert value == 200.0


def test_read_timing_refuses_a_non_numeric_field():
    """字段值不是数值就读不到——不把字符串里的数字抠出来当耗时。"""
    from msagent.tuner_orchestrator.executors import operator as op_exec

    output = json.dumps({"output_throughput": "254.5035"}, indent=2)
    value, note = op_exec._read_timing(  # noqa: SLF001 - 单测直入纯函数
        output, {"timing_json_field": "output_throughput"}
    )
    assert value is None
    assert "没有含字段" in note


def test_locate_requires_the_source_of_the_shapes(tmp_path):
    """给了 shape/dtype 就要说它们从哪读出来的。

    **真机验出的那一类：值看着合理而它是错的，且不报错。** agent 给的 dtype 是
    ``bfloat16``，而那个算子是整数计数（输入 token id、输出计数）——上一轮另一个
    agent 去读了源码确认是 INT32，这一轮没读。

    这组 shape/dtype 要同时喂给基线、采集与精度三处，所以写错时**三处一起错**，
    而且错得一致不会有任何一步报错（与"禁止 smoke shape 替代"同一条理由）。
    """
    from msagent.tuner_orchestrator.executors import proposal

    run_dir, deps = attribution_run(tmp_path)
    run_proposal(
        proposal.analyze,
        run_dir,
        deps,
        {
            **JUDGMENT,
            "scope": "x",
            "non_operator": False,
            "candidates": [{"op": OP, "source": "vllm-ascend", "score_pct": 13.3}],
        },
    )
    refused = run_proposal(
        proposal.locate,
        run_dir,
        deps,
        {"op": OP, "source_path": "/src/x.py", "shapes_topn": [["8,157", "bfloat16"]]},
    )
    assert refused.ok is False and "shapes_source" in (refused.error or "")

    ok = run_proposal(
        proposal.locate,
        run_dir,
        deps,
        {
            "op": OP,
            "source_path": "/src/x.py",
            "shapes_topn": [["8,157", "int64"]],
            "shapes_source": "kernel_details.csv；dtype 由 bincount.py:110 确认",
        },
    )
    assert ok.ok, ok.error
    pool = json.loads(
        (run_dir / "round-1" / "hotspots.json").read_text(encoding="utf-8")
    )
    # 来源随候选池保留：事后要能回答"这组 shape 是哪来的"
    assert "bincount.py:110" in pool["candidates"][0]["shapes_source"]


# ------------------------------------------------- 结论类产物的纪元章
#
# 完成记录与产物脱钩的死锁（b24d4d3 真机）修在派发门与转移门两处，键控章由
# 执行器落盘：critic 盖编辑轮次（stop_eval 随派发退役，章与消费一并撤）。


    # 派发方已退役（④）而执行器保留——历史 run 的任务回放是活机制
    # （actions.py 条目注释），盖章行为照旧被钉：

def test_stop_eval_stamps_the_state_it_judged(tmp_path):
    """verdict 落盘时盖上 state_sha256 与 edit_round——freeze 按它对账。"""
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.phases import op_machine as om
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    tuning = run_dir / "round-1" / "tuning" / OP
    tuning.mkdir(parents=True)
    scripts = RecordingBenchScripts()
    scripts.behaviors["stop_condition_eval.py"] = lambda args, output_path: (
        json.dump({"action": "continue", "reason": "带内"}, Path(output_path).open("w")),
        (0, "", ""),
    )[1]
    deps = ExecutorDeps(run_dir=run_dir, scripts=scripts)
    state = {"rounds": [{"round": 1, "delta_pct": -3.1}]}
    task = Task(
        task_id="t",
        kind="op.stop_eval",
        params={"op": OP, "state": state, "edit_round": 2},
    )

    result = op_exec.stop_eval(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    verdict = json.loads((tuning / "stop_verdict.json").read_text(encoding="utf-8"))
    assert verdict["action"] == "continue"  # 脚本结论原样保留
    assert verdict["state_sha256"] == om.state_digest(state)
    assert verdict["edit_round"] == 2


def test_stop_eval_materializes_run_level_stop_conditions(tmp_path):
    """run 级 stop_conditions 物化成配置文件走 --config；不传则一个字都不加。

    采信开关由人按 run 决定（handlers 从 context.params 透传到这里），默认值
    就是"仅记录"——不在这里替人开任何开关。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    tuning = run_dir / "round-1" / "tuning" / OP
    tuning.mkdir(parents=True)
    seen: list[list[str]] = []

    def fake_stop_eval(args, output_path):
        seen.append(list(args))
        json.dump({"action": "continue", "reason": "带内"}, Path(output_path).open("w"))
        return 0, "", ""

    scripts = RecordingBenchScripts()
    scripts.behaviors["stop_condition_eval.py"] = fake_stop_eval
    deps = ExecutorDeps(run_dir=run_dir, scripts=scripts)
    state = {"rounds": [{"round": 1, "delta_pct": -3.1}]}

    # 不给 run 级配置：argv 里不得出现 --config（默认仅记录）
    task = Task(task_id="t1", kind="op.stop_eval", params={"op": OP, "state": state})
    assert op_exec.stop_eval(RunnerContext(task=task, run_dir=run_dir), deps).ok
    assert "--config" not in seen[0]

    # 给了：物化成 tuning/<op>/stop_config.json 并接 --config（脚本与默认值深合并）
    task = Task(
        task_id="t2",
        kind="op.stop_eval",
        params={
            "op": OP,
            "state": state,
            "stop_conditions": {"hardware_limit_evidence": True},
        },
    )
    assert op_exec.stop_eval(RunnerContext(task=task, run_dir=run_dir), deps).ok
    config_flag = seen[1].index("--config")
    assert seen[1][config_flag + 1] == str(tuning / "stop_config.json")
    assert json.loads(
        (tuning / "stop_config.json").read_text(encoding="utf-8")
    ) == {"stop_conditions": {"hardware_limit_evidence": True}}


def test_critic_stamps_its_edit_round(tmp_path):
    """critic verdict 落盘时盖上 edit_round——翻轮后旧 verdict 不顶 OT-8。"""
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    tuning = run_dir / "round-1" / "tuning" / OP
    tuning.mkdir(parents=True)
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=RecordingBenchScripts(),
        critic=lambda evidence, timeout: {"verdict": "approve", "rationale": "收益真实"},
    )
    task = Task(
        task_id="t",
        kind="op.critic",
        params={"op": OP, "edit_round": 3},
    )

    result = op_exec.critic(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    verdict = json.loads((tuning / "critic.json").read_text(encoding="utf-8"))
    assert verdict["verdict"] == "approve"
    assert verdict["edit_round"] == 3


def test_critic_gets_the_patch_diff_of_the_reviewed_round(tmp_path):
    """默认证据包带当前编辑轮的 patch diff——单变量归因的验材。

    真机 1.95 round 2 的 critic 三缺之首：评审指导要求验「改动是否单变量、
    范围与机制是否一致」，但默认证据包只有 comparison.md 与 bound.json——
    审查者想验也没料，只能按「证据缺失」拒，+8.299% 唯一过线真收益被烧。
    三缺里两缺是控制面没给料，不是调优者没交。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    tuning = run_dir / "round-1" / "tuning" / OP
    (tuning / "rounds" / "3").mkdir(parents=True)
    (tuning / "comparison.md").write_text("# delta\n", encoding="utf-8")
    (tuning / "rounds" / "3" / "patch.diff").write_text("+ one line\n", encoding="utf-8")

    captured: dict = {}

    def reviewer(evidence, timeout):
        captured["evidence"] = list(evidence)
        return {"verdict": "approve", "rationale": "单变量成立"}

    deps = ExecutorDeps(run_dir=run_dir, scripts=RecordingBenchScripts(), critic=reviewer)
    task = Task(
        task_id="t",
        kind="op.critic",
        params={"op": OP, "edit_round": 3},
    )
    result = op_exec.critic(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    # patch 在证据包里且在最前（先看改了什么，再看对比结论），判的是第 3 轮
    assert captured["evidence"][0] == str(tuning / "rounds" / "3" / "patch.diff")
    assert str(tuning / "comparison.md") in captured["evidence"]
    # 无 patch 的旧形态（文件不在）保持原两组件，不因缺这一份而整个拒收
    (tuning / "rounds" / "3" / "patch.diff").unlink()
    result = op_exec.critic(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    assert captured["evidence"] == [str(tuning / "comparison.md")]


# ------------------------------------------------- 停止准则的判读文案


def test_goal_reached_detail_states_the_direction(tmp_path):
    """达标判读必须带方向与 speedup（真机 #28a）。

    真机 round 1 的 verdict detail 是"最近一轮 delta 6.377%（达标线 5.0%）"——
    没有方向、没有绝对读数，-6.4% 的劣化在 agent 眼里与"6.377% 的变化量"无法
    区分，它原样重提了同一份改动。直跑随包分发的脚本钉住新文案。
    """
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[3]
    script = (
        repo
        / "skills"
        / "operator"
        / "ops-performance-tuning"
        / "scripts"
        / "stop_condition_eval.py"
    )
    if not script.is_file():
        import pytest

        pytest.skip(f"脚本不在预期位置：{script}")

    # 真机 round 1 的实测形态：250.053 → 266.0µs，劣化 6.377%
    state = {
        "operator": "demo",
        "goal": {
            "metric": "kernel_avg_us",
            "direction": "lower",
            "goal_pct": None,
            "noise_band_pct": 5.0,
        },
        "rounds": [
            {
                "round": 1,
                "mechanism": "SEQ_BLOCK 256→32",
                "precision": "pass",
                "delta_pct": 6.377,
                "in_noise": False,
                "after_us": 266.0,
                "speedup_pct": -6.377,
            }
        ],
        "candidates": {"remaining": ["别的机制"], "exhausted": []},
        "hardware_limit_evidence": None,
        "budget": {"max_rounds": 8, "deadline": None},
    }
    state_path = tmp_path / "state.json"
    verdict_path = tmp_path / "verdict.json"
    state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), "--state", str(state_path), "--output", str(verdict_path)],
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    goal = next(h for h in verdict["rule_hits"] if h["rule"] == "goal_reached")
    assert goal["hit"] is False  # 劣化不达标
    assert "数值变小才是改善" in goal["detail"]
    assert "≤ -5.0%" in goal["detail"]
    assert "speedup -6.377%" in goal["detail"]
    # 单轮劣化不触发"连续 N 轮无收益"（N=2），也不判停——该继续试
    assert verdict["action"] == "continue"


def test_hardware_limit_evidence_stops_only_when_the_run_enables_it(tmp_path):
    """规则④默认仅记录；run 级配置开启才据此终止——直跑随包脚本钉住。

    证据进 state、判读记原文，都不足以停：是否采信是 run 级配置的事（人决定，
    不让提案自证收手）。这条直跑钉的是"开了真停、不开真不停"。
    """
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[3]
    script = (
        repo
        / "skills"
        / "operator"
        / "ops-performance-tuning"
        / "scripts"
        / "stop_condition_eval.py"
    )
    if not script.is_file():
        import pytest

        pytest.skip(f"脚本不在预期位置：{script}")

    evidence = (
        "msopprof：aicore 利用率 95.2%、HBM 带宽占实测峰值 93%"
        "（出处 round-1/tuning/demo/msopprof.json）"
    )
    # 一轮噪声内的小幅波动：其余停止条件都不命中，判读只看规则④
    state = {
        "operator": "demo",
        "goal": {
            "metric": "kernel_avg_us",
            "direction": "lower",
            "goal_pct": None,
            "noise_band_pct": 5.0,
        },
        "rounds": [
            {
                "round": 1,
                "mechanism": "SEQ_BLOCK 256→32",
                "precision": "pass",
                "delta_pct": 0.2,
                "in_noise": True,
                "after_us": 100.2,
                "speedup_pct": -0.2,
            }
        ],
        "candidates": {"remaining": ["别的机制"], "exhausted": []},
        "hardware_limit_evidence": evidence,
        "budget": {"max_rounds": 8, "deadline": None},
    }
    state_path = tmp_path / "state.json"

    def run_script(*extra: str) -> tuple[int, dict]:
        verdict_path = tmp_path / f"verdict{len(extra)}.json"
        state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(script), "--state", str(state_path),
             "--output", str(verdict_path), *extra],
            capture_output=True,
            timeout=60,
        )
        assert proc.stderr == b"", proc.stderr
        return proc.returncode, json.loads(verdict_path.read_text(encoding="utf-8"))

    # 默认（不传 --config）：规则④不采信——证据记进 detail 但不停
    code, verdict = run_script()
    rule = next(h for h in verdict["rule_hits"] if h["rule"] == "hardware_limit_evidence")
    assert rule["hit"] is False
    assert evidence in rule["detail"]
    assert "仅记录" in rule["detail"]
    assert verdict["action"] == "continue"
    assert code == 0  # 退出码契约：0=continue

    # run 级配置开启采信：据此终止
    config_path = tmp_path / "stop_config.json"
    config_path.write_text(
        json.dumps({"stop_conditions": {"hardware_limit_evidence": True}}),
        encoding="utf-8",
    )
    code, verdict = run_script("--config", str(config_path))
    rule = next(h for h in verdict["rule_hits"] if h["rule"] == "hardware_limit_evidence")
    assert rule["hit"] is True
    assert verdict["action"] == "stop"
    assert verdict["reason"] == "存在接近硬件上限的证据——继续迭代无空间"
    assert code == 1  # 退出码契约：1=停止类


def test_stop_script_names_a_malformed_candidates_field(tmp_path):
    """candidates 形态不符时判读说破，不显示「? ?」装作数过了。

    真机 1.95 的形态：耗尽信息记在自由文本、remaining/exhausted 键形态
    不对，判读显示「剩余候选 ? 个，已证伪 ? 个」后照常 continue——档案里
    分不清是「还有候选」还是「组装错了形态」。判定维持保守（非列表不
    臆造成空——错报耗尽会直接判停，比多试一轮危险），detail 必须把形态
    不符说破，让组装方当轮就看见。
    """
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[3]
    script = (
        repo
        / "skills"
        / "operator"
        / "ops-performance-tuning"
        / "scripts"
        / "stop_condition_eval.py"
    )
    if not script.is_file():
        import pytest

        pytest.skip(f"脚本不在预期位置：{script}")

    state = {
        "operator": "demo",
        "goal": {
            "metric": "kernel_avg_us",
            "direction": "lower",
            "goal_pct": None,
            "noise_band_pct": 5.0,
        },
        "rounds": [
            {
                "round": 1,
                "mechanism": "SEQ_BLOCK 256→32",
                "precision": "pass",
                "delta_pct": 0.2,
                "in_noise": True,
                "after_us": 100.2,
                "speedup_pct": -0.2,
            }
        ],
        # 真机形态：耗尽记在自由文本，结构化键缺失
        "candidates": {"note": "机制①②已证伪；机制③越权移交人工"},
        "hardware_limit_evidence": None,
        "budget": {"max_rounds": 8, "deadline": None},
    }
    state_path = tmp_path / "state.json"
    verdict_path = tmp_path / "verdict.json"
    state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), "--state", str(state_path), "--output", str(verdict_path)],
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    rule = next(h for h in verdict["rule_hits"] if h["rule"] == "candidates_exhausted")
    # 保守判定：形态不符不算耗尽（臆造「空」比「未知」危险）
    assert rule["hit"] is False
    assert "形态不符" in rule["detail"]
    assert "remaining/exhausted 须为字符串数组" in rule["detail"]
    assert verdict["action"] == "continue"


def test_stop_script_judges_the_goal_line_by_the_explicit_target(tmp_path):
    """显式目标时达标线取目标值而非噪声带——直跑随包脚本钉住（真机账 #4）。

    同一份实测（-8.377% 改善、精度通过）：目标 8% 时达标即停；目标 20% 时
    不够线继续——两个方向都钉，防的是"接线后达标线纹丝不动"的假修复。
    """
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[3]
    script = (
        repo
        / "skills"
        / "operator"
        / "ops-performance-tuning"
        / "scripts"
        / "stop_condition_eval.py"
    )
    if not script.is_file():
        pytest.skip(f"脚本不在预期位置：{script}")

    def state_with(goal_pct):
        return {
            "operator": "demo",
            "goal": {
                "metric": "kernel_avg_us",
                "direction": "lower",
                "goal_pct": goal_pct,
                "noise_band_pct": 5.0,
            },
            "rounds": [
                {
                    "round": 1,
                    "mechanism": "SEQ_BLOCK 256→32",
                    "precision": "pass",
                    "delta_pct": -8.377,
                    "in_noise": False,
                    "after_us": 229.1,
                    "speedup_pct": 8.377,
                }
            ],
            "candidates": {"remaining": ["别的机制"], "exhausted": []},
            "hardware_limit_evidence": None,
            "budget": {"max_rounds": 8, "deadline": None},
        }

    def run(goal_pct):
        state_path = tmp_path / "state.json"
        verdict_path = tmp_path / "verdict.json"
        state_path.write_text(
            json.dumps(state_with(goal_pct), ensure_ascii=False), encoding="utf-8"
        )
        proc = subprocess.run(
            [sys.executable, str(script), "--state", str(state_path),
             "--output", str(verdict_path)],
            capture_output=True,
            timeout=60,
        )
        assert proc.stderr == b"", proc.stderr
        return proc.returncode, json.loads(verdict_path.read_text(encoding="utf-8"))

    # 目标 8%：-8.377% 的改善够线，达标即停
    code, verdict = run(8.0)
    goal = next(h for h in verdict["rule_hits"] if h["rule"] == "goal_reached")
    assert goal["hit"] is True
    assert "显式目标 8.0%" in goal["detail"]
    assert verdict["action"] == "stop"
    assert code == 1  # 退出码契约：1=停止类

    # 目标 20%：同一份改善不够线——继续（不是噪声带说了算）
    code, verdict = run(20.0)
    goal = next(h for h in verdict["rule_hits"] if h["rule"] == "goal_reached")
    assert goal["hit"] is False
    assert "显式目标 20.0%" in goal["detail"]
    assert verdict["action"] == "continue"
    assert code == 0  # 退出码契约：0=continue


def test_critic_stamps_its_edit_round(tmp_path):
    """critic verdict 落盘时盖上 edit_round——翻轮后旧 verdict 不顶 OT-8。"""
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    tuning = run_dir / "round-1" / "tuning" / OP
    tuning.mkdir(parents=True)
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=RecordingBenchScripts(),
        critic=lambda evidence, timeout: {"verdict": "approve", "rationale": "收益真实"},
    )
    task = Task(
        task_id="t",
        kind="op.critic",
        params={"op": OP, "edit_round": 3},
    )

    result = op_exec.critic(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    verdict = json.loads((tuning / "critic.json").read_text(encoding="utf-8"))
    assert verdict["verdict"] == "approve"
    assert verdict["edit_round"] == 3


def test_critic_gets_the_patch_diff_of_the_reviewed_round(tmp_path):
    """默认证据包带当前编辑轮的 patch diff——单变量归因的验材。

    真机 1.95 round 2 的 critic 三缺之首：评审指导要求验「改动是否单变量、
    范围与机制是否一致」，但默认证据包只有 comparison.md 与 bound.json——
    审查者想验也没料，只能按「证据缺失」拒，+8.299% 唯一过线真收益被烧。
    三缺里两缺是控制面没给料，不是调优者没交。
    """
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    tuning = run_dir / "round-1" / "tuning" / OP
    (tuning / "rounds" / "3").mkdir(parents=True)
    (tuning / "comparison.md").write_text("# delta\n", encoding="utf-8")
    (tuning / "rounds" / "3" / "patch.diff").write_text("+ one line\n", encoding="utf-8")

    captured: dict = {}

    def reviewer(evidence, timeout):
        captured["evidence"] = list(evidence)
        return {"verdict": "approve", "rationale": "单变量成立"}

    deps = ExecutorDeps(run_dir=run_dir, scripts=RecordingBenchScripts(), critic=reviewer)
    task = Task(
        task_id="t",
        kind="op.critic",
        params={"op": OP, "edit_round": 3},
    )
    result = op_exec.critic(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    # patch 在证据包里且在最前（先看改了什么，再看对比结论），判的是第 3 轮
    assert captured["evidence"][0] == str(tuning / "rounds" / "3" / "patch.diff")
    assert str(tuning / "comparison.md") in captured["evidence"]
    # 无 patch 的旧形态（文件不在）保持原两组件，不因缺这一份而整个拒收
    (tuning / "rounds" / "3" / "patch.diff").unlink()
    result = op_exec.critic(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    assert captured["evidence"] == [str(tuning / "comparison.md")]


# ------------------------------------------------- 停止准则的判读文案


def test_goal_reached_detail_states_the_direction(tmp_path):
    """达标判读必须带方向与 speedup（真机 #28a）。

    真机 round 1 的 verdict detail 是"最近一轮 delta 6.377%（达标线 5.0%）"——
    没有方向、没有绝对读数，-6.4% 的劣化在 agent 眼里与"6.377% 的变化量"无法
    区分，它原样重提了同一份改动。直跑随包分发的脚本钉住新文案。
    """
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[3]
    script = (
        repo
        / "skills"
        / "operator"
        / "ops-performance-tuning"
        / "scripts"
        / "stop_condition_eval.py"
    )
    if not script.is_file():
        import pytest

        pytest.skip(f"脚本不在预期位置：{script}")

    # 真机 round 1 的实测形态：250.053 → 266.0µs，劣化 6.377%
    state = {
        "operator": "demo",
        "goal": {
            "metric": "kernel_avg_us",
            "direction": "lower",
            "goal_pct": None,
            "noise_band_pct": 5.0,
        },
        "rounds": [
            {
                "round": 1,
                "mechanism": "SEQ_BLOCK 256→32",
                "precision": "pass",
                "delta_pct": 6.377,
                "in_noise": False,
                "after_us": 266.0,
                "speedup_pct": -6.377,
            }
        ],
        "candidates": {"remaining": ["别的机制"], "exhausted": []},
        "hardware_limit_evidence": None,
        "budget": {"max_rounds": 8, "deadline": None},
    }
    state_path = tmp_path / "state.json"
    verdict_path = tmp_path / "verdict.json"
    state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), "--state", str(state_path), "--output", str(verdict_path)],
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    goal = next(h for h in verdict["rule_hits"] if h["rule"] == "goal_reached")
    assert goal["hit"] is False  # 劣化不达标
    assert "数值变小才是改善" in goal["detail"]
    assert "≤ -5.0%" in goal["detail"]
    assert "speedup -6.377%" in goal["detail"]
    # 单轮劣化不触发"连续 N 轮无收益"（N=2），也不判停——该继续试
    assert verdict["action"] == "continue"


def test_hardware_limit_evidence_stops_only_when_the_run_enables_it(tmp_path):
    """规则④默认仅记录；run 级配置开启才据此终止——直跑随包脚本钉住。

    证据进 state、判读记原文，都不足以停：是否采信是 run 级配置的事（人决定，
    不让提案自证收手）。这条直跑钉的是"开了真停、不开真不停"。
    """
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[3]
    script = (
        repo
        / "skills"
        / "operator"
        / "ops-performance-tuning"
        / "scripts"
        / "stop_condition_eval.py"
    )
    if not script.is_file():
        import pytest

        pytest.skip(f"脚本不在预期位置：{script}")

    evidence = (
        "msopprof：aicore 利用率 95.2%、HBM 带宽占实测峰值 93%"
        "（出处 round-1/tuning/demo/msopprof.json）"
    )
    # 一轮噪声内的小幅波动：其余停止条件都不命中，判读只看规则④
    state = {
        "operator": "demo",
        "goal": {
            "metric": "kernel_avg_us",
            "direction": "lower",
            "goal_pct": None,
            "noise_band_pct": 5.0,
        },
        "rounds": [
            {
                "round": 1,
                "mechanism": "SEQ_BLOCK 256→32",
                "precision": "pass",
                "delta_pct": 0.2,
                "in_noise": True,
                "after_us": 100.2,
                "speedup_pct": -0.2,
            }
        ],
        "candidates": {"remaining": ["别的机制"], "exhausted": []},
        "hardware_limit_evidence": evidence,
        "budget": {"max_rounds": 8, "deadline": None},
    }
    state_path = tmp_path / "state.json"

    def run_script(*extra: str) -> tuple[int, dict]:
        verdict_path = tmp_path / f"verdict{len(extra)}.json"
        state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(script), "--state", str(state_path),
             "--output", str(verdict_path), *extra],
            capture_output=True,
            timeout=60,
        )
        assert proc.stderr == b"", proc.stderr
        return proc.returncode, json.loads(verdict_path.read_text(encoding="utf-8"))

    # 默认（不传 --config）：规则④不采信——证据记进 detail 但不停
    code, verdict = run_script()
    rule = next(h for h in verdict["rule_hits"] if h["rule"] == "hardware_limit_evidence")
    assert rule["hit"] is False
    assert evidence in rule["detail"]
    assert "仅记录" in rule["detail"]
    assert verdict["action"] == "continue"
    assert code == 0  # 退出码契约：0=continue

    # run 级配置开启采信：据此终止
    config_path = tmp_path / "stop_config.json"
    config_path.write_text(
        json.dumps({"stop_conditions": {"hardware_limit_evidence": True}}),
        encoding="utf-8",
    )
    code, verdict = run_script("--config", str(config_path))
    rule = next(h for h in verdict["rule_hits"] if h["rule"] == "hardware_limit_evidence")
    assert rule["hit"] is True
    assert verdict["action"] == "stop"
    assert verdict["reason"] == "存在接近硬件上限的证据——继续迭代无空间"
    assert code == 1  # 退出码契约：1=停止类


def test_stop_script_names_a_malformed_candidates_field(tmp_path):
    """candidates 形态不符时判读说破，不显示「? ?」装作数过了。

    真机 1.95 的形态：耗尽信息记在自由文本、remaining/exhausted 键形态
    不对，判读显示「剩余候选 ? 个，已证伪 ? 个」后照常 continue——档案里
    分不清是「还有候选」还是「组装错了形态」。判定维持保守（非列表不
    臆造成空——错报耗尽会直接判停，比多试一轮危险），detail 必须把形态
    不符说破，让组装方当轮就看见。
    """
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[3]
    script = (
        repo
        / "skills"
        / "operator"
        / "ops-performance-tuning"
        / "scripts"
        / "stop_condition_eval.py"
    )
    if not script.is_file():
        import pytest

        pytest.skip(f"脚本不在预期位置：{script}")

    state = {
        "operator": "demo",
        "goal": {
            "metric": "kernel_avg_us",
            "direction": "lower",
            "goal_pct": None,
            "noise_band_pct": 5.0,
        },
        "rounds": [
            {
                "round": 1,
                "mechanism": "SEQ_BLOCK 256→32",
                "precision": "pass",
                "delta_pct": 0.2,
                "in_noise": True,
                "after_us": 100.2,
                "speedup_pct": -0.2,
            }
        ],
        # 真机形态：耗尽记在自由文本，结构化键缺失
        "candidates": {"note": "机制①②已证伪；机制③越权移交人工"},
        "hardware_limit_evidence": None,
        "budget": {"max_rounds": 8, "deadline": None},
    }
    state_path = tmp_path / "state.json"
    verdict_path = tmp_path / "verdict.json"
    state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), "--state", str(state_path), "--output", str(verdict_path)],
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    rule = next(h for h in verdict["rule_hits"] if h["rule"] == "candidates_exhausted")
    # 保守判定：形态不符不算耗尽（臆造「空」比「未知」危险）
    assert rule["hit"] is False
    assert "形态不符" in rule["detail"]
    assert "remaining/exhausted 须为字符串数组" in rule["detail"]
    assert verdict["action"] == "continue"


def test_stop_script_judges_the_goal_line_by_the_explicit_target(tmp_path):
    """显式目标时达标线取目标值而非噪声带——直跑随包脚本钉住（真机账 #4）。

    同一份实测（-8.377% 改善、精度通过）：目标 8% 时达标即停；目标 20% 时
    不够线继续——两个方向都钉，防的是"接线后达标线纹丝不动"的假修复。
    """
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[3]
    script = (
        repo
        / "skills"
        / "operator"
        / "ops-performance-tuning"
        / "scripts"
        / "stop_condition_eval.py"
    )
    if not script.is_file():
        pytest.skip(f"脚本不在预期位置：{script}")

    def state_with(goal_pct):
        return {
            "operator": "demo",
            "goal": {
                "metric": "kernel_avg_us",
                "direction": "lower",
                "goal_pct": goal_pct,
                "noise_band_pct": 5.0,
            },
            "rounds": [
                {
                    "round": 1,
                    "mechanism": "SEQ_BLOCK 256→32",
                    "precision": "pass",
                    "delta_pct": -8.377,
                    "in_noise": False,
                    "after_us": 229.1,
                    "speedup_pct": 8.377,
                }
            ],
            "candidates": {"remaining": ["别的机制"], "exhausted": []},
            "hardware_limit_evidence": None,
            "budget": {"max_rounds": 8, "deadline": None},
        }

    def run(goal_pct):
        state_path = tmp_path / "state.json"
        verdict_path = tmp_path / "verdict.json"
        state_path.write_text(
            json.dumps(state_with(goal_pct), ensure_ascii=False), encoding="utf-8"
        )
        proc = subprocess.run(
            [sys.executable, str(script), "--state", str(state_path),
             "--output", str(verdict_path)],
            capture_output=True,
            timeout=60,
        )
        assert proc.stderr == b"", proc.stderr
        return proc.returncode, json.loads(verdict_path.read_text(encoding="utf-8"))

    # 目标 8%：-8.377% 的改善够线，达标即停
    code, verdict = run(8.0)
    goal = next(h for h in verdict["rule_hits"] if h["rule"] == "goal_reached")
    assert goal["hit"] is True
    assert "显式目标 8.0%" in goal["detail"]
    assert verdict["action"] == "stop"
    assert code == 1  # 退出码契约：1=停止类

    # 目标 20%：同一份改善不够线——继续（不是噪声带说了算）
    code, verdict = run(20.0)
    goal = next(h for h in verdict["rule_hits"] if h["rule"] == "goal_reached")
    assert goal["hit"] is False
    assert "显式目标 20.0%" in goal["detail"]
    assert verdict["action"] == "continue"
    assert code == 0  # 退出码契约：0=continue
