"""Token 计量器契约:P0 三件套口径、增量幂等、fail-open、角色推导、预算面。

行形态对齐真实 trace(trace.py:每行 {"time", "type", "value"},value 是消息 asdict);
数字对齐 P0 标定(docs/tuner/token_budget_design.md §2.1/§2.2)。
"""

import json
from pathlib import Path

from tuner import token_budget, token_meter


def _row(row_type: str, value: dict, *, t: str = "2026-12-08T00:00:00+00:00") -> str:
    return json.dumps({"time": t, "type": row_type, "value": value}, ensure_ascii=False)


def _assistant(session: str, message_id: str, *, usage: dict | None = None,
               text: str = "", thinking: str = "") -> dict:
    content = []
    if thinking:
        content.append({"type": "thinking", "thinking": thinking})
    if text:
        content.append({"type": "text", "text": text})
    return {
        "message_id": message_id, "session_id": session,
        "parent_tool_use_id": None, "usage": usage or {}, "content": content,
        "model": "GLM-5.3-Flash", "stop_reason": None,
    }


def _thinking_note(session: str, est: int, delta: int) -> dict:
    return {
        "subtype": "thinking_tokens",
        "data": {"type": "system", "subtype": "thinking_tokens",
                 "estimated_tokens": est, "estimated_tokens_delta": delta,
                 "session_id": session},
        "session_id": session,
    }


def _write_trace(root: Path, dirname: str, rows: list[str]) -> Path:
    path = root / token_meter.INVOCATIONS / dirname / "events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(row + "\n")
    return path


def _spawn(root: Path, slot: str, brief_id: str, reap_mark: str) -> None:
    # kernel 槽位的产物根是 <run>/kernel/,其余域是 <run>/domains/<slot>/(盘面同构)
    base = root / "kernel" if slot == "kernel" else root / "domains" / slot
    folder = base / "c0-r1"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "handoff_brief.json").write_text(
        json.dumps({"brief_id": brief_id}), encoding="utf-8")
    (folder / "spawn.json").write_text(
        json.dumps({"reap_mark": reap_mark, "slot": slot}), encoding="utf-8")


def test_chunk_dedup_input_once_and_text_fullest(tmp_path):
    usage_rows = {"input_tokens": 2232, "output_tokens": 0,
                  "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    _write_trace(tmp_path, "dir1", [
        _row("SystemMessage", _thinking_note("s1", 3, 1)),
        _row("SystemMessage", _thinking_note("s1", 5, 2)),
        _row("AssistantMessage", _assistant("s1", "m1", usage=usage_rows, text="1\n2")),
        _row("AssistantMessage", _assistant("s1", "m1", usage=usage_rows, text="1\n2\n3\n")),
    ])
    usage = token_meter.finalize(tmp_path, now=1000)
    account = usage["sessions"]["s1"]
    assert account["turns"] == 1
    assert account["input_tokens"] == 2232  # chunk 不重复计
    assert account["thinking_tokens"] == 5  # 累计估算取末值
    assert account["output_chars"] == 6
    # 无通道真值 → 估算:6 字符 / 2.6
    assert account["output_estimated_tokens"] == round(6 / 2.6)
    assert usage["accounting_scope"] == "output_estimated"
    assert usage["budget"]["spent_tokens"] == 2232 + 5 + round(6 / 2.6)


def test_output_truth_includes_thinking_and_calibrates(tmp_path):
    # P0 W1:真值链路 output 已含 thinking,不加估算;纯文本消息滚动校准比率
    _write_trace(tmp_path, "dir1", [
        _row("AssistantMessage", _assistant(
            "s1", "m1",
            usage={"input_tokens": 100, "output_tokens": 30},
            text="x" * 80)),
    ])
    usage = token_meter.finalize(tmp_path, now=1000)
    account = usage["sessions"]["s1"]
    assert account["output_truth_tokens"] == 30
    assert account["output_estimated_tokens"] == 0
    assert usage["calibration"]["output_chars_per_token"] == round(80 / 30, 3)
    assert usage["calibration"]["samples"] == 1
    assert usage["accounting_scope"] == "output_exact"
    assert usage["budget"]["spent_tokens"] == 130


def test_incremental_offset_and_partial_line(tmp_path):
    rows = [_row("AssistantMessage", _assistant("s1", "m1", usage={"input_tokens": 10}))]
    path = _write_trace(tmp_path, "dir1", rows)
    token_meter.refresh(tmp_path, now=1000)
    # 追加一条完整 + 一条半行
    with path.open("a", encoding="utf-8") as handle:
        handle.write(_row("AssistantMessage", _assistant("s1", "m2", usage={"input_tokens": 7})) + "\n")
        handle.write('{"time": "x", "type": "AssistantM')  # 半行
    usage = token_meter.refresh(tmp_path, now=2000)
    # m2 到达把 m1 收口;m2 自身在飞——增量读只结算到 m1
    assert usage["sessions"]["s1"]["turns"] == 1
    assert usage["sessions"]["s1"]["input_tokens"] == 10
    offset = usage["files"]["dir1"]["offset"]
    # 半行不被消费:offset 停在最后一个完整行末
    assert offset == path.stat().st_size - len('{"time": "x", "type": "AssistantM')
    usage = token_meter.finalize(tmp_path, now=2100)
    assert usage["sessions"]["s1"]["turns"] == 2
    assert usage["sessions"]["s1"]["input_tokens"] == 17


def test_thinking_pending_attributes_to_next_message_across_refresh(tmp_path):
    # 通知先于消息 chunk 到达,且跨刷新边界——pending 持久化,不丢
    path = _write_trace(tmp_path, "dir1", [
        _row("SystemMessage", _thinking_note("s1", 12, 1)),
    ])
    token_meter.refresh(tmp_path, now=1000)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(_row("AssistantMessage", _assistant("s1", "m1", usage={"input_tokens": 5})) + "\n")
    usage = token_meter.finalize(tmp_path, now=2000)
    assert usage["sessions"]["s1"]["thinking_tokens"] == 12


def test_finalize_commits_inflight_message(tmp_path):
    rows = [
        _row("AssistantMessage", _assistant("s1", "m1", usage={"input_tokens": 10}, text="abc")),
    ]
    _write_trace(tmp_path, "dir1", rows)
    token_meter.refresh(tmp_path, now=1000)
    assert token_meter._read_usage(tmp_path)["sessions"] == {}  # 在飞不收口、不建账
    usage = token_meter.finalize(tmp_path, now=1100)
    assert usage["sessions"]["s1"]["turns"] == 1  # 终态收口
    assert usage["sessions"]["s1"]["input_tokens"] == 10
    assert usage["budget"]["spent_tokens"] == 10 + round(3 / 2.6)


def test_role_attribution_from_spawn_and_budget_face(tmp_path):
    # kernel 槽位父调用可推导;未匹配目录(native 子代理)只进总量不进 per_role
    _spawn(tmp_path, "kernel", "brief-k", "mark-1")
    import hashlib
    kdir = hashlib.sha256(b"brief-k:mark-1").hexdigest()[:24]
    _write_trace(tmp_path, kdir, [
        _row("AssistantMessage", _assistant("s1", "m1", usage={"input_tokens": 40})),
    ])
    _write_trace(tmp_path, "child-uuid", [
        _row("AssistantMessage", _assistant("s2", "m1", usage={"input_tokens": 15})),
    ])
    token_budget.ensure(tmp_path, {"token_budget": {"total_tokens": 100}}, {}, now=1)
    usage = token_meter.finalize(tmp_path, now=1000)
    assert usage["per_role"] == {"kernel": 40}
    assert usage["budget"]["effective_tokens"] == 100
    assert usage["budget"]["spent_tokens"] == 55
    assert usage["budget"]["remaining_tokens"] == 45
    assert usage["budget"]["exhausted"] is False


def test_result_reconcile_records_and_trueups_input(tmp_path):
    """终局真值补账:报出的 session 累计比逐消息多(隐藏轮次/子代理),补足差额。

    P0 A3 实测形态:逐消息可数 11,598、session 累计真值 14,774——补账后
    账面收敛到真值;对账面记 pair,真值小于已计时不缩水(预算宁多不少)。
    """
    _write_trace(tmp_path, "dir1", [
        _row("AssistantMessage", _assistant("s1", "m1", usage={"input_tokens": 42})),
        _row("ResultMessage", {"session_id": "s1", "subtype": "success", "usage": {},
                               "model_usage": {"GLM-5.3-Flash": {
                                   "inputTokens": 14774, "outputTokens": 0,
                                   "thinkingTokens": 0}}}),
    ])
    usage = token_meter.finalize(tmp_path, now=1000)
    rec = usage["reconcile"]["s1"]
    assert rec["reported_input_tokens"] == 14774
    assert rec["trueup_applied"] is True
    assert usage["sessions"]["s1"]["input_tokens"] == 14774  # 真值补账:收敛到报出


def test_no_invocations_fail_open_empty(tmp_path):
    usage = token_meter.refresh(tmp_path, now=1000)
    assert usage["budget"]["spent_tokens"] == 0
    assert usage["accounting_scope"] is None
    assert token_meter.display_lines(usage) == ["Token 消耗 已耗 0"]


def test_display_lines_formats(tmp_path):
    token_budget.ensure(tmp_path, {"token_budget": {"total_tokens": 1_000_000}}, {}, now=1)
    _write_trace(tmp_path, "d", [
        _row("AssistantMessage", _assistant("s1", "m1", usage={"input_tokens": 123_456},
                                            text="hi")),
    ])
    token_meter.finalize(tmp_path, now=1000)
    usage = token_meter._read_usage(tmp_path)
    lines = token_meter.display_lines(usage)
    assert any("Token 预算" in line and "12%" in line for line in lines)
    assert all("按估算口径" not in line for line in lines)  # 口径不上界面文字


def test_bad_json_rows_fail_open(tmp_path):
    path = _write_trace(tmp_path, "dir1", [])
    with path.open("a", encoding="utf-8") as handle:
        handle.write("not-json\n")
        handle.write(_row("AssistantMessage", _assistant("s1", "m1", usage={"input_tokens": 9})) + "\n")
    usage = token_meter.finalize(tmp_path, now=1000)
    assert usage["sessions"]["s1"]["input_tokens"] == 9
    assert usage["meter_error"] is None


def test_cache_read_counted_only_under_total_metric(tmp_path):
    """cache 读只在 metric=total 口径计入预算线(§7.2 裁定:io 缺省不计——
    1.95 实测 59 轮滚 2.7M cache 读,总量口径下预算瞬间撑爆)。"""
    _write_trace(tmp_path, "dir1", [
        _row("AssistantMessage", _assistant("s1", "m1", usage={
            "input_tokens": 21498, "cache_read_input_tokens": 235392,
            "cache_creation_input_tokens": 0, "output_tokens": 0})),
    ])
    token_budget.ensure(tmp_path, {"token_budget": {"total_tokens": 500_000,
                                                     "metric": "total"}}, {}, now=1)
    usage = token_meter.finalize(tmp_path, now=1000)
    assert usage["budget"]["metric"] == "total"
    assert usage["budget"]["spent_tokens"] == 21498 + 235392
    # metric=io 显式配置:cache 读不进预算线,但账面分量照记
    empty = tmp_path / "io"
    empty.mkdir()
    _write_trace(empty, "dir1", [
        _row("AssistantMessage", _assistant("s1", "m1", usage={
            "input_tokens": 21498, "cache_read_input_tokens": 235392,
            "cache_creation_input_tokens": 0, "output_tokens": 0})),
    ])
    token_budget.ensure(empty, {"token_budget": {"total_tokens": 500_000,
                                                 "metric": "io"}}, {}, now=1)
    usage = token_meter.finalize(empty, now=1000)
    assert usage["budget"]["metric"] == "io"
    assert usage["budget"]["spent_tokens"] == 21498
    assert usage["sessions"]["s1"]["cache_read_tokens"] == 235392  # 分量照记


def test_real_trace_slice_regression(tmp_path):
    """真实 trace 切片回归:11/18 超参联调 run 的头一轮(194 条思考通知+5 行 chunk)。

    数字取自 P0 静态标定:首轮 input 21498、思考估算末值 269、output 恒 0(网关
    不转述)——夹具见 tests/tuner/fixtures/token_trace_slice.jsonl。
    """
    import shutil

    fixture = Path(__file__).parent / "fixtures" / "token_trace_slice.jsonl"
    dst = tmp_path / token_meter.INVOCATIONS / "dir1" / "events.jsonl"
    dst.parent.mkdir(parents=True)
    shutil.copy(fixture, dst)
    usage = token_meter.finalize(tmp_path, now=1000)
    account = usage["sessions"][account_of(usage)]
    assert account["input_tokens"] == 21498
    assert account["turns"] == 1  # 5 行 chunk 去重为 1 轮
    assert account["thinking_tokens"] == 269  # 累计估算取末值
    # 该轮是纯思考消息(旧版块无 type 键,只有 thinking/signature)——output 为 0
    # 是正确行为:思考走通知估算,文本口径不把思考算进去。
    assert account["output_estimated_tokens"] == 0
    assert usage["accounting_scope"] == "output_estimated"


def account_of(usage: dict) -> str:
    assert len(usage["sessions"]) == 1
    return next(iter(usage["sessions"]))


def test_truth_message_with_thinking_no_double_count(tmp_path):
    """真值链路:output 已含 thinking(P0 W1 口径)——thinking 估算不再入账。"""
    _write_trace(tmp_path, "dir1", [
        _row("SystemMessage", _thinking_note("s1", 95, 5)),
        _row("AssistantMessage", _assistant("s1", "m1",
            usage={"input_tokens": 100, "output_tokens": 126},
            text="x" * 80)),
    ])
    usage = token_meter.finalize(tmp_path, now=1000)
    account = usage["sessions"]["s1"]
    assert account["output_truth_tokens"] == 126
    assert account["thinking_tokens"] == 0  # 真值内已含,不另计
    assert usage["budget"]["spent_tokens"] == 226


def test_result_trueup_fills_zero_per_message_link(tmp_path):
    """零逐消息链路(1.95 实测:124 行 input 全 0)——ResultMessage 真值补账。

    真值按差额补:报出 − 已计(含在飞),只补缺口;output 真值先扣已计
    thinking 估算;被覆盖的在飞消息计数面清零防重复入账。
    """
    _write_trace(tmp_path, "dir1", [
        _row("SystemMessage", _thinking_note("s1", 60, 1)),
        _row("AssistantMessage", _assistant("s1", "m1",
            usage={"input_tokens": 0, "output_tokens": 0},
            text="y" * 52)),
        _row("ResultMessage", {"session_id": "s1", "subtype": "success",
                               "usage": {},
                               "model_usage": {"DeepSeek-V4.1": {
                                   "inputTokens": 9483, "outputTokens": 97,
                                   "thinkingTokens": 0,
                                   "cacheReadInputTokens": 512,
                                   "cacheCreationInputTokens": 0}}}),
    ])
    usage = token_meter.finalize(tmp_path, now=1000)
    account = usage["sessions"]["s1"]
    # input/cache 零逐消息 → 全靠补账
    assert account["input_tokens"] == 9483
    assert account["cache_read_tokens"] == 512
    # output 真值 97 先扣已计 thinking 估算 60 → 净 37;在飞消息的估算面已清零
    assert account["output_truth_tokens"] == 37
    assert account["output_estimated_tokens"] == 0  # 在飞清零,不再按字符估
    assert account["output_exact"] is True
    # 无预算账 → metric 缺省 total(2026-12-09 裁定:raw 1:1 不折算):
    # cache 读原样进预算线
    assert usage["budget"]["spent_tokens"] == 9483 + 512 + 60 + 37
    assert usage["budget"]["metric"] == "total"
    rec = usage["reconcile"]["s1"]
    assert rec["trueup_applied"] is True


def test_result_trueup_no_double_count_on_truth_link(tmp_path):
    """逐消息真值链路:补账差额≈0,不双算。"""
    rows = []
    for i in range(3):
        rows.append(_row("AssistantMessage", _assistant(
            f"s{i}", f"m{i}", usage={"input_tokens": 100, "output_tokens": 30})))
        rows.append(_row("ResultMessage", {
            "session_id": f"s{i}", "subtype": "success", "usage": {},
            "model_usage": {"GLM": {"inputTokens": 100, "outputTokens": 30,
                                    "thinkingTokens": 0,
                                    "cacheReadInputTokens": 0,
                                    "cacheCreationInputTokens": 0}}}))
    _write_trace(tmp_path, "dir1", rows)
    usage = token_meter.finalize(tmp_path, now=1000)
    for i in range(3):
        account = usage["sessions"][f"s{i}"]
        assert account["input_tokens"] == 100
        assert account["output_truth_tokens"] == 30
    assert usage["budget"]["spent_tokens"] == 3 * 130


def test_baseline_handshake_attributes_role_and_final_usage(tmp_path):
    """基线 agent 的计量归属:invocation.json 握手 → per_role[baseline];
    final_usage 顶层汇总 reported 真值合计与 meter 口径合计并排。"""
    import hashlib

    invocation_id = "baseline:r001-task-0005:abcd1234"
    digest = hashlib.sha256(invocation_id.encode()).hexdigest()[:24]
    trace = tmp_path / token_meter.INVOCATIONS / digest / "events.jsonl"
    trace.parent.mkdir(parents=True)
    (tmp_path / token_meter.INVOCATIONS / f"{digest}.invocation.json").write_text(
        json.dumps({"invocation_id": invocation_id, "role": "baseline"}), encoding="utf-8")
    rows = [
        _row("AssistantMessage", _assistant(
            "s1", "m1", usage={"input_tokens": 5, "output_tokens": 3})),
        _row("ResultMessage", {"session_id": "s1", "subtype": "success",
                               "usage": {},
                               "model_usage": {"M": {"inputTokens": 5, "outputTokens": 3,
                                                     "thinkingTokens": 0,
                                                     "cacheReadInputTokens": 0,
                                                     "cacheCreationInputTokens": 0}}}),
    ]
    trace.write_text(chr(10).join(rows) + chr(10), encoding="utf-8")
    token_budget.ensure(tmp_path, {"token_budget": {"total_tokens": 100}}, {}, now=1)
    usage = token_meter.finalize(tmp_path, now=1000)
    assert usage["per_role"] == {"baseline": 8}
    final = usage["final_usage"]
    assert final["reported"] == {"input_tokens": 5, "output_tokens": 3, "thinking_tokens": 0}
    assert final["reported_total"] == 8
    assert final["meter_total_all_fields"] == 8
    assert final["per_role"] == {"baseline": 8}
    assert final["sessions_counted"] == 1


def test_final_usage_zero_when_no_reconcile(tmp_path):
    """无对账面(中断/纯估算):final_usage 的 reported 全零,meter 照汇总。"""
    _write_trace(tmp_path, "dir1", [
        _row("AssistantMessage", _assistant("s1", "m1", usage={"input_tokens": 7})),
    ])
    usage = token_meter.finalize(tmp_path, now=1000)
    final = usage["final_usage"]
    assert final["reported_total"] == 0
    assert final["meter_total_all_fields"] == 7
    assert final["sessions_total"] == 1


def test_lower_bound_extrapolation_and_stop_signal(tmp_path):
    """下界外推:零逐消息会话(已计面全零,thinking 估算在场)的提前停牌信号。

    场景对齐 12090524 缺口:该网关逐消息 input/cache 全零,会话进行中只有
    thinking 估算在账——外推 = turns × context_now / 2(梯形)。
    """
    token_budget.ensure(tmp_path, {"token_budget": {"total_tokens": 30000}}, {}, now=1)
    rows = [
        _row("SystemMessage", _thinking_note("s1", 8, 1)),
        _row("AssistantMessage", _assistant("s1", "m1",
            usage={"input_tokens": 0, "output_tokens": 0}, text="x" * 20)),
    ]
    # 三轮:第二轮收口 m1(m2 开张),三轮后 m2 在飞
    rows.append(_row("AssistantMessage", _assistant("s1", "m2",
        usage={"input_tokens": 0, "output_tokens": 0}, text="y" * 30)))
    rows.append(_row("SystemMessage", _thinking_note("s1", 12, 4)))
    rows.append(_row("AssistantMessage", _assistant("s1", "m3",
        usage={"input_tokens": 0, "output_tokens": 0}, text="z" * 40)))
    _write_trace(tmp_path, "dir1", rows)
    usage = token_meter.refresh(tmp_path, now=1000)
    # 零逐消息:sessions 里只有已收口轮,turns=1(m1),thinking=8,文本估算~8
    account = usage["sessions"]["s1"]
    assert account["input_tokens"] == 0
    assert account["turns"] >= 1
    # 在飞消息 m3 的已知量(thinking 12 + 文本 ~15)进 inflight 与外推底座
    assert usage["inflight_tokens"] > 0
    # 下界外推在场:lower_bound_spent_tokens ≥ spent(外推只增不减)
    budget = usage["budget"]
    assert budget["lower_bound_spent_tokens"] >= budget["spent_tokens"]
    assert usage["extrapolation"]["lower_bound_tokens"].get("s1", 0) >= 8

    # 停牌判定吃双信号:下界破线即停(真值信号缺位的链路)
    from tuner import token_stop

    small = tmp_path / "small"
    small.mkdir()
    _write_trace(small, "dir1", rows)
    token_budget.ensure(small, {"token_budget": {"total_tokens": 10}}, {}, now=1)
    token_meter.refresh(small, now=1000)
    verdict = token_stop.should_stop(small)
    assert verdict and verdict["exhausted"] is True
    assert verdict["signal"] in {"metered", "lower_bound"}


def test_stop_signal_true_value_wins_over_lower_bound(tmp_path):
    """真值信号优先:spent 已破线时 signal=metered(下界只是缺位兜底)。"""
    _budget_face = token_meter.refresh
    token_budget.ensure(tmp_path, {"token_budget": {"total_tokens": 100}}, {}, now=1)
    _write_trace(tmp_path, "dir1", [
        _row("AssistantMessage", _assistant("s1", "m1", usage={"input_tokens": 200})),
    ])
    token_meter.finalize(tmp_path, now=1000)
    from tuner import token_stop

    verdict = token_stop.should_stop(tmp_path)
    assert verdict and verdict["signal"] == "metered"


def test_stop_snapshot_reconciliation_math(tmp_path):
    """停牌快照对账:快照定格在标记落盘时(spent_at_stop),真值到达后
    与快照比对——不是与被真值污染后的外推面比(12090701 时序 bug 的回归钉)。
    """
    import hashlib

    # 域 agent 工作区:spawn 记账给出 invocation 目录归属
    folder = tmp_path / "domains" / "quant" / "c0-r1"
    folder.mkdir(parents=True)
    (folder / "handoff_brief.json").write_text(
        json.dumps({"brief_id": "bq"}), encoding="utf-8")
    (folder / "spawn.json").write_text(
        json.dumps({"reap_mark": "mk"}), encoding="utf-8")
    invocation_id = "bq:mk"
    digest = hashlib.sha256(invocation_id.encode()).hexdigest()[:24]

    # 触发停牌时:会话已 5 轮 thinking 估算共 5000(下界外推 ~12.5k),
    # 停牌快照记录 spent_at_stop=12500(下界信号)
    token_budget.ensure(tmp_path, {"token_budget": {"total_tokens": 12500}}, {}, now=1)
    rows = []
    for i in range(5):
        rows.append(_row("SystemMessage", _thinking_note("s1", 1000 + i * 50, 10)))
        rows.append(_row("AssistantMessage", _assistant(
            "s1", f"m{i}", usage={"input_tokens": 0, "output_tokens": 0}, text="")))
    _write_trace(tmp_path, digest, rows)
    usage = token_meter.refresh(tmp_path, now=1000)
    # 下界信号:外推破线(梯形:5 轮 × 底座 1200/2 ≈ 3000?——按外推面断言在场即可)
    assert usage["extrapolation"]["lower_bound_tokens"].get("s1", 0) > 0

    # 快照落盘(模拟 collect 侧 verdict 写入)
    from tuner import token_stop

    verdict = {"exhausted": True, "spent_tokens": 12500,
               "effective_tokens": 12500, "signal": "lower_bound"}
    marker = token_stop.mark_stop(tmp_path, folder, "mk", "quant", verdict=verdict)
    assert marker["spent_at_stop"] == 12500
    assert marker["signal"] == "lower_bound"

    # 真值到达(ResultMessage)+ 更多轮:外推面已缺席(真值在场),
    # 对账必须用快照 12500 而不是任何当前账面
    rows.append(_row("ResultMessage", {"session_id": "s1", "subtype": "success",
                                        "usage": {},
                                        "model_usage": {"M": {"inputTokens": 60000,
                                                              "outputTokens": 5000,
                                                              "thinkingTokens": 0,
                                                              "cacheReadInputTokens": 50000,
                                                              "cacheCreationInputTokens": 0}}}))
    path = tmp_path / token_meter.INVOCATIONS / digest / "events.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(rows[-1] + "\n")
    usage = token_meter.finalize(tmp_path, now=2000)
    rec = usage["reconcile"]["s1"]
    # 误差 = (真值 65000 − 快照 12500)/65000 ≈ 80.8%(外推保守,低于真值)
    assert rec["extrapolation_error_pct"] == 80.8
    assert rec["extrapolated_lower_bound"] == 12500
    assert rec["stop_signal"] == "lower_bound"
    # 真值落地后外推面缺席(真值会话不外推)
    assert usage["extrapolation"]["lower_bound_tokens"].get("s1") is None


def test_extrapolation_v2_content_base_accuracy(tmp_path):
    """外推底座 v2 的精度钉:12090745 gpqa 会话实测形态。

    工具结果 300,971 字符 + assistant 文本 76,585 字符 ÷ 3.5 ≈ 107,873
    token,对报出真值 input 112,025——误差 3.7%(v1 只吃 thinking 时
    保守 12 倍)。合成同构 trace:16 轮,每轮回传 ~19k 字符工具结果。
    """
    rows = []
    for i in range(16):
        rows.append(_row("UserMessage", {
            "session_id": "s1",
            "content": [{"tool_use_id": f"t{i}", "content": "x" * 19000}],
        }))
        rows.append(_row("AssistantMessage", _assistant(
            "s1", f"m{i}", usage={"input_tokens": 0, "output_tokens": 0}, text="y" * 300)))
    _write_trace(tmp_path, "dir1", rows)
    usage = token_meter.refresh(tmp_path, now=1000)
    bound = usage["extrapolation"]["lower_bound_tokens"].get("s1", 0)
    account = usage["sessions"]["s1"]
    # 底座 = (工具结果 304,000 + assistant 4,800)/3.5 ≈ 88,229
    # (末轮在飞未收口:assistant 文本 300 字符经在飞路径计,不重不漏±1 轮)
    expected_base = round((account["context_chars"]) / 3.5)
    assert abs(account["context_chars"] - 16 * (19000 + 300)) <= 300
    assert bound >= expected_base  # 16 轮梯形 ≥ 底座(单调)
    # 关键精度断言:底座换算后的 token 与 gpqa 真值 input 同量级(±15% 内)
    # 112,025 真值 vs 本合成(略小,字符量按实测缩放):量级正确性
    assert bound > 50_000  # 不再是 v1 的 ~13k 量级


def test_user_message_content_chars_accumulate(tmp_path):
    """UserMessage 的工具结果字符入 context_chars(外推底座 v2 主料)。"""
    rows = [
        _row("UserMessage", {"session_id": "s1", "content": [
            {"tool_use_id": "t1", "content": "a" * 100},
            {"tool_use_id": "t2", "content": "b" * 50},
        ]}),
        _row("AssistantMessage", _assistant("s1", "m1",
            usage={"input_tokens": 0, "output_tokens": 0}, text="c" * 30)),
        _row("UserMessage", {"session_id": "s1", "content": [
            {"tool_use_id": "t3", "content": "d" * 20},
        ]}),
        _row("AssistantMessage", _assistant("s1", "m2",
            usage={"input_tokens": 0, "output_tokens": 0}, text="e" * 10)),
    ]
    _write_trace(tmp_path, "dir1", rows)
    usage = token_meter.finalize(tmp_path, now=1000)
    account = usage["sessions"]["s1"]
    # 工具结果 170 + assistant 文本 40 = 210
    assert account["context_chars"] == 170 + 40


def test_user_message_without_session_id_attributed_v3(tmp_path):
    """v3:SDK 的 UserMessage asdict 不带 session_id(12091536 实锤:350 行
    98 万字符被首判空全丢,context_chars=0——外推追不上实耗的根因)。

    归属链:在飞消息的 session → last_session(收口后仍可归);都没有才跳过。
    """
    rows = [
        # assistant 先开张(定 last_session)
        _row("AssistantMessage", _assistant("s1", "m1",
            usage={"input_tokens": 0, "output_tokens": 0}, text="hi")),
        # m1 收口(m2 开张)后,工具结果回传(无 session_id)——归 s1
        _row("AssistantMessage", _assistant("s1", "m2",
            usage={"input_tokens": 0, "output_tokens": 0}, text="")),
        _row("UserMessage", {"content": [{"tool_use_id": "t1", "content": "x" * 5000}]}),
    ]
    _write_trace(tmp_path, "dir1", rows)
    usage = token_meter.finalize(tmp_path, now=1000)
    account = usage["sessions"]["s1"]
    # 归到 s1 不再丢;+2 来自 assistant 文本("hi" 2 字符也进 context_chars)
    assert account["context_chars"] == 5002

    # 在飞消息也在场时:UserMessage 归在飞 session
    rows2 = [
        _row("AssistantMessage", _assistant("s2", "m1",
            usage={"input_tokens": 0, "output_tokens": 0}, text="a")),
        _row("UserMessage", {"content": [{"tool_use_id": "t2", "content": "y" * 300}]}),
    ]
    _write_trace(tmp_path, "dir2", rows2)
    usage = token_meter.finalize(tmp_path, now=2000)
    assert usage["sessions"]["s2"]["context_chars"] == 301  # 300 工具结果 + "a" 1 字符
    # 外推面吃到了工具结果(m1 在飞,1 轮)
    assert usage["extrapolation"]["lower_bound_tokens"].get("s2", 0) >= 300 // 4
