"""Token 计量器：编排器侧的 ground truth（docs/tuner/token_budget_design.md §2/§4.2）。

带内三件套口径（P0 于 1.95 实机标定，§2.1/§2.2）：

- **input**：``AssistantMessage`` 行 ``usage.input_tokens``——单次 API 调用增量，
  同一响应的流式 chunk 行共享 ``message_id``，按消息去重取一份；
- **thinking**：``SystemMessage(subtype=thinking_tokens)`` 通知的
  ``data.estimated_tokens``——当前消息内累计的 CLI 分词器估算，消息收口取末值；
- **output**：``usage.output_tokens`` 通道真值优先（真值链路上已含 thinking，
  不再加估算防双算）；恒 0 的链路按 ``text_chars ÷ output_chars_per_token``
  估算，真值出现时自动校准比率。

纪律：

- 计量器不信任终局 ResultMessage——被中断/被杀的 invocation 带内账全零
  （P0 实测），逐消息增量自累计为准；``model_usage`` 只做对账，差值落
  ``reconcile`` 面，不改计量账。
- fail-open：任何读错只记 ``meter_error``（展示面如实标注「计量失明」），
  不抛、不拦。
- 发现面零 agent 侧改动：父调用的 trace 目录从盘上事实推导
  （``invocation_id = brief_id:reap_mark``，目录名 ``sha256[:24]``，trace.py 同式），
  native 子代理的 uuid4 目录扫盘归入总量（per_role 只认可推导的父调用）。
- 增量读是性能必修：thinking 通知洪流使 events.jsonl 一次 run 可达 11 万行，
  offset 游标持久化在账面自身。同一消息的流式 chunk 可能跨刷新边界——
  在飞消息状态持久化在 ``files[].msg``，不断链、不重计。

新鲜度：collect 轮询步进内刷新（agent 在飞时段秒级）；终态经
:func:`finalize` 收口在飞消息（进程已死，最后一条消息不再有后续 chunk）。
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from tuner.state.artifacts import atomic_write_json

USAGE = "state/token-usage.json"
INVOCATIONS = "agent-sdk/invocations"
VERSION = 1

# P0 §2.2 ③：W1 336c/126t≈2.7、W2 224c/97t≈2.3 的折中；真值出现即滚动校准。
DEFAULT_OUTPUT_CHARS_PER_TOKEN = 2.6


def _digest_invocation(invocation_id: str) -> str:
    """trace 目录名（trace.py:18 同式：sha256(invocation_id)[:24]）。"""
    return hashlib.sha256(invocation_id.encode()).hexdigest()[:24]


def _num(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return value


def _text_chars(value: dict) -> int:
    content = value.get("content") or []
    if not isinstance(content, list):
        return 0
    total = 0
    for block in content:
        if not isinstance(block, dict):
            continue
        # 新版块带 type="text";旧版 CLI 的块可能缺 type——有 text 键即文本。
        # 思考块(type="thinking" 或仅 thinking/signature 键)不进 output 口径。
        if block.get("type") == "text" or (
            block.get("type") is None and isinstance(block.get("text"), str)
        ):
            total += len(block["text"])
    return total


def _new_usage(now: float) -> dict:
    return {
        "version": VERSION,
        "updated_epoch": now,
        "sessions": {},
        "files": {},
        "pending_thinking": {},
        "calibration": {"output_chars_per_token": DEFAULT_OUTPUT_CHARS_PER_TOKEN, "samples": 0},
        "budget": None,
        "per_role": {},
        "accounting_scope": None,
        "reconcile": {},
        "meter_error": None,
    }


def _read_usage(run_dir: Path) -> dict | None:
    path = run_dir / USAGE
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("version") == VERSION else None


def _file_state(usage: dict, dirname: str) -> dict:
    files = usage.setdefault("files", {})
    state = files.get(dirname)
    if not isinstance(state, dict):
        state = {"offset": 0, "msg": None}
        files[dirname] = state
    state.setdefault("offset", 0)
    if not isinstance(state.get("msg"), dict):
        state["msg"] = None
    return state


def _session_account(usage: dict, session_id: str) -> dict:
    sessions = usage.setdefault("sessions", {})
    account = sessions.get(session_id)
    if not isinstance(account, dict):
        account = {"turns": 0, "input_tokens": 0, "cache_read_tokens": 0,
                   "cache_creation_tokens": 0, "output_truth_tokens": 0,
                   "output_estimated_tokens": 0, "thinking_tokens": 0,
                   "output_chars": 0, "output_exact": False, "invocation_dir": None,
                   "context_chars": 0}
        sessions[session_id] = account
    return account


def _commit_message(usage: dict, msg: dict) -> None:
    """消息收口：三件套按 P0 口径落 session 账（§2.2 ③ 双算防护）。"""
    session_id = msg["session"]
    account = _session_account(usage, session_id)
    if msg.get("invocation_dir") and account.get("invocation_dir") is None:
        account["invocation_dir"] = msg["invocation_dir"]
    account["turns"] += 1
    account["input_tokens"] += msg.get("input_tokens") or 0
    account["cache_read_tokens"] += msg.get("cache_read_input_tokens") or 0
    account["cache_creation_tokens"] += msg.get("cache_creation_input_tokens") or 0
    account["output_chars"] += msg.get("text_chars") or 0
    # 外推底座 v2:assistant 内容字符也进 context(会话上下文的一部分)
    account["context_chars"] = (account.get("context_chars") or 0) + (msg.get("text_chars") or 0)
    thinking = msg.get("thinking_est") or 0
    output = msg.get("output_tokens") or 0
    if output > 0:
        # 通道真值链路：output 已含 thinking（P0 W1 实测 126≈95+31）——thinking
        # 估算不加入账面（只留在通知流与对账面），防双算。
        account["output_truth_tokens"] += output
        account["output_exact"] = True
        chars = msg.get("text_chars") or 0
        if chars > 0 and not thinking:
            # 有思考时 output 里混着两部分，字符比不可用——只有纯文本消息才校准。
            _calibrate(usage, output, chars)
    else:
        if thinking:
            account["thinking_tokens"] += thinking
        ratio = (usage.get("calibration") or {}).get("output_chars_per_token") \
            or DEFAULT_OUTPUT_CHARS_PER_TOKEN
        account["output_estimated_tokens"] += round((msg.get("text_chars") or 0) / ratio)


def _calibrate(usage: dict, output_tokens: float, chars: float) -> None:
    """真值/字符数的滚动均值校准比率——跨链路自愈，不靠人工调参。"""
    calibration = usage.setdefault(
        "calibration", {"output_chars_per_token": DEFAULT_OUTPUT_CHARS_PER_TOKEN, "samples": 0}
    )
    samples = calibration.get("samples") or 0
    old = calibration.get("output_chars_per_token") or DEFAULT_OUTPUT_CHARS_PER_TOKEN
    observed = chars / output_tokens
    blended = observed if samples == 0 else (old * samples + observed) / (samples + 1)
    calibration["output_chars_per_token"] = round(blended, 3)
    calibration["samples"] = samples + 1


def _scan_assistant(state: dict, value: dict, usage: dict, dirname: str) -> None:
    """AssistantMessage 行入账：同消息 chunk 合并，新消息收口上一条。"""
    session_id = str(value.get("session_id") or "")
    message_id = str(value.get("message_id") or "")
    if not session_id or not message_id:
        return
    # 最近活跃 session(UserMessage 无 session_id 时的归属锚——SDK 的 asdict
    # 不带它,v3:工具结果回传经此归账,见 _scan_user)
    state["last_session"] = session_id
    msg = state["msg"]
    if msg is None or msg.get("id") != message_id or msg.get("session") != session_id:
        if msg is not None:
            _commit_message(usage, msg)
        pending = usage.setdefault("pending_thinking", {})
        usage_field = value.get("usage") or {}
        state["msg"] = {
            "id": message_id,
            "session": session_id,
            "invocation_dir": dirname,
            "input_tokens": _num(usage_field.get("input_tokens")),
            "cache_read_input_tokens": _num(usage_field.get("cache_read_input_tokens")),
            "cache_creation_input_tokens": _num(usage_field.get("cache_creation_input_tokens")),
            "output_tokens": _num(usage_field.get("output_tokens")),
            "text_chars": _text_chars(value),
            "thinking_est": pending.pop(session_id, None),
        }
        return
    # 同一消息的后续 chunk：usage 各 chunk 相同（不重取），文本取更满的一份。
    msg["text_chars"] = max(msg.get("text_chars") or 0, _text_chars(value))


# 内容字符→token 的折算比(gpqa 实测标定:377,556 字符 ÷ 3.5 ≈ 107,873,
# 对报出真值 input 112,025,误差 3.7%——工具结果/文本为主的混合内容)。
CONTENT_CHARS_PER_TOKEN = 3.5


def _scan_user(usage: dict, value: dict, state: dict) -> None:
    """UserMessage 行入账:工具结果/用户内容的字符量(外推底座 v3 的主料)。

    会话的 input 大头是逐轮回传的工具结果(trace 实测:工具结果字符 98 万
    vs assistant 内容 7.6 万)——thinking 估算不含它们(v1 外推保守 12 倍的
    根因)。累计进 session 账的 ``context_chars``,外推底座用它折 token。

    **v3 修(12091536 实锤)**:SDK 的 UserMessage asdict 不带 session_id
    (350 行 98 万字符全被首判空丢弃,账面 context_chars=0——外推追不上
    实耗 200 倍剪刀差的直接根因)。归属规则:UserMessage 无 session 时,
    归到本 invocation 的在飞消息 session(工具结果是它的回传;单文件单
    会话常态);在飞也没有则跳过(会话尚未开张)。
    """
    session_id = str(value.get("session_id") or "")
    if not session_id and isinstance(state, dict):
        msg = state.get("msg")
        if isinstance(msg, dict):
            session_id = str(msg.get("session") or "")
        if not session_id:
            session_id = str(state.get("last_session") or "")
    if not session_id:
        return
    account = _session_account(usage, session_id)
    chars = 0
    content = value.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict):
                chars += len(str(block.get("content") or ""))
    account["context_chars"] = (account.get("context_chars") or 0) + chars


def _scan_system(usage: dict, value: dict) -> None:
    """thinking_tokens 通知：累计估算，挂到 session 的 pending 上等消息收口。"""
    if value.get("subtype") != "thinking_tokens":
        return
    data = value.get("data") or {}
    est = data.get("estimated_tokens")
    if isinstance(est, bool) or not isinstance(est, (int, float)) or est < 0:
        return
    session_id = str(value.get("session_id") or data.get("session_id") or "")
    if session_id:
        usage.setdefault("pending_thinking", {})[session_id] = float(est)


def _reconcile(usage: dict, value: dict, state: dict) -> None:
    """ResultMessage 的 model_usage 对账 + **真值补账**（P1 §2.1/§2.2）。

    部分网关逐消息 usage 全零（1.95 演示链路实测：124 行 input 全 0），真值只
    在终局 ResultMessage——只认逐消息会全程漏 input。补账按差额式：报出值 −
    已计值（含在飞消息），只补缺口；逐消息本来就准的链路差额≈0，不双算。
    output 真值按 Anthropic 口径**已含 thinking**（P0 W1:126≈95+31）——净补值
    先扣掉已计的 thinking 估算,再补 output;被真值覆盖的在飞消息各计数面就地
    清零,防它收口时重复入账。

    中断/被杀的 invocation 无 ResultMessage——拿不到真值,以逐消息自累计为准
    （设计如此,不是缺陷）;thinking 的 CLI 估算在真值链路里不额外加
    （_commit_message 同规则）,防 output 真值 + thinking 估算双算。
    """
    session_id = str(value.get("session_id") or "")
    model_usage = value.get("model_usage") or {}
    if not session_id or not isinstance(model_usage, dict):
        return
    totals = {"inputTokens": 0, "outputTokens": 0, "thinkingTokens": 0,
              "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0}
    for entry in model_usage.values():
        if isinstance(entry, dict):
            for key in totals:
                totals[key] += _num(entry.get(key))
    account = _session_account(usage, session_id)
    # 真值到达＝本笔 query 的消息已收完:先把在飞消息按正常口径物化入账
    # (差额比较只对已物化账面做,否则在飞的「看见」会被当成「已计」然后丢),
    # 再做纯账面差额。result 之后同文件不会再有本消息的 chunk。
    open_msg = state.get("msg") if isinstance(state.get("msg"), dict) else None
    if open_msg is not None and open_msg.get("session") == session_id:
        _commit_message(usage, open_msg)
        state["msg"] = None

    # ── 差额式真值补账（只对已物化账面）──
    if totals["inputTokens"] > account.get("input_tokens", 0):
        account["input_tokens"] = totals["inputTokens"]
    if totals["cacheReadInputTokens"] > account.get("cache_read_tokens", 0):
        account["cache_read_tokens"] = totals["cacheReadInputTokens"]
    if totals["cacheCreationInputTokens"] > account.get("cache_creation_tokens", 0):
        account["cache_creation_tokens"] = totals["cacheCreationInputTokens"]
    # output 真值已含 thinking(P0 W1 实测口径):同会话的文本估算就地作废
    # (被真值覆盖),净补值再扣已计 thinking 估算。
    if totals["outputTokens"] > 0:
        account["output_estimated_tokens"] = 0
        net_output = totals["outputTokens"] - account.get("thinking_tokens", 0)
        if net_output > account.get("output_truth_tokens", 0):
            account["output_truth_tokens"] = net_output
        account["output_exact"] = True
    usage.setdefault("reconcile", {})[session_id] = {
        "reported_input_tokens": round(totals["inputTokens"]),
        "reported_output_tokens": round(totals["outputTokens"]),
        "reported_thinking_tokens": round(totals["thinkingTokens"]),
        "trueup_applied": bool(totals["inputTokens"] > 0 or totals["outputTokens"] > 0),
    }


def _scan_file(path: Path, state: dict, usage: dict, dirname: str) -> None:
    """从持久化 offset 追增量。只认完整行；半行留待下次（写侧 append-only）。"""
    try:
        size = path.stat().st_size
    except OSError:
        return
    if size <= state["offset"]:
        return
    try:
        with path.open("rb") as handle:
            handle.seek(state["offset"])
            blob = handle.read()
    except OSError:
        return
    last_nl = blob.rfind(b"\n")
    if last_nl < 0:
        return  # 一行未写完，下次再来
    state["offset"] += last_nl + 1
    for line in blob[: last_nl + 1].splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue  # 坏行不计，offset 已过——fail-open
        if not isinstance(row, dict):
            continue
        row_type = str(row.get("type") or "")
        value = row.get("value")
        value = value if isinstance(value, dict) else {}
        if row_type == "AssistantMessage":
            _scan_assistant(state, value, usage, dirname)
        elif row_type == "SystemMessage":
            _scan_system(usage, value)
        elif row_type == "UserMessage":
            _scan_user(usage, value, state)
        elif row_type == "ResultMessage":
            _reconcile(usage, value, state)


def _role_map(run_dir: Path) -> dict[str, str]:
    """出：trace 目录名 → slot。父调用从盘上事实推导。

    两个来源：域 agent 走 spawn.json+handoff_brief（invocation_id =
    brief_id:reap_mark）；基线 agent 不发车、无 spawn 记账——读它在 run 根
    落的 ``invocation.json`` 握手件（``_run_role`` 写入，同构 sha256 目录名）。
    """
    roles: dict[str, str] = {}
    invocations = run_dir / INVOCATIONS
    if invocations.is_dir():
        # 基线握手件在 invocations 根下(``<digest>.invocation.json``——不进
        # trace 目录:InvocationTrace 以 mkdir(exist_ok=False) 独创目录,握手
        # 先建目录会让基线部署 File exists 崩。
        for handshake in invocations.glob("*.invocation.json"):
            try:
                record = json.loads(handshake.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            role = str(record.get("role") or "")
            digest = handshake.name[: -len(".invocation.json")]
            if role and digest:
                roles.setdefault(digest, role)
    folders = list((run_dir / "domains").glob("*/"))
    kernel = run_dir / "kernel"
    if kernel.is_dir():
        folders.append(kernel)
    for folder in folders:
        slot = folder.name
        for spawn_path in folder.glob("c*-r*/spawn.json"):
            try:
                record = json.loads(spawn_path.read_text(encoding="utf-8"))
                brief = json.loads(
                    (spawn_path.parent / "handoff_brief.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                continue
            reap_mark = str(record.get("reap_mark") or "")
            brief_id = str(brief.get("brief_id") or "")
            if not reap_mark or not brief_id:
                continue
            roles[_digest_invocation(f"{brief_id}:{reap_mark}")] = slot
    return roles


def _stop_snapshot_of(run_dir: Path, session_id: str, usage: dict) -> dict | None:
    """出:该会话所属 invocation 工作区的停牌快照(token_stop.json)。

    路径推导:session 账的 invocation_dir → 该目录若归属某域工作区
    (spawn 记账/握手推导出的 role 工作区),读其 token_stop.json。
    基线 agent 的握手件不含工作区,快照缺席(基线停牌时对账经 run 根
    的世界面兜底——本函数返回 None,对账跳过,不是错误)。
    """
    account = (usage.get("sessions") or {}).get(session_id) or {}
    dirname = str(account.get("invocation_dir") or "")
    if not dirname:
        return None
    invocations = Path(run_dir) / INVOCATIONS
    workspace = None
    # 域 agent:invocation 目录名 = sha256(brief_id:reap_mark),遍历域工作区
    # 匹配 spawn 记账
    for folder in list((Path(run_dir) / "domains").glob("*/")) + [Path(run_dir) / "kernel"]:
        for spawn_path in folder.glob("c*-r*/spawn.json"):
            try:
                record = json.loads(spawn_path.read_text(encoding="utf-8"))
                brief = json.loads(
                    (spawn_path.parent / "handoff_brief.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                continue
            reap_mark = str(record.get("reap_mark") or "")
            brief_id = str(brief.get("brief_id") or "")
            if reap_mark and brief_id and \
                    _digest_invocation(f"{brief_id}:{reap_mark}") == dirname:
                workspace = spawn_path.parent
                break
        if workspace is not None:
            break
    if workspace is None:
        return None
    try:
        marker = json.loads((workspace / "token_stop.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return marker if isinstance(marker, dict) else None


def _inflight_known(usage: dict, session_id: str) -> float:
    """出：该会话在飞消息的已知量(零逐消息链路自举上下文规模的依据)。"""
    ratio = (usage.get("calibration") or {}).get("output_chars_per_token") \
        or DEFAULT_OUTPUT_CHARS_PER_TOKEN
    for state in (usage.get("files") or {}).values():
        if not isinstance(state, dict):
            continue
        msg = state.get("msg")
        if not isinstance(msg, dict) or msg.get("session") != session_id:
            continue
        output = msg.get("output_tokens") or 0
        return (
            (msg.get("input_tokens") or 0)
            + (msg.get("cache_read_input_tokens") or 0)
            + (msg.get("cache_creation_input_tokens") or 0)
            + (output if output > 0 else
               round((msg.get("text_chars") or 0) / ratio) + (msg.get("thinking_est") or 0))
        )
    return 0.0


def _summarize(usage: dict, run_dir: Path, now: float) -> dict:
    """收口账面：总消耗、预算面、per_role、口径标注。

    在飞消息（最后一条，chunk 可能还在流）的已知量以**临时派生值**计入
    spent——每次 summarize 从 ``files[].msg`` 现算、不落账，后续 chunk 到达
    只是替换这个派生值，不存在双算；这让单条长消息生成期间账面也是活的
    （input 随首 chunk 已知）。commit 后从派生路径自然消失、进正式账。
    """
    roles = _role_map(run_dir)
    per_role: dict[str, float] = {}
    spent = 0.0
    exact_outputs = False
    from tuner import token_budget

    metric = (token_budget.read(run_dir) or {}).get("metric") or "total"
    # 口径(预算账的 metric 字段,缺省 total):全字段 raw 1:1、无折算(2026-12-09
    # 用户裁定——缓存 token 照算);io = 不计 cache 读(显式配置才生效)。
    # 账面各分量始终照记,预算线按口径取数。
    count_cache_read = metric != "io"
    for account in usage.get("sessions", {}).values():
        if not isinstance(account, dict):
            continue
        total = (
            account.get("input_tokens", 0)
            + ((account.get("cache_read_tokens", 0)) if count_cache_read else 0)
            + account.get("cache_creation_tokens", 0)
            + account.get("output_truth_tokens", 0)
            + account.get("output_estimated_tokens", 0)
            + account.get("thinking_tokens", 0)
        )
        spent += total
        if account.get("output_exact"):
            exact_outputs = True
        slot = roles.get(str(account.get("invocation_dir") or ""))
        if slot:
            per_role[slot] = per_role.get(slot, 0.0) + total
    inflight = 0.0
    ratio = (usage.get("calibration") or {}).get("output_chars_per_token") \
        or DEFAULT_OUTPUT_CHARS_PER_TOKEN
    for dirname, state in (usage.get("files") or {}).items():
        msg = state.get("msg") if isinstance(state, dict) else None
        if not isinstance(msg, dict):
            continue
        output = msg.get("output_tokens") or 0
        partial = (
            (msg.get("input_tokens") or 0)
            + ((msg.get("cache_read_input_tokens") or 0) if count_cache_read else 0)
            + (msg.get("cache_creation_input_tokens") or 0)
            + (output if output > 0 else
               round((msg.get("text_chars") or 0) / ratio) + (msg.get("thinking_est") or 0))
        )
        inflight += partial
        if output > 0:
            exact_outputs = True
        slot = roles.get(str(dirname))
        if slot:
            per_role[slot] = per_role.get(slot, 0.0) + partial
    usage["inflight_tokens"] = round(inflight)
    usage["accounting_scope"] = (
        "output_exact" if exact_outputs else ("output_estimated" if spent + inflight > 0 else None)
    )
    # ── 下界外推(P2 补全:零逐消息链路的会话内提前停牌依据)──
    # 只对「真值不可得」的会话估计:每轮 input ≥ 当时上下文规模(逐轮全量
    # 重读是下界),上下文规模自举自该会话**外推专用底座**——thinking 估算
    # +输出估算+在飞消息已知量。外推 = Σ_{k=1..n} C(k) 的梯形近似
    # (n×C(n)/2,n≥2;C(n),n=1)。
    #
    # 底座纪律(12090701 验收对账实锤的 1500 倍高估根因):
    # ①绝不混入补账后的真值面(input/cache/output_truth)——真值落地后该
    #   会话的外推本该缺席,若拿真值当上下文再乘轮数就是量级爆炸;
    # ②激活判据看真值面而非「metered 合计」——只有 input/cache 真值全零
    #   (零逐消息链路)才外推;估算面(thinking/输出估算)非零不算。
    extrapolated = {}
    for session_id, account in usage.get("sessions", {}).items():
        if not isinstance(account, dict):
            continue
        turns = account.get("turns", 0) or 0
        if turns <= 0:
            continue
        truth_face = (
            account.get("input_tokens", 0) + account.get("cache_read_tokens", 0)
            + account.get("cache_creation_tokens", 0)
            + account.get("output_truth_tokens", 0)
        )
        if truth_face > 0:
            continue  # 真值已在:判定吃真值,外推缺席(不引入估计误差)
        # 底座 v2(12090745 实测标定,误差 3.7%):上下文 token 规模 ≈
        # 内容字符(工具结果+assistant 文本)/3.5 + thinking 估算。v1 只吃
        # thinking(保守 12 倍)——input 的大头是工具结果回传,字符量在
        # trace 里现成,UserMessage 扫描累计进 context_chars。
        content_tokens = round((account.get("context_chars") or 0) / CONTENT_CHARS_PER_TOKEN)
        context_now = content_tokens + (
            account.get("thinking_tokens", 0)
            + account.get("output_estimated_tokens", 0)
        )
        if context_now == 0:
            context_now = _inflight_known(usage, session_id)
        if turns >= 2 and context_now > 0:
            extrapolated[session_id] = round(turns * context_now / 2)
        elif context_now > 0:
            extrapolated[session_id] = round(context_now)
    usage["extrapolation"] = {
        "lower_bound_tokens": extrapolated,
        "basis": "zero-per-message link: per-turn input >= context size (full re-read); "
                  "context bootstrapped ONLY from thinking/output estimates + inflight knowns "
                  "(never the true-up face)",
    }
    budget = token_budget.read(run_dir)
    effective = (budget or {}).get("effective_tokens")
    live_spent = spent + inflight  # 预算面吃活账(含在飞派生值);对账面只吃已收口账
    usage["budget"] = {
        "effective_tokens": effective,
        "metric": metric,
        "spent_tokens": round(live_spent),
        "lower_bound_spent_tokens": round(live_spent + sum(extrapolated.values())),
        "remaining_tokens": round(effective - live_spent) if effective is not None else None,
        "exhausted": bool(effective is not None and live_spent >= effective),
    }
    usage["per_role"] = {slot: round(value) for slot, value in sorted(per_role.items())}
    for session_id, entry in usage.get("reconcile", {}).items():
        if not isinstance(entry, dict):
            continue
        account = usage.get("sessions", {}).get(session_id) or {}
        entry["meter_input_tokens"] = account.get("input_tokens", 0)
        entry["meter_output_tokens"] = (account.get("output_truth_tokens", 0)
                                         + account.get("output_estimated_tokens", 0))
        entry["meter_thinking_tokens"] = account.get("thinking_tokens", 0)
    # 停牌外推对账(§2.2 补全):interrupt 收口时 ResultMessage 带来该会话
    # 精确真值——与**停牌快照**(token_stop.json 落盘时的判定值,collect 侧
    # 写入)比对,误差率落 reconcile 面(extrapolation_error_pct)。
    # 快照纪律(12090701 实锤的时序 bug):真值落地后再拿当时的外推面比对,
    # 拿到的是被真值污染后的外推——对账必须在快照与真值之间,不在两个
    # 会变的账面之间。真值信号(metered)触发的停牌快照即 spent 本身,
    # 误差恒 0,不记。
    for session_id, entry in usage.get("reconcile", {}).items():
        if not isinstance(entry, dict) or "extrapolation_error_pct" in entry:
            continue
        stop_snapshot = _stop_snapshot_of(run_dir, session_id, usage)
        if stop_snapshot is None:
            continue
        stopped_at = stop_snapshot.get("spent_at_stop")
        if stopped_at is None or stopped_at <= 0:
            continue
        # metered 信号的快照就是 meter 口径数(含 cache/真值补账),与
        # reported(网关三字段)不同面——对账无意义(12091436 实锤误记
        # -6612.8%:29.6M 含 cache 的 spent vs 662k 不含 cache 的 reported)。
        # 只记 lower_bound 信号的外推误差;metered 只留信号标注。
        if stop_snapshot.get("signal") == "metered":
            entry["stop_signal"] = "metered"
            continue
        reported = (entry.get("reported_input_tokens", 0)
                    + entry.get("reported_output_tokens", 0)
                    + entry.get("reported_thinking_tokens", 0))
        if reported > 0:
            entry["extrapolation_error_pct"] = round(
                (reported - stopped_at) / reported * 100, 1)
            entry["extrapolated_lower_bound"] = round(stopped_at)
            entry["stop_signal"] = stop_snapshot.get("signal")
    reported = {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0}
    for entry in usage.get("reconcile", {}).values():
        if isinstance(entry, dict):
            reported["input_tokens"] += entry.get("reported_input_tokens", 0) or 0
            reported["output_tokens"] += entry.get("reported_output_tokens", 0) or 0
            reported["thinking_tokens"] += entry.get("reported_thinking_tokens", 0) or 0
    # meter 口径合计遍历全部 session(无 ResultMessage 的中断会话只有 meter 数)
    meter_total = 0.0
    for account in usage.get("sessions", {}).values():
        if isinstance(account, dict):
            meter_total += (
                account.get("input_tokens", 0) + account.get("cache_read_tokens", 0)
                + account.get("cache_creation_tokens", 0)
                + account.get("output_truth_tokens", 0)
                + account.get("output_estimated_tokens", 0)
                + account.get("thinking_tokens", 0)
            )
    usage["final_usage"] = {
        "reported": {k: round(v) for k, v in reported.items()},
        "reported_total": round(sum(reported.values())),
        "meter_total_all_fields": round(meter_total),
        "per_role": usage["per_role"],
        "sessions_counted": len(usage.get("reconcile", {})),
        "sessions_total": len(usage.get("sessions", {})),
    }
    usage["updated_epoch"] = now
    return usage


def read_usage(run_dir: Path) -> dict | None:
    """出：盘上的 token 账面（展示面只读，不跑计量）。

    follow/pane/快照从这里取数——账面由 collect 轮询与 world_checks 查6 的
    refresh/finalize 维护；读方永远不触发计量（观察者不写世界）。
    """
    return _read_usage(Path(run_dir))


def refresh(run_dir: Path, *, now: float | None = None) -> dict:
    """幂等增量刷新 ``state/token-usage.json``。fail-open：读错记 ``meter_error``。

    挂点：collect 轮询步进（agent 在飞的时段，秒级新鲜度）与 collect 终态
    收口（:func:`finalize`）；follow/pane/world_checks 只读账面，不跑计量。
    在飞消息（最后一条，chunk 可能还在流）保持未收口——跨刷新边界不断链，
    终态由 finalize 收口。
    """
    run_dir = Path(run_dir)
    now = time.time() if now is None else now
    usage = _read_usage(run_dir) or _new_usage(now)
    usage["meter_error"] = None
    invocation_root = run_dir / INVOCATIONS
    if not invocation_root.is_dir():
        dirnames = []  # 没有 invocation ＝ 没烧 token,不是错误(老 run/前置阶段)
    else:
        try:
            dirnames = sorted(e.name for e in invocation_root.iterdir() if e.is_dir())
        except OSError as exc:
            usage["meter_error"] = f"invocations 不可读: {exc}"
            atomic_write_json(run_dir / USAGE, usage)
            return usage
    for dirname in dirnames:
        _scan_file(invocation_root / dirname / "events.jsonl",
                   _file_state(usage, dirname), usage, dirname)
    usage = _summarize(usage, run_dir, now)
    atomic_write_json(run_dir / USAGE, usage)
    return usage


def finalize(run_dir: Path, *, now: float | None = None) -> dict:
    """终态收口：invocation 进程已死,把仍在飞的消息（最后一条）落账。

    collect 观察到进程退出后调用；普通 refresh 不收口在飞消息——chunk 还在流,
    提前收口会把后续 chunk 记成新一轮。幂等:再调一次没有在飞消息即无操作。
    """
    run_dir = Path(run_dir)
    now = time.time() if now is None else now
    usage = _read_usage(run_dir) or _new_usage(now)
    usage["meter_error"] = None
    invocation_root = run_dir / INVOCATIONS
    if not invocation_root.is_dir():
        dirnames = []
    else:
        try:
            dirnames = sorted(e.name for e in invocation_root.iterdir() if e.is_dir())
        except OSError as exc:
            usage["meter_error"] = f"finalize 扫描失败: {exc}"
            dirnames = []
    for dirname in dirnames:
        state = _file_state(usage, dirname)
        _scan_file(invocation_root / dirname / "events.jsonl", state, usage, dirname)
        if state.get("msg") is not None:
            _commit_message(usage, state["msg"])
            state["msg"] = None
    usage = _summarize(usage, run_dir, now)
    atomic_write_json(run_dir / USAGE, usage)
    return usage


def display_lines(usage: dict | None) -> list[str]:
    """出：人可读的预算/消耗行（follow 看板与 key_lines 共用的单一来源）。"""
    if not isinstance(usage, dict):
        return []
    budget = usage.get("budget") or {}
    spent = budget.get("spent_tokens")
    if spent is None:
        return []
    error = usage.get("meter_error")
    if error:
        return [f"Token 消耗：计量失明（{error}）"]
    effective = budget.get("effective_tokens")
    # 口径标注只留在账面 JSON 的 accounting_scope 字段与设计文档里,不上界面
    # 文字(2026-12-09 用户裁定:展示行保持干净;估算/真值的切换本质是账面校正,
    # 对账细节由 reconcile 面与方案文档承载)。
    lines = []
    if effective is None:
        lines.append(f"Token 消耗 已耗 {_human(spent)}")
    else:
        ratio = (spent / effective) if effective else 0
        lines.append(
            f"Token 预算 已耗 {_human(spent)}/{_human(effective)} （{ratio:.0%}"
            + (" ·已超限" if budget.get("exhausted") else "") + "）"
        )
    for slot, value in (usage.get("per_role") or {}).items():
        lines.append(f"  {slot}: {_human(value)}")
    return lines


def _human(value: float) -> str:
    n = float(value)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 10_000:
        return f"{n / 1_000:.0f}k"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return f"{n:.0f}"
