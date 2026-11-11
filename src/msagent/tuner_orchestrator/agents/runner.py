"""把角色装配描述变成一次真实的 claude 会话（SB1-2：runner seam 换 claude CLI）。

**本模块是 ``tuner_orchestrator`` 里唯一决定「一次 agent 调起长什么样」的地方。**
它把 :class:`~msagent.tuner_orchestrator.agents.registry.AgentRequest` 变成一个
``claude -p`` headless 子进程：按角色开会话专属的脊柱 MCP server（SB1-1）、提示词
走 stdin、跑到底、把 claude 的 JSON 信封归一成 :class:`AgentOutcome`。

与旧底座（msagent bootstrap 栈：建图 → 工具目录绑定 → ``ainvoke`` → 审批中断
应答）的形态对照，退役与直迁照录：

- **审批自动应答面退役**（``_resolve_approvals``／否决名单／轮数上限）。claude
  有自己的权限系统（许可面在
  :mod:`~msagent.tuner_orchestrator.agents.session_config` 按角色配置），没有
  「图执行中挂起等审批」的中间件形态。``AgentRequest.approval_policy`` 保留在
  契约上但不再被消费，``auto_approved`` 恒为空列表——字段与 ``agent_finished``
  键保留为 seam 契约稳定，协调器与 CLI 的装配面不随底座翻版。
- **会话标识不需要再造**：每次调起一个新进程、不带 ``--resume``/``--continue``，
  结构上就是「每次调起新会话」——旧底座要靠 thread_id 带调起序号才有的性质，
  这里由进程边界免费提供。事实一律从状态投影拉取的设计不变，对话历史只是
  token 开销。
- **max_turns 直迁**：``--max-turns`` 旗标，语义同旧 ``recursion_limit``——单次
  调起的护栏，与阶段预算（deadline）是两层。
- **时间预算直迁**：deadline 仍是整次调起的上限，落在子进程超时上；到期走
  TERM → 宽限（:data:`CLEANUP_TIMEOUT_SEC`）→ KILL。
- **失败一律转成 ``ok=False`` 不抛**：网关抖动、claude 未装机、预算耗尽都是常态
  输入，协调器那一步要能退回人工接管。

**收尾结构化回账（S1-4 接线，UPDATE_NOTE 纯文本通道退役）**：会话提示词教 agent
在最终回答里带一个 ``{"handoff_memory": {...五字段...}}`` JSON 块；runner 从结果
文本提取、经 :func:`~msagent.tuner_orchestrator.intents.model.validate_handoff_note`
（UPDATE_NOTE 门禁的同一份校验器——回账面不造第二套标准）校验后装进
``AgentOutcome.closing_note``，协调器入 ``agent_finished`` 事件。提不出／不合
schema＝``None``——回账是增益不是门，会话结论（ok／turns／计数）不因它翻盘。

本机验不了的面照录：claude CLI 侧的旗标名与非交互权限行为（``--max-turns``、
``--output-format json``、``--mcp-config`` 的实测确认、凭证面）属 SB1-6 装机面
实测；本模块验的是脊柱这一侧的调起契约。

**会话配置三件套（SB1-3 角色迁移）**：角色说明（``--append-system-prompt``）、
skill 物化（``<run_dir>/.claude/skills/``）、内置工具配给（``--allowedTools``/
``--disallowedTools``）与外部 MCP 服，全在
:mod:`~msagent.tuner_orchestrator.agents.session_config` 单点拼装，本模块只
接线（调 ``prepare_session``/``session_argv``/``external_mcp_servers`` 三个
口），不另拼第二处——旗标面实测的修正也因此只落一个文件。
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.agents import registry as reg
from msagent.tuner_orchestrator.agents import session_config as sc
from msagent.tuner_orchestrator.agents import spine_mcp
from msagent.tuner_orchestrator.intents import model as im
from msagent.tuner_orchestrator.state.schema import CRITIC_VERDICT_VALUES

__all__ = ["build_critic", "build_runner", "claude_executable", "run_agent"]

# 边界日志的 logger。INFO 级进 app.log：间歇性挂死没法复刻探针，只能让每次
# 调起的免费采样常在——挂死时最后一行边界日志＝挂点前最后一个已知位置。
_log = logging.getLogger("msagent.tuner.runner")

# 子进程超的宽限期：claude 收到 TERM 后给它收尾（MCP 连接清理、日志落盘）的
# 余量，宽限过了仍不退即 KILL 硬杀。时限直迁自旧底座的清理护栏——正常收尾
# 亚秒级，60s 是给挂死现场的；这层只影响「陪等多久」，不影响调起结论必然
# 入账（结论在宽限起点已到手）。Windows 注记：该平台没有优雅 TERM（见
# :func:`_graceful_stop`），宽限段在 Windows 上等不到也不需要等。
CLEANUP_TIMEOUT_SEC = 60.0


def build_runner() -> reg.AgentRunner:
    """出：一个绑定到 claude 底座的 :class:`AgentRunner`。

    返回同步可调用对象：控制面全程同步，本模块内部也全程同步（子进程），
    无异步可收口。**不得抛**：任何异常归一为 ``ok=False``——协调器靠这条
    不崩。

    会话配置三件套不需要在这里绑定：角色说明与工具配给只看角色名，skill
    物化只看 run 目录，两者都从 ``AgentRequest`` 自带信息解析——旧底座
    ``working_dir``（装配根）在 claude 底座下没有对应面，参数随角色 yml
    一并退役。
    """

    def _runner(request: reg.AgentRequest) -> reg.AgentOutcome:
        try:
            return run_agent(request)
        except Exception as exc:  # 契约要求不抛
            return reg.AgentOutcome(ok=False, error=f"{type(exc).__name__}: {exc}")

    return _runner


# ---------------------------------------------------------------- claude 装配


def claude_executable() -> str | None:
    """出：claude 可执行文件路径；找不到为 None。

    解析序：``TUNER_CLAUDE_EXE`` 环境变量（装机面给非缺省路径留的口子）→
    ``shutil.which("claude")``（PATH）。None 由调用方归一为干净失败——调起
    失败是常态输入，不是异常。

    **单源**：``executors/env.py`` 的 claude 版本快照探针也走这里（SB1-6
    条款——claude 版本进 env_versions 快照）：快照必须记**实际会话跑的那份
    claude**，另起一路解析会记错对象。
    """
    override = os.environ.get("TUNER_CLAUDE_EXE")
    if override:
        return override
    return shutil.which("claude")


# 脊柱 MCP 管理器的进程内单例（SB1-1 荐「进程内嵌单例」形态）：runner 是它
# 唯一的调用方，模块级持一份即可；atexit 兜底在 SpineMCP 内部。
_manager: spine_mcp.SpineMCP | None = None
_manager_lock = threading.Lock()


def _spine_mcp() -> spine_mcp.SpineMCP:
    """出：进程内唯一的 :class:`~.spine_mcp.SpineMCP` 管理器。"""
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = spine_mcp.SpineMCP()
        return _manager


def _run_claude(
    argv: list[str],
    prompt: str,
    *,
    cwd: Path | None,
    timeout: float | None,
) -> tuple[int | None, str, str, bool]:
    """起一个 claude 子进程跑到底。

    入：``argv`` 完整命令行（首项是可执行文件）、``prompt`` 从 stdin 喂入的
    提示词（走 stdin 不走 argv——Windows 命令行长度上限装不下带全量投影的
    提示词）、``cwd`` 工作目录、``timeout`` 秒级超时（None＝不限时，仅
    max_turns 一层护栏）。
    出：``(退出码, stdout, stderr, 是否超时)``。

    超时纪律 TERM → 宽限 → KILL：到期先优雅收停（:func:`_graceful_stop`），
    给 :data:`CLEANUP_TIMEOUT_SEC` 收尾余量；仍不退即硬杀收尸
    （:func:`_final_kill`）。语义沿旧底座「结论先行」的清理护栏——超时路径上
    结论（超时归一）在宽限起点就成立，宽限与 KILL 只影响「陪等多久」。
    """
    proc = subprocess.Popen(  # noqa: S603 - 路径经 claude_executable seam，测试面可注入
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(cwd) if cwd is not None else None,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    timed_out = False
    try:
        if timeout is None:
            out, err = proc.communicate(prompt)
        else:
            out, err = proc.communicate(prompt, timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _log.info("runner: 超时，收停子进程（pid=%s）", proc.pid)
        _graceful_stop(proc)
        try:
            out, err = proc.communicate(timeout=CLEANUP_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            _log.warning(
                "runner: 宽限 %.0fs 内未退，KILL 收尸（pid=%s）",
                CLEANUP_TIMEOUT_SEC,
                proc.pid,
            )
            _final_kill(proc)
            out, err = proc.communicate()
    return proc.returncode, out, err, timed_out


def _graceful_stop(proc: subprocess.Popen) -> None:
    """尽力收停（第一刀）。

    POSIX：``terminate()``＝SIGTERM——优雅形态，宽限段等的就是它。Windows：
    ``terminate()`` 本就是硬杀（无信号层），且 claude 在该平台常以 ``.cmd``
    壳起进程（npm shim），只杀直子会留孤儿占住 stdout/stderr 管道——宽限
    等不来 EOF、白陪挂（本机实测即此形）；故用 ``taskkill /T`` 连树收割，
    语义仍是硬杀，把树收干净后宽限段自然立即返回。
    """
    if os.name == "nt":
        subprocess.run(  # noqa: S603, S607 - 平台收停原语，PID 来自自有子进程
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            capture_output=True,
            check=False,
        )
    else:
        proc.terminate()


def _final_kill(proc: subprocess.Popen) -> None:
    """硬杀收尸（第二刀）。POSIX：``kill()``；Windows：树杀再执行一次（幂等）。"""
    if os.name == "nt":
        subprocess.run(  # noqa: S603, S607 - 同上
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            capture_output=True,
            check=False,
        )
    else:
        proc.kill()


def _parse_envelope(stdout: str) -> dict[str, Any] | None:
    """入：``stdout`` claude 的输出。出：结果信封（dict）；解不出为 None。

    ``claude -p --output-format json`` 理应整段输出恰好一个 JSON 对象；宽限
    的是**行级杂音**（版本横幅、代理警告之类）——从尾部找最后一个能解析的
    ``{`` 开头行，而不是全文扫描拼凑：信封永远在最后，中间的杂音不值得为它
    建解析规则。
    """
    text = (stdout or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
        for line in reversed(text.splitlines()):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                parsed = json.loads(line)
            except ValueError:
                continue
            break
    return parsed if isinstance(parsed, dict) else None


# ---------------------------------------------------------------- 会话调起


def run_agent(request: reg.AgentRequest) -> reg.AgentOutcome:
    """跑一次 claude 会话并归一化结果。

    入：``request`` 调起输入。出：:class:`AgentOutcome`。

    形态：skill 物化进 run 目录（:func:`sc.prepare_session`，claude 以项目
    skill 发现、会话 cwd＝run 目录）→ 起会话专属 MCP server → ``claude -p``
    子进程（cwd＝run 目录，与旧 ``AgentContext.working_dir`` 同一条纪律——
    提示词说「你的文件在 run 目录」，shell cwd 就得真在那）→ 跑到底 →
    信封归一。

    提交计数取自事件流而非 agent 自述：**claude 说自己提了几条不作数**，事件
    流里有几条才作数（工具经 MCP 直达通道，计数路径不变）。
    """
    if request.role not in sc.SESSION_ROLES:
        return reg.AgentOutcome(
            ok=False,
            error=(
                f"角色 {request.role} 不开 MCP 会话"
                f"（可调起：{sorted(sc.SESSION_ROLES)}；critic 走 build_critic"
                " 的无工具一次性审查）"
            ),
        )
    before = _channel_counts(request.channel)
    if request.deadline is not None and time.monotonic() > request.deadline:
        return reg.AgentOutcome(ok=False, error="调起前时间预算已耗尽——不再起会话")
    exe = claude_executable()
    if exe is None:
        return reg.AgentOutcome(
            ok=False,
            error="找不到 claude 可执行文件（TUNER_CLAUDE_EXE 或 PATH）"
            "——claude 底座未装机",
        )
    sc.prepare_session(request.role, Path(request.run_dir).resolve())
    try:
        handle = _spine_mcp().open_session(
            request.role,
            channel=request.channel,
            tester=request.tester,
            bound=request.bound,
            caller=request.caller,
            lab=request.lab,
            extra_servers=sc.external_mcp_servers(request.role),
        )
    except Exception as exc:
        return reg.AgentOutcome(
            ok=False,
            error=f"脊柱 MCP 会话开不起来（{type(exc).__name__}: {exc}）",
        )
    _log.info(
        "runner: claude 会话进入（%s，port=%d，turns 上限 %d，prompt %d 字符）",
        request.role,
        handle.port,
        request.max_turns,
        len(request.prompt),
    )
    try:
        argv = [
            exe,
            "-p",
            "--output-format",
            "json",
            "--max-turns",
            str(int(request.max_turns)),
            *sc.session_argv(request.role),
            "--mcp-config",
            str(handle.config_path),
        ]
        timeout = None
        if request.deadline is not None:
            timeout = max(request.deadline - time.monotonic(), 0.0)
        try:
            rc, out, err, timed_out = _run_claude(
                argv, request.prompt,
                cwd=Path(request.run_dir).resolve(), timeout=timeout,
            )
        except OSError as exc:
            return reg.AgentOutcome(
                ok=False,
                error=f"claude 子进程起不来（{type(exc).__name__}: {exc}）",
            )
        counts = _delta(before, _channel_counts(request.channel))
        if timed_out:
            # 预算到期：与其它失败同一条归一（不抛、退回人工），文案单列——
            # 排查方向完全不同（预算与挂死 vs 会话缺陷）。turns 留空：截断路径
            # 拿不到可信的轮数，"没跑"与"跑了很久被截断"的处置不同
            return reg.AgentOutcome(
                ok=False,
                error=(
                    "调起达时间预算被截断（claude 子进程已 TERM→宽限→KILL；"
                    "详见 stop_reason=budget_exhausted）"
                ),
                turns=None,
                intents=counts["intents"],
                accepted=counts["accepted"],
                denied=counts["denied"],
            )
        _log.info("runner: claude 会话返回（rc=%s）", rc)
        if rc != 0:
            return reg.AgentOutcome(
                ok=False,
                error=f"claude 退出码 {rc}",
                detail=f"stderr 尾：{err[-2000:]}" if err else "",
                intents=counts["intents"],
                accepted=counts["accepted"],
                denied=counts["denied"],
            )
        envelope = _parse_envelope(out)
        if envelope is None:
            return reg.AgentOutcome(
                ok=False,
                error="claude 输出不是合法的 JSON 信封（--output-format json）",
                detail=f"stdout 尾：{out[-2000:]}" if out else "",
                intents=counts["intents"],
                accepted=counts["accepted"],
                denied=counts["denied"],
            )
        subtype = str(envelope.get("subtype") or "")
        is_error = bool(envelope.get("is_error"))
        raw_turns = envelope.get("num_turns")
        turns = int(raw_turns) if isinstance(raw_turns, (int, float)) else None
        result_text = str(envelope.get("result") or "")
        if is_error or subtype != "success":
            if subtype == "error_max_turns":
                # 轮次上限：会话真跑过（turns 有值），被 --max-turns 截断——
                # 处置在提示词与工具可达性，与预算截断（turns=None）分流
                error = (
                    f"claude 会话达轮次上限被截断（--max-turns="
                    f"{request.max_turns}）"
                )
            else:
                error = (
                    "claude 会话未正常收尾"
                    f"（subtype={subtype or '（空）'}{'，is_error' if is_error else ''}）"
                )
            return reg.AgentOutcome(
                ok=False,
                error=error,
                detail=result_text[-2000:],
                turns=turns,
                intents=counts["intents"],
                accepted=counts["accepted"],
                denied=counts["denied"],
                last_message=result_text,
            )
        return reg.AgentOutcome(
            ok=True,
            turns=turns,
            intents=counts["intents"],
            accepted=counts["accepted"],
            denied=counts["denied"],
            # 结束语一并带回。**早停只能从它看出来**：计数说得出"提了几条"，
            # 说不出"它为什么认为自己做完了"。
            last_message=result_text,
            closing_note=_closing_note(result_text),
        )
    finally:
        try:
            _spine_mcp().close_session(handle)
        except Exception:  # noqa: BLE001 - 收尾不拦路：守护线程伺服，临时目录有 atexit 兜底
            _log.warning(
                "MCP 会话收尾异常（role=%s）", request.role, exc_info=True
            )


# ---------------------------------------------------------------- 收尾回账

# 提取收尾 JSON 块的锚：```json ... ``` 或 ``` ... ``` 围栏（模型给的格式），
# 以及裸 JSON 兜底。
_FENCED_JSON = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _closing_note(text: str) -> Any:
    """入：``text`` claude 的最终回答。出：结构化回账（五字段 dict 或旧形态
    字符串）；提不出／不合 schema 为 None。

    候选序＝**从尾往头**：收尾块按约定是回答的最后一段，先看最后的围栏；围栏
    全不合法再试裸 JSON（整段、再到最外层花括号跨度）。每个候选都要过
    :func:`~msagent.tuner_orchestrator.intents.model.validate_handoff_note`
    ——UPDATE_NOTE 门禁的同一份校验器，回账面不造第二套标准。
    """
    if not text:
        return None
    for candidate in reversed(_FENCED_JSON.findall(text)):
        note = _adopt_closing_json(candidate)
        if note is not None:
            return note
    note = _adopt_closing_json(text)
    if note is not None:
        return note
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        return _adopt_closing_json(text[start : end + 1])
    return None


def _adopt_closing_json(candidate: str) -> Any:
    """入：``candidate`` 一段可能是回账 JSON 的文本。出：采纳的
    ``handoff_memory`` 值；不是／不合法为 None。

    不合 schema 只告警不拦——回账是增益不是门；schema 问题的可见面是
    ``closing_note=None``，教它的是提示词（SB1-3），不是这里。
    """
    try:
        parsed = json.loads(candidate)
    except ValueError:
        return None
    if not isinstance(parsed, dict) or "handoff_memory" not in parsed:
        return None
    memory = parsed["handoff_memory"]
    if not memory:
        return None
    problems = im.validate_handoff_note(parsed)
    if problems:
        _log.warning(
            "收尾回账不合 schema（%s）——按无回账处理", "；".join(problems)
        )
        return None
    return memory


# ---------------------------------------------------------------- 计数口径


def _channel_counts(channel: Any) -> tuple[int, int, int]:
    """入：``channel`` 写入通道。出：``(已提交数, 已接纳数, 被拒条数)``。

    从事件流数，不问 agent。它自述提了几条不作数——事件流里有几条才作数。

    **被拒数也必须从事件流数。** 原先它是 ``提交 - 接纳`` 算出来的，于是
    ``REQUEST``（只读取事实的正常路径，本就没有"接纳/拒绝"之分）被全算成了拒绝：
    真机一次调起 5 条 intent（3 条 REQUEST + 2 条提案，1 条提案被接纳），报出
    ``denied: 4``，而事件流里只有 1 条 ``policy_denial``。测试会话核出了这处不吻合。
    这是我自己立的规矩（"从事件流数，不信自述"）在同一个函数里破了一半。

    **按 ``intent_id`` 去重**：门禁逐条规则各写一条事件（规则名是审计的分组键），
    一条提案撞两条规则会写两条事件，而被拒的提交仍是一条。
    """
    store = getattr(channel, "store", None)
    if store is None:
        return (0, 0, 0)
    submitted = len(store.events(event_type="intent_submitted"))
    accepted = len(store.events(event_type="intent_accepted"))
    denied_ids = {
        (event.get("payload") or {}).get("intent_id")
        for event in store.events(event_type="policy_denial")
    }
    return (submitted, accepted, len(denied_ids - {None}))


def _delta(before: tuple[int, int, int], after: tuple[int, int, int]) -> dict[str, int]:
    """入：调起前后的 ``(提交, 接纳, 被拒)`` 计数。出：本次的三项增量。

    三项不构成"提交 = 接纳 + 被拒"：差额是 ``REQUEST`` 这类被正常服务、既未转成
    任务也未被拒的提交。硬让它们相等，就只能把其中一类算错。
    """
    return {
        "intents": max(after[0] - before[0], 0),
        "accepted": max(after[1] - before[1], 0),
        "denied": max(after[2] - before[2], 0),
    }


# ---------------------------------------------------------------- 独立审查

# 审查结论的封闭词表，真同源自 schema（此前手抄三值而 schema/executors 各执一词，
# redirect 在 op_machine 有消费分支却在这里产不出——真机 1.95 round 2 的 +8.299%
# 真收益被「证据三缺」终审烧掉，回炉通道机制上不可达）
CRITIC_VERDICTS: tuple[str, ...] = CRITIC_VERDICT_VALUES

# 单份证据读入提示词的上限。证据是给审查者看的，太大的交付件（采集 CSV）不该整份
# 塞进去——截断并说明比塞爆上下文强，而**说明被截断**比静默截断强：它据此知道
# 自己看到的不是全部。
MAX_EVIDENCE_BYTES = 32 * 1024

# 解析结论用的锚。取最后一次出现，故正文里讨论"为什么不是 reject"不受影响。
_VERDICT_PATTERN = re.compile(
    r"VERDICT:\s*(approve|advise|redirect|reject)", re.IGNORECASE
)
_REASON_PATTERN = re.compile(r"REASON:\s*(.+)")


def build_critic(*, working_dir: Path) -> Any:
    """出：一个可注入 ``ExecutorDeps.critic`` 的审查者。

    入：``working_dir`` 会话 cwd（critic 的一次性会话落点——与主会话不同，
    它没有 run 目录归属，cli 侧给装配根）。

    签名为 ``(证据路径列表, 超时秒或 None) -> {verdict, rationale, timed_out}``，与
    ``executors/operator.py::critic`` 期望的一致（``None``＝不设超时，候裁⑤）。

    **此前这个注入点全仓没有产出方**：审查执行器拿不到审查者时落 ``reject``
    （无人审查时默认不合入，这条是对的），于是 OT-8 永远不通过，**算子调优阶段
    永远走不完**。而用例里注入假审查者之后全绿——一个未完成的功能看起来像完成了。

    **证据写进提示词，不给工具。** critic 的角色描述里工具面为空：它看不到调优者
    的推理，也不能去翻别的材料为某个结论找支持。独立性由构造保证，不靠提示词请
    它自觉。机器面已落
    :mod:`~msagent.tuner_orchestrator.agents.session_config`：claude 自带工具
    （含只读面）全数禁用、无 ``--mcp-config``——零通道，构造性独立。
    """

    def _review(evidence: list[str], timeout_sec: float | None) -> dict[str, Any]:
        try:
            return _run_critic(evidence, timeout_sec, working_dir=working_dir)
        except Exception as exc:  # 审查失败不得抛：拿不到结论按 reject 处置
            return {
                "verdict": "reject",
                "rationale": f"审查调起失败（{type(exc).__name__}: {exc}），按 reject 处理",
                "timed_out": False,
            }

    return _review


def _run_critic(
    evidence: list[str], timeout_sec: float | None, *, working_dir: Path
) -> dict[str, Any]:
    """跑一次审查并解析结论。

    入：``evidence`` 证据文件路径、``timeout_sec`` 超时（``None``＝不设）、
    ``working_dir`` 会话 cwd。出：``{verdict, rationale, timed_out}``。

    形态与主会话同一套纪律（``claude -p``、JSON 信封、TERM→宽限→KILL），差别
    只在无 MCP 工具、超时直接来自任务参数。超时与失败都归一 reject——
    拿不到结论默认不合入。
    """
    exe = claude_executable()
    if exe is None:
        return {
            "verdict": "reject",
            "rationale": (
                "审查调起失败：找不到 claude 可执行文件"
                "（TUNER_CLAUDE_EXE 或 PATH），按 reject 处理"
            ),
            "timed_out": False,
        }
    argv = [exe, "-p", "--output-format", "json", *sc.session_argv("critic")]
    rc, out, err, timed_out = _run_claude(
        argv, _critic_prompt(evidence), cwd=working_dir, timeout=timeout_sec
    )
    if timed_out:
        return {
            "verdict": "reject",
            "rationale": f"审查超时（{timeout_sec:.0f}s），按 reject 处理",
            "timed_out": True,
        }
    if rc != 0:
        return {
            "verdict": "reject",
            "rationale": f"审查调起失败（claude 退出码 {rc}）：{err[-300:] or '（无 stderr）'}",
            "timed_out": False,
        }
    envelope = _parse_envelope(out)
    if envelope is None:
        return {
            "verdict": "reject",
            "rationale": "审查调起失败：claude 输出不是合法的 JSON 信封",
            "timed_out": False,
        }
    subtype = str(envelope.get("subtype") or "")
    if bool(envelope.get("is_error")) or subtype != "success":
        return {
            "verdict": "reject",
            "rationale": (
                f"审查会话未正常收尾（subtype={subtype or '（空）'}）："
                f"{str(envelope.get('result') or '')[-300:]}"
            ),
            "timed_out": False,
        }
    return _parse_verdict(str(envelope.get("result") or ""))


def _critic_prompt(evidence: list[str]) -> str:
    """入：``evidence`` 证据文件路径。出：提示词正文（证据就地展开＋结论格式）。

    读不到的证据**如实写"读不到"**，而不是省略：审查者的纪律是"证据缺失就是 reject
    的理由"，而省略会让它以为那份证据不存在于本次审查的范围内。

    结论格式由提示词自带（角色说明 critic.md 已随 ``--append-system-prompt``
    挂上，但输出契约是控制面的解析面——落在提示词尾部而非角色说明里，两份
    角色 md 不会各自漂一份格式）：``VERDICT``/``REASON`` 两行，控制面按它解析。
    """
    blocks = ["以下是本轮改动的全部证据。请只依据它们给结论。\n"]
    for item in evidence:
        path = Path(str(item))
        blocks.append(f"\n===== {path.name}（{item}）=====")
        try:
            raw = path.read_bytes()
        except OSError as exc:
            blocks.append(f"[读不到：{type(exc).__name__}]")
            continue
        text = raw[:MAX_EVIDENCE_BYTES].decode("utf-8", errors="replace")
        blocks.append(text)
        if len(raw) > MAX_EVIDENCE_BYTES:
            blocks.append(
                f"\n[已截断：原文 {len(raw)} 字节，此处只给前 {MAX_EVIDENCE_BYTES} 字节。"
                "若判断依赖被截断的部分，请据此判 reject 并说明缺什么]"
            )
    if len(blocks) == 1:
        blocks.append("\n[本次没有任何证据可读]")
    blocks.append(
        "\n===== 结论格式 =====\n"
        "审阅完毕后，在回答的最后给出如下两行（缺一不可，控制面按它解析；"
        "正文中可以讨论理由，但最后一行结论必须是它）：\n"
        "VERDICT: approve 或 advise 或 redirect 或 reject\n"
        "REASON: <一句话理由>"
    )
    return "\n".join(blocks)


def _parse_verdict(text: str) -> dict[str, Any]:
    """入：``text`` 审查者的回答。出：``{verdict, rationale, timed_out}``。

    **格式不对即 reject**，并把原文尾部带回去供排查。控制面无法从一段散文里可靠地
    读出一个裁决，而读错的方向可能是放行一个不该合入的改动。
    """
    matches = _VERDICT_PATTERN.findall(text or "")
    if not matches:
        return {
            "verdict": "reject",
            "rationale": (
                "结论未按约定格式给出（缺 VERDICT: 行），按 reject 处理。"
                f"回答尾部：{(text or '')[-300:]}"
            ),
            "timed_out": False,
        }
    reason = _REASON_PATTERN.search(text or "")
    return {
        "verdict": matches[-1].lower(),
        "rationale": (reason.group(1).strip() if reason else "").strip(),
        "timed_out": False,
    }
