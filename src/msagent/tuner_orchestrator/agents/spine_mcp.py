"""脊柱 MCP server（SB1-1）——会话工具在 claude 底座上的 HTTP 渲染面。

背景与形态（v8 SB1-1；实现形态＝计划荐「进程内嵌单例」，随底座切换拍板采）：
- claude 会话（``claude -p``）不像旧底座的 msagent agent 框架那样有进程内的
  ``run_tool`` 注入点，它接受工具的标准路是 MCP。脊柱把控制面工具暴露为
  **会话专属的 MCP server**：每个会话起一个 FastMCP 实例，绑 127.0.0.1 上的
  临时端口、由脊柱进程内的 uvicorn 守护线程伺服，会话结束即收。
- **端口即能力（capability）**：server 只听 loopback，与 claude 进程同机；
  不加鉴权令牌——能连上这个端口本身就意味着已经在脊柱进程里。
- **单源契约**：工具可见性、契约文、参数表、转发语义全部来自
  :func:`.tools.session_tools`（与旧底座 :func:`.tools.build_tool_catalog`
  同一份骨架），本模块只做 MCP 形态渲染。两个渲染面看同一份契约＝
  换底座不换契约；脊柱保持唯一的 intent 消费者与 Dispatcher，claude
  会话只是新底座上的工具使用方——控制权不随传输形态搬家。

生命周期（SB1-2 的 runner seam 是调用方）：

1. 脊柱按流程位置绑定通道（``channel`` / ``tester`` / ``bound`` / ``caller``
   / ``lab`` / ``search``），``SpineMCP.open_session`` 据此注册工具、起
   server、写 ``--mcp-config`` 文件；
2. runner 用 ``handle.config_path`` 起会话（``claude -p --mcp-config <path>``
   ），会话侧凭 URL 连上**本会话专属**的 server——不同会话不同端口不同
   工具集，会话 A 结构性连不上会话 B 的端点；
3. 会话结束，``close_session`` 落闸（优雅停服、收线程、删临时目录）。

线程模型：脊柱线程在会话期间阻塞在 ``subprocess.wait`` 上，工具调用从
uvicorn 伺服线程到达——控制面（StateStore 等）因此必须可跨线程使用
（Python 3.11 ``sqlite3.threadsafety=3``＝serialized，连接已开
``check_same_thread=False``，见 state/store.py 的初始化注记）。

嵌入 uvicorn 的两个选择点，照录：
- 端口绑定用**预绑 socket**（先 ``bind(("127.0.0.1", 0))`` 自取端口号，
  再交 ``server.run(sockets=[sock])``）——端口由脊柱分配，不由 uvicorn 挑，
  起服前就能写进 ``--mcp-config`` 的 URL；
- uvicorn 0.42 的 ``Server.run`` 用 loop_factory 在**伺服线程内**起新循环、
  不碰进程全局 event loop policy（源码实证）；非主线程伺服时它跳过 signal
  捕获（``capture_signals`` 对非主线程显式让路），守护线程里跑是受支持形态。

FastMCP 的参数表面板（``mcp>=1.28.1,<2.0.0`` 已是仓内既定依赖，不新增）：
``add_tool`` 从闭包签名推导参数表——**会丢 args_model 里的字段描述**
（``Field(description=...)`` 不进签名，实测推导形不带 description）。故
注册后取回存储的 Tool 实例、把 ``.parameters`` 覆写成
``args_model.model_json_schema()``——两渲染面参数表逐字一致，字段描述与
交接提示词同源不分叉。
"""

from __future__ import annotations

import atexit
import json
import logging
import shutil
import socket
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import uvicorn
from mcp.server.fastmcp import FastMCP

from msagent.tuner_orchestrator.agents.tools import SessionTool, session_tools

if TYPE_CHECKING:
    from msagent.tuner_orchestrator.intents.channel import IntentChannel

logger = logging.getLogger(__name__)

SERVER_NAME = "tuner"  # --mcp-config 里 claude 侧看到的服务名
START_TIMEOUT_SEC = 10.0  # 起 server 的时限（本机起服，秒级）
CLOSE_JOIN_TIMEOUT_SEC = 5.0  # 落闸时等伺服线程退出的时限
POLL_INTERVAL_SEC = 0.02  # 等就位的轮询间隔（uvicorn 的 started 是普通布尔非事件）

__all__ = ["SessionHandle", "SERVER_NAME", "SpineMCP"]


@dataclass(eq=False)  # 按身份入册/收口（registry 集合），不做值相等
class SessionHandle:
    """一次会话的 MCP 端点手柄。

    入：由 :meth:`SpineMCP.open_session` 构造，调用方不自造。
    出/用：调用方（SB1-2 runner seam）只读 ``role`` / ``port`` / ``url`` /
    ``config_path`` 四样——``config_path`` 可直接作 ``claude -p --mcp-config``
    的入参；会话收尾调 :meth:`close`（幂等，首调生效余调静默）。下划线
    开头的字段是接线面，调用方不碰。
    """

    role: str
    port: int
    url: str
    config_path: Path
    _server: uvicorn.Server = field(repr=False)
    _thread: threading.Thread = field(repr=False)
    _sock: socket.socket = field(repr=False)
    _tmpdir: str = field(repr=False)
    _closed: threading.Event = field(default_factory=threading.Event, repr=False)

    def close(self) -> None:
        """落闸：停服、收线程、删临时目录。

        入：无。出：无（幂等；伺服线程未在时限内退出时只告警不抛——收尾
        不拦路，它是守护线程，进程退出时随之收尾）。
        """
        if self._closed.is_set():
            return
        self._closed.set()
        # 跨线程布尔，uvicorn 伺服循环每 0.1s 轮询它退出
        self._server.should_exit = True
        self._thread.join(timeout=CLOSE_JOIN_TIMEOUT_SEC)
        if self._thread.is_alive():
            logger.warning(
                "MCP 伺服线程未在 %.1fs 内退出（role=%s, port=%d）；"
                "它是守护线程，进程退出时随之收尾",
                CLOSE_JOIN_TIMEOUT_SEC,
                self.role,
                self.port,
            )
        try:
            # uvicorn 正常停服时已关掉它接管的 socket；再关一次幂等无害
            self._sock.close()
        except OSError:  # pragma: no cover - 关已关 socket 的防守面
            pass
        shutil.rmtree(self._tmpdir, ignore_errors=True)
        logger.info("MCP 会话已收（role=%s, port=%d）", self.role, self.port)


class SpineMCP:
    """脊柱内嵌的会话 MCP server 管理器（进程内单例形态）。

    每个会话一个 FastMCP 实例＋一个临时端口：互不复用、互不可见（会话 A
    连不上会话 B 的端口，工具集按会话绑定），有状态伺服（stateful，会话
    管理走 FastMCP 缺省的 streamable HTTP 会话管理器）。

    入：无（构造零副作用——不开端口不起线程；server 全在 ``open_session``
    时按会话起）。出：``open_session`` 的手柄；``close`` 收全部并注销退出
    钩子。atexit 兜底：进程退出前收未收的会话（正常路径由 runner 显式收）。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._handles: set[SessionHandle] = set()
        self._atexit_hook = atexit.register(self._close_all_on_exit)

    # ------------------------------------------------------------ 会话面

    def open_session(
        self,
        role: str,
        *,
        channel: IntentChannel,
        tester: Any | None = None,
        bound: Any | None = None,
        caller: Any | None = None,
        lab: Any | None = None,
        search: Any | None = None,
        extra_servers: dict[str, dict[str, Any]] | None = None,
    ) -> SessionHandle:
        """开一个会话专属的 MCP server，出该会话的端点手柄。

        入：``role`` 角色名、``channel`` 已绑定到当前 run 与流程位置的写入
        通道，其余绑定与 :func:`.tools.session_tools` 同义（可见性在那里
        按角色声明×绑定在场性裁决——本方法不做第二份裁决）。
        ``extra_servers``＝随会话并进 ``--mcp-config`` 的外部 stdio 服
        （SB1-3 角色迁移面：msprof-mcp/cannbot-skills 等外部只读分析服，
        形态由 session_config 译成 claude 的 mcp-config 形；与脊柱 server
        撞名时脊柱优先——脊柱是工具门的持有者，名字被覆盖等于丢门）。
        出：``SessionHandle``。起服失败（端口、依赖、装载）抛 RuntimeError
        ——会话没开起来不静默给假端点；critic 的零工具会话照常可开（空
        server 是合法形态，零工具＝零写入路径）。
        """
        specs = session_tools(
            role,
            channel=channel,
            tester=tester,
            bound=bound,
            caller=caller,
            lab=lab,
            search=search,
        )
        mcp = FastMCP(name=SERVER_NAME, host="127.0.0.1", port=0)
        for spec in specs:
            self._register(mcp, spec)
        app = mcp.streamable_http_app()

        sock = self._bind_loopback_socket()
        port = int(sock.getsockname()[1])
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=port,
                log_level="warning",
                access_log=False,
            )
        )
        thread = threading.Thread(
            target=server.run,
            kwargs={"sockets": [sock]},
            name=f"mcp-{role}-{port}",
            daemon=True,
        )
        thread.start()
        if not self._await_started(server, thread):
            self._abort_startup(server, thread, sock, role)
            raise AssertionError("unreachable")  # pragma: no cover

        url = f"http://127.0.0.1:{port}{mcp.settings.streamable_http_path}"
        tmpdir = tempfile.mkdtemp(prefix="tuner-mcp-")
        config_path = Path(tmpdir) / "mcp.json"
        servers: dict[str, Any] = {SERVER_NAME: {"type": "http", "url": url}}
        for name, cfg in (extra_servers or {}).items():
            if name == SERVER_NAME:
                logger.warning("外部 MCP 服与脊柱撞名（%s），脊柱优先", name)
                continue
            servers[name] = cfg
        config_path.write_text(
            json.dumps({"mcpServers": servers}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        handle = SessionHandle(
            role=role,
            port=port,
            url=url,
            config_path=config_path,
            _server=server,
            _thread=thread,
            _sock=sock,
            _tmpdir=tmpdir,
        )
        with self._lock:
            self._handles.add(handle)
        logger.info(
            "MCP 会话已开（role=%s, port=%d, tools=%d, config=%s）",
            role,
            port,
            len(specs),
            config_path,
        )
        return handle

    def close_session(self, handle: SessionHandle) -> None:
        """收一个会话（幂等；不在册的手柄也无害）。

        入：``handle`` open_session 出的手柄。出：无（落闸细节见
        :meth:`SessionHandle.close`）。
        """
        handle.close()
        with self._lock:
            self._handles.discard(handle)

    def close(self) -> None:
        """收全部会话并注销退出钩子（进程收尾面；测试里显式收干净用）。

        入/出：无。幂等。
        """
        with self._lock:
            handles = list(self._handles)
        for handle in handles:
            handle.close()
        with self._lock:
            self._handles.clear()
        atexit.unregister(self._atexit_hook)

    def __enter__(self) -> SpineMCP:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------ 内部

    @staticmethod
    def _register(mcp: FastMCP, spec: SessionTool) -> None:
        """按骨架注册一件工具，并把参数表覆写成 args_model 的逐字面。

        ``add_tool`` 只认闭包签名——args_model 里的字段描述
        （``Field(description=...)``，与提示词同源）进不了推导形，实测
        推导形不带 description；注册后取回存储实例覆写 ``.parameters``，
        claude 侧读到的参数表才与旧底座 langchain 侧（StructuredTool 的
        args_schema）逐字一致。``_tool_manager`` 是 FastMCP 未公开的存取
        面——版本区间钉 ``mcp>=1.28.1,<2.0.0``，覆写结果由
        test_spine_mcp 的 schema 一致性用例钉死。
        """
        mcp.add_tool(spec.fn, name=spec.name, description=spec.description)
        if spec.args_model is None:  # 骨架允许无 schema 工具；现目录里没有
            return
        stored = mcp._tool_manager.get_tool(spec.name)  # noqa: SLF001 - 见上
        if stored is None:  # pragma: no cover - add_tool 刚注册过必在
            raise RuntimeError(f"FastMCP 未存住刚注册的工具 {spec.name}")
        stored.parameters = spec.args_model.model_json_schema()

    @staticmethod
    def _bind_loopback_socket() -> socket.socket:
        """预绑 loopback 临时端口：端口由脊柱分配，uvicorn 只接管伺服。

        入/出：无入；出监听 socket（调用方持有，uvicorn 停服时关它，手柄
        落闸再兜底关一次）。绑不上抛 OSError——起会话失败要响亮。
        """
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", 0))
            sock.listen(128)
        except OSError:
            sock.close()
            raise
        return sock

    @staticmethod
    def _await_started(server: uvicorn.Server, thread: threading.Thread) -> bool:
        """等伺服线程就位。``started`` 是普通布尔（非 Event），轮询等它置位；
        线程早死（装载/依赖失败）立即报 False，不烧满时限。"""
        deadline = time.monotonic() + START_TIMEOUT_SEC
        while not server.started:
            if not thread.is_alive():
                return False
            if time.monotonic() >= deadline:
                return False
            time.sleep(POLL_INTERVAL_SEC)
        return True

    @staticmethod
    def _abort_startup(
        server: uvicorn.Server,
        thread: threading.Thread,
        sock: socket.socket,
        role: str,
    ) -> None:
        """起服失败的收尾与报错（一律 RuntimeError——假端点比失败更糟）。"""
        died = not thread.is_alive()
        if not died:
            # 超时未死：劝退伺服线程、尽力收（收不掉也只是守着一个没人连的端口）
            server.should_exit = True
            thread.join(timeout=CLOSE_JOIN_TIMEOUT_SEC)
            if thread.is_alive():
                logger.warning(
                    "起服失败后伺服线程未退（role=%s），留守护线程随进程收尾", role
                )
        sock.close()
        state = (
            "伺服线程早死（装载/依赖失败，见 stderr 尾）"
            if died
            else f"{START_TIMEOUT_SEC}s 内未就位"
        )
        raise RuntimeError(f"脊柱 MCP server 起服失败（role={role}）：{state}")

    def _close_all_on_exit(self) -> None:
        """atexit 兜底：进程退出前收全部未收会话（正常路径由 runner 显式收）。"""
        with self._lock:
            handles = list(self._handles)
        for handle in handles:
            try:
                handle.close()
            except Exception:  # noqa: BLE001 - 退出兜底不抛
                pass
