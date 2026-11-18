"""调用 skill 脚本的统一入口。

执行器不直接拼 ``subprocess`` 调用，而是经本模块定位脚本、执行并收集结果。本模块
负责三件事：

1. **定位脚本**：按与 msagent 其余部分一致的顺序查找 skill 目录（工作目录下的
   ``skills/`` → 用户目录 ``~/.msagent/skills`` → 仓库内置目录），在其中按
   ``<技能名>/scripts/<脚本名>`` 取得绝对路径。
2. **执行并记录**：以子进程方式运行，捕获退出码、标准输出与标准错误，并把命令行
   与输出追加写入指定日志文件，供失败后排查。
3. **读取产物**：多数脚本在 ``--output`` 指定的文件中写出完整 JSON，而标准输出
   另带提示行。故结果一律从产物文件读取，不解析标准输出。

执行入口 ``executor`` 可替换，测试据此以假执行器驱动全流程，无需真实的昇腾环境。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["ScriptNotFound", "ScriptResult", "ScriptRunner"]

# 覆盖 skill 根目录的环境变量，供部署位置非标准时使用
SCRIPTS_ROOT_ENV = "MSAGENT_TUNER_SCRIPTS_ROOT"
DEFAULT_SCRIPT_TIMEOUT_SEC = 1800


class ScriptNotFound(FileNotFoundError):
    """在所有候选目录中都未找到目标脚本。"""

    def __init__(self, skill: str, script: str, searched: Sequence[Path]) -> None:
        super().__init__(
            f"未找到脚本 {skill}/scripts/{script}；已查找："
            + "、".join(str(p) for p in searched)
        )
        self.skill = skill
        self.script = script
        self.searched = list(searched)


@dataclass
class ScriptResult:
    """一次脚本执行的结果。

    ``output`` 为 ``--output`` 产物文件解析出的 JSON；脚本未写产物或非 JSON 时为 None。
    """

    returncode: int
    stdout: str
    stderr: str
    elapsed_sec: float
    command: list[str] = field(default_factory=list)
    output: Any | None = None

    @property
    def ok(self) -> bool:
        """出：脚本是否以 0 退出。"""
        return self.returncode == 0

    def error_summary(self, limit: int = 400) -> str:
        """入：``limit`` 摘要最大字符数。
        出：失败原因摘要，优先取标准错误尾部，为空时退回标准输出尾部。
        """
        text = (self.stderr or self.stdout or "").strip()
        tail = text[-limit:] if len(text) > limit else text
        return tail or f"脚本以退出码 {self.returncode} 结束，无输出"


def _default_executor(
    command: list[str],
    *,
    cwd: str | None,
    env: dict[str, str] | None,
    timeout: float | None,
) -> tuple[int, str, str]:
    """默认执行入口：以子进程运行命令。

    入：``command`` 完整命令行、``cwd`` 工作目录、``env`` 环境变量、``timeout`` 超时秒数。
    出：``(退出码, 标准输出, 标准错误)``；超时按退出码 124 返回，与 shell 惯例一致。
    """
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            timeout=timeout,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        # 超时异常携带的已有输出可能是字节串（取决于超时发生的时机）
        raw = exc.stdout
        partial: str = (
            raw.decode("utf-8", errors="replace")
            if isinstance(raw, bytes)
            else (raw or "")
        )
        return 124, partial, f"执行超时（{timeout}s）"
    return completed.returncode, completed.stdout or "", completed.stderr or ""


class ScriptRunner:
    """skill 脚本的定位与执行。

    入参 ``scripts_root`` 显式指定 skill 根目录（给定时不再搜索其余候选）；
    ``python`` 为运行脚本的解释器，默认取当前解释器；``executor`` 为实际执行入口，
    替换后可在不启动子进程的情况下测试。
    """

    def __init__(
        self,
        scripts_root: Path | None = None,
        *,
        python: str | None = None,
        executor: Callable[..., tuple[int, str, str]] | None = None,
        spawner: Callable[..., Any] | None = None,
        working_dir: Path | None = None,
    ) -> None:
        self.scripts_root = Path(scripts_root) if scripts_root else None
        self.python = python or sys.executable
        self._executor = executor or _default_executor
        self._spawner = spawner or _default_spawner
        self.working_dir = Path(working_dir) if working_dir else Path.cwd()
        self._cache: dict[tuple[str, str], Path] = {}

    # ------------------------------------------------------------ 定位

    def candidate_roots(self) -> list[Path]:
        """出：skill 根目录的候选列表，按优先级排序。

        显式指定或环境变量给定时只返回该目录；否则按工作目录、用户目录、仓库内置
        目录的顺序返回，与 msagent 加载 skill 的顺序一致。
        """
        if self.scripts_root is not None:
            return [self.scripts_root]
        override = os.environ.get(SCRIPTS_ROOT_ENV)
        if override:
            return [Path(override)]

        roots = [self.working_dir / "skills"]
        try:
            from tuner.core.paths import AppPaths

            roots.append(AppPaths.resolve().skills_dir)
        except Exception:  # 配置不可用时跳过该候选，不影响其余查找
            pass
        try:
            from domain_agents.common.skills.factory import SkillFactory

            roots.append(SkillFactory.get_default_skills_dir())
        except Exception:
            pass

        unique: list[Path] = []
        seen: set[str] = set()
        for root in roots:
            key = str(root)
            if key not in seen:
                seen.add(key)
                unique.append(root)
        return unique

    def locate(self, skill: str, script: str) -> Path:
        """定位脚本的绝对路径。

        入：``skill`` 技能目录名（如 ``aisbench-model-benchmark``）、``script`` 脚本
        文件名。技能按类别分目录存放，故在每个根目录下同时尝试直接子目录与下一级
        类别目录。
        出：脚本绝对路径；全部候选均未命中时抛 :class:`ScriptNotFound`。
        """
        cached = self._cache.get((skill, script))
        if cached is not None and cached.is_file():
            return cached

        searched: list[Path] = []
        for root in self.candidate_roots():
            direct = root / skill / "scripts" / script
            searched.append(direct)
            if direct.is_file():
                self._cache[(skill, script)] = direct
                return direct
            if not root.is_dir():
                continue
            for category in sorted(p for p in root.iterdir() if p.is_dir()):
                nested = category / skill / "scripts" / script
                if nested.is_file():
                    self._cache[(skill, script)] = nested
                    return nested
                searched.append(nested)
        raise ScriptNotFound(skill, script, searched)

    # ------------------------------------------------------------ 执行

    def run_command(
        self,
        command: Sequence[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: float | None = 300.0,
    ) -> ScriptResult:
        """运行一条**非 skill 脚本**的命令（git 等）。

        入：``command`` 完整命令行、``cwd`` 工作目录、``env`` 追加的环境变量（与当前
        环境合并）、``timeout_sec`` 超时秒数。出：:class:`ScriptResult`（``output``
        恒为 None——这类命令不写 JSON 产物）。

        存在的理由是此前只有 :meth:`run`：回退执行器要跑 ``git checkout``，于是直接
        取了私有的 ``_executor`` 并挂了一行 ``noqa``。批次 4 要跑六七条 git 命令，
        把那个形状复制下去的代价是**替换执行入口的测试会漏掉这些调用**——私有访问
        绕过的不只是封装，还有同一个替换点。
        """
        merged = {**os.environ, **env} if env else None
        started = time.monotonic()
        returncode, stdout, stderr = self._executor(
            list(command),
            cwd=str(cwd) if cwd else None,
            env=merged,
            timeout=timeout_sec,
        )
        return ScriptResult(
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
            elapsed_sec=time.monotonic() - started,
            command=list(command),
        )

    def run(
        self,
        skill: str,
        script: str,
        args: Sequence[str],
        *,
        output_path: Path | None = None,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: float | None = None,
        log_path: Path | None = None,
    ) -> ScriptResult:
        """运行脚本并收集结果。

        入：``skill`` 与 ``script`` 定位脚本；``args`` 命令行参数（不含解释器与脚本
        路径）；``output_path`` 脚本写出 JSON 的产物路径，给定时从该文件读取结果；
        ``cwd`` 工作目录；``env`` 追加的环境变量（与当前环境合并）；``timeout_sec``
        超时秒数；``log_path`` 命令行与输出的追加日志。
        出：:class:`ScriptResult`。脚本不存在时同样返回结果对象（退出码 127），
        不抛异常——缺脚本属任务失败，不应中断整个 tick。
        """
        try:
            script_path = self.locate(skill, script)
        except ScriptNotFound as exc:
            return ScriptResult(
                returncode=127, stdout="", stderr=str(exc), elapsed_sec=0.0
            )

        command = [self.python, str(script_path), *args]
        merged_env = {**os.environ, **(env or {})} if env else None
        started = time.monotonic()
        returncode, stdout, stderr = self._executor(
            command,
            cwd=str(cwd) if cwd else None,
            env=merged_env,
            timeout=timeout_sec or DEFAULT_SCRIPT_TIMEOUT_SEC,
        )
        elapsed = time.monotonic() - started

        result = ScriptResult(
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
            elapsed_sec=elapsed,
            command=command,
        )
        if output_path is not None:
            result.output = _read_json(Path(output_path))
        if log_path is not None:
            _append_log(Path(log_path), result)
        return result

    def spawn(
        self,
        skill: str,
        script: str,
        args: Sequence[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        log_path: Path | None = None,
    ) -> Any:
        """在后台启动脚本，立即返回进程句柄。

        入：参数同 :meth:`run`，``log_path`` 为进程输出的重定向目标。
        出：进程句柄，具备 ``poll`` / ``wait`` / ``kill`` 方法；脚本不存在时抛
        :class:`ScriptNotFound`。

        采集阶段需要压测负载与采集窗口并发——负载持续运行期间才能发出采集的起止
        请求，故该场景不能用同步执行。
        """
        script_path = self.locate(skill, script)
        command = [self.python, str(script_path), *args]
        merged_env = {**os.environ, **(env or {})} if env else None
        return self._spawner(
            command,
            cwd=str(cwd) if cwd else None,
            env=merged_env,
            log_path=Path(log_path) if log_path else None,
        )


def _default_spawner(
    command: list[str],
    *,
    cwd: str | None,
    env: dict[str, str] | None,
    log_path: Path | None,
) -> subprocess.Popen:
    """默认后台启动入口。

    入：``command`` 完整命令行、``cwd`` 工作目录、``env`` 环境变量、``log_path``
    输出重定向目标。
    出：:class:`subprocess.Popen` 句柄。进程以独立进程组启动，便于整组终止。
    """
    stream = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream = log_path.open("a", encoding="utf-8")

    kwargs: dict[str, Any] = {
        "cwd": cwd,
        "env": env,
        "stdout": stream or subprocess.DEVNULL,
        "stderr": subprocess.STDOUT,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(command, **kwargs)


def _read_json(path: Path) -> Any | None:
    """入：``path`` 产物路径。出：解析出的 JSON；文件不存在或内容非法时为 None。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _append_log(path: Path, result: ScriptResult) -> None:
    """入：``path`` 日志路径、``result`` 执行结果。出：无（追加写入命令与输出）。"""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as log:
            log.write(f"\n$ {' '.join(result.command)}\n")
            log.write(f"[exit {result.returncode}] [{result.elapsed_sec:.1f}s]\n")
            if result.stdout:
                log.write(result.stdout.rstrip() + "\n")
            if result.stderr:
                log.write("--- stderr ---\n" + result.stderr.rstrip() + "\n")
    except OSError:
        pass  # 日志写入失败不应影响任务结论
