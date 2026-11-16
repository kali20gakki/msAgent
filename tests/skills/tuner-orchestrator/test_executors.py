"""执行器测试：脚本调用层、七类动作的成功与失败路径。

覆盖 `executors/` 下的 `script.py`（脚本定位与执行）、`base.py`（结果构造）以及
env / service / benchmark / profiling / decide / rollback / report 七个动作模块。

脚本执行入口与 HTTP 请求均以假实现注入，故无需真实的昇腾环境与 AISBench 即可
验证完整链路：命令行构造是否正确、产物是否按约定落盘、失败是否归入正确类别。
另有少量用例走真实子进程，确认默认执行入口本身可用。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from msagent.tuner_orchestrator.executors import register_all
from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.executors.script import (
    ScriptNotFound,
    ScriptResult,
    ScriptRunner,
)
from msagent.tuner_orchestrator.tasks.dispatcher import ExecutorRegistry
from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task


# ---------------------------------------------------------------- 测试脚手架


class FakeScripts:
    """记录调用并按预设行为响应的假脚本执行器。

    入参 ``behaviors`` 为 ``脚本名 -> 处理函数`` 的映射，处理函数接受
    ``(参数列表, 产物路径)``，返回 ``(退出码, 标准输出, 标准错误)``，可在其中
    写出产物文件以模拟脚本落盘。
    """

    def __init__(
        self,
        behaviors: dict[str, Any] | None = None,
        *,
        status_lines: dict[str, str] | None = None,
    ) -> None:
        self.behaviors = behaviors or {}
        self.calls: list[tuple[str, list[str]]] = []
        # run_command 的 cwd 逐次记录：git 跑在哪个目录是批次 4 的要害——
        # 跑错目录的 `git checkout -- .` 会丢掉真实工程仓的改动
        self.command_cwds: list[str | None] = []
        self.spawned: list[tuple[str, list[str]]] = []
        self.python = sys.executable
        # git 有状态：checkout 移动 HEAD，rev-parse HEAD 读回——假件也得有，
        # 否则"防御性切回提交后复验 HEAD"的用例永远对不上
        self._heads: dict[str, str] = {}
        # git status 同样有状态：回退形态判定扫的是**丢弃前**的树、代码组复验
        # 量的是**丢弃后**的树，两次 status 要看见不同的树态——预设的
        # porcelain 行挂在树上，丢弃（checkout -- .）即清（真 git 如此）
        self._status_lines: dict[str, str] = dict(status_lines or {})

    def run(
        self,
        skill: str,
        script: str,
        args: Any,
        *,
        output_path: Path | None = None,
        **kwargs: Any,
    ) -> ScriptResult:
        """出：:class:`ScriptResult`。未预设行为的脚本按成功且无产物处理。

        例外：``check_aisbench_env.py`` 的成功面默认带 package_version——
        真脚本总在 stdout 打 JSON 报告（含装机包版本），量具口径冻结件
        ``bench_spec.json`` 从报告取版本钉 ``tool_version``，空 stdout 的
        「成功」在这只脚本上不是忠实形态。
        """
        args = list(args)
        self.calls.append((script, args))
        handler = self.behaviors.get(script)
        if handler is None:
            if script == "check_aisbench_env.py":
                report = json.dumps(
                    {"package_version": "3.1.20260630", "problems": []}
                )
                return ScriptResult(0, report, "", 0.0, output=None)
            return ScriptResult(0, "", "", 0.0, output=None)
        returncode, stdout, stderr = handler(args, output_path)
        output = None
        if output_path is not None and Path(output_path).is_file():
            output = json.loads(Path(output_path).read_text(encoding="utf-8"))
        return ScriptResult(returncode, stdout, stderr, 0.0, output=output)

    def spawn(self, skill: str, script: str, args: Any, **kwargs: Any) -> Any:
        """出：立即结束的假进程句柄，用于采集时序测试。"""
        args = list(args)
        self.spawned.append((script, args))
        handler = self.behaviors.get(f"spawn:{script}")
        if handler is not None:
            return handler(args)
        return FakeProcess()

    def _executor(
        self, command: list[str], *, cwd: Any, env: Any, timeout: Any
    ) -> tuple[int, str, str]:
        """出：非 skill 脚本（git、离线解析）的执行结果。"""
        self.calls.append(("<direct>", list(command)))
        handler = self.behaviors.get("<direct>")
        if handler is None:
            return self._fake_git(list(command))
        return handler(command, None)

    def _fake_git(self, command: list[str]) -> tuple[int, str, str]:
        """入：``command`` 完整命令行。出：git 查询类子命令的可信默认回答。

        默认回答成"一棵干净的主工作树"。**这不是在绕过护栏**：护栏的真实行为由
        ``test_patch.py`` 用真临时 git 仓验（它要验的就是 git 自己怎么答）；本模块的
        用例验的是步骤顺序与失败处置，那些需要一个说得过去的环境，而不是一个什么都
        答空串的桩——答空串会让"回退"这类用例以环境不合格的理由失败，验不到它们要验
        的东西。

        ``rev-parse HEAD`` 有默认值且随 ``checkout <commit>`` 移动——真 git 是这样，
        复验"切回提交后 HEAD 是否为目标"的用例依赖这个状态。
        """
        if len(command) < 4 or command[0] != "git" or command[1] != "-C":
            return 0, "", ""
        tree = command[2]
        args = command[3:]
        if args[:1] == ["checkout"] and len(args) > 1:
            if args[1] == "--":
                # 丢弃工作区改动 → 该树后续 status 答干净（真 git 如此）
                self._status_lines.pop(tree, None)
            else:
                self._heads[tree] = str(args[1])
        if args[:1] == ["status"]:
            return 0, self._status_lines.get(tree, ""), ""
        if "rev-parse" not in args:
            return 0, "", ""
        if "--is-inside-work-tree" in args:
            return 0, "true\n", ""
        if "--show-toplevel" in args:
            return 0, f"{tree}\n", ""
        if "--absolute-git-dir" in args or "--git-common-dir" in args:
            # 两者相同 → 判为主工作树（副本那一侧由真 git 用例覆盖）
            return 0, f"{tree}/.git\n", ""
        if args[:2] == ["rev-parse", "HEAD"]:
            return 0, f"{self._heads.get(tree, 'deadbeef')}\n", ""
        return 0, "", ""

    def run_command(
        self,
        command: Any,
        *,
        cwd: Any = None,
        env: Any = None,
        timeout_sec: Any = None,
    ) -> ScriptResult:
        """出：非 skill 命令（git 等）的结果。

        行为与 :meth:`_executor` 共用同一套 ``<direct>`` 预设，故既有用例按
        ``("<direct>", 命令)`` 读调用记录的写法不变。
        """
        self.command_cwds.append(str(cwd) if cwd is not None else None)
        returncode, stdout, stderr = self._executor(
            list(command), cwd=cwd, env=env, timeout=timeout_sec
        )
        return ScriptResult(returncode, stdout, stderr, 0.0, command=list(command))


class FakeProcess:
    """假进程句柄：默认表现为仍在运行，等待时立即返回。"""

    def __init__(self, *, alive: bool = True) -> None:
        self._alive = alive
        self.killed = False
        self.waited = False

    def poll(self) -> int | None:
        return None if self._alive else 0

    def wait(self, timeout: float | None = None) -> int:
        self.waited = True
        return 0

    def kill(self) -> None:
        self.killed = True


def make_deps(tmp_path: Path, scripts: Any = None, **kwargs: Any) -> ExecutorDeps:
    """入：``tmp_path`` 临时目录、``scripts`` 假脚本执行器、``kwargs`` 其余依赖覆盖。
    出：指向临时 run 目录的 :class:`ExecutorDeps`。
    """
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir(exist_ok=True)
    kwargs.setdefault("service_probe", lambda port: True)
    return ExecutorDeps(run_dir=run_dir, scripts=scripts or FakeScripts(), **kwargs)


def make_context(kind: str, params: dict[str, Any] | None = None, round_no: int = 1):
    """入：``kind`` 动作类型、``params`` 任务参数、``round_no`` 轮号。
    出：:class:`RunnerContext`。
    """
    task = Task(task_id="t1", kind=kind, params=params or {}, round_no=round_no)
    return RunnerContext(task=task, run_dir=Path("."), extra={})


def write_json(path: Path, payload: Any) -> None:
    """入：``path`` 目标路径、``payload`` 内容。出：无（建目录并写出 JSON）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


RESOLVED = {
    "serve_command": ["vllm", "serve", "/models/demo"],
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


# ---------------------------------------------------------------- 脚本调用层


def test_locate_finds_script_in_category_subdir(tmp_path):
    """技能按类别分目录存放，故定位须在类别层下继续查找，而非只看根目录直接子项。"""
    target = tmp_path / "tuner" / "demo-skill" / "scripts" / "x.py"
    target.parent.mkdir(parents=True)
    target.write_text("", encoding="utf-8")
    runner = ScriptRunner(scripts_root=tmp_path)
    assert runner.locate("demo-skill", "x.py") == target


def test_locate_raises_with_searched_paths(tmp_path):
    """未找到脚本时报出已查找的路径，便于判断是部署位置问题还是脚本名写错。"""
    runner = ScriptRunner(scripts_root=tmp_path)
    with pytest.raises(ScriptNotFound) as excinfo:
        runner.locate("nope", "x.py")
    assert excinfo.value.searched
    assert "nope" in str(excinfo.value)


def test_run_returns_result_instead_of_raising_when_script_missing(tmp_path):
    """脚本缺失按退出码 127 的结果返回，不抛异常——缺脚本属任务失败，不应中断 tick。"""
    runner = ScriptRunner(scripts_root=tmp_path)
    result = runner.run("nope", "x.py", [])
    assert result.returncode == 127 and not result.ok
    assert "未找到脚本" in result.stderr


def test_run_reads_output_file_not_stdout(tmp_path):
    """结果从产物文件读取。

    多个脚本带 --output 时会先在标准输出打一行提示再打 JSON，直接解析标准输出
    会失败。
    """
    script = tmp_path / "tuner" / "s" / "scripts" / "w.py"
    script.parent.mkdir(parents=True)
    script.write_text(
        "import json,sys,pathlib\n"
        "p=pathlib.Path(sys.argv[sys.argv.index('--output')+1])\n"
        "p.write_text(json.dumps({'ok': True}))\n"
        "print('Resolved config saved: ' + str(p))\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.json"
    runner = ScriptRunner(scripts_root=tmp_path)
    result = runner.run("s", "w.py", ["--output", str(out)], output_path=out)
    assert result.ok
    assert result.output == {"ok": True}
    assert result.stdout.startswith("Resolved config saved")


def test_run_appends_command_and_output_to_log(tmp_path):
    """命令行与输出追加写入日志，供失败后排查实际执行了什么。"""
    script = tmp_path / "tuner" / "s" / "scripts" / "e.py"
    script.parent.mkdir(parents=True)
    script.write_text("print('hello')\n", encoding="utf-8")
    log = tmp_path / "logs" / "run.log"
    runner = ScriptRunner(scripts_root=tmp_path)
    runner.run("s", "e.py", [], log_path=log)
    text = log.read_text(encoding="utf-8")
    assert "e.py" in text and "hello" in text and "[exit 0]" in text


def test_run_reports_nonzero_exit(tmp_path):
    """脚本非零退出时结果判失败，摘要优先取标准错误。"""
    script = tmp_path / "tuner" / "s" / "scripts" / "bad.py"
    script.parent.mkdir(parents=True)
    script.write_text(
        "import sys; print('boom', file=sys.stderr); sys.exit(3)\n", encoding="utf-8"
    )
    result = ScriptRunner(scripts_root=tmp_path).run("s", "bad.py", [])
    assert result.returncode == 3 and not result.ok
    assert "boom" in result.error_summary()


def test_error_summary_falls_back_to_stdout():
    """标准错误为空时摘要退回标准输出；两者皆空时给出退出码说明。"""
    assert "out" in ScriptResult(1, "out", "", 0.0).error_summary()
    assert "退出码 1" in ScriptResult(1, "", "", 0.0).error_summary()


def test_explicit_root_takes_precedence(tmp_path, monkeypatch):
    """显式指定根目录时不再搜索其余候选，使测试与非标准部署都可定向。"""
    monkeypatch.setenv("MSAGENT_TUNER_SCRIPTS_ROOT", str(tmp_path / "ignored"))
    runner = ScriptRunner(scripts_root=tmp_path / "chosen")
    assert runner.candidate_roots() == [tmp_path / "chosen"]


def test_env_override_is_used_when_no_explicit_root(tmp_path, monkeypatch):
    """未显式指定时环境变量可覆盖 skill 根目录。"""
    monkeypatch.setenv("MSAGENT_TUNER_SCRIPTS_ROOT", str(tmp_path))
    assert ScriptRunner().candidate_roots() == [tmp_path]


def test_default_roots_follow_msagent_order(tmp_path, monkeypatch):
    """默认候选顺序与 msagent 加载 skill 的顺序一致：工作目录优先且不重复。

    其余候选依赖 msagent 的配置与内置目录，在精简环境下可能取不到，故只断言
    首位与去重，不断言候选个数。
    """
    monkeypatch.delenv("MSAGENT_TUNER_SCRIPTS_ROOT", raising=False)
    roots = ScriptRunner(working_dir=tmp_path).candidate_roots()
    assert roots[0] == tmp_path / "skills"
    assert len(roots) == len({str(r) for r in roots}), "候选目录不应重复"


def test_real_tuner_scripts_are_locatable():
    """仓库内的 e2e 脚本可被定位——这是执行器在开发环境可直接跑通的前提。"""
    runner = ScriptRunner()
    path = runner.locate("vllm-operator-e2e-test", "resolve_e2e_config.py")
    assert path.is_file()


# ---------------------------------------------------------------- env


def test_env_resolve_writes_resolved_config(tmp_path):
    """解析成功后产物落至 baseline/resolved.json，指标带出端口、卡号与采集开关。"""
    from msagent.tuner_orchestrator.executors import env

    def _resolve(args, output_path):
        write_json(Path(output_path), RESOLVED)
        return 0, "Resolved config saved", ""

    deps = make_deps(tmp_path, FakeScripts({"resolve_e2e_config.py": _resolve}))
    result = env.resolve(make_context("env.resolve", {"config": "e2e.yaml"}), deps)

    assert result.ok
    assert result.artifacts[0]["path"] == "baseline/resolved.json"
    assert result.metrics["port"] == 8000
    assert (deps.run_dir / "baseline" / "resolved.json").is_file()


def test_env_resolve_passes_overrides(tmp_path):
    """卡号与端口覆盖参数须透传给脚本，否则换卡重试无从生效。"""
    from msagent.tuner_orchestrator.executors import env

    def _resolve(args, output_path):
        write_json(Path(output_path), RESOLVED)
        return 0, "", ""

    scripts = FakeScripts({"resolve_e2e_config.py": _resolve})
    env.resolve(
        make_context("env.resolve", {"npu_devices": "2,3", "port": 9000}),
        make_deps(tmp_path, scripts),
    )
    args = scripts.calls[0][1]
    assert "--npu-devices" in args and "2,3" in args
    assert "--port" in args and "9000" in args


def test_env_resolve_rejects_incomplete_output(tmp_path):
    """产物缺少启动命令等关键字段时判失败，不把残缺配置交给后续阶段。"""
    from msagent.tuner_orchestrator.executors import env

    def _resolve(args, output_path):
        write_json(Path(output_path), {"port": 8000})
        return 0, "", ""

    deps = make_deps(tmp_path, FakeScripts({"resolve_e2e_config.py": _resolve}))
    result = env.resolve(make_context("env.resolve"), deps)
    assert result.status == "failed"
    assert "serve_command" in (result.error or "")


def test_env_resolve_reports_script_failure(tmp_path):
    """脚本失败归入环境类别——该类不重试，需人工修配置或环境。"""
    from msagent.tuner_orchestrator.executors import env

    deps = make_deps(
        tmp_path,
        FakeScripts({"resolve_e2e_config.py": lambda a, o: (1, "", "配置文件不存在")}),
    )
    result = env.resolve(make_context("env.resolve"), deps)
    assert result.status == "failed" and result.error_class == "environment"


def test_env_check_aisbench_records_failure_as_fact(tmp_path):
    """AISBench 不可用时按成功落盘并把事实并入预检报告，判断归 PF-7 门禁。

    与本模块其余检查一致：执行器只查清事实，任务失败仅指检查本身没做成。
    """
    from msagent.tuner_orchestrator.executors import env

    deps = make_deps(
        tmp_path,
        FakeScripts({"check_aisbench_env.py": lambda a, o: (1, "", "缺少依赖")}),
    )
    result = env.check_aisbench(make_context("env.check_aisbench"), deps)
    assert result.ok, "检查执行成功，结论为不可用"
    assert result.metrics["aisbench_env_ok"] is False
    report = json.loads(
        (deps.run_dir / "baseline" / "preflight_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["aisbench_env_ok"] is False


def test_env_check_aisbench_merges_into_shared_report(tmp_path):
    """检查结果并入已有报告而非覆盖：多个检查动作共享同一份产物。"""
    from msagent.tuner_orchestrator.executors import env

    deps = make_deps(tmp_path, FakeScripts())
    report_path = deps.run_dir / "baseline" / "preflight_report.json"
    write_json(report_path, {"model_path_exists": True, "port_available": True})
    env.check_aisbench(make_context("env.check_aisbench"), deps)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["model_path_exists"] is True, "既有字段不得被覆盖"
    assert report["aisbench_env_ok"] is True


def test_env_versions_writes_snapshot_with_explicit_interpreter(tmp_path, monkeypatch):
    """显式传入解释器时直接使用，各模块版本、仓库 HEAD 与 CANN 信息一并落盘。

    claude CLI 版本随快照记录（SB1-6 条款行使）：``TUNER_CLAUDE_EXE`` 是装机面
    给非缺省路径留的口子——探针必须记配置的那份 claude，解析序经真函数而非
    直接桩函数，与 runner 调起共用单源。
    """
    from msagent.tuner_orchestrator.executors import env

    def _direct(command, output_path):
        if command[1:] == ["--version"]:
            return 0, "1.0.66 (Claude Code)\n", ""
        if command[:2] == ["git", "-C"]:
            return 0, "abc1234\n", ""
        code = command[2]
        if "torch_npu" in code:
            return 0, "2.1.0\n", ""
        if "vllm_ascend" in code:
            return 0, "0.9.0\n", ""
        if "vllm" in code:
            return 0, "0.8.0\n", ""
        return 0, "", ""

    def _cann(args, output_path):
        payload = {
            "cann_version": "8.0.0",
            "cann_path": "/usr/local/Ascend/ascend-toolkit/8.0.0",
            "soc_family": "ascend910b",
        }
        return 0, json.dumps(payload), ""

    deps = make_deps(
        tmp_path,
        FakeScripts({"<direct>": _direct, "resolve_cann_version.py": _cann}),
    )
    monkeypatch.setenv("TUNER_CLAUDE_EXE", "C:/claude-bin/claude.cmd")
    resolved = {**RESOLVED, "vllm_ascend_root": "/work/vllm-ascend"}
    result = env.versions(
        make_context(
            "env.versions",
            {"resolved": resolved, "torch_npu_python": "/opt/py/bin/python3"},
        ),
        deps,
    )

    assert result.ok
    assert result.artifacts[0]["path"] == "baseline/env_versions.json"
    saved = json.loads(
        (deps.run_dir / "baseline" / "env_versions.json").read_text(encoding="utf-8")
    )
    values = saved["values"]
    assert values["npu_interpreter"] == "/opt/py/bin/python3"
    assert values["torch_npu_version"] == "2.1.0"
    assert values["vllm_version"] == "0.8.0"
    assert values["vllm_ascend_version"] == "0.9.0"
    assert values["vllm_ascend_commit"] == "abc1234"
    assert values["cann_version"] == "8.0.0"
    assert values["soc_family"] == "ascend910b"
    assert values["claude_version"] == "1.0.66 (Claude Code)"
    assert saved["unknown"] == []


def test_env_versions_reuses_preflight_interpreter(tmp_path):
    """未显式传入解释器时，从预检报告里取 PF-9 已探到的那份，不重新探测。"""
    from msagent.tuner_orchestrator.executors import env

    deps = make_deps(
        tmp_path, FakeScripts({"<direct>": lambda c, o: (0, "unknown\n", "")})
    )
    write_json(
        deps.run_dir / "baseline" / "preflight_report.json",
        {"torch_npu_python": "/sys/python3"},
    )
    result = env.versions(make_context("env.versions", {}), deps)
    assert result.ok
    saved = json.loads(
        (deps.run_dir / "baseline" / "env_versions.json").read_text(encoding="utf-8")
    )
    assert saved["values"]["npu_interpreter"] == "/sys/python3"


def test_env_versions_records_unknown_when_nothing_available(tmp_path):
    """探不到任何解释器或 CANN 信息时不判失败，缺项落入 unknown 而非凑数造值。"""
    from msagent.tuner_orchestrator.executors import env

    deps = make_deps(
        tmp_path,
        FakeScripts({"resolve_cann_version.py": lambda a, o: (1, "", "未找到安装")}),
    )
    result = env.versions(make_context("env.versions", {}), deps)
    assert result.ok
    saved = json.loads(
        (deps.run_dir / "baseline" / "env_versions.json").read_text(encoding="utf-8")
    )
    assert saved["values"] == {}
    assert set(saved["unknown"]) == {
        "npu_interpreter",
        "torch_npu_version",
        "vllm_version",
        "vllm_ascend_version",
        "vllm_ascend_commit",
        "cann_version",
        "cann_path",
        "soc_family",
        "claude_version",
    }


def test_env_versions_records_claude_unknown_when_not_installed(tmp_path, monkeypatch):
    """claude CLI 未装机时缺项落 unknown——底座缺位不是快照的失败面。

    与显式解释器用例构成双向对照（SB1-6）：在场则记录版本，缺位则落
    unknown 且不判失败——底座未装机的 run 本就起不了角色会话，快照只
    负责如实记录现场。探针不得在无可执行文件时发起任何 ``--version``
    探测命令。
    """
    from msagent.tuner_orchestrator.executors import env

    monkeypatch.setattr(env, "claude_executable", lambda: None)
    deps = make_deps(
        tmp_path,
        FakeScripts({"resolve_cann_version.py": lambda a, o: (1, "", "未找到安装")}),
    )
    result = env.versions(make_context("env.versions", {}), deps)
    assert result.ok
    saved = json.loads(
        (deps.run_dir / "baseline" / "env_versions.json").read_text(encoding="utf-8")
    )
    assert "claude_version" in saved["unknown"]
    assert "claude_version" not in saved["values"]
    assert not any(args[1:] == ["--version"] for _, args in deps.scripts.calls)


# ---------------------------------------------------------------- service


class FakeServiceManager:
    """假服务管理器：记录调用并按预设决定健康检查结果。"""

    def __init__(self, *, healthy: bool = True, running: bool = False) -> None:
        self.healthy = healthy
        self.running = running
        self.started: list[list[str]] = []
        self.stop_calls = 0

    def is_running(self) -> bool:
        return self.running

    def read_pid(self) -> int:
        return 4321

    def start(self, command, *, port, env=None, cwd=None):
        from msagent.tuner_orchestrator.resources.service import ServiceHandle

        self.started.append(list(command))
        self.running = True
        return ServiceHandle(
            pid=1234,
            pgid=1234,
            port=port,
            command=list(command),
            log_path=Path("serve.log"),
            pid_path=Path("serve.pid"),
        )

    def wait_healthy(self, port, *, timeout_sec=0.0) -> bool:
        return self.healthy

    def stop(self, *, timeout_sec=0.0) -> bool:
        self.stop_calls += 1
        self.running = False
        return True


def test_service_start_uses_resolved_command(tmp_path):
    """启动命令取自已解析配置，成功后指标带出进程号与端口供生效态登记。"""
    from msagent.tuner_orchestrator.executors import service

    manager = FakeServiceManager()
    deps = make_deps(tmp_path, services=manager)
    result = service.start(
        make_context("service.start", {"resolved": RESOLVED, "health_timeout_sec": 1}),
        deps,
    )
    assert result.ok
    assert manager.started == [RESOLVED["serve_command"]]
    assert result.metrics["port"] == 8000 and result.metrics["reused"] is False


def test_service_start_reads_resolved_from_disk(tmp_path):
    """未传入已解析配置时从 baseline/resolved.json 读取，避免每个任务重复携带大对象。"""
    from msagent.tuner_orchestrator.executors import service

    deps = make_deps(tmp_path, services=FakeServiceManager())
    write_json(deps.run_dir / "baseline" / "resolved.json", RESOLVED)
    result = service.start(
        make_context("service.start", {"health_timeout_sec": 1}), deps
    )
    assert result.ok


def test_service_start_stops_service_that_never_became_healthy(tmp_path):
    """未就绪的服务必须停掉：否则它继续占着卡与端口，下次启动必然失败。"""
    from msagent.tuner_orchestrator.executors import service

    manager = FakeServiceManager(healthy=False)
    deps = make_deps(tmp_path, services=manager)
    result = service.start(
        make_context(
            "service.start", {"resolved": RESOLVED, "health_timeout_sec": 0.01}
        ),
        deps,
    )
    assert result.status == "failed"
    assert result.error_class == "timeout", "超时属基础设施类失败，允许重试"
    assert manager.stop_calls == 1


def test_service_start_reuses_running_service(tmp_path):
    """已有服务存活时默认复用，不重复拉起——重复启动会端口冲突且显存不足。"""
    from msagent.tuner_orchestrator.executors import service

    manager = FakeServiceManager(running=True)
    deps = make_deps(tmp_path, services=manager)
    result = service.start(make_context("service.start", {"resolved": RESOLVED}), deps)
    assert result.ok and result.metrics["reused"] is True
    assert manager.started == []


def test_service_start_restarts_when_reuse_disabled(tmp_path):
    """显式要求不复用时先停后起，用于回灌后必须加载新代码的场景。"""
    from msagent.tuner_orchestrator.executors import service

    manager = FakeServiceManager(running=True)
    deps = make_deps(tmp_path, services=manager)
    service.start(
        make_context(
            "service.start",
            {"resolved": RESOLVED, "reuse_running": False, "health_timeout_sec": 1},
        ),
        deps,
    )
    assert manager.stop_calls == 1 and len(manager.started) == 1


def test_service_start_rejects_missing_command(tmp_path):
    """已解析配置缺启动命令时判契约失败，不猜测命令行。"""
    from msagent.tuner_orchestrator.executors import service

    deps = make_deps(tmp_path, services=FakeServiceManager())
    result = service.start(
        make_context("service.start", {"resolved": {"port": 8000}}), deps
    )
    assert result.status == "failed" and result.error_class == "contract_violation"


def test_service_stop_reports_when_process_survives(tmp_path):
    """强制终止后仍存活属环境异常，须判失败而非按成功继续。"""
    from msagent.tuner_orchestrator.executors import service

    class Stubborn(FakeServiceManager):
        def stop(self, *, timeout_sec=0.0) -> bool:
            self.stop_calls += 1
            return True  # 声称已终止但进程仍在

    manager = Stubborn(running=True)
    manager.running = True
    deps = make_deps(tmp_path, services=manager)
    result = service.stop(make_context("service.stop"), deps)
    assert result.status == "failed"


# ---------------------------------------------------------------- benchmark


def _perf_behavior(throughput: float):
    """入：``throughput`` 期望写出的吞吐。
    出：模拟 AISBench 执行与归一化的行为映射，供 FakeScripts 使用。
    """

    def _gen(args, output_path):
        work_dir = Path(args[args.index("--work-dir") + 1])
        (work_dir / "20261014_120000" / "performances").mkdir(
            parents=True, exist_ok=True
        )
        return 0, "", ""

    def _parse(args, output_path):
        write_json(
            Path(output_path),
            {"output_throughput": throughput, "stable_confidence_ok": True},
        )
        return 0, "Normalized perf result saved", ""

    return {"gen_aisbench_cmd.py": _gen, "parse_aisbench_result.py": _parse}


def test_bench_perf_writes_round_file(tmp_path):
    """单轮 perf 产出 <范围>/e2e/perf/r{序号}.json，指标带出该轮吞吐。"""
    from msagent.tuner_orchestrator.executors import benchmark

    deps = make_deps(tmp_path, FakeScripts(_perf_behavior(180.5)))
    result = benchmark.perf(
        make_context(
            "bench.perf", {"resolved": RESOLVED, "scope": "baseline", "repeat": 2}
        ),
        deps,
    )
    assert result.ok
    assert result.artifacts[0]["path"] == "baseline/e2e/perf/r2.json"
    assert result.metrics["throughput"] == 180.5


def test_bench_perf_rejects_result_without_throughput(tmp_path):
    """归一化结果缺吞吐时判失败——没有吞吐的产物无法参与中位数计算。"""
    from msagent.tuner_orchestrator.executors import benchmark

    behaviors = _perf_behavior(1.0)

    def _parse(args, output_path):
        write_json(Path(output_path), {"stable_confidence_ok": True})
        return 0, "", ""

    behaviors["parse_aisbench_result.py"] = _parse
    deps = make_deps(tmp_path, FakeScripts(behaviors))
    result = benchmark.perf(make_context("bench.perf", {"resolved": RESOLVED}), deps)
    assert result.status == "failed" and "output_throughput" in (result.error or "")


def test_bench_perf_detects_missing_output_dir(tmp_path):
    """脚本声称成功但工作目录下未出现结果目录时判失败，不静默产出空轮次。"""
    from msagent.tuner_orchestrator.executors import benchmark

    deps = make_deps(
        tmp_path, FakeScripts({"gen_aisbench_cmd.py": lambda a, o: (0, "", "")})
    )
    result = benchmark.perf(make_context("bench.perf", {"resolved": RESOLVED}), deps)
    assert result.status == "failed" and "未出现新的结果目录" in (result.error or "")


def test_bench_perf_uses_round_scope(tmp_path):
    """范围为轮号时产物落入 round-N 目录，与基线分开存放。"""
    from msagent.tuner_orchestrator.executors import benchmark

    deps = make_deps(tmp_path, FakeScripts(_perf_behavior(100.0)))
    result = benchmark.perf(
        make_context("bench.perf", {"resolved": RESOLVED, "scope": 3, "repeat": 1}),
        deps,
    )
    assert result.artifacts[0]["path"] == "round-3/e2e/perf/r1.json"


def test_bench_perf_measure_tag_subdir(tmp_path):
    """带 measure_tag 时产物落入 round-N/<tag>/（域弧逐支测量：一轮多提案
    的测量件互不串——同轮多 tag 各自隔离，无 tag 零变化〔上例〕）。"""
    from msagent.tuner_orchestrator.executors import benchmark

    deps = make_deps(tmp_path, FakeScripts(_perf_behavior(100.0)))
    result = benchmark.perf(
        make_context(
            "bench.perf",
            {"resolved": RESOLVED, "scope": 5, "repeat": 2, "measure_tag": "prop-001"},
        ),
        deps,
    )
    assert result.artifacts[0]["path"] == "round-5/prop-001/e2e/perf/r2.json"


def test_bench_aggregate_measure_tag_subdir(tmp_path):
    """aggregate 同 scope＋tag 取件：perf_summary 落 round-N/<tag>/e2e/，
    与同轮其他提案的汇总件互不覆盖。"""
    from msagent.tuner_orchestrator.executors import benchmark

    deps = make_deps(tmp_path)
    base = deps.run_dir / "round-5" / "prop-001" / "e2e" / "perf"
    base.mkdir(parents=True)
    for i in (1, 2, 3):
        write_json(base / f"r{i}.json", {"output_throughput": 100.0 + i})
    result = benchmark.aggregate(
        make_context("bench.aggregate", {"scope": 5, "measure_tag": "prop-001"}),
        deps,
    )
    assert result.ok
    assert result.artifacts[0]["path"] == "round-5/prop-001/e2e/perf_summary.json"
    assert result.metrics["throughput_median"] == 102.0  # 101/102/103 的中位


def test_bench_golden_writes_prediction_index(tmp_path):
    """预测结果是多个文件，无法整体登记哈希，故写出清单文件作为产物。

    清单按采样序号落 ``golden.r{N}.json``（关联项 3）：固定名覆盖写会使多轮
    采样互冲——第 N 份吃掉第 N-1 份，判读端底座法的多基线份无从谈起。
    """
    from msagent.tuner_orchestrator.executors import benchmark

    def _gen(args, output_path):
        work_dir = Path(args[args.index("--work-dir") + 1])
        pred = work_dir / "20261014_120000" / "predictions" / "demo"
        pred.mkdir(parents=True, exist_ok=True)
        (pred / "0.json").write_text("{}", encoding="utf-8")
        (pred / "1.json").write_text("{}", encoding="utf-8")
        return 0, "", ""

    deps = make_deps(tmp_path, FakeScripts({"gen_aisbench_cmd.py": _gen}))
    result = benchmark.golden(
        make_context(
            "bench.golden", {"resolved": RESOLVED, "custom_dataset_path": "qa.jsonl"}
        ),
        deps,
    )
    assert result.ok
    assert result.artifacts[0]["path"] == "baseline/e2e/accuracy/golden.r1.json"
    assert result.metrics["prediction_files"] == 2
    index = json.loads(
        (deps.run_dir / "baseline" / "e2e" / "accuracy" / "golden.r1.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(index["predictions"]) == 2


def test_bench_golden_repeat_rounds_keep_both_indices(tmp_path):
    """第 2 轮采样落 golden.r2.json，第 1 轮的清单不被覆盖——底座法靠两份并存。

    固定名覆盖写形态下第 2 轮会吃掉第 1 份：基线侧永远只剩一份清单，判读端
    「多基线两两互比建底座」的分支成死代码，底座一致率只能拿无轮数支撑的
    缺省值充数。
    """
    from msagent.tuner_orchestrator.executors import benchmark

    calls = {"n": 0}

    def _gen(args, output_path):
        calls["n"] += 1
        work_dir = Path(args[args.index("--work-dir") + 1])
        pred = work_dir / f"20261014_12000{calls['n']}" / "predictions" / "demo"
        pred.mkdir(parents=True, exist_ok=True)
        (pred / "0.json").write_text("{}", encoding="utf-8")
        return 0, "", ""

    deps = make_deps(tmp_path, FakeScripts({"gen_aisbench_cmd.py": _gen}))
    for repeat in (1, 2):
        result = benchmark.golden(
            make_context(
                "bench.golden",
                {
                    "resolved": RESOLVED,
                    "custom_dataset_path": "qa.jsonl",
                    "repeat": repeat,
                },
            ),
            deps,
        )
        assert result.ok, f"第 {repeat} 轮采样应成功"
    acc = deps.run_dir / "baseline" / "e2e" / "accuracy"
    first = json.loads((acc / "golden.r1.json").read_text(encoding="utf-8"))
    second = json.loads((acc / "golden.r2.json").read_text(encoding="utf-8"))
    # 两份清单各自指向各自的采样目录——第 2 轮没有吃掉第 1 轮
    assert first["run_dir"] != second["run_dir"]


def test_bench_golden_requires_dataset(tmp_path):
    """golden 模式缺问答数据集时直接判失败，不退化为性能测试。"""
    from msagent.tuner_orchestrator.executors import benchmark

    result = benchmark.golden(
        make_context("bench.golden", {"resolved": RESOLVED}), make_deps(tmp_path)
    )
    assert result.status == "failed" and "custom_dataset_path" in (result.error or "")


def test_bench_aggregate_computes_median_and_spread(tmp_path):
    """汇总取吞吐中位数，并记录离散度——判定阈值的可信度取决于跨轮噪声。"""
    from msagent.tuner_orchestrator.executors import benchmark

    deps = make_deps(tmp_path)
    for index, value in enumerate([170.0, 180.0, 175.0], start=1):
        write_json(
            deps.run_dir / "baseline" / "e2e" / "perf" / f"r{index}.json",
            {"output_throughput": value},
        )
    result = benchmark.aggregate(
        make_context("bench.aggregate", {"scope": "baseline"}), deps
    )
    assert result.ok
    assert result.metrics["throughput_median"] == 175.0
    assert result.metrics["spread_pct"] == pytest.approx(5.71, abs=0.01)


def test_bench_aggregate_requires_three_rounds(tmp_path):
    """轮次不足三轮时判失败：中位数需要至少三个样本才有意义。"""
    from msagent.tuner_orchestrator.executors import benchmark

    deps = make_deps(tmp_path)
    for index in (1, 2):
        write_json(
            deps.run_dir / "baseline" / "e2e" / "perf" / f"r{index}.json",
            {"output_throughput": 100.0},
        )
    result = benchmark.aggregate(
        make_context("bench.aggregate", {"scope": "baseline"}), deps
    )
    assert result.status == "failed" and "少于要求的 3 轮" in (result.error or "")


def test_bench_aggregate_rejects_corrupt_round(tmp_path):
    """任一轮产物损坏即判失败，不跳过——跳过会让中位数建立在更少的样本上。"""
    from msagent.tuner_orchestrator.executors import benchmark

    deps = make_deps(tmp_path)
    perf_dir = deps.run_dir / "baseline" / "e2e" / "perf"
    for index in (1, 2):
        write_json(perf_dir / f"r{index}.json", {"output_throughput": 100.0})
    perf_dir.mkdir(parents=True, exist_ok=True)
    (perf_dir / "r3.json").write_text("{损坏", encoding="utf-8")
    result = benchmark.aggregate(
        make_context("bench.aggregate", {"scope": "baseline"}), deps
    )
    assert result.status == "failed" and "不可读" in (result.error or "")


# ------------------------------------------- 刀②：量具稳健统计（关联项 1）


def test_bench_perf_stamps_serving_session_from_lease(tmp_path):
    """轮件盖服务会话戳（刀② (c)）：取租约的 pid＋started_at；租约不在或形态
    不全（缺 started_at）写 null——残缺戳冒充身份会把两次启动认成同窗。"""
    from msagent.tuner_orchestrator.executors import benchmark

    # 形态齐全的租约 → 戳带 pid＋started_at
    (tmp_path / "full").mkdir()
    deps = make_deps(tmp_path / "full", FakeScripts(_perf_behavior(180.0)))
    baseline = deps.run_dir / "baseline"
    baseline.mkdir(parents=True, exist_ok=True)
    write_json(
        baseline / "service_lease.json",
        {
            "pid": 4321,
            "pgid": 4321,
            "port": 8000,
            "started_at": "2026-11-07T05:00:00",
            "stop_command": "kill -- -4321",
        },
    )
    result = benchmark.perf(
        make_context("bench.perf", {"resolved": RESOLVED, "repeat": 1}), deps
    )
    assert result.ok
    stamped = json.loads(
        (baseline / "e2e" / "perf" / "r1.json").read_text(encoding="utf-8")
    )
    assert stamped["serving_session"] == {
        "pid": 4321,
        "started_at": "2026-11-07T05:00:00",
    }

    # 形态不全（缺 started_at——测试假件的真形态）→ null，不拿残缺戳冒充
    (tmp_path / "partial").mkdir()
    deps2 = make_deps(tmp_path / "partial", FakeScripts(_perf_behavior(180.0)))
    baseline2 = deps2.run_dir / "baseline"
    baseline2.mkdir(parents=True, exist_ok=True)
    write_json(baseline2 / "service_lease.json", {"pid": 4321, "port": 8000})
    result2 = benchmark.perf(
        make_context("bench.perf", {"resolved": RESOLVED, "repeat": 1}), deps2
    )
    assert result2.ok
    partial = json.loads(
        (baseline2 / "e2e" / "perf" / "r1.json").read_text(encoding="utf-8")
    )
    assert partial["serving_session"] is None


def test_bench_aggregate_drops_warmup_and_computes_robust_band(tmp_path):
    """五轮时 r1 弃为 warmup、四轮入统计；IQR/MAD 定带取宽者（刀② (b)）。

    双向对照：三轮（旧 run／量不足形态）不弃首轮、全量入统计——弃 warmup 的
    门槛是「弃后仍有足量轮」，不能把旧面三轮数据的统计口径 silently 改掉。
    """
    from msagent.tuner_orchestrator.executors import benchmark

    deps = make_deps(tmp_path)
    perf_dir = deps.run_dir / "baseline" / "e2e" / "perf"
    for index, value in enumerate(
        [100.0, 101.0, 102.0, 103.0, 104.0], start=1
    ):
        write_json(perf_dir / f"r{index}.json", {"output_throughput": value})
    result = benchmark.aggregate(
        make_context("bench.aggregate", {"scope": "baseline"}), deps
    )
    assert result.ok
    summary = json.loads(
        (deps.run_dir / "baseline" / "e2e" / "perf_summary.json").read_text(
            encoding="utf-8"
        )
    )
    # r1 弃为 warmup：统计四轮、弃轮带吞吐与来源落档
    assert summary["throughput_rounds"] == [101.0, 102.0, 103.0, 104.0]
    assert summary["rounds"] == 4
    assert summary["warmup_dropped"]["round"] == 1
    assert summary["warmup_dropped"]["throughput"] == 100.0
    assert summary["sources"] == [
        f"baseline/e2e/perf/r{i}.json" for i in (2, 3, 4, 5)
    ]
    # IQR=1.5（101.75~103.25）、归一化 MAD=1.4826*1.0——带取宽者 1.46%
    assert summary["iqr_pct"] == pytest.approx(1.46, abs=0.01)
    assert summary["mad_pct"] == pytest.approx(1.45, abs=0.01)
    assert summary["noise_band_pct"] == pytest.approx(1.46, abs=0.01)
    assert result.metrics["noise_band_pct"] == pytest.approx(1.46, abs=0.01)
    assert summary["restart_detected"] is None  # 无会话戳＝量不到，不判
    assert summary["outlier_rounds"] == []

    # 对照侧：三轮不弃（门槛 4 只起弃），统计口径与旧面一致
    (tmp_path / "legacy").mkdir()
    deps2 = make_deps(tmp_path / "legacy")
    for index, value in enumerate([170.0, 180.0, 175.0], start=1):
        write_json(
            deps2.run_dir / "baseline" / "e2e" / "perf" / f"r{index}.json",
            {"output_throughput": value},
        )
    result2 = benchmark.aggregate(
        make_context("bench.aggregate", {"scope": "baseline"}), deps2
    )
    assert result2.ok
    summary2 = json.loads(
        (deps2.run_dir / "baseline" / "e2e" / "perf_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary2["rounds"] == 3
    assert summary2["warmup_dropped"] is None
    assert summary2["throughput_median"] == 175.0
    assert "未弃 warmup" in (summary2["perf_outlier_note"] or "")


def test_bench_aggregate_flags_outlier_round_with_note(tmp_path):
    """1.5×IQR 栅外的轮记进 outlier_rounds 并写处置注记——中位数不删它，
    但判读面必须看得见（skill 线「离群轮处置记录」同位面）。"""
    from msagent.tuner_orchestrator.executors import benchmark

    deps = make_deps(tmp_path)
    perf_dir = deps.run_dir / "baseline" / "e2e" / "perf"
    # 五轮（r1 弃 warmup）：统计轮 [100.5, 101.0, 101.5, 130.0]——前三抱团、
    # 末轮 +28% 离群（115 真机 r3 +8.5% 离群形态的放大版）
    for index, value in enumerate(
        [100.0, 100.5, 101.0, 101.5, 130.0], start=1
    ):
        write_json(perf_dir / f"r{index}.json", {"output_throughput": value})
    result = benchmark.aggregate(
        make_context("bench.aggregate", {"scope": "baseline"}), deps
    )
    assert result.ok
    summary = json.loads(
        (deps.run_dir / "baseline" / "e2e" / "perf_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert [item["round"] for item in summary["outlier_rounds"]] == [5]
    assert summary["perf_outlier_note"] and "r5" in summary["perf_outlier_note"]
    assert "栅外" in summary["perf_outlier_note"]
    # 极差口径保留（旧消费方 compat）：离群在场时它如实偏大
    assert summary["spread_pct"] > 20.0


def test_bench_aggregate_latency_medians_with_real_round_shape(tmp_path):
    """延迟中位聚合（刀② (f)）：轮件真形态键（115 实测：median_ttft_ms 等）
    跨轮取中位；缺键轮不顶 0 进中位、记降级注记。

    双向对照：全部轮带键 → 三中位齐、注记为 null；部分轮缺键 → 该面记注记。
    """
    from msagent.tuner_orchestrator.executors import benchmark

    deps = make_deps(tmp_path)
    perf_dir = deps.run_dir / "baseline" / "e2e" / "perf"
    rounds_payload = [
        # r1: 115 真机 baseline r1 的延迟面实测值
        {
            "output_throughput": 154.2515,
            "median_ttft_ms": 311.3,
            "median_tpot_ms": 16.9,
            "median_itl_ms": 13.7,
        },
        {
            "output_throughput": 153.4154,
            "median_ttft_ms": 310.0,
            "median_tpot_ms": 17.1,
            "median_itl_ms": 14.1,
        },
        {
            "output_throughput": 166.5397,
            "median_ttft_ms": 312.0,
            "median_tpot_ms": 16.8,
            "median_itl_ms": 13.9,
        },
    ]
    for index, payload in enumerate(rounds_payload, start=1):
        write_json(perf_dir / f"r{index}.json", payload)
    result = benchmark.aggregate(
        make_context("bench.aggregate", {"scope": "baseline"}), deps
    )
    assert result.ok
    summary = json.loads(
        (deps.run_dir / "baseline" / "e2e" / "perf_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["latency"] == {
        "ttft_median_ms": 311.3,
        "tpot_median_ms": 16.9,
        "itl_median_ms": 13.9,
    }
    assert summary["ttft_gate_note"] is None

    # 对照侧：一轮缺延迟键 → 缺键轮不进该指标中位、降级注记与布局桥点名
    (tmp_path / "mixed").mkdir()
    deps2 = make_deps(tmp_path / "mixed")
    perf_dir2 = deps2.run_dir / "baseline" / "e2e" / "perf"
    for index, payload in enumerate(rounds_payload, start=1):
        write_json(perf_dir2 / f"r{index}.json", dict(payload))
    # r4 无任何延迟键（旧解析器产物形态）；四轮在场 → r1 弃为 warmup，
    # 统计轮＝r2/r3/r4
    write_json(perf_dir2 / "r4.json", {"output_throughput": 155.0})
    result2 = benchmark.aggregate(
        make_context("bench.aggregate", {"scope": "baseline"}), deps2
    )
    assert result2.ok
    summary2 = json.loads(
        (deps2.run_dir / "baseline" / "e2e" / "perf_summary.json").read_text(
            encoding="utf-8"
        )
    )
    # ttft 在 r2/r3 上取中位（310.0/312.0 → 311.0），r4 缺键不顶 0 进中位
    assert summary2["latency"]["ttft_median_ms"] == 311.0
    assert summary2["ttft_gate_note"] and "1/3" in summary2["ttft_gate_note"]
    # 布局异质（r4 缺延迟键面）→ 口径桥注记点名
    assert summary2["json_layout_bridge"] and "r4" in summary2["json_layout_bridge"]


def test_bench_aggregate_detects_mid_measurement_restart(tmp_path):
    """重启污染检测（刀② (c)）：同范围轮件出现两种会话戳＝测量中途换过服务，
    restart_detected=true；全同戳＝false；无戳（旧产物）＝null 量不到不判。

    混戳形态（部分轮有戳）同样 null：戳不全时「无重启」证不出来，不猜。
    """
    from msagent.tuner_orchestrator.executors import benchmark

    session_a = {"pid": 100, "started_at": "2026-11-07T05:00:00"}
    session_b = {"pid": 200, "started_at": "2026-11-07T07:30:00"}

    def _scene(tmp: Path, stamps: list) -> dict:
        tmp.mkdir(parents=True, exist_ok=True)
        deps = make_deps(tmp)
        perf_dir = deps.run_dir / "baseline" / "e2e" / "perf"
        for index, (stamp, throughput) in enumerate(stamps, start=1):
            write_json(
                perf_dir / f"r{index}.json",
                {"output_throughput": throughput, "serving_session": stamp},
            )
        result = benchmark.aggregate(
            make_context("bench.aggregate", {"scope": "baseline"}), deps
        )
        assert result.ok
        return json.loads(
            (deps.run_dir / "baseline" / "e2e" / "perf_summary.json").read_text(
                encoding="utf-8"
            )
        )

    # 两种戳 → 污染
    summary = _scene(
        tmp_path / "restart",
        [
            (session_a, 100.0),
            (session_a, 101.0),
            (session_b, 100.5),
            (session_a, 100.2),
        ],
    )
    assert summary["restart_detected"] is True
    assert {s["pid"] for s in summary["serving_sessions"]} == {100, 200}

    # 全同戳 → 干净
    clean = _scene(
        tmp_path / "clean",
        [(session_a, 100.0), (session_a, 101.0), (session_a, 100.5)],
    )
    assert clean["restart_detected"] is False
    assert clean["serving_sessions"] == [session_a]

    # 无戳（旧代码产物） → 量不到
    legacy = _scene(
        tmp_path / "legacy",
        [(None, 100.0), (None, 101.0), (None, 100.5)],
    )
    assert legacy["restart_detected"] is None
    assert legacy["serving_sessions"] == []

    # 混戳（一轮无戳） → 同样量不到
    mixed = _scene(
        tmp_path / "mixed",
        [(session_a, 100.0), (None, 101.0), (session_a, 100.5)],
    )
    assert mixed["restart_detected"] is None
    assert mixed["json_layout_bridge"] and "serving_session" in mixed["json_layout_bridge"]


def test_bench_aggregate_sorts_rounds_numerically(tmp_path):
    """轮件按轮号数值排序：r10 在 r2 之后（旧实现的字典序会把 r10 排到 r2 前，
    轮号过十时中位数取错轮）；非 r{N} 形态的杂名件不混进统计。"""
    from msagent.tuner_orchestrator.executors import benchmark

    deps = make_deps(tmp_path)
    perf_dir = deps.run_dir / "baseline" / "e2e" / "perf"
    values = {1: 100.0, 2: 101.0, 10: 102.0}
    for number, value in values.items():
        write_json(perf_dir / f"r{number}.json", {"output_throughput": value})
    write_json(perf_dir / "stray.json", {"output_throughput": 999.0})
    result = benchmark.aggregate(
        make_context("bench.aggregate", {"scope": "baseline"}), deps
    )
    assert result.ok
    summary = json.loads(
        (deps.run_dir / "baseline" / "e2e" / "perf_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["sources"] == [
        f"baseline/e2e/perf/r{i}.json" for i in (1, 2, 10)
    ]
    assert summary["throughput_median"] == 101.0
    assert 999.0 not in summary["throughput_rounds"]


# ---------------------------------------------------------------- profiling


def test_profile_plan_rejects_window_over_hard_cap(tmp_path):
    """采集窗口有硬上限，超限的计划直接拒绝。"""
    from msagent.tuner_orchestrator.executors import profiling

    result = profiling.plan(
        make_context("profile.plan", {"resolved": RESOLVED, "window_seconds": 400}),
        make_deps(tmp_path),
    )
    assert result.status == "failed" and "硬上限" in (result.error or "")


def test_profile_plan_requires_two_load_types(tmp_path):
    """负载须覆盖 decode 型与 prefill 型两类，单一负载的归因结论不可靠。"""
    from msagent.tuner_orchestrator.executors import profiling

    resolved = {**RESOLVED, "profiling": {"loads": [{"name": "only", "output_len": 1}]}}
    result = profiling.plan(
        make_context("profile.plan", {"resolved": resolved}), make_deps(tmp_path)
    )
    assert result.status == "failed" and "至少需覆盖" in (result.error or "")


def test_profile_plan_derives_num_prompts_from_throughput(tmp_path):
    """请求数按窗口与基线吞吐推算：请求发完而窗口未满，采集到的是空转段。"""
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path)
    result = profiling.plan(
        make_context(
            "profile.plan",
            {"resolved": RESOLVED, "baseline_throughput": 200.0, "round_no": 2},
        ),
        deps,
    )
    assert result.ok
    plan = json.loads(
        (deps.run_dir / "round-2" / "profiling" / "plan.json").read_text(
            encoding="utf-8"
        )
    )
    decode = plan["loads"][0]
    # 窗口 60s × 吞吐 200 token/s ÷ 输出长度 128 + warmup 3
    assert decode["num_prompts"] == int(60 * 200 / 128) + 3
    assert decode["pressure_time"] > decode["window_seconds"]


def test_profile_collect_follows_start_stop_sequence(tmp_path):
    """采集按"启动负载 → 等达峰 → 起采 → 窗口 → 停采"的时序执行。"""
    from msagent.tuner_orchestrator.executors import profiling

    posted: list[str] = []
    profiler_dir = tmp_path / "prof"
    profiler_dir.mkdir()

    def _post(url: str, timeout: float) -> int:
        posted.append(url)
        if url.endswith("/stop_profile"):
            (profiler_dir / "run_rank0_ascend_pt").mkdir(exist_ok=True)
        return 200

    deps = make_deps(tmp_path, FakeScripts(), http_post=_post)
    result = profiling.collect(
        make_context(
            "profile.collect",
            {
                "resolved": RESOLVED,
                "port": 8000,
                "profiler_dir": str(profiler_dir),
                "ramp_up_sec": 0,
                "load": {
                    "name": "decode_128",
                    "input_len": 128,
                    "output_len": 128,
                    "window_seconds": 0,
                    "pressure_time": 1,
                },
            },
        ),
        deps,
    )
    assert result.ok, result.error
    assert [u.rsplit("/", 1)[-1] for u in posted] == ["start_profile", "stop_profile"]
    # 原始数据归档到 round-N/profiling/<负载>/raw/，而非留在服务侧落盘目录
    assert result.metrics["raw_dir"].endswith("raw")
    assert "decode_128" in result.metrics["raw_dir"]
    assert result.metrics["archived"] == ["run_rank0_ascend_pt"]


def test_profile_collect_fails_when_start_rejected(tmp_path):
    """采集起始端点返回非 2xx 时判失败，不进入无采集的空窗口。"""
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path, FakeScripts(), http_post=lambda url, t: 500)
    result = profiling.collect(
        make_context(
            "profile.collect",
            {
                "resolved": RESOLVED,
                "port": 8000,
                "profiler_dir": str(tmp_path / "prof"),
                "ramp_up_sec": 0,
                "load": {"name": "d", "window_seconds": 0},
            },
        ),
        deps,
    )
    assert result.status == "failed" and "启动采集失败" in (result.error or "")


def test_profile_collect_detects_load_exited_early(tmp_path):
    """压测负载在采集开始前已退出时判失败——窗口无法与稳态对齐。"""
    from msagent.tuner_orchestrator.executors import profiling

    scripts = FakeScripts(
        {"spawn:gen_aisbench_cmd.py": lambda a: FakeProcess(alive=False)}
    )
    deps = make_deps(tmp_path, scripts, http_post=lambda url, t: 200)
    result = profiling.collect(
        make_context(
            "profile.collect",
            {
                "resolved": RESOLVED,
                "port": 8000,
                "profiler_dir": str(tmp_path / "prof"),
                "ramp_up_sec": 0,
                "load": {"name": "d", "window_seconds": 0},
            },
        ),
        deps,
    )
    assert result.status == "failed" and "已退出" in (result.error or "")


def test_profile_collect_times_out_without_raw_data(tmp_path):
    """停采后原始数据未落盘时按超时判失败，供上层重试或转阻塞。"""
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path, FakeScripts(), http_post=lambda url, t: 200)
    result = profiling.collect(
        make_context(
            "profile.collect",
            {
                "resolved": RESOLVED,
                "port": 8000,
                "profiler_dir": str(tmp_path / "prof"),
                "ramp_up_sec": 0,
                "flush_timeout_sec": 0.1,
                "load": {"name": "d", "window_seconds": 0},
            },
        ),
        deps,
    )
    assert result.status == "failed" and result.error_class == "timeout"


def test_profile_validate_passes_with_all_deliverables(tmp_path):
    """三个交付件齐备且非空时校验通过。"""
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path)
    output = (
        deps.run_dir
        / "round-1"
        / "profiling"
        / "decode"
        / "raw"
        / "ASCEND_PROFILER_OUTPUT"
    )
    output.mkdir(parents=True)
    for name in profiling.DELIVERABLES:
        (output / name).write_text("data", encoding="utf-8")
    result = profiling.validate(make_context("profile.validate", {"round_no": 1}), deps)
    assert result.ok


def test_profile_validate_reports_missing_deliverable(tmp_path):
    """缺件时判失败并指明缺哪个文件，便于决定补采还是补解析。"""
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path)
    output = (
        deps.run_dir
        / "round-1"
        / "profiling"
        / "decode"
        / "raw"
        / "ASCEND_PROFILER_OUTPUT"
    )
    output.mkdir(parents=True)
    (output / "trace_view.json").write_text("data", encoding="utf-8")
    result = profiling.validate(make_context("profile.validate", {"round_no": 1}), deps)
    assert result.status == "failed"
    assert "op_statistic.csv" in (result.error or "")


def test_profile_validate_treats_empty_file_as_missing(tmp_path):
    """空文件视为缺件：采集中断常留下零字节占位，按存在处理会让归因读到空数据。"""
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path)
    output = (
        deps.run_dir
        / "round-1"
        / "profiling"
        / "decode"
        / "raw"
        / "ASCEND_PROFILER_OUTPUT"
    )
    output.mkdir(parents=True)
    for name in profiling.DELIVERABLES:
        (output / name).write_text("", encoding="utf-8")
    result = profiling.validate(make_context("profile.validate", {"round_no": 1}), deps)
    assert result.status == "failed"


def _rank_output(
    deps: ExecutorDeps, rank: str, *, load: str = "decode"
) -> Path:
    """建一个 rank 的 ``ASCEND_PROFILER_OUTPUT`` 目录并返回其路径。

    目录名带 PID 与时间戳（与真机形态一致），排序后 rank0 最先——交付件校验
    （``_find_profiler_output`` 取首个）落在它头上。
    """
    output = (
        deps.run_dir
        / "round-1"
        / "profiling"
        / load
        / "raw"
        / rank
        / "ASCEND_PROFILER_OUTPUT"
    )
    output.mkdir(parents=True, exist_ok=True)
    return output


def _count_csv(path: Path, rows: int) -> None:
    """写一份表头加 ``rows`` 行数据的 CSV——跨 rank 核验只看行数，不看列语义。"""
    path.write_text(
        "header\n" + "".join("row\n" for _ in range(rows)), encoding="utf-8"
    )


def _read_manifest(deps: ExecutorDeps) -> dict:
    """读 profile.validate 落盘的采集清单。"""
    return json.loads(
        (deps.run_dir / "round-1" / "profile_manifest.json").read_text(
            encoding="utf-8"
        )
    )


def test_profile_validate_marks_truncated_ranks_from_count_divergence(tmp_path):
    """【刀③ 刀D】跨 rank 计数分叉记 truncated 落 manifest。

    真机锚＝30B decode_128 四 rank 前向计数 517/512/139/139，而 TP allreduce
    锁步下前向数分叉物理上不可能——分叉即采集截断假象（30B round-1 曾被当成
    「rank 前向差异」写进归因发现）。截断**不判失败**：齐整 rank 数据自足
    （主结论由 rank0/rank1 撑起），拦停整轮反而葬送可用数据。
    """
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path)
    counts = [517, 512, 139, 139]
    for index, rows in enumerate(counts):
        output = _rank_output(deps, f"rank{index}_16047_20261019_ascend_pt")
        _count_csv(output / "kernel_details.csv", rows)
    # rank0 的输出承担交付件校验：kernel_details 兼作计数件，另两件补齐
    output0 = _rank_output(deps, "rank0_16047_20261019_ascend_pt")
    for name in ("trace_view.json", "op_statistic.csv"):
        (output0 / name).write_text("data", encoding="utf-8")

    result = profiling.validate(make_context("profile.validate", {"round_no": 1}), deps)
    assert result.ok, result.error
    block = _read_manifest(deps)["loads"]["decode"]["rank_completeness"]
    assert block["basis"] == "kernel_details.csv:rows"
    assert block["truncated"] == [
        "rank2_16047_20261019_ascend_pt",
        "rank3_16047_20261019_ascend_pt",
    ]
    assert "截断" in (block["note"] or "")
    # 信号全量落档：截断 rank 的数据不删，判定依据（谁是多少、比的什么）可审计
    assert block["signals"]["rank0_16047_20261019_ascend_pt"] == 517
    assert block["signals"]["rank3_16047_20261019_ascend_pt"] == 139


def test_profile_validate_clean_ranks_are_not_marked(tmp_path):
    """双向对照：计数齐整（组内落差远小于阈值）零截断零注记——门只拦真分叉。"""
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path)
    for index, rows in enumerate([517, 512, 505, 498]):
        output = _rank_output(deps, f"rank{index}_16047_20261019_ascend_pt")
        _count_csv(output / "kernel_details.csv", rows)
    output0 = _rank_output(deps, "rank0_16047_20261019_ascend_pt")
    for name in ("trace_view.json", "op_statistic.csv"):
        (output0 / name).write_text("data", encoding="utf-8")

    result = profiling.validate(make_context("profile.validate", {"round_no": 1}), deps)
    assert result.ok, result.error
    block = _read_manifest(deps)["loads"]["decode"]["rank_completeness"]
    assert block["truncated"] == []
    assert block["note"] is None


def test_profile_validate_falls_back_to_volume_when_counts_missing(tmp_path):
    """计数件不全（任一 rank 缺件）时全组退产物体积比。

    比较基准必须组内统一——拿一家的行数比另一家的字节没有意义；真机锚的
    体积信号同样分叉（2841/2566/1139/1140MB）。
    """
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path)
    # rank0 有 kernel_details（交付件校验需要），其余 rank 无任何计数件
    output0 = _rank_output(deps, "rank0_16047_20261019_ascend_pt")
    _count_csv(output0 / "kernel_details.csv", 517)
    for name in ("trace_view.json", "op_statistic.csv"):
        (output0 / name).write_text("data", encoding="utf-8")
    pads = {0: 150 * 1024, 1: 140 * 1024, 2: 1024, 3: 1024}
    for index in (1, 2, 3):
        _rank_output(deps, f"rank{index}_16047_20261019_ascend_pt")
    for index, size in pads.items():
        rank_dir = (
            deps.run_dir
            / "round-1"
            / "profiling"
            / "decode"
            / "raw"
            / f"rank{index}_16047_20261019_ascend_pt"
        )
        (rank_dir / "pad.bin").write_bytes(b"x" * size)

    result = profiling.validate(make_context("profile.validate", {"round_no": 1}), deps)
    assert result.ok, result.error
    block = _read_manifest(deps)["loads"]["decode"]["rank_completeness"]
    assert block["basis"] == "rank_volume_bytes"
    assert block["truncated"] == [
        "rank2_16047_20261019_ascend_pt",
        "rank3_16047_20261019_ascend_pt",
    ]


def test_profile_validate_single_rank_has_no_completeness_block(tmp_path):
    """单 rank 无组可比时不落完备性块——量不到的判断不做（宁缺勿造）。"""
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path)
    output = _rank_output(deps, "rank0_16047_20261019_ascend_pt")
    for name in profiling.DELIVERABLES:
        (output / name).write_text("data", encoding="utf-8")
    result = profiling.validate(make_context("profile.validate", {"round_no": 1}), deps)
    assert result.ok, result.error
    assert "rank_completeness" not in _read_manifest(deps)["loads"]["decode"]


def test_profile_validate_truncation_ratio_param_is_guarded(tmp_path):
    """阈值参数可调且受护栏：合法值生效、非法值回落缺省而非报错。

    校验动作不该被一个坏参数拦停；合法收紧/放宽则把门移动（0.2 下 139/517≈0.27
    不再落网＝分界确实由参数驱动，不是硬编码名单）。
    """
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path)
    for index, rows in enumerate([517, 512, 139, 139]):
        output = _rank_output(deps, f"rank{index}_16047_20261019_ascend_pt")
        _count_csv(output / "kernel_details.csv", rows)
    output0 = _rank_output(deps, "rank0_16047_20261019_ascend_pt")
    for name in ("trace_view.json", "op_statistic.csv"):
        (output0 / name).write_text("data", encoding="utf-8")

    loose = profiling.validate(
        make_context("profile.validate", {"round_no": 1, "truncation_ratio": 0.2}),
        deps,
    )
    assert loose.ok, loose.error
    block = _read_manifest(deps)["loads"]["decode"]["rank_completeness"]
    assert block["truncated"] == []

    bogus = profiling.validate(
        make_context("profile.validate", {"round_no": 1, "truncation_ratio": 1.5}),
        deps,
    )
    assert bogus.ok, bogus.error
    assert _read_manifest(deps)["loads"]["decode"]["rank_completeness"]["truncated"] == [
        "rank2_16047_20261019_ascend_pt",
        "rank3_16047_20261019_ascend_pt",
    ]


def test_profile_cleanup_keeps_recent_rounds_and_deliverables(tmp_path):
    """清理只删较早轮次的原始数据目录，保留近期轮次与全部交付件。"""
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path)
    for index in (1, 2, 3, 4):
        raw = deps.run_dir / f"round-{index}" / "profiling" / "decode" / "raw"
        raw.mkdir(parents=True)
        (raw / "big.bin").write_bytes(b"x" * 1024)
        output = raw.parent / "ASCEND_PROFILER_OUTPUT"
        output.mkdir()
        (output / "trace_view.json").write_text("data", encoding="utf-8")

    result = profiling.cleanup(
        make_context("profile.cleanup", {"round_no": 4, "keep_rounds": 2}), deps
    )
    assert result.ok
    assert len(result.metrics["removed"]) == 2, "应删 round-1 与 round-2"
    assert not (deps.run_dir / "round-1" / "profiling" / "decode" / "raw").exists()
    assert (deps.run_dir / "round-3" / "profiling" / "decode" / "raw").exists()
    assert (
        deps.run_dir
        / "round-1"
        / "profiling"
        / "decode"
        / "ASCEND_PROFILER_OUTPUT"
        / "trace_view.json"
    ).is_file(), "交付件是归因结论的证据，不得随原始数据一并删除"


# ---------------------------------------------------------------- 算子级 MFU


def scripts_ran_direct(deps: ExecutorDeps) -> list[list[str]]:
    """出：假脚本执行器记录的非 skill 命令（``<direct>`` 行）。"""
    return [args for name, args in deps.scripts.calls if name == "<direct>"]  # type: ignore[attr-defined]


def _write_operator_mfu_db(db: Path, rows: list[tuple[Any, ...]]) -> None:
    """入：``db`` cluster_analysis.db 落点、``rows`` OperatorMFU 表行。
    出：无（建库建表写行——msprof-analyze 的产出形态，字段取其真表列集）。
    """
    import sqlite3

    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db))
    try:
        conn.execute(
            "CREATE TABLE OperatorMFU (rank_id INT, op_name TEXT, kernel_name TEXT,"
            " kernel_duration INT, mfu REAL, actual_tflops REAL,"
            " chip_peak_tflops REAL, flops REAL, input_shapes TEXT)"
        )
        conn.executemany(
            "INSERT INTO OperatorMFU VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
        )
        conn.commit()
    finally:
        conn.close()


def _seed_mfu_raw(
    raw: Path, rows: list[tuple[Any, ...]], *, with_profiler_db: bool = True
) -> Path:
    """入：``raw`` 采集归档目录、``rows`` 解析产出的 MFU 行、``with_profiler_db``
    是否落服务侧导出 db（False＝复刻导出未含 Db 的形态）。出：``raw`` 本身。

    db 已在的形态＝msprof-analyze 之前跑过（幂等复用）；不在的形态由用例里的
    ``<direct>`` 假行为现场产出。
    """
    raw.mkdir(parents=True, exist_ok=True)
    if with_profiler_db:
        output = raw / "rank0_20261103_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
        output.mkdir(parents=True, exist_ok=True)
        (output / "ascend_pytorch_profiler_1.db").write_bytes(b"")
    if rows:
        _write_operator_mfu_db(
            raw / "mfu_analysis" / "cluster_analysis_output" / "cluster_analysis.db",
            rows,
        )
    return raw


def test_op_mfu_aggregates_median_over_sources(tmp_path):
    """两侧聚合：全源合并取中位、按算子名子串过滤——已有解析产物时不重跑工具。"""
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path)
    left = _seed_mfu_raw(
        tmp_path / "left",
        [
            (0, "MatMulV2#401", "k1", 100, 0.30, 1.0, 320.0, 1e9, "[]"),
            (0, "MatMulV2#402", "k2", 100, 0.50, 1.0, 320.0, 1e9, "[]"),
            (0, "Transpose#1", "k3", 100, 0.99, 1.0, 320.0, 1e9, "[]"),
        ],
    )
    right = _seed_mfu_raw(
        tmp_path / "right",
        [(0, "matmulv2#403", "k4", 100, 0.20, 1.0, 320.0, 1e9, "[]")],
    )
    output = deps.run_dir / "round-1" / "e2e" / "op_mfu_baseline.json"

    result = profiling.op_mfu(
        make_context(
            "profile.op_mfu",
            {
                "raw_dirs": [str(left), str(right)],
                "op": "MatMulV2",
                "side": "baseline",
                "output": str(output),
            },
        ),
        deps,
    )
    assert result.ok, result.error
    # [0.30, 0.50, 0.20] 的中位是 0.30；Transpose 行不匹配；匹配大小写不敏感
    assert result.metrics["mfu"] == 0.30
    assert result.metrics["samples"] == 3
    assert result.metrics["side"] == "baseline"
    assert len(result.metrics["per_source"]) == 2
    assert result.artifacts and result.artifacts[0]["path"].endswith(
        "op_mfu_baseline.json"
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["mfu"] == 0.30 and payload["op"] == "MatMulV2"
    # 解析产物已在 → 不重跑 msprof-analyze（重跑是分钟级开销）
    assert scripts_ran_direct(deps) == []


def test_op_mfu_runs_msprof_analyze_when_db_absent(tmp_path):
    """解析产物不在时逐源跑 msprof-analyze——``-d`` 传归档目录（ascend_pt 父目录）。"""
    from msagent.tuner_orchestrator.executors import profiling

    raw = _seed_mfu_raw(tmp_path / "fresh", [], with_profiler_db=True)
    commands: list[list[str]] = []

    def _fake_analyze(command: list[str], _path: Any) -> tuple[int, str, str]:
        commands.append(list(command))
        assert "-d" in command and "-o" in command
        index = command.index("-d")
        assert command[index + 1] == str(raw), "-d 须是归档目录而非 ascend_pt 本身"
        # 产出 msprof-analyze 的分析库形态
        _write_operator_mfu_db(
            raw / "mfu_analysis" / "cluster_analysis_output" / "cluster_analysis.db",
            [(0, "MatMulV2#401", "k1", 100, 0.40, 1.0, 320.0, 1e9, "[]")],
        )
        return 0, "", ""

    deps = make_deps(tmp_path, FakeScripts({"<direct>": _fake_analyze}))
    result = profiling.op_mfu(
        make_context("profile.op_mfu", {"raw_dirs": [str(raw)], "op": "MatMulV2"}),
        deps,
    )
    assert result.ok, result.error
    assert result.metrics["mfu"] == 0.40
    assert commands and commands[0][:3] == ["msprof-analyze", "--agent", "-m"]


def test_op_mfu_zero_samples_succeeds_without_artifact(tmp_path):
    """零样本＝成功零产物：不落 JSON 才能让报告脚本走缺行降级，不挡折算报告。"""
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path)
    # 表在而无匹配行＝采集侧未开 FLOPs 打点的典型形态
    raw = _seed_mfu_raw(tmp_path / "empty", [(0, "Transpose#1", "k", 100, 0.99, 1.0, 320.0, 1e9, "[]")])
    output = deps.run_dir / "round-1" / "e2e" / "op_mfu_optimized.json"

    result = profiling.op_mfu(
        make_context(
            "profile.op_mfu",
            {"raw_dirs": [str(raw)], "op": "MatMulV2", "output": str(output)},
        ),
        deps,
    )
    assert result.ok, result.error
    assert result.metrics["samples"] == 0
    assert not result.artifacts, "零样本不得落产物——缺行比「None → None (N/A)」诚实"
    assert not output.exists()
    assert "无匹配行" in str(result.metrics["per_source"])


def test_op_mfu_skips_sources_without_profiler_db(tmp_path):
    """导出未含 Db 的源跳过并记因，其余源照常聚合——一源缺件不判全链失败。"""
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path)
    good = _seed_mfu_raw(
        tmp_path / "good", [(0, "MatMulV2#401", "k1", 100, 0.35, 1.0, 320.0, 1e9, "[]")]
    )
    bad = _seed_mfu_raw(tmp_path / "bad", [], with_profiler_db=False)

    result = profiling.op_mfu(
        make_context(
            "profile.op_mfu", {"raw_dirs": [str(good), str(bad)], "op": "MatMulV2"}
        ),
        deps,
    )
    assert result.ok, result.error
    assert result.metrics["samples"] == 1 and result.metrics["mfu"] == 0.35
    notes = [s for s in result.metrics["per_source"] if s["source"] == "bad"]
    assert notes and "db" in notes[0]["note"]


def test_op_mfu_idempotent_skip_when_output_exists(tmp_path):
    """聚合产物在场且带 mfu 键时直接复用——不重跑任何源（含不校验源目录）。"""
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path)
    output = deps.run_dir / "round-1" / "e2e" / "op_mfu_baseline.json"
    write_json(output, {"op": "MatMulV2", "mfu": 0.42, "samples": 5})

    result = profiling.op_mfu(
        make_context(
            "profile.op_mfu",
            {"raw_dirs": [str(tmp_path / "nope")], "op": "MatMulV2",
             "output": str(output)},
        ),
        deps,
    )
    assert result.ok, result.error
    assert result.metrics["skipped_existing"] == str(output)
    assert result.metrics["mfu"] == 0.42
    assert scripts_ran_direct(deps) == []


def test_op_mfu_requires_dirs_and_op(tmp_path):
    """契约门：缺 raw_dirs / 缺 op / 目录不在盘上，均按 contract 失败并指路。"""
    from msagent.tuner_orchestrator.executors import profiling

    deps = make_deps(tmp_path)
    missing_dirs = profiling.op_mfu(
        make_context("profile.op_mfu", {"op": "MatMulV2"}), deps
    )
    assert missing_dirs.status == "failed"
    assert missing_dirs.error_class == "contract_violation"
    assert "raw_dirs" in (missing_dirs.error or "")

    missing_op = profiling.op_mfu(
        make_context("profile.op_mfu", {"raw_dirs": [str(tmp_path)]}), deps
    )
    assert missing_op.status == "failed"
    assert "算子名" in (missing_op.error or "")

    absent = profiling.op_mfu(
        make_context(
            "profile.op_mfu", {"raw_dirs": [str(tmp_path / "nope")], "op": "M"}
        ),
        deps,
    )
    assert absent.status == "failed"
    assert "不存在" in (absent.error or "")


def test_profile_collect_archive_scope_e2e_keeps_g_side_intact(tmp_path):
    """Q 轮采集（archive_scope=e2e）归档到 round-N/e2e/profiling/，不碰 G 侧目录。

    collect 归档对同名目标先 rmtree 再 move——两种用途不分流时，Q 轮归档会把
    G 侧已解析的原始数据整目录覆盖掉（缺口 C 接线时防的正是这一坑）。
    """
    from msagent.tuner_orchestrator.executors import profiling

    profiler_dir = tmp_path / "prof"
    profiler_dir.mkdir()

    def _post(url: str, timeout: float) -> int:
        if url.endswith("/stop_profile"):
            (profiler_dir / "run_rank0_ascend_pt").mkdir(exist_ok=True)
        return 200

    deps = make_deps(tmp_path, FakeScripts(), http_post=_post)
    g_side = deps.run_dir / "round-1" / "profiling" / "decode_128" / "raw"
    g_side.mkdir(parents=True)
    (g_side / "rank0_g_ascend_pt").mkdir()

    result = profiling.collect(
        make_context(
            "profile.collect",
            {
                "resolved": RESOLVED,
                "port": 8000,
                "profiler_dir": str(profiler_dir),
                "ramp_up_sec": 0,
                "archive_scope": "e2e",
                "load": {
                    "name": "decode_128",
                    "input_len": 128,
                    "output_len": 128,
                    "window_seconds": 0,
                    "pressure_time": 1,
                },
            },
        ),
        deps,
    )
    assert result.ok, result.error
    q_side = deps.run_dir / "round-1" / "e2e" / "profiling" / "decode_128" / "raw"
    assert result.metrics["raw_dir"] == str(q_side)
    assert (q_side / "run_rank0_ascend_pt").is_dir()
    assert (g_side / "rank0_g_ascend_pt").is_dir(), "G 侧已解析数据必须原样保留"


# ---------------------------------------------------------------- decide


def _seed_decidable_run(run_dir: Path, *, gain: float) -> None:
    """入：``run_dir`` run 目录、``gain`` 本轮相对上次保留态的收益百分比。
    出：无（写出可供判定的基线与单轮产物）。
    """
    write_json(
        run_dir / "baseline" / "baseline.json",
        {"throughput_median": 100.0, "bench_lock": {"seed": 0}},
    )
    write_json(
        run_dir / "round-1" / "round-1.json",
        {
            "round": 1,
            "status": "active",
            "action": None,
            "candidates_remaining": 2,
            "e2e": {
                "throughput_median": 100.0 * (1 + gain / 100),
                "gain_vs_baseline_pct": gain,
                "gain_vs_last_effective_pct": gain,
                "precision_pass": True,
                "service_stable": True,
            },
        },
    )


def test_decide_writes_verdict_file(tmp_path):
    """判定结果落至 state/verdict-N.json，指标带出动作与指令供阶段谓词路由。"""
    from msagent.tuner_orchestrator.executors import decide

    deps = make_deps(tmp_path)
    _seed_decidable_run(deps.run_dir, gain=3.0)
    result = decide.evaluate(
        make_context("decide.evaluate", {"round_no": 1, "max_rounds": 20}), deps
    )
    assert result.ok
    assert result.artifacts[0]["path"] == "state/verdict-1.json"
    assert result.metrics["action"] == "continue"
    assert result.metrics["directive"] == "keep"


def test_decide_records_rollback_directive(tmp_path):
    """负收益判回退，指令随之落盘——回退执行以该指令为依据。"""
    from msagent.tuner_orchestrator.executors import decide

    deps = make_deps(tmp_path)
    _seed_decidable_run(deps.run_dir, gain=-4.0)
    result = decide.evaluate(make_context("decide.evaluate", {"round_no": 1}), deps)
    assert result.metrics["directive"] == "rollback"


def test_decide_persists_blocked_verdict_as_success(tmp_path):
    """产物损坏导致无法判定时，阻塞结论仍按成功落盘——阻塞是有效结论，须留痕。"""
    from msagent.tuner_orchestrator.executors import decide

    deps = make_deps(tmp_path)
    _seed_decidable_run(deps.run_dir, gain=1.0)
    (deps.run_dir / "round-1" / "round-1.json").write_text("{坏", encoding="utf-8")
    result = decide.evaluate(make_context("decide.evaluate", {"round_no": 1}), deps)
    assert result.ok, "任务本身执行成功"
    assert result.metrics["action"] == "blocked"
    assert (deps.run_dir / "state" / "verdict-1.json").is_file()


def test_decide_exhausted_entry_zero_rounds_stops(tmp_path):
    """池耗尽入口事实随任务参数传入：全弃选扫描（零 E2E 轮）判 stop_exhausted
    正常收工，而非 blocked 误报「产物缺失」（10-30 拍板「候选池耗尽＝整体停」）。
    """
    from msagent.tuner_orchestrator.executors import decide

    deps = make_deps(tmp_path)
    write_json(
        deps.run_dir / "baseline" / "baseline.json",
        {"throughput_median": 100.0, "bench_lock": {"seed": 0}},
    )
    result = decide.evaluate(
        make_context("decide.evaluate", {"round_no": 1, "exhausted_entry": True}),
        deps,
    )
    assert result.ok
    assert result.metrics["action"] == "stop_exhausted"


def test_decide_without_entry_fact_zero_rounds_still_blocks(tmp_path):
    """同一语料不传入口事实＝人工补跑路径＝旧语义 blocked：差分回归面不动。"""
    from msagent.tuner_orchestrator.executors import decide

    deps = make_deps(tmp_path)
    write_json(
        deps.run_dir / "baseline" / "baseline.json",
        {"throughput_median": 100.0, "bench_lock": {"seed": 0}},
    )
    result = decide.evaluate(make_context("decide.evaluate", {"round_no": 1}), deps)
    assert result.ok
    assert result.metrics["action"] == "blocked"


# ---------------------------------------------------------------- rollback


def test_rollback_double_missing_falls_back_to_head_semantics(tmp_path):
    """双缺（参数无 target_commit、生效态无记录〔keep 未跑〕）不再拒收：按
    丢弃未提交改动语义回退到 HEAD——27B r002 rollback-0026/0027/0028 三连败
    停泊的结构口（生效态只在 keep 物化时写、REJECT/ROLLBACK 弧永不到 keep，
    任何首轮/未 keep 形态都结构性双缺，等一个没人能补的参数就是死锁）。
    recorded 缺席×repo_dir 在＝17 落码边界 a 钉的形态：trees 解析靠参数，
    恢复通道走 target=None 语义（丢弃工作树改动、不切提交）。"""
    from msagent.tuner_orchestrator.executors import rollback

    scripts = FakeScripts()
    deps = make_deps(tmp_path, scripts)
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {"repo_dir": str(tmp_path), "restart_service": False},
        ),
        deps,
    )
    assert result.ok, result.error
    steps = result.metrics["steps"]
    # 双缺标记进 steps：审计面分得清「回退到了 HEAD」与「回退到了记录态」
    assert "双缺" in steps["target_source"]
    # 双缺语义＝只丢工作树改动、不切提交：允许 checkout -- .（丢弃通道），
    # 不允许 checkout <commit>（切提交通道）——按命令里有无 "--" 判，不按位置
    checkouts = [
        c[1] for c in scripts.calls if c[0] == "<direct>" and "checkout" in c[1]
    ]
    assert checkouts, "双缺形态也须走丢弃工作树改动的恢复通道"
    for cmd in checkouts:
        assert "--" in cmd, f"双缺形态不该切提交，却发了 {cmd}"
    # 落档如实：state/rollback-1.json 里 target_commit=null（无目标可记），
    # 不冒充一个 HEAD 短串
    state = json.loads(
        (deps.run_dir / "state" / "rollback-1.json").read_text(encoding="utf-8")
    )
    assert state["target_commit"] is None
    assert result.metrics["target_commit"] is None


def test_rollback_double_missing_resolves_tree_from_config(tmp_path):
    """双缺的第二种树解析形态（17 落码边界 a 的「resolved 在」半边）：参数不带
    repo_dir、生效态无记录，但 baseline/resolved.json 解析出了 vllm_ascend_root
    ——editable_trees 接得住，双缺语义照走（树从配置来、目标从 HEAD 语义来，
    两个来源互不挡：recorded 缺席×resolved 在，两头各管各的）。"""
    from msagent.tuner_orchestrator.executors import rollback

    scripts = FakeScripts()
    deps = make_deps(tmp_path, scripts)
    baseline = Path(deps.run_dir) / "baseline"
    baseline.mkdir(parents=True, exist_ok=True)
    (baseline / "resolved.json").write_text(
        json.dumps({"vllm_ascend_root": str(tmp_path)}), encoding="utf-8"
    )
    result = rollback.execute(
        make_context("rollback.execute", {"restart_service": False}),
        deps,
    )
    assert result.ok, result.error
    steps = result.metrics["steps"]
    assert "双缺" in steps["target_source"]
    assert steps["trees"] == [str(tmp_path)]


def test_rollback_still_fails_when_no_tree_can_be_determined(tmp_path):
    """真多解形态的失败文案保留：repo 无从解析（无参数也无 resolved 配置）时
    仍判失败交人工——HEAD 语义的前提是「有一棵可恢复的树」，树都没有就无从
    谈回退（原 requires_a_target 的守卫语义收缩到这里，双缺不再属于它）。"""
    from msagent.tuner_orchestrator.executors import rollback

    result = rollback.execute(
        make_context("rollback.execute", {"restart_service": False}),
        make_deps(tmp_path),
    )
    assert result.status == "failed" and "无法确定代码仓目录" in (
        result.error or ""
    ), result.error


def test_rollback_discards_workspace_before_checkout(tmp_path):
    """先丢弃工作区改动再切回目标提交：补丁可能只应用了一半，残留改动会使
    构建出的实现既非新版也非旧版。"""
    from msagent.tuner_orchestrator.executors import rollback

    scripts = FakeScripts()
    deps = make_deps(tmp_path, scripts)
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {
                "repo_dir": str(tmp_path),
                "target_commit": "abc123",
                "restart_service": False,
            },
        ),
        deps,
    )
    assert result.ok
    # 只看 checkout 这两条的相对顺序：恢复代码之前还会先问几句 rev-parse 确认这到底
    # 是什么目录（`git checkout -- .` 会丢弃该目录下全部未提交改动，而路径来自上游
    # 的事实；上游算错了的后果不是报错，是别人的工作被丢掉）。按下标断言会让任何
    # 新增的只读探测把这条用例弄红，而那不是它要守的东西
    checkouts = [
        c[1] for c in scripts.calls if c[0] == "<direct>" and "checkout" in c[1]
    ]
    assert len(checkouts) == 2
    assert checkouts[0][-2:] == ["--", "."], "第一条 checkout 应为丢弃工作区改动"
    assert checkouts[1][-1] == "abc123", "第二条 checkout 应为切到目标提交"


def test_rollback_fails_when_checkout_fails(tmp_path):
    """恢复代码失败即终止，不继续重启服务——此时代码态不明。"""
    from msagent.tuner_orchestrator.executors import rollback

    scripts = FakeScripts({"<direct>": lambda cmd, o: (1, "", "冲突未解决")})
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {
                "repo_dir": str(tmp_path),
                "target_commit": "abc",
                "restart_service": False,
            },
        ),
        make_deps(tmp_path, scripts),
    )
    assert result.status == "failed" and "恢复代码失败" in (result.error or "")


def test_rollback_restarts_service(tmp_path):
    """回退后须重启服务：旧进程仍加载着被回退的实现。

    本条验的是重启这一步，故降 minimal 档——full 的生效观测（maps/冒烟）另有
    用例，且那些观测在无假件注入的桩环境里本就量不到。"""
    from msagent.tuner_orchestrator.executors import rollback

    manager = FakeServiceManager(running=True)
    deps = make_deps(tmp_path, services=manager)
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {
                "repo_dir": str(tmp_path),
                "target_commit": "abc",
                "serve_command": ["vllm", "serve", "x"],
                "port": 8000,
                "health_timeout_sec": 1,
                "verify_mode": "minimal",
            },
        ),
        deps,
    )
    assert result.ok
    assert manager.stop_calls >= 1 and len(manager.started) == 1


class FakeRollbackService:
    """带 log_path 的假服务管理器——三层生效观测的第三层要读 serve.log 的重启
    窗口，而 FakeServiceManager 没有这个属性（与 test_redeploy 的假件同款形状）。
    """

    def __init__(self, run_dir: Path, *, jit_markers: str = ""):
        self.run_dir = Path(run_dir)
        self.jit_markers = jit_markers
        self.running = False
        self.started: list[list[str]] = []
        self.stop_calls = 0
        self.log_path = self.run_dir / "baseline" / "serve.log"

    def read_pid(self) -> int | None:
        return 4321 if self.running else None

    def is_running(self) -> bool:
        return self.running

    def start(self, command, *, port, env=None, cwd=None):
        from msagent.tuner_orchestrator.resources.service import ServiceHandle

        self.started.append(list(command))
        self.running = True
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write("\n=== start 2026-10-27 00:00:00 ===\n")
            if self.jit_markers:
                log.write(self.jit_markers)
        return ServiceHandle(
            pid=9999,
            pgid=9999,
            port=port,
            command=list(command),
            log_path=self.log_path,
            pid_path=self.run_dir / "baseline" / "serve.pid",
        )

    def wait_healthy(self, port, *, timeout_sec: float = 0.0) -> bool:
        return True

    def stop(self, *, timeout_sec: float = 0.0) -> bool:
        self.stop_calls += 1
        self.running = False
        return True


def test_rollback_full_mode_verifies_effective_layers(tmp_path, monkeypatch):
    """full 档复验走三层生效观测（服务新起 / maps 指向本 run 实现 / 冒烟后
    serve.log 无 JIT 回退标记）——与 redeploy 同一套观测、方向无关。

    服务重启后 PID 必然变化，这是"与上次 keep 的瞬时指纹比对"必假阴性的地方，
    也是旧 compare 口径不能当回退复验的原因；这里钉的是新口径。"""
    from msagent.tuner_orchestrator.executors import redeploy, rollback

    manager = FakeRollbackService(tmp_path / "tuner-demo")
    deps = make_deps(
        tmp_path,
        services=manager,
        http_json=lambda method, url, payload, timeout: (200, "{}"),
    )
    monkeypatch.setattr(
        redeploy, "maps_layer", lambda pid, subs: ("pass", "fake maps")
    )
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {
                "repo_dir": str(tmp_path),
                "target_commit": "abc123",
                "serve_command": ["vllm", "serve", "x"],
                "port": 8000,
                "health_timeout_sec": 1,
                "model_name": "demo",
            },
        ),
        deps,
    )
    assert result.ok
    effective = result.metrics["steps"]["verify"]["effective"]
    assert effective["new_process"] is True  # 9999 != 4321：重启本身就是一层证据
    assert effective["maps"] is True
    assert effective["no_jit_fallback"] is True
    assert result.metrics["rollback_verified"] is True
    # 复验结论落盘：RB-1/RB-2 与 rollback_done 的产出方（① 的收口件）。
    # make_context 默认 round_no=1 → state/rollback-1.json
    state = json.loads(
        (deps.run_dir / "state" / "rollback-1.json").read_text(encoding="utf-8")
    )
    assert state["executed"] is True and state["verified"] is True


def test_rollback_fails_when_effective_observation_fails(tmp_path, monkeypatch):
    """② 形态分派的反向钉（17 裁）：树改动带编译产物（.so）→ 编译形态，maps
    fail 仍判整体失败——分派不是放水。maps 指不到本 run 的实现即判失败：实际
    在跑的不是回退到的实现，再往下的度量会把别的代码的数字记进账本。（树净
    形态下 maps fail 不再判失败，由
    test_rollback_python_form_maps_fail_does_not_gate 钉另一半。）"""
    from msagent.tuner_orchestrator.executors import redeploy, rollback

    scripts = FakeScripts(status_lines={str(tmp_path): " M lib/libgdn.so\n"})
    manager = FakeRollbackService(tmp_path / "tuner-demo")
    deps = make_deps(
        tmp_path,
        scripts=scripts,
        services=manager,
        http_json=lambda method, url, payload, timeout: (200, "{}"),
    )
    monkeypatch.setattr(
        redeploy, "maps_layer", lambda pid, subs: ("fail", "fake miss")
    )
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {
                "repo_dir": str(tmp_path),
                "target_commit": "abc123",
                "serve_command": ["vllm", "serve", "x"],
                "port": 8000,
                "health_timeout_sec": 1,
                "model_name": "demo",
            },
        ),
        deps,
    )
    assert result.status == "failed" and "生效观测未过" in (result.error or "")
    assert result.metrics["steps"]["verify_form"] == "compiled"


def test_rollback_python_form_maps_fail_does_not_gate(tmp_path, monkeypatch):
    """① 形态分派（17 裁、27B r002 rollback-0029 同形状）：丢弃前的树改动全
    .py → python 形态，maps 层照跑照记（布尔 False、三态 fail 落档、note 写明
    不适用非未通过）但不参与三态合成——整体由进程新起＋冒烟定过。真机形状：
    qwen 物理回退全对（树回 HEAD、冷加载重启、新进程、冒烟 200），挂的只有
    maps 层对纯 .py 的结构性失明（期望路径给了工程树、serve 不 mmap 工程树）。"""
    from msagent.tuner_orchestrator.executors import redeploy, rollback

    scripts = FakeScripts(status_lines={str(tmp_path): " M gdn.py\n"})
    manager = FakeRollbackService(tmp_path / "tuner-demo")
    deps = make_deps(
        tmp_path,
        scripts=scripts,
        services=manager,
        http_json=lambda method, url, payload, timeout: (200, "{}"),
    )
    monkeypatch.setattr(
        redeploy, "maps_layer", lambda pid, subs: ("fail", "fake miss")
    )
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {
                "repo_dir": str(tmp_path),
                "target_commit": "abc123",
                "serve_command": ["vllm", "serve", "x"],
                "port": 8000,
                "health_timeout_sec": 1,
                "model_name": "demo",
            },
        ),
        deps,
    )
    assert result.ok, result.error
    assert result.metrics["rollback_verified"] is True
    steps = result.metrics["steps"]
    assert steps["verify_form"] == "python_layer"
    effective = steps["verify"]["effective"]
    assert effective["maps"] is False  # 照记：实测 fail 的布尔照落
    assert effective["layer_status"]["maps"] == "fail"  # 照记：实测三态在档
    assert "不适用非未通过" in effective["maps_note"]  # note 写明非未通过
    assert "fake miss" in effective["maps_note"]  # 实测明细同样在档


def test_rollback_clean_tree_retry_dispatches_python_form(tmp_path, monkeypatch):
    """③ 树净重派形态：熔断重试时树已回净（rollback-0030/0031 的形状），零改动
    天然落 python 侧——maps 照跑照记不参与合成，重派照走通，不再三连败停泊。"""
    from msagent.tuner_orchestrator.executors import redeploy, rollback

    manager = FakeRollbackService(tmp_path / "tuner-demo")
    deps = make_deps(
        tmp_path,
        services=manager,
        http_json=lambda method, url, payload, timeout: (200, "{}"),
    )
    monkeypatch.setattr(
        redeploy, "maps_layer", lambda pid, subs: ("fail", "fake miss")
    )
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {
                "repo_dir": str(tmp_path),
                "target_commit": "abc123",
                "serve_command": ["vllm", "serve", "x"],
                "port": 8000,
                "health_timeout_sec": 1,
                "model_name": "demo",
            },
        ),
        deps,
    )
    assert result.ok, result.error
    assert result.metrics["rollback_verified"] is True
    assert result.metrics["steps"]["verify_form"] == "python_layer"
    effective = result.metrics["steps"]["verify"]["effective"]
    assert effective["maps"] is False
    assert "不适用非未通过" in effective["maps_note"]


def test_rollback_mixed_py_and_so_changes_stay_compiled(tmp_path, monkeypatch):
    """④ 混合改动（.py＋.so 同树）：有编译产物级改动即编译形态——.py 的存在
    不把形态拉回 python 侧，maps 照旧参与三态合成，fail 即整体失败。"""
    from msagent.tuner_orchestrator.executors import redeploy, rollback

    scripts = FakeScripts(
        status_lines={str(tmp_path): " M gdn.py\n M lib/libgdn.so\n"}
    )
    manager = FakeRollbackService(tmp_path / "tuner-demo")
    deps = make_deps(
        tmp_path,
        scripts=scripts,
        services=manager,
        http_json=lambda method, url, payload, timeout: (200, "{}"),
    )
    monkeypatch.setattr(
        redeploy, "maps_layer", lambda pid, subs: ("fail", "fake miss")
    )
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {
                "repo_dir": str(tmp_path),
                "target_commit": "abc123",
                "serve_command": ["vllm", "serve", "x"],
                "port": 8000,
                "health_timeout_sec": 1,
                "model_name": "demo",
            },
        ),
        deps,
    )
    assert result.status == "failed" and "生效观测未过" in (result.error or "")
    assert result.metrics["steps"]["verify_form"] == "compiled"


def test_rollback_fails_when_jit_fallback_markers_appear(tmp_path, monkeypatch):
    """回退后冒烟请求让 serve.log 出现 JIT 回退标记（207000 等）→ 第三层挡住：
    旧实现没被加载、回了 JIT 兜底——源码对了不等于跑的是它。"""
    from msagent.tuner_orchestrator.executors import redeploy, rollback

    manager = FakeRollbackService(tmp_path / "tuner-demo", jit_markers="207000 boom\n")
    deps = make_deps(
        tmp_path,
        services=manager,
        http_json=lambda method, url, payload, timeout: (200, "{}"),
    )
    monkeypatch.setattr(
        redeploy, "maps_layer", lambda pid, subs: ("pass", "fake maps")
    )
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {
                "repo_dir": str(tmp_path),
                "target_commit": "abc123",
                "serve_command": ["vllm", "serve", "x"],
                "port": 8000,
                "health_timeout_sec": 1,
                "model_name": "demo",
            },
        ),
        deps,
    )
    assert result.status == "failed" and "生效观测未过" in (result.error or "")


def test_rollback_unavailable_observation_is_succeeded_but_unverified(
    tmp_path, monkeypatch
):
    """① 三态：观测通道不在（maps 读不到）＝"没测到"，不判失败——回退序列
    本身已执行完，判失败会按确定性失败自动重试、每次白白重启一回服务。以
    "已执行未复验"收口：succeeded + verified=False + verify_unavailable=True，
    复验门据 state 文件转 BLOCKED 交人工观测。（树带 .so 改动＝编译形态：
    python 形态的 maps 不参与合成，其"没测到"也不再走这条阻塞路径。）"""
    from msagent.tuner_orchestrator.executors import redeploy, rollback

    scripts = FakeScripts(status_lines={str(tmp_path): " M lib/libgdn.so\n"})
    manager = FakeRollbackService(tmp_path / "tuner-demo")
    deps = make_deps(
        tmp_path,
        scripts=scripts,
        services=manager,
        http_json=lambda method, url, payload, timeout: (200, "{}"),
    )
    monkeypatch.setattr(
        redeploy,
        "maps_layer",
        lambda pid, subs: ("unavailable", "读不到 /proc/{pid}/maps——该层无从验证"),
    )
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {
                "repo_dir": str(tmp_path),
                "target_commit": "abc123",
                "serve_command": ["vllm", "serve", "x"],
                "port": 8000,
                "health_timeout_sec": 1,
                "model_name": "demo",
            },
        ),
        deps,
    )
    assert result.ok
    assert result.metrics["rollback_executed"] is True
    assert result.metrics["rollback_verified"] is False
    assert result.metrics["verify_unavailable"] is True
    assert "maps" in result.metrics["verify_unavailable_note"]
    state = json.loads(
        (deps.run_dir / "state" / "rollback-1.json").read_text(encoding="utf-8")
    )
    assert state["executed"] is True
    assert state["verified"] is False
    assert state["verify_unavailable"] is True
    assert "maps" in state["unavailable_note"]


def test_rollback_same_pid_is_definite_fail(tmp_path, monkeypatch):
    """① 三态：重启后进程号未变＝"测到没有"（确定的未过）——跑着的还是重启前
    那个进程，判失败；失败行带 steps 层明细（③）。"""
    from msagent.tuner_orchestrator.executors import redeploy, rollback

    class SamePidService(FakeRollbackService):
        def read_pid(self) -> int | None:
            return 9999

    manager = SamePidService(tmp_path / "tuner-demo")
    deps = make_deps(
        tmp_path,
        services=manager,
        http_json=lambda method, url, payload, timeout: (200, "{}"),
    )
    monkeypatch.setattr(
        redeploy, "maps_layer", lambda pid, subs: ("pass", "fake maps")
    )
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {
                "repo_dir": str(tmp_path),
                "target_commit": "abc123",
                "serve_command": ["vllm", "serve", "x"],
                "port": 8000,
                "health_timeout_sec": 1,
                "model_name": "demo",
            },
        ),
        deps,
    )
    assert result.status == "failed" and "生效观测未过" in (result.error or "")
    layer_status = result.metrics["steps"]["verify"]["effective"]["layer_status"]
    assert layer_status["new_process"] == "fail"


def test_rollback_smoke_unavailable_without_http_channel(tmp_path, monkeypatch):
    """① 三态：HTTP 通道不可用＝冒烟层"没测到"（unavailable），其余层通过 →
    整体不可得而非未过——与 maps 不可得同一条纪律。"""
    from msagent.tuner_orchestrator.executors import redeploy, rollback

    manager = FakeRollbackService(tmp_path / "tuner-demo")
    deps = make_deps(tmp_path, services=manager)  # 无 http_json → 冒烟发不出
    monkeypatch.setattr(
        redeploy, "maps_layer", lambda pid, subs: ("pass", "fake maps")
    )
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {
                "repo_dir": str(tmp_path),
                "target_commit": "abc123",
                "serve_command": ["vllm", "serve", "x"],
                "port": 8000,
                "health_timeout_sec": 1,
                "model_name": "demo",
            },
        ),
        deps,
    )
    assert result.ok
    assert result.metrics["rollback_verified"] is False
    assert result.metrics["verify_unavailable"] is True
    assert "冒烟" in result.metrics["verify_unavailable_note"]


def test_rollback_failed_attempt_carries_steps_detail(tmp_path, monkeypatch):
    """③：复验判失败的失败行带 steps 层明细——真机 0057/0058 复验层误报时
    排障只能靠猜，就是失败行丢了层明细的教训。（树带 .so 改动＝编译形态，
    maps fail 判失败；python 形态下同注入不再判失败。）"""
    from msagent.tuner_orchestrator.executors import redeploy, rollback

    scripts = FakeScripts(status_lines={str(tmp_path): " M lib/libgdn.so\n"})
    manager = FakeRollbackService(tmp_path / "tuner-demo")
    deps = make_deps(
        tmp_path,
        scripts=scripts,
        services=manager,
        http_json=lambda method, url, payload, timeout: (200, "{}"),
    )
    monkeypatch.setattr(
        redeploy, "maps_layer", lambda pid, subs: ("fail", "fake miss")
    )
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {
                "repo_dir": str(tmp_path),
                "target_commit": "abc123",
                "serve_command": ["vllm", "serve", "x"],
                "port": 8000,
                "health_timeout_sec": 1,
                "model_name": "demo",
            },
        ),
        deps,
    )
    assert result.status == "failed"
    steps = result.metrics["steps"]
    assert steps["verify"]["effective"]["layer_status"]["maps"] == "fail"
    assert steps["restart_service"].startswith("就绪")  # 计时进 steps（② 面）


def test_rollback_minimal_mode_skips_effective_observation(tmp_path):
    """minimal 档只验代码组（观测通道受限或调试时显式降档），生效观测记跳过。"""
    from msagent.tuner_orchestrator.executors import rollback

    manager = FakeServiceManager(running=True)
    deps = make_deps(tmp_path, services=manager)
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {
                "repo_dir": str(tmp_path),
                "target_commit": "abc",
                "serve_command": ["vllm", "serve", "x"],
                "port": 8000,
                "health_timeout_sec": 1,
                "verify_mode": "minimal",
            },
        ),
        deps,
    )
    assert result.ok
    assert "跳过" in result.metrics["steps"]["verify"]["effective"]


def test_rollback_restores_every_editable_tree(tmp_path):
    """编辑可落上游 vllm 仓（kernel 真身在上游），回退就清两棵树——只清主树
    会把负收益轮落在上游的实现继续留在树上被 import（真机 r25 的形状）。"""
    from msagent.tuner_orchestrator.executors import rollback

    deps = make_deps(tmp_path)
    (tmp_path / "main").mkdir()
    (tmp_path / "up").mkdir()
    write_json(
        deps.run_dir / "baseline" / "resolved.json",
        {
            "vllm_ascend_root": str(tmp_path / "main"),
            "vllm_root": str(tmp_path / "up"),
        },
    )
    result = rollback.execute(
        make_context(
            "rollback.execute", {"target_commit": "abc123", "restart_service": False}
        ),
        deps,
    )
    assert result.ok
    scripts = deps.scripts
    assert isinstance(scripts, FakeScripts)

    def ran(tree: Path, *tail: str) -> bool:
        return any(
            c[0] == "<direct>"
            and c[1][:3] == ["git", "-C", str(tree)]
            and c[1][3:] == list(tail)
            for c in scripts.calls
        )

    assert ran(tmp_path / "main", "checkout", "--", ".")
    assert ran(tmp_path / "main", "checkout", "abc123")
    assert ran(tmp_path / "up", "checkout", "--", ".")
    # 上游树只清工作树改动、不切提交：编辑不动 HEAD，它的好态就是当前 HEAD
    assert not ran(tmp_path / "up", "checkout", "abc123")


def test_rollback_notes_partial_restore_when_ledger_has_diff(tmp_path):
    """账本 keep 的是"commit + 工作树改动"时，回退只能回到提交基态——如实记
    partial_restore，不装作完整回退（完整恢复 keep 工作树态需 keep 时的快照，
    属轮间回退件的范畴）。"""
    from msagent.tuner_orchestrator.executors import rollback
    from msagent.tuner_orchestrator.state.effective import (
        EffectiveState,
        fingerprint_dict,
    )

    deps = make_deps(tmp_path)
    state = EffectiveState.build(
        1,
        commit="good",
        repo=str(tmp_path),
        diff_sha256=fingerprint_dict({"diff": "+ 改动\n"}),
        bench_lock={"seed": 0},
    )
    state.write(deps.run_dir)
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {"repo_dir": str(tmp_path), "restart_service": False},
        ),
        deps,
    )
    assert result.ok
    assert "提交基态" in result.metrics["steps"]["partial_restore"]


def test_rollback_fails_when_tree_still_dirty_after_restore(tmp_path):
    """复验独立量到已跟踪改动仍在（恢复没生效）即判失败：树不是回退到的态，
    此时任何度量测的都是不明代码。"""
    from msagent.tuner_orchestrator.executors import rollback

    def direct(command, _output):
        if command[:2] != ["git", "-C"]:
            return 0, "", ""
        args = command[3:]
        if "status" in args:
            return 0, " M kernel.py\n", ""
        if "--is-inside-work-tree" in args:
            return 0, "true\n", ""
        if "--show-toplevel" in args:
            return 0, f"{command[2]}\n", ""
        if "--absolute-git-dir" in args or "--git-common-dir" in args:
            return 0, f"{command[2]}/.git\n", ""
        if args[:2] == ["rev-parse", "HEAD"]:
            return 0, "abc123\n", ""
        return 0, "", ""

    scripts = FakeScripts({"<direct>": direct})
    deps = make_deps(tmp_path, scripts)
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {"repo_dir": str(tmp_path), "target_commit": "abc123", "restart_service": False},
        ),
        deps,
    )
    assert result.status == "failed" and "仍有已跟踪改动" in (result.error or "")


# ---------------------------------------------------------------- report


def test_round_summary_computes_both_gain_measures(tmp_path):
    """两个收益口径都须给出：相对基线反映累计效果，相对上次保留态反映本轮增量。"""
    from msagent.tuner_orchestrator.executors import report

    deps = make_deps(tmp_path)
    write_json(
        deps.run_dir / "baseline" / "e2e" / "perf_summary.json",
        {"throughput_median": 100.0},
    )
    write_json(
        deps.run_dir / "round-2" / "e2e" / "perf_summary.json",
        {"throughput_median": 110.0},
    )
    write_json(
        deps.run_dir / "round-1" / "round-1.json",
        {"round": 1, "action": "keep", "e2e": {"throughput_median": 105.0}},
    )
    result = report.round_summary(
        make_context(
            "report.round_summary",
            {
                "round_no": 2,
                "candidates_remaining": 3,
                "precision_pass": True,
                "service_stable": True,
            },
        ),
        deps,
    )
    assert result.ok
    assert result.metrics["gain_vs_baseline_pct"] == 10.0
    assert result.metrics["gain_vs_last_effective_pct"] == pytest.approx(4.76, abs=0.01)


def test_round_summary_falls_back_to_baseline_without_keep(tmp_path):
    """尚无保留轮次时以基线为参照——首轮两个口径相同。"""
    from msagent.tuner_orchestrator.executors import report

    deps = make_deps(tmp_path)
    write_json(
        deps.run_dir / "baseline" / "e2e" / "perf_summary.json",
        {"throughput_median": 100.0},
    )
    write_json(
        deps.run_dir / "round-1" / "e2e" / "perf_summary.json",
        {"throughput_median": 103.0},
    )
    result = report.round_summary(
        make_context(
            "report.round_summary", {"round_no": 1, "candidates_remaining": 1}
        ),
        deps,
    )
    assert result.metrics["gain_vs_baseline_pct"] == 3.0
    assert result.metrics["gain_vs_last_effective_pct"] == 3.0


def test_round_summary_requires_candidates_remaining(tmp_path):
    """剩余候选数必填：漏填会使候选耗尽的停止条件永不触发，循环空转至轮数上限。"""
    from msagent.tuner_orchestrator.executors import report

    deps = make_deps(tmp_path)
    write_json(
        deps.run_dir / "baseline" / "e2e" / "perf_summary.json",
        {"throughput_median": 100.0},
    )
    write_json(
        deps.run_dir / "round-1" / "e2e" / "perf_summary.json",
        {"throughput_median": 100.0},
    )
    result = report.round_summary(
        make_context("report.round_summary", {"round_no": 1}), deps
    )
    assert result.status == "failed" and "candidates_remaining" in (result.error or "")


def test_round_summary_output_passes_schema(tmp_path):
    """组装后即按同一套规则自检，不合格不落盘——避免等到判定阶段才暴露。"""
    from msagent.tuner_orchestrator.executors import report
    from msagent.tuner_orchestrator.state import schema

    deps = make_deps(tmp_path)
    write_json(
        deps.run_dir / "baseline" / "e2e" / "perf_summary.json",
        {"throughput_median": 100.0},
    )
    write_json(
        deps.run_dir / "round-1" / "e2e" / "perf_summary.json",
        {"throughput_median": 100.0},
    )
    report.round_summary(
        make_context(
            "report.round_summary", {"round_no": 1, "candidates_remaining": 0}
        ),
        deps,
    )
    payload = json.loads(
        (deps.run_dir / "round-1" / "round-1.json").read_text(encoding="utf-8")
    )
    errors, _ = schema.validate_round(payload, path="round-1/round-1.json", round_no=1)
    assert errors == []
    assert payload["action"] is None, "本轮尚未裁决，裁决由判定阶段写回"


def test_round_summary_stamps_producer_identity(tmp_path):
    """【第六刀产出面】轮摘要落 producer 戳（写侧的代码身份 + 任务号）：消费面
    （decision.collect）拿它与当前进程身份比对，失配轮不被新判定代码消费。"""
    from msagent.tuner_orchestrator.executors import report
    from msagent.tuner_orchestrator.state import codeid

    deps = make_deps(tmp_path)
    write_json(
        deps.run_dir / "baseline" / "e2e" / "perf_summary.json",
        {"throughput_median": 100.0},
    )
    write_json(
        deps.run_dir / "round-1" / "e2e" / "perf_summary.json",
        {"throughput_median": 100.0},
    )
    result = report.round_summary(
        make_context("report.round_summary", {"round_no": 1, "candidates_remaining": 0}),
        deps,
    )
    assert result.ok
    payload = json.loads(
        (deps.run_dir / "round-1" / "round-1.json").read_text(encoding="utf-8")
    )
    producer = payload["producer"]
    # 戳＝写侧 import 时刻的代码身份（codeid 进程内缓存），不是磁盘现值
    assert producer["code_id"] == codeid.compute()["code_id"]
    assert producer["task_id"] == "t1"  # make_context 的任务号


def test_baseline_summary_records_measured_at(tmp_path):
    """④ 基线新鲜度：baseline.json 落 measured_at（取基线环境快照的 captured_at
    ——与吞吐数字同一场测量的时间）；快照缺失时为 None，年龄门按"量不到"放行。"""
    from msagent.tuner_orchestrator.executors import report

    def _make(resolved: dict, snapshot: dict | None):
        deps = make_deps(tmp_path)
        write_json(
            deps.run_dir / "baseline" / "e2e" / "perf_summary.json",
            {"throughput_median": 100.0},
        )
        if snapshot is not None:
            write_json(deps.run_dir / "baseline" / "env_snapshot.json", snapshot)
        return (
            report.baseline_summary(
                make_context("report.baseline_summary", {"resolved": resolved}),
                deps,
            ),
            deps,
        )

    resolved = {
        "model_name": "demo",
        "model_path": "/m",
        "aisbench_args": {
            "model_name": "demo",
            "model_path": "/m",
            "perf": {
                "input_len": 128,
                "output_len": 128,
                "num_prompts": 64,
                "batch_size": 16,
                "request_rate": 1,
                "temperature": 0,
                "seed": 0,
            },
        },
    }
    result, deps = _make(
        resolved, {"captured_at": "2026-10-30T00:00:00+00:00", "values": {}}
    )
    assert result.ok
    payload = json.loads(
        (deps.run_dir / "baseline" / "baseline.json").read_text(encoding="utf-8")
    )
    assert payload["measured_at"] == "2026-10-30T00:00:00+00:00"
    # 快照缺失（老 run / 未采）→ None，不猜
    (deps.run_dir / "baseline" / "env_snapshot.json").unlink()
    result, deps = _make(resolved, None)
    assert result.ok
    payload = json.loads(
        (deps.run_dir / "baseline" / "baseline.json").read_text(encoding="utf-8")
    )
    assert payload["measured_at"] is None


def test_round_summary_requires_perf_summary(tmp_path):
    """缺本轮性能汇总时判失败，不以单轮数据充当中位数。"""
    from msagent.tuner_orchestrator.executors import report

    result = report.round_summary(
        make_context(
            "report.round_summary", {"round_no": 1, "candidates_remaining": 0}
        ),
        make_deps(tmp_path),
    )
    assert result.status == "failed" and "perf_summary.json" in (result.error or "")


def test_round_summary_combines_band_and_comparison_basis(tmp_path):
    """【刀② (c)/(d)】轮摘要带出量具面两键：噪声带取两侧宽者（保守侧——比较的
    两侧各带一份测量噪声，判读带须盖住两边）；配对基准按两侧服务会话戳判
    同服同窗／跨窗。旧代码产物（无带／无戳）两键缺席——量不到不硬造，判定面
    走旧口径。"""
    from msagent.tuner_orchestrator.executors import report

    session = {"pid": 100, "started_at": "2026-11-07T05:00:00"}

    def _summary(value, band, sessions):
        payload = {"throughput_median": value}
        if band is not None:
            payload["noise_band_pct"] = band
        if sessions is not None:
            payload["serving_sessions"] = sessions
        return payload

    def _run(baseline_perf, round_perf, subdir):
        (tmp_path / subdir).mkdir()
        deps = make_deps(tmp_path / subdir)
        write_json(deps.run_dir / "baseline" / "e2e" / "perf_summary.json", baseline_perf)
        write_json(deps.run_dir / "round-1" / "e2e" / "perf_summary.json", round_perf)
        result = report.round_summary(
            make_context(
                "report.round_summary", {"round_no": 1, "candidates_remaining": 0}
            ),
            deps,
        )
        assert result.ok
        payload = json.loads(
            (deps.run_dir / "round-1" / "round-1.json").read_text(encoding="utf-8")
        )
        return payload, result

    # 同服同窗＋两侧带宽不同 → 取宽者；基准＝same_serving_session
    payload, result = _run(
        _summary(100.0, 1.2, [session]),
        _summary(103.0, 2.4, [session]),
        "same",
    )
    assert payload["e2e"]["noise_band_pct"] == 2.4
    assert payload["e2e"]["comparison_basis"] == "same_serving_session"
    assert result.metrics["noise_band_pct"] == 2.4
    assert result.metrics["comparison_basis"] == "same_serving_session"

    # 跨窗（本轮换了服务会话）→ cross_session：读数间夹着会话间方差，
    # 判定面须带 caveat（记进 derived_state），但不拦轮（跨窗是今日常态）
    payload, _ = _run(
        _summary(100.0, 1.2, [session]),
        _summary(
            103.0,
            1.2,
            [{"pid": 200, "started_at": "2026-11-07T07:00:00"}],
        ),
        "cross",
    )
    assert payload["e2e"]["comparison_basis"] == "cross_session"

    # 旧代码产物（一侧无带／无戳）→ 两键缺席，不硬造半边带
    payload, _ = _run(
        {"throughput_median": 100.0},
        _summary(103.0, 2.4, [session]),
        "legacy",
    )
    assert "noise_band_pct" not in payload["e2e"]
    assert "comparison_basis" not in payload["e2e"]


def test_baseline_summary_plumbs_latency_and_notes(tmp_path):
    """【刀② (f)】基线摘要带出延迟中位聚合（TTFT/TPOT/ITL）与三注记位
    （离群轮处置／布局口径桥／延迟锚降级理由）——键常驻、无事或旧面产物写
    null：终报可按「无注记」占位，不把缺键当「没这回事」。"""
    from msagent.tuner_orchestrator.executors import report

    resolved = {
        "model_name": "demo",
        "model_path": "/m",
        "aisbench_args": {
            "model_name": "demo",
            "model_path": "/m",
            "perf": {
                "input_len": 128,
                "output_len": 128,
                "num_prompts": 64,
                "batch_size": 16,
                "request_rate": 1,
                "temperature": 0,
                "seed": 0,
            },
        },
    }

    # 新面汇总：延迟聚合＋带＋注记全在场 → 全数落档
    deps = make_deps(tmp_path)
    write_json(
        deps.run_dir / "baseline" / "e2e" / "perf_summary.json",
        {
            "throughput_median": 100.0,
            "latency": {"ttft": 311.3, "tpot": 16.9, "itl": 13.9},
            "noise_band_pct": 8.51,
            "perf_outlier_note": "r3 吞吐 166.54 在 1.5×IQR 栅外",
            "json_layout_bridge": None,
            "ttft_gate_note": None,
        },
    )
    result = report.baseline_summary(
        make_context("report.baseline_summary", {"resolved": resolved}), deps
    )
    assert result.ok
    payload = json.loads(
        (deps.run_dir / "baseline" / "baseline.json").read_text(encoding="utf-8")
    )
    assert payload["latency"] == {"ttft": 311.3, "tpot": 16.9, "itl": 13.9}
    assert payload["noise_band_pct"] == 8.51
    assert "栅外" in payload["perf_outlier_note"]
    assert payload["json_layout_bridge"] is None
    assert payload["ttft_gate_note"] is None

    # 旧面汇总（只有吞吐）→ 五键全 null（位常在，值可缺）
    (tmp_path / "legacy").mkdir()
    deps2 = make_deps(tmp_path / "legacy")
    write_json(
        deps2.run_dir / "baseline" / "e2e" / "perf_summary.json",
        {"throughput_median": 100.0},
    )
    result2 = report.baseline_summary(
        make_context("report.baseline_summary", {"resolved": resolved}), deps2
    )
    assert result2.ok
    payload2 = json.loads(
        (deps2.run_dir / "baseline" / "baseline.json").read_text(encoding="utf-8")
    )
    for key in (
        "latency",
        "noise_band_pct",
        "perf_outlier_note",
        "json_layout_bridge",
        "ttft_gate_note",
    ):
        assert payload2[key] is None, f"{key} 键常驻、旧面产物写 null"


# ------------------------------------------------------- 终报三段（刀⑤ 关联项4）


def _final_report_fixture(
    tmp_path: Path,
    *,
    baseline: dict[str, Any] | None = None,
    verdict: dict[str, Any] | None = None,
    rounds: tuple[tuple[int, dict[str, Any]], ...] = (),
    hotspots: tuple[tuple[int, dict[str, Any]], ...] = (),
) -> str:
    """落一份终报盘面夹具并生成终报，返回正文。

    只写约定件本体（终报按文件名取数，不跑产出链）；rounds 写轮摘要、
    hotspots 写候选池——两者按各自的存在判据独立扫描（close_non_operator
    形态有归因产物而无轮摘要）。
    """
    from msagent.tuner_orchestrator.executors import report

    run_dir = tmp_path / "run"
    if baseline is not None:
        write_json(run_dir / "baseline" / "baseline.json", baseline)
    if verdict is not None:
        write_json(run_dir / "state" / "verdict-1.json", verdict)
    for number, data in rounds:
        write_json(run_dir / f"round-{number}" / f"round-{number}.json", data)
    for number, data in hotspots:
        write_json(run_dir / f"round-{number}" / "hotspots.json", data)
    ok, error = report.write_final_report(
        run_dir, stop_reason="stop_max_rounds", based_on_round=1
    )
    assert ok, error
    return (run_dir / "final_report.md").read_text(encoding="utf-8")


def test_final_report_renders_non_operator_findings(tmp_path):
    """【刀⑤】N 路径告知段：声明 non_operator 的轮逐轮交棒给策略层，
    未声明的轮不误伤；候选池进产物索引（读者循索引能翻到声明原文）。"""
    text = _final_report_fixture(
        tmp_path,
        hotspots=(
            # close_non_operator 形态：空候选＋non_operator 声明
            (1, {"round": 1, "non_operator": True, "candidates": []}),
            # 常规归因轮：有候选、未声明
            (
                2,
                {
                    "round": 2,
                    "non_operator": False,
                    "candidates": [{"op": "MatMulV2", "status": "pending"}],
                },
            ),
        ),
    )
    assert "## 未纳入算子路径的发现" in text
    assert "round-1：归因声明瓶颈非算子类" in text
    assert "无非算子发现记录" not in text
    # round-2 未声明：不出现在发现清单里，但候选池本体进产物索引
    assert "round-2：归因声明" not in text
    assert "- round-1/hotspots.json" in text
    assert "- round-2/hotspots.json" in text


def test_final_report_names_absorbed_selected_in_non_operator_round(tmp_path):
    """【11-08 验证窗裁小刀】close_non_operator 吸收轮点名已选型未做候选：
    run A round-4 真机样本（select-0011 CausalConv1d 1.41% 刚 succeeded 即
    close、定性＝analyze 宣告优先＝正形）——选型资产不沉默沉在 hotspots.json，
    「新 run 可复选」去向进终报；pending 条目不点名、非 non_operator 轮的
    selected 不掺和（正常弧各段有自己的账）。"""
    text = _final_report_fixture(
        tmp_path,
        hotspots=(
            (
                4,
                {
                    "round": 4,
                    "non_operator": True,
                    "candidates": [
                        {
                            "op": "CausalConv1d",
                            "status": "selected",
                            "score_pct": 1.41,
                        },
                        {"op": "MatMulV3", "status": "pending"},
                        {"op": "UnscoredOp", "status": "selected"},
                    ],
                },
            ),
            (
                2,
                {
                    "round": 2,
                    "non_operator": False,
                    "candidates": [{"op": "ConcatD", "status": "selected"}],
                },
            ),
        ),
    )
    assert "另有已选型未做候选 CausalConv1d（score_pct 1.41）" in text
    assert "被本轮 close 吸收" in text
    assert "（未判死，新 run 可复选）" in text
    assert "另有已选型未做候选 UnscoredOp" in text  # 无分数照点名
    assert "另有已选型未做候选 MatMulV3" not in text  # pending 不点名
    assert "另有已选型未做候选 ConcatD" not in text  # 非吸收轮不掺和
    assert "round-4：归因声明瓶颈非算子类" in text  # 宣告行原样在前


def test_final_report_non_operator_section_present_when_nothing_found(tmp_path):
    """【刀⑤】无发现不静默缺段：有归因产物但均未声明→「均未声明」口径；
    零归因产物→「无归因产物」口径（两种「没有」不是一回事）；损坏件不炸
    （按在场未声明处理、进产物索引——与轮摘要同纪律：行保留、数据空，
    异常盘面交给判定阶段报，终报是快照不是校验器）。"""
    # 有归因产物、均未声明
    text = _final_report_fixture(
        tmp_path,
        hotspots=((1, {"round": 1, "non_operator": False, "candidates": []}),),
    )
    assert "## 未纳入算子路径的发现" in text
    assert "无非算子发现记录（各轮归因均未声明 non_operator）" in text

    # 零归因产物（run 未进归因段）：空盘面也出段
    run_dir = tmp_path / "bare"
    run_dir.mkdir()
    from msagent.tuner_orchestrator.executors import report

    ok, error = report.write_final_report(
        run_dir, stop_reason="stop_max_rounds", based_on_round=1
    )
    assert ok, error
    text = (run_dir / "final_report.md").read_text(encoding="utf-8")
    assert "无非算子发现记录（无归因产物——run 未产出 hotspots.json）" in text

    # 损坏件：不炸、按在场未声明走、本体进产物索引
    (run_dir / "round-9" / "hotspots.json").parent.mkdir(parents=True)
    (run_dir / "round-9" / "hotspots.json").write_text("{bad json", encoding="utf-8")
    ok, error = report.write_final_report(
        run_dir, stop_reason="stop_max_rounds", based_on_round=1
    )
    assert ok, error
    text = (run_dir / "final_report.md").read_text(encoding="utf-8")
    assert "无非算子发现记录（各轮归因均未声明 non_operator）" in text
    assert "- round-9/hotspots.json" in text


def test_final_report_baseline_section_carries_latency_and_band(tmp_path):
    """【刀⑤】基线段多指标行：刀② (f) 落档的延迟中位（真产键形 *_median_ms）
    与稳健带随基线段渲染；逐键缺席如实「未量到」，旧面产物行在场不缺。"""
    full = {
        "throughput_median": 100.0,
        "metric": "output_throughput",
        "measured_at": "2026-11-07T02:30:00",
        "latency": {
            "ttft_median_ms": 311.3,
            "tpot_median_ms": 16.9,
            "itl_median_ms": 13.9,
        },
        "noise_band_pct": 8.51,
    }
    text = _final_report_fixture(tmp_path, baseline=full)
    assert "TTFT 311.3 ms / TPOT 16.9 ms / ITL 13.9 ms" in text
    assert "±8.51%（IQR/MAD 宽者）" in text

    # 部分量到：缺键指标如实「未量到」，量到的照报
    partial = dict(full, latency={"ttft_median_ms": 311.3})
    text = _final_report_fixture(tmp_path / "partial", baseline=partial)
    assert "TTFT 311.3 ms / TPOT 未量到 / ITL 未量到" in text

    # 旧面产物（刀② (f) 之前的 baseline.json）：行在场、值如实缺席
    legacy = {
        "throughput_median": 100.0,
        "metric": "output_throughput",
    }
    text = _final_report_fixture(tmp_path / "legacy", baseline=legacy)
    assert "延迟中位：未量到（基线汇总无延迟聚合——旧代码产物或缺键）" in text
    assert "稳健噪声带：未量到" in text


def test_final_report_caveat_section_compiles_notes(tmp_path):
    """【刀⑤】限制与 caveat 段：基线三注记位（刀② (f)）＋各轮采集注记
    （刀③ 刀D——schema 注释明言「给后续轮次与终报读」）两路汇编；
    全无时「无注记」占位、段不缺。"""
    baseline = {
        "throughput_median": 100.0,
        "metric": "output_throughput",
        "perf_outlier_note": "r3 吞吐 166.54 在 1.5×IQR 栅外",
        "json_layout_bridge": None,
        "ttft_gate_note": None,
    }
    hotspots = (
        (
            1,
            {
                "round": 1,
                "non_operator": False,
                "candidates": [],
                "notes": ["decode_128 rank2/rank3 采集截断（计数 139/517），已摘出归因输入"],
            },
        ),
    )
    text = _final_report_fixture(
        tmp_path, baseline=baseline, hotspots=hotspots
    )
    assert "## 限制与 caveat" in text
    assert "- 基线·离群轮处置：r3 吞吐 166.54 在 1.5×IQR 栅外" in text
    assert "- round-1·采集注记：decode_128 rank2/rank3 采集截断" in text
    assert "无注记。" not in text
    # null 注记位不渲染成噪声行
    assert "布局口径桥" not in text
    assert "延迟锚降级" not in text

    # 全无（旧面 baseline＋无注记 hotspots）→ 占位语义：段在、话没有
    text = _final_report_fixture(
        tmp_path / "quiet",
        baseline={"throughput_median": 100.0, "metric": "output_throughput"},
        hotspots=((1, {"round": 1, "non_operator": False, "candidates": []}),),
    )
    assert "## 限制与 caveat" in text
    assert "无注记。" in text


def test_final_report_contract_frontmatter_and_section_order(tmp_path):
    """【刀⑤ 契约钉】frontmatter 三键与旧五段不回归：满盘面下段序＝
    判定结论 → 基线 → 各轮读数 → N 路径告知 → 限制与 caveat → 产物索引，
    frontmatter 恰三键（新段只增不改，收口契约的消费者不换口径）。"""
    text = _final_report_fixture(
        tmp_path,
        verdict={
            "action": "rollback_then_stop",
            "reason": "stop_max_rounds",
            "derived_state": {
                "cumulative_gain_vs_baseline_pct": 1.0,
                "rounds_completed": 1,
                "max_rounds": None,
            },
        },
        baseline={
            "throughput_median": 100.0,
            "metric": "output_throughput",
            "latency": {"ttft_median_ms": 311.3},
        },
        rounds=((1, {"round": 1, "status": "done", "action": "keep", "e2e": {}}),),
        hotspots=((1, {"round": 1, "non_operator": False, "candidates": []}),),
    )
    # frontmatter 恰三键、顺序与旧契约一致
    lines = text.splitlines()
    assert lines[0] == "---"
    end = lines.index("---", 1)
    frontmatter = [line for line in lines[1:end] if line]
    assert frontmatter == [
        "stop_reason: stop_max_rounds",
        "based_on_round: 1",
        "cumulative_gain_pct: 1.0",
    ]
    # 旧五段全在、新两段插在轮读数与产物索引之间
    order = [
        "## 判定结论",
        "## 基线",
        "## 各轮读数",
        "## 未纳入算子路径的发现",
        "## 限制与 caveat",
        "## 产物索引",
    ]
    positions = [text.index(header) for header in order]
    assert positions == sorted(positions), "段序偏离收口契约"


def test_final_report_latency_keys_match_bench_producer():
    """【刀⑤ 防漂移】终报读的延迟汇总键与 bench 聚合真产键逐键对账——
    report 侧只读不产、不 import 私有名，键形漂移由本钉拦住（漂了会静默
    渲染成全「未量到」，不炸不报，最阴）。"""
    from msagent.tuner_orchestrator.executors import benchmark, report

    produced = {f"{label}_median_ms" for label, _key in benchmark._LATENCY_KEYS}
    assert set(report._LATENCY_SUMMARY_KEYS) == produced


def test_golden_compare_keeps_failing_precision_as_success(tmp_path):
    """精度不通过是有效业务结论，须落盘供判定读取，不按任务失败处理。"""
    from msagent.tuner_orchestrator.executors import report

    def _compare(args, output_path):
        write_json(Path(output_path), {"passed": False, "mismatch_count": 7})
        return 0, "", ""

    deps = make_deps(
        tmp_path, FakeScripts({"compare_aisbench_predictions.py": _compare})
    )
    result = report.golden_compare(
        make_context(
            "report.golden_compare", {"round_no": 1, "baseline": ["/p/0.json"]}
        ),
        deps,
    )
    assert result.ok
    assert result.metrics["precision_pass"] is False
    assert result.metrics["mismatch_count"] == 7


def test_golden_compare_reads_only_script_keys(tmp_path):
    """执行器只认脚本实产键（115修 C）：首选的 ``pass`` 从无产出方、单配对
    又不写 ``passed``——一律折叠成 False，一轮字面全对也记成精度回归。
    修后：passed 在场即如实透传，缺键走保守侧 False。"""
    from msagent.tuner_orchestrator.executors import report

    def _compare(args, output_path):
        write_json(Path(output_path), {"passed": True, "mismatch_count": 0})
        return 0, "", ""

    deps = make_deps(
        tmp_path, FakeScripts({"compare_aisbench_predictions.py": _compare})
    )
    result = report.golden_compare(
        make_context(
            "report.golden_compare", {"round_no": 1, "baseline": ["/p/0.json"]}
        ),
        deps,
    )
    assert result.ok
    assert result.metrics["precision_pass"] is True

    def _no_verdict(args, output_path):
        # 灰带形态：脚本判不了就不写 passed
        write_json(Path(output_path), {"match_rate": 99.5, "mismatch_count": 1})
        return 0, "", ""

    deps = make_deps(
        tmp_path, FakeScripts({"compare_aisbench_predictions.py": _no_verdict})
    )
    result = report.golden_compare(
        make_context(
            "report.golden_compare", {"round_no": 1, "baseline": ["/p/0.json"]}
        ),
        deps,
    )
    assert result.ok
    assert result.metrics["precision_pass"] is False, "缺 passed＝判不了，保守侧"


def test_golden_compare_expands_prediction_index(tmp_path):
    """基线可传 golden 清单文件，比对时自动展开为逐个预测文件。"""
    from msagent.tuner_orchestrator.executors import report

    deps = make_deps(tmp_path)
    index = deps.run_dir / "baseline" / "e2e" / "accuracy" / "golden.json"
    write_json(index, {"predictions": ["/p/0.json", "/p/1.json"]})

    def _compare(args, output_path):
        write_json(Path(output_path), {"passed": True, "mismatch_count": 0})
        return 0, "", ""

    scripts = FakeScripts({"compare_aisbench_predictions.py": _compare})
    deps = ExecutorDeps(run_dir=deps.run_dir, scripts=scripts)
    report.golden_compare(
        make_context("report.golden_compare", {"round_no": 1, "baseline": str(index)}),
        deps,
    )
    args = scripts.calls[0][1]
    assert args.count("--baseline") == 2


def test_golden_compare_baseline_scope_builds_floor(tmp_path):
    """基线侧底座互比（scope=baseline）：产物落 golden_base_compare.json，清单
    列表逐份展开喂判读端，下沿＝逐对一致率最低值——「仅建底座」分支不写
    baseline_floor，聚合面在执行器（判读端零改动红线）。基线侧没有判定语义，
    不落 precision_pass。"""
    from msagent.tuner_orchestrator.executors import report

    deps = make_deps(tmp_path)
    acc = deps.run_dir / "baseline" / "e2e" / "accuracy"
    for repeat in (1, 2, 3):
        write_json(
            acc / f"golden.r{repeat}.json",
            {"predictions": [f"/p/r{repeat}.json"]},
        )

    def _compare(args, output_path):
        # 判读端「仅建底座」形态：只落 pairwise＋最差计数，不写 passed/下沿
        write_json(
            Path(output_path),
            {
                "note": "仅建底座（无 optimized）；Q 阶段复验时再带 --optimized 对比",
                "baseline_pairwise": [
                    {
                        "pair": "baseline_r1_vs_r2",
                        "match_rate": 100.0,
                        "mismatch_count": 0,
                    },
                    {
                        "pair": "baseline_r1_vs_r3",
                        "match_rate": 98.5,
                        "mismatch_count": 2,
                    },
                    {
                        "pair": "baseline_r2_vs_r3",
                        "match_rate": 99.25,
                        "mismatch_count": 1,
                    },
                ],
                "mismatch_count": 2,
                "total": 16,
            },
        )
        return 0, "", ""

    scripts = FakeScripts({"compare_aisbench_predictions.py": _compare})
    deps = ExecutorDeps(run_dir=deps.run_dir, scripts=scripts)
    result = report.golden_compare(
        make_context(
            "report.golden_compare",
            {
                "scope": "baseline",
                "baseline": [
                    str(acc / f"golden.r{n}.json") for n in (1, 2, 3)
                ],
            },
        ),
        deps,
    )
    assert result.ok
    assert (
        result.artifacts[0]["path"]
        == "baseline/e2e/accuracy/golden_base_compare.json"
    )
    # 三份清单各展开一份预测 → 判读端收三份 --baseline（底座法入口）
    args = scripts.calls[0][1]
    assert args.count("--baseline") == 3
    assert "--optimized" not in args
    # 下沿＝逐对最低一致率；基线侧没有判定语义，不落 precision_pass
    assert result.metrics["baseline_floor"] == 98.5
    assert result.metrics["mismatch_count"] == 2
    assert "precision_pass" not in result.metrics


def test_golden_compare_round_mode_prefers_script_floor(tmp_path):
    """轮侧 floor 模式判读端直写 baseline_floor——执行器如实透传，不重算。"""
    from msagent.tuner_orchestrator.executors import report

    def _compare(args, output_path):
        write_json(
            Path(output_path),
            {
                "passed": True,
                "match_rate": 99.75,
                "baseline_floor": 97.5,
                "baseline_pairwise": [
                    {
                        "pair": "baseline_r1_vs_r2",
                        "match_rate": 100.0,
                        "mismatch_count": 0,
                    }
                ],
                "mismatch_count": 0,
            },
        )
        return 0, "", ""

    deps = make_deps(
        tmp_path, FakeScripts({"compare_aisbench_predictions.py": _compare})
    )
    result = report.golden_compare(
        make_context(
            "report.golden_compare",
            {
                "round_no": 1,
                "baseline": ["/p/0.json", "/p/1.json"],
                "optimized": ["/p/r1.json"],
            },
        ),
        deps,
    )
    assert result.ok
    assert result.metrics["baseline_floor"] == 97.5
    assert result.metrics["precision_pass"] is True


def test_projection_requires_all_inputs(tmp_path):
    """折算报告缺任一必需输入时判失败，不生成只有部分口径的报告。"""
    from msagent.tuner_orchestrator.executors import report

    result = report.projection(
        make_context("report.projection", {"op": "matmul"}), make_deps(tmp_path)
    )
    assert result.status == "failed" and "缺少必需参数" in (result.error or "")


def test_projection_detects_empty_report(tmp_path):
    """脚本声称成功但报告为空时判失败——该文件存在是进入判定阶段的门禁条件。"""
    from msagent.tuner_orchestrator.executors import report

    deps = make_deps(
        tmp_path, FakeScripts({"e2e_projection_report.py": lambda a, o: (0, "", "")})
    )
    params = {
        "round_no": 1,
        "op": "matmul",
        "operator_baseline": "a.json",
        "operator_optimized": "b.json",
        "e2e_perf_baseline": "c.json",
        "e2e_perf_optimized": "d.json",
    }
    result = report.projection(make_context("report.projection", params), deps)
    assert result.status == "failed" and "产物为空" in (result.error or "")


# ---------------------------------------------------------------- 注册


def test_register_all_covers_every_deterministic_action(tmp_path):
    """一次登记全部确定性动作，供协调器启动时调用并自检覆盖范围。"""
    registry = ExecutorRegistry()
    kinds = register_all(registry, make_deps(tmp_path))
    expected = {
        "env.resolve",
        "env.check_aisbench",
        "env.versions",
        "service.start",
        "service.stop",
        "bench.golden",
        "bench.perf",
        "bench.aggregate",
        "profile.plan",
        "profile.collect",
        "profile.parse",
        "profile.validate",
        "profile.cleanup",
        "decide.evaluate",
        "rollback.execute",
        "report.golden_compare",
        "report.round_summary",
        "report.projection",
    }
    assert expected <= set(kinds)


def test_registered_executors_are_callable_through_dispatcher(tmp_path):
    """经派发层调用登记后的执行器，确认签名与派发层约定一致。"""
    from msagent.tuner_orchestrator.state.artifacts import ArtifactStore
    from msagent.tuner_orchestrator.state.store import StateStore
    from msagent.tuner_orchestrator.resources.leases import ResourceManager
    from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher

    deps = make_deps(tmp_path)
    store = StateStore(deps.run_dir, "demo")
    store.create_run(model="demo")
    registry = ExecutorRegistry()
    register_all(registry, deps)
    dispatcher = Dispatcher(
        deps.run_dir,
        store,
        ResourceManager(),
        registry,
        artifacts=ArtifactStore(deps.run_dir, store),
    )
    task = Task(task_id="t1", kind="profile.plan", params={"resolved": RESOLVED})
    dispatcher.submit(task)
    result = dispatcher.execute(task)
    assert result.ok
    assert store.get_artifact("round-1/profiling/plan.json") is not None
    store.close()


def test_rollback_clears_the_half_applied_marker(tmp_path):
    """恢复成功即清除半应用标记。

    不清的话，回退后的校验用 ``observe`` 对账，标记还在会让 compare 判
    ``undecidable``——于是**半应用之后的那次回退永远过不了自己的校验**，尽管它
    恰恰是半应用的处置手段。代码已恢复到已知提交，"代码态未知"的前提不复存在。
    """
    from msagent.tuner_orchestrator.executors import rollback
    from msagent.tuner_orchestrator.state.observe import (
        PATCH_APPLY_MARKER,
        patch_half_applied,
    )

    marker = tmp_path / "tuner-demo" / PATCH_APPLY_MARKER
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("/repo", encoding="utf-8")
    assert patch_half_applied(tmp_path / "tuner-demo")

    scripts = FakeScripts()
    deps = make_deps(tmp_path, scripts)
    result = rollback.execute(
        make_context(
            "rollback.execute",
            {
                "repo_dir": str(tmp_path),
                "target_commit": "abc123",
                "restart_service": False,
            },
        ),
        deps,
    )
    assert result.ok
    assert not patch_half_applied(
        tmp_path / "tuner-demo"
    ), "恢复成功后标记必须清除"


# ----------------------------- ATTRIBUTION 提案执行器（v7 S3c G 步判断记录）

_JUDGMENT_ARGS = {
    "scope": "rank0 decode",
    "rationale": "瓶颈在算子面，GroupedMatmul 占首、通信次之",
    "expected_leverage_pct": 5.0,
    "facts": ["op_shape_topn.csv: GroupedMatmul 40%", "kernel_details.csv: hcom 20%"],
}


def _analyze_args(**overrides):
    """出：一份带判断三面的最小合法 analyze 参数（覆盖项就地替换）。"""
    args = {
        "candidates": [{"op": "demo_op", "source": "vllm-ascend", "score_pct": 13.3}],
        "non_operator": False,
        **_JUDGMENT_ARGS,
    }
    args.update(overrides)
    return args


def test_analyze_writes_the_g_plan_record(tmp_path):
    """S3c：analyze 落池同时落 G 步判断记录 attribution_plan.json——过 S1-6
    schema、栈指纹由 distill 单源组、候选由池镜像、老 scope/drill_down 折进
    facts 首部（审计信息不丢档）。"""
    from msagent.tuner_orchestrator.executors import distill, proposal
    from msagent.tuner_orchestrator.state import schema

    deps = make_deps(tmp_path)
    result = proposal.analyze(
        make_context("attribution.analyze", _analyze_args(drill_down="rank0")),
        deps,
    )
    assert result.ok, result.error

    plan = json.loads(
        (deps.run_dir / "round-1" / "attribution_plan.json").read_text(
            encoding="utf-8"
        )
    )
    assert schema.validate_attribution_plan(
        plan, path="round-1/attribution_plan.json"
    ) == []
    # 栈指纹＝distill 单源（「栈变了计划就该重派生」的对账面）
    assert plan["stack_fingerprint"] == distill.stack_fingerprint(deps.run_dir, 1)
    # 候选镜像自池
    assert plan["candidates"] == [
        {"op": "demo_op", "source": "vllm-ascend", "score_pct": 13.3}
    ]
    # 判断三面来自提案
    assert plan["rationale"] == _JUDGMENT_ARGS["rationale"]
    assert plan["expected_leverage_pct"] == 5.0
    assert plan["facts"][0] == "scope: rank0 decode"
    assert plan["facts"][1] == "drill_down: rank0"
    assert plan["facts"][2:] == _JUDGMENT_ARGS["facts"]
    # 池照落（双写一致性：老 candidates 形态与判断记录并存）
    pool = json.loads(
        (deps.run_dir / "round-1" / "hotspots.json").read_text(encoding="utf-8")
    )
    assert pool["candidates"][0]["op"] == "demo_op"


def test_analyze_without_judgment_fields_writes_nothing(tmp_path):
    """判断面缺件＝整提案拒收（池也不写）——「判断不给理由等于没判断」是
    S1-6 schema 的契约；拒文点名判断记录与三面字段，照着改即可重提。"""
    from msagent.tuner_orchestrator.executors import proposal

    deps = make_deps(tmp_path)
    result = proposal.analyze(
        make_context(
            "attribution.analyze",
            {
                "candidates": [
                    {"op": "demo_op", "source": "vllm-ascend", "score_pct": 13.3}
                ],
                "non_operator": False,
            },
        ),
        deps,
    )
    assert result.status == "failed"
    assert "判断记录" in (result.error or "")
    assert "rationale" in (result.error or "")
    assert not (deps.run_dir / "round-1" / "attribution_plan.json").exists()
    assert not (deps.run_dir / "round-1" / "hotspots.json").exists()


def test_analyze_plan_follows_pool_merges(tmp_path):
    """合并而非覆盖的老纪律不破：重复提案按算子名合并（status／定位不被
    洗掉），判断记录随后写的那份为准（last-write-wins）。"""
    from msagent.tuner_orchestrator.executors import proposal
    from msagent.tuner_orchestrator.state import schema

    deps = make_deps(tmp_path)
    assert proposal.analyze(
        make_context("attribution.analyze", _analyze_args()), deps
    ).ok
    # 模拟 locate/select 已写回：status 与定位在池里（selected 须带 shape 清单
    # 才过 validate_hotspots——这是池自己的契约，不是本测试的裁量）
    pool_path = deps.run_dir / "round-1" / "hotspots.json"
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    pool["candidates"][0]["status"] = "selected"
    pool["candidates"][0]["source_path"] = "/somewhere/demo.py"
    pool["candidates"][0]["shapes_topn"] = ["2x4096"]
    pool_path.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")

    result = proposal.analyze(
        make_context(
            "attribution.analyze",
            _analyze_args(
                candidates=[
                    {"op": "demo_op", "source": "vllm", "score_pct": 9.9},
                    {"op": "second_op", "source": "cann", "score_pct": 2.0},
                ],
                rationale="更新后的判读：通信面升席",
                expected_leverage_pct=3.0,
            ),
        ),
        deps,
    )
    assert result.ok, result.error

    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    by_op = {c["op"]: c for c in pool["candidates"]}
    assert by_op["demo_op"]["status"] == "selected", "重复提案不洗定位与选中"
    assert by_op["demo_op"]["source_path"] == "/somewhere/demo.py"
    assert by_op["demo_op"]["score_pct"] == 9.9, "占比与来源更新"
    assert "second_op" in by_op

    plan = json.loads(
        (deps.run_dir / "round-1" / "attribution_plan.json").read_text(
            encoding="utf-8"
        )
    )
    assert schema.validate_attribution_plan(
        plan, path="round-1/attribution_plan.json"
    ) == []
    assert plan["rationale"] == "更新后的判读：通信面升席"
    assert {c["op"] for c in plan["candidates"]} == {"demo_op", "second_op"}


# ------------------------------------------------- shape/dtype 修正通道


def _pool_with_selected(tmp_path, *, dtype: str = "bfloat16", source=None):
    """入：``tmp_path``、``dtype`` 记录里的 dtype、``source`` 记录里的来源。
    出：(run 目录, 候选池路径)。模拟真机那份错记录：dtype bfloat16、来源 None。
    """
    import json

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir(exist_ok=True)
    pool = run_dir / "round-1" / "hotspots.json"
    pool.parent.mkdir(parents=True, exist_ok=True)
    pool.write_text(
        json.dumps(
            {
                "round": 1,
                "candidates": [
                    {
                        "op": "demo_op",
                        "status": "selected",
                        "source": "vllm-ascend",
                        "shapes_topn": [["8,157", dtype]],
                        "shapes_source": source,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return run_dir, pool


def test_plan_corrects_the_recorded_shapes(tmp_path):
    """op.plan 可修正候选记录里错的 shape/dtype——这就是真机那条错记录的出路。

    记录写着 bfloat16 而实际是 int64（整数计数算子）；错的记录会被规划器原样塞进
    op.baseline 的参数、冻进 scope.json，于是"基准实际用的 shape"与"记录锁定的
    shape"不一致。修正走 op.plan 而非 attribution.locate：locate 的阶段 scope 只有
    ATTRIBUTION，而需要修正的时刻在调优中段。
    """
    import json

    from msagent.tuner_orchestrator.executors import proposal

    run_dir, pool = _pool_with_selected(tmp_path)
    deps = make_deps(tmp_path)  # make_deps 自建 tuner-demo，与夹具同一路径
    result = proposal.plan(
        make_context(
            "op.plan",
            {
                "op": "demo_op",
                "shapes_topn": [["8,157", "int64"]],
                "shapes_source": "kernel_details.csv 的 Input Shapes；dtype 由源码确认",
                "benchmark_command": ["python", "bench.py"],
                "timing_regex": r"us=([0-9.]+)",
            },
        ),
        deps,
    )
    assert result.ok, result.error
    assert result.metrics["shapes_corrected"] is True
    fixed = json.loads(pool.read_text(encoding="utf-8"))["candidates"][0]
    assert fixed["shapes_topn"] == [["8,157", "int64"]]
    assert "源码" in fixed["shapes_source"]
    # 修正不是重新归因：其余字段一概不动
    assert fixed["status"] == "selected"
    assert fixed["source"] == "vllm-ascend"
    # 写回了候选池就必须连同声明：声明即摘要重登记，漏了它门禁会拿旧摘要把
    # 有据修正判成篡改（真机 round-1 就此阻塞过）。locate 与 select 都带
    declared = {item["path"]: item["type"] for item in result.artifacts}
    assert declared[pool.relative_to(deps.run_dir).as_posix()] == "hotspots"
    assert "round-1/tuning/demo_op/plan.json" in declared


def test_plan_correction_requires_a_source(tmp_path):
    """无据的修正被拒——换一个错的值不叫修正。"""
    from msagent.tuner_orchestrator.executors import proposal

    run_dir, _pool = _pool_with_selected(tmp_path)
    deps = make_deps(tmp_path)  # 同上
    result = proposal.plan(
        make_context(
            "op.plan",
            {
                "op": "demo_op",
                "shapes_topn": [["8,157", "int64"]],
                "benchmark_command": ["python", "bench.py"],
                "timing_regex": r"us=([0-9.]+)",
            },
        ),
        deps,
    )
    assert result.status == "failed"
    assert "无据可查" in (result.error or "")


def test_plan_without_correction_leaves_the_pool_untouched(tmp_path):
    """不给修正就不动候选池——这条通道只在显式给出时生效。"""
    from msagent.tuner_orchestrator.executors import proposal

    run_dir, pool = _pool_with_selected(tmp_path)
    before = pool.read_text(encoding="utf-8")
    deps = make_deps(tmp_path)  # 同上
    result = proposal.plan(
        make_context(
            "op.plan",
            {
                "op": "demo_op",
                "benchmark_command": ["python", "bench.py"],
                "timing_regex": r"us=([0-9.]+)",
            },
        ),
        deps,
    )
    assert result.ok
    assert result.metrics["shapes_corrected"] is False
    assert pool.read_text(encoding="utf-8") == before
    # 没写回就不声明——声明只跟着实际的写回走
    assert not [a for a in result.artifacts if a["path"].endswith("hotspots.json")]


def test_final_report_surfaces_kernel_agent_delivery(tmp_path):
    """终报必须看得见 KERNEL agent 的交付面。

    真机实锤：agent 零阻塞跑完并交了完整验证过的候选，但终报三处全报空
    （cumulative_gain_pct 留空、"零 E2E 轮形态"、"无归因产物"）——取数全走
    老内置算子流程那三个路径（state/verdict-N.json／round-N/round-N.json／
    round-N/hotspots.json），而 agent 的产出全在自己工作区 kernel/c0-r1/ 下。
    只看终报会以为这个 run 什么都没干出来。
    """
    import json as _json

    from msagent.tuner_orchestrator.executors import report

    run_dir = tmp_path / "tuner-kernel-agent-run"
    (run_dir / "baseline").mkdir(parents=True)
    (run_dir / "baseline" / "baseline.json").write_text(
        _json.dumps({"throughput_median": 278.91, "noise_band_pct": 6.45}),
        encoding="utf-8",
    )
    workspace = run_dir / "kernel" / "c0-r1"
    (workspace / "evidence" / "prof").mkdir(parents=True)
    (workspace / "e2e" / "perf").mkdir(parents=True)
    (workspace / "e2e" / "golden").mkdir(parents=True)
    (workspace / "e2e" / "golden" / "golden_compare.json").write_text(
        "{}", encoding="utf-8"
    )
    (workspace / "evidence" / "iteration_log.json").write_text("{}", encoding="utf-8")
    (workspace / "kernel_result.json").write_text(
        _json.dumps(
            {
                "schema_version": "1.3",
                "status": "completed",
                "status_detail": "删 penalties 冗余 masked_fill",
                "proposals": ["proposals/c0r1-001.json"],
                "claimed_summary": {
                    "best_proposal_id": "c0r1-001",
                    "claimed_e2e_delta_pct": 2.61,
                    "claimed_vs": "baseline_reference",
                    "best_round": 1,
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    ok, error = report.write_final_report(
        run_dir, stop_reason="closed", based_on_round=1
    )
    assert ok, error
    text = (run_dir / "final_report.md").read_text(encoding="utf-8")

    # 交付段在场，状态/说明/提案/产物指路齐全
    assert "## KERNEL agent 交付" in text
    assert "c0-r1（status: completed）" in text
    assert "删 penalties 冗余 masked_fill" in text
    assert "`c0-r1/proposals/c0r1-001.json`" in text
    assert "`kernel/c0-r1/evidence/prof`" in text
    assert "`kernel/c0-r1/e2e/perf`" in text
    assert "- kernel/c0-r1/kernel_result.json" in text

    # claimed 一律标注为声明，且**不**进 frontmatter 的 cumulative_gain_pct
    # （契约 §2.2：claims 与 measurements 两列分记，权威 E2E 在脊柱侧账本）
    assert "**agent 声明**" in text
    assert "+2.61%" in text
    assert "cumulative_gain_pct: \n" in text or "cumulative_gain_pct:\n" in text

    # 两处"什么都没有"的话术不得与盘上事实矛盾
    assert "零 E2E 轮形态" not in text
    assert "无非算子发现记录（无归因产物" not in text
    assert "KERNEL agent 工作区" in text


def test_final_report_without_kernel_delivery_keeps_the_old_wording(tmp_path):
    """负腿：没有 kernel 交付件的 run（老内置流程/空盘面）话术原样不变——
    新段只增不改，不把"没这回事"改写成"在别处"。"""
    from msagent.tuner_orchestrator.executors import report

    run_dir = tmp_path / "bare-run"
    run_dir.mkdir()
    ok, error = report.write_final_report(
        run_dir, stop_reason="stop_max_rounds", based_on_round=1
    )
    assert ok, error
    text = (run_dir / "final_report.md").read_text(encoding="utf-8")
    assert "## KERNEL agent 交付" not in text
    assert "（无 round-N/round-N.json——零 E2E 轮形态）" in text
    assert "无非算子发现记录（无归因产物——run 未产出 hotspots.json）" in text


def _kernel_run_with_claim(tmp_path, claimed, *, status="completed", proposals=("proposals/p1.json",)):
    """出：带一个 kernel 交卷件的 run 目录（claimed_summary 可控）。"""
    import json as _json

    run_dir = tmp_path / f"run-{abs(hash((status, len(proposals), str(claimed)))) % 10**8}"
    (run_dir / "baseline").mkdir(parents=True)
    (run_dir / "baseline" / "baseline.json").write_text(
        _json.dumps({"throughput_median": 278.91}), encoding="utf-8"
    )
    workspace = run_dir / "kernel" / "c0-r1"
    workspace.mkdir(parents=True)
    (workspace / "kernel_result.json").write_text(
        _json.dumps(
            {
                "status": status,
                "status_detail": "pooled median +5.46% / 噪声带 6.18%",
                "proposals": list(proposals),
                "claimed_summary": claimed,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return run_dir


def test_final_report_distinguishes_withheld_claim_from_no_measurement(tmp_path):
    """agent 按噪声带纪律不声明收益时，终报不能显示成"根本没测"。

    真机实锤：agent 诚实地把 claimed_summary 各键填空/填 null（pooled median
    +5.46% 落 6.18% 噪声带内，故不宣称），旧判据只挡 None、空串照样进来，
    于是渲染出 `best=— E2E 增量 未声明 参照 —` 一行全破折号——把 agent 的
    诚实显示成了失职。
    """
    from msagent.tuner_orchestrator.executors import report

    # 真机这次的形态：空串 + null 混填
    run_dir = _kernel_run_with_claim(
        tmp_path,
        {
            "best_proposal_id": "",
            "claimed_e2e_delta_pct": None,
            "claimed_vs": "",
            "best_round": None,
        },
    )
    ok, error = report.write_final_report(
        run_dir, stop_reason="closed", based_on_round=1
    )
    assert ok, error
    text = (run_dir / "final_report.md").read_text(encoding="utf-8")
    assert "按噪声带纪律**未作收益声明**" in text
    assert "已测但读数落噪声带内，非未测" in text
    # 不得再渲染那行全破折号的"声明"
    assert "best=—" not in text

    # 对照腿：claim 有真实读数时照旧渲染具体数字
    run_dir = _kernel_run_with_claim(
        tmp_path,
        {
            "best_proposal_id": "c0r1-001",
            "claimed_e2e_delta_pct": 2.61,
            "claimed_vs": "baseline_reference",
            "best_round": 1,
        },
    )
    ok, error = report.write_final_report(
        run_dir, stop_reason="closed", based_on_round=1
    )
    assert ok, error
    text = (run_dir / "final_report.md").read_text(encoding="utf-8")
    assert "+2.61%" in text
    assert "best=c0r1-001" in text
    assert "未作收益声明" not in text

    # 负腿：零提案（exhausted 形态）＝整行不出——没交东西就别提"声明"
    run_dir = _kernel_run_with_claim(
        tmp_path,
        {
            "best_proposal_id": "",
            "claimed_e2e_delta_pct": None,
            "claimed_vs": "",
            "best_round": None,
        },
        status="exhausted",
        proposals=(),
    )
    ok, error = report.write_final_report(
        run_dir, stop_reason="closed", based_on_round=1
    )
    assert ok, error
    text = (run_dir / "final_report.md").read_text(encoding="utf-8")
    assert "agent 声明" not in text
