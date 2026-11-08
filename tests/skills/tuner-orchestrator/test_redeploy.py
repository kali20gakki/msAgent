"""批次 5 回灌执行器的用例：五类来源矩阵、三层生效验证、双产出方先后规则。

三层验证的用例**注入假观测**（maps 读不到、冒烟请求可假），但 git 与文件系统用
真的——`classify_tree`/`tree_status` 验的恰恰是 git 自己的行为，mtime 那层验的
是文件系统自己的行为；把这些也换成假的，验的就只是我对它们的想象。

与协调器的接线用一条端到端用例钉住：REDEPLOY 的交接分支先派执行器，产物落盘
后**同一个 tick** 内吸收、判定、放行——这条回路断了的话，每个环节的单测全绿
也照样走不通（真机三轮卡死的教训：单环节全对，接线缺一处）。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from msagent.tuner_orchestrator.executors import redeploy as rd
from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.executors.script import ScriptRunner
from msagent.tuner_orchestrator.phases import handlers, model as pm
from msagent.tuner_orchestrator.resources.service import ServiceHandle
from msagent.tuner_orchestrator.state.store import StateStore
from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="本机没有 git，自动回灌路径要验 git 的真实行为"
)

REPO_ROOT = Path(__file__).resolve().parents[3]

RESOLVED = {
    "serve_command": ["vllm", "serve", "/models/demo"],
    "port": 8000,
    "env": {"ASCEND_RT_VISIBLE_DEVICES": "0,1"},
    "model_name": "demo-model",
    "soc": "a2",
}


def _git(cwd: Path, *args: str) -> None:
    """入：``cwd`` 工作目录、``args`` git 参数。出：无（失败即抛）。"""
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=t@example.com",
            "-c",
            "user.name=t",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """出：带一次提交且工作树有改动的 git 仓（回灌的合入对象）。"""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    (root / "kernel.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    # 调优改动：已跟踪文件的修改（tree_status 的 modified）
    (root / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    return root


def make_scripts(
    records: list[list[str]] | None = None,
    *,
    bash_ok: bool = True,
    cache_clean_ok: bool = True,
    probe_ok: bool = False,
) -> ScriptRunner:
    """出：记录所有命令的 ScriptRunner——git 走真件，skill/编译/探测按预设。

    git 用真件是这组用例的前提（见模块 docstring）；其余命令不真跑：真跑
    ``check_triton_cache.py --clean`` 会清开发者本机的缓存，真跑 build 会要昇腾
    工具链——它们在这组用例里是被测行为的**输入**，不是被测对象。
    """
    log = records if records is not None else []

    def executor(command, *, cwd, env, timeout):
        log.append(list(command))
        if command[:1] == ["git"]:
            done = subprocess.run(
                command, cwd=cwd, capture_output=True, text=True, check=False
            )
            return done.returncode, done.stdout or "", done.stderr or ""
        if len(command) > 1 and command[1] == "-c":
            # 解释器探测（torch_npu / vllm_ascend 的 import）
            return (0, "/fake/site-packages/vllm_ascend\n", "") if probe_ok else (
                1,
                "",
                "ModuleNotFoundError: No module named 'torch_npu'",
            )
        if any("check_triton_cache.py" in part for part in command):
            return (0, "cleaned", "") if cache_clean_ok else (1, "", "cache busy")
        if command[:1] == ["bash"]:
            return (0, "built", "") if bash_ok else (1, "build error", "")
        return 0, "", ""

    return ScriptRunner(
        executor=executor, scripts_root=REPO_ROOT / "skills", working_dir=REPO_ROOT
    )


class FakeRedeployService:
    """带 log_path 的假服务管理器——协调器测试的 FakeService 没有这个属性，
    而三层验证的第三层要读 serve.log 的重启窗口。"""

    def __init__(self, run_dir: Path, *, healthy: bool = True, jit_markers: str = ""):
        self.run_dir = Path(run_dir)
        self.healthy = healthy
        self.jit_markers = jit_markers
        self.running = False
        self.start_count = 0
        self.stop_count = 0
        self.log_path = self.run_dir / "baseline" / "serve.log"

    def read_pid(self) -> int | None:
        return 4321 if self.running else None

    def is_running(self) -> bool:
        return self.running

    def start(self, command, *, port, env=None, cwd=None) -> ServiceHandle:
        self.start_count += 1
        self.running = True
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n=== start 2026-10-26 00:00:00 ===\n")
            log.write(f"command: {' '.join(command)}\n")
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
        return self.healthy

    def stop(self, *, timeout_sec: float = 0.0) -> bool:
        self.stop_count += 1
        self.running = False
        return True


def http_ok(records: list[tuple[str, str, Any]] | None = None):
    """出：冒烟请求的假通道——GET 回 model id，POST 回 200。"""

    def _call(method: str, url: str, payload: Any, timeout: float):
        if records is not None:
            records.append((method, url, payload))
        if method == "GET":
            return 200, '{"data": [{"id": "demo-model"}]}'
        return 200, "{}"

    return _call


def write_fixtures(
    run_dir: Path,
    repo: Path,
    round_no: int = 1,
    *,
    source: str = "vllm",
    dsl: str = "torch",
    op: str = "demo_kernel",
    source_path: str = "/opt/ops-xxx/op_host/demo_kernel.cpp",
    resolved: dict[str, Any] | None = None,
) -> None:
    """落 hotspots.json（selected 候选）与 baseline/resolved.json。"""
    round_dir = run_dir / f"round-{round_no}"
    round_dir.mkdir(parents=True, exist_ok=True)
    (round_dir / "hotspots.json").write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "op": op,
                        "source": source,
                        "dsl": dsl,
                        "status": "selected",
                        "source_path": source_path,
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_dir / "baseline").mkdir(exist_ok=True)
    (run_dir / "baseline" / "resolved.json").write_text(
        json.dumps(
            {**RESOLVED, "vllm_ascend_root": str(repo), **(resolved or {})},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def run_execute(
    deps: ExecutorDeps, params: dict[str, Any] | None = None, round_no: int = 1
):
    """出：执行一次回灌动作的结果。"""
    task = Task(
        task_id="t", kind="redeploy.execute", params={"round_no": round_no, **(params or {})}
    )
    return rd.execute(RunnerContext(task=task, run_dir=deps.run_dir), deps)


# ---------------------------------------------------------------- 分类矩阵


@pytest.mark.parametrize(
    ("source", "dsl", "expected"),
    [
        ("vllm", "torch", rd.CLASS_PYTHON_LAYER),
        ("vllm-ascend", "torch", rd.CLASS_PYTHON_LAYER),
        ("vllm", "triton", rd.CLASS_TRITON_KERNEL),
        ("vllm-ascend", "triton", rd.CLASS_TRITON_KERNEL),
        ("vllm-ascend", "ascendc", rd.CLASS_VLLM_ASCEND_CSRC),
        ("cann", "ascendc", rd.CLASS_CANN_BUILTIN),
        # 1.95 round-6 Cast 工件钉的口径（10-31 classify 小刀）：dsl＝改面
        # 工具链承诺（proposal 选中面）、source＝算子定义所在。CANN 算子的
        # 改面可走 torch/triton 工具链——source=cann×dsl=torch×带 source_path
        # 是真实形态，旧矩阵把这类拒了＝契约误报
        ("cann", "torch", rd.CLASS_PYTHON_LAYER),
        ("cann", "triton", rd.CLASS_TRITON_KERNEL),
    ],
)
def test_classify_matrix(source, dsl, expected):
    """合法组合各归其类——矩阵来自归因侧既有交付，不是执行器的自由裁量。"""
    cls, _ = rd.classify(source, dsl)
    assert cls == expected


@pytest.mark.parametrize(
    ("source", "dsl"),
    [
        (None, "triton"),
        ("vllm", None),
        ("", ""),
        ("vllm", "ascendc"),  # vllm 主仓没有 AscendC 域——真矛盾，拒绝保留
        ("k8s", "triton"),  # 词表外
        ("vllm", "cuda"),  # 词表外
    ],
)
def test_classify_refuses_missing_or_illegal_facts(source, dsl):
    """缺事实或组合不合法一律拒收，说明里讲清原因——回灌路径不能猜。

    cann×torch / cann×triton 已移出拒绝清单（改面语义，见上方矩阵）；
    vllm×ascendc 保留拒绝——那是真矛盾（主仓没有 AscendC 域），不是改面问题。"""
    cls, reason = rd.classify(source, dsl)
    assert cls == ""
    assert reason


def test_auto_and_manual_classes_partition():
    """五类两分：三类自动执行，两类只 dry-run 交人工。"""
    all_classes = {
        rd.CLASS_PYTHON_LAYER,
        rd.CLASS_TRITON_KERNEL,
        rd.CLASS_VLLM_ASCEND_CSRC,
        rd.CLASS_STANDALONE_ASCENDC,
        rd.CLASS_CANN_BUILTIN,
    }
    assert rd.AUTO_CLASSES | rd.MANUAL_CLASSES == all_classes
    assert not (rd.AUTO_CLASSES & rd.MANUAL_CLASSES)


# ---------------------------------------------------------------- 步骤矩阵


def test_plan_steps_python_layer():
    """python 层两步：验改动、重启——无编译动作。"""
    steps = rd.plan_steps(rd.CLASS_PYTHON_LAYER, op="op1", repo="/r", arch="")
    assert [s["step"] for s in steps] == [
        "verify_change",
        "restart_service",
        "verify_effective",
    ]


def test_plan_steps_triton_cleans_jit_cache():
    """triton 类必须清 JIT 缓存且非交互——不清则旧 CCE 二进制污染重编译。"""
    steps = rd.plan_steps(rd.CLASS_TRITON_KERNEL, op="op1", repo="/r", arch="")
    clean = next(s for s in steps if s["step"] == "clean_jit_cache")
    assert "check_triton_cache.py" in " ".join(clean["argv"])
    assert "--clean" in clean["argv"] and "--yes" in clean["argv"]


def test_plan_steps_csrc_builds_with_family_arch():
    """csrc 编译命令带仓根与家族级架构——soc 换算的产物在这里落地。"""
    steps = rd.plan_steps(rd.CLASS_VLLM_ASCEND_CSRC, op="op1", repo="/r", arch="ascend910b")
    build = next(s for s in steps if s["step"] == "build_aclnn")
    assert build["argv"] == ["bash", "/r/csrc/build_aclnn.sh", "/r", "ascend910b"]


@pytest.mark.parametrize("cls", sorted(rd.MANUAL_CLASSES))
def test_plan_steps_manual_classes_only_assemble_commands(cls):
    """manual 两类只拼命令：CANN 版本解析、单算子打包、隔离安装提示。"""
    steps = rd.plan_steps(cls, op="op1", repo="/r", arch="ascend910_93")
    names = [s["step"] for s in steps]
    assert names[:2] == ["verify_change", "resolve_cann_version"]
    pkg = next(s for s in steps if s["step"] == "build_ops_pkg")
    assert "--soc=ascend910_93" in " ".join(pkg["argv"])
    assert "--ops=op1" in " ".join(pkg["argv"])
    # 隔离安装是内部说明（装全局影响所有进程，须先确认），不是可直跑命令
    install = next(s for s in steps if s["step"] == "install_pkg")
    assert install["argv"] is None


def test_unknown_soc_refuses_with_known_mapping(tmp_path):
    """未知芯片代际拒收并列出已知映射——各仓叫法不同，拿错会静默按默认代际编译。"""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    write_fixtures(
        run_dir, repo, source="vllm-ascend", dsl="ascendc", resolved={"soc": "a9"}
    )
    deps = ExecutorDeps(run_dir=run_dir)
    result = run_execute(deps)
    assert not result.ok
    assert result.error_class == "contract_violation"
    assert "ascend910b" in result.error and "写明 soc" in result.error


# ---------------------------------------------------------------- 先后规则


def test_refuses_when_result_already_present(tmp_path):
    """产物已在（人工先回灌）即拒收——两个产出方不可相互覆盖。"""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_fixtures(run_dir, tmp_path)
    existing = run_dir / "round-1" / "redeploy_result.json"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_text('{"producer": "handoff"}', encoding="utf-8")
    deps = ExecutorDeps(run_dir=run_dir)
    result = run_execute(deps)
    assert not result.ok
    assert "已在" in result.error and "handoff" in result.error
    assert json.loads(existing.read_text(encoding="utf-8"))["producer"] == "handoff"


def test_refuses_without_selected_candidate(tmp_path):
    """取不到唯一 selected 候选即拒收——来源判定事实缺了不猜。"""
    run_dir = tmp_path / "run"
    (run_dir / "round-1").mkdir(parents=True)
    (run_dir / "baseline").mkdir()
    deps = ExecutorDeps(run_dir=run_dir)
    result = run_execute(deps)
    assert not result.ok
    assert "selected" in result.error


def test_refuses_with_multiple_selected(tmp_path):
    """两个 selected 同样拒收——不取第一个凑数（一轮一个是归因侧的契约）。"""
    run_dir = tmp_path / "run"
    (run_dir / "round-1").mkdir(parents=True)
    (run_dir / "round-1" / "hotspots.json").write_text(
        json.dumps(
            {
                "candidates": [
                    {"op": "a", "source": "vllm", "dsl": "torch", "status": "selected"},
                    {"op": "b", "source": "vllm", "dsl": "torch", "status": "selected"},
                ]
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "baseline").mkdir()
    deps = ExecutorDeps(run_dir=run_dir)
    result = run_execute(deps)
    assert not result.ok
    assert "selected" in result.error


def test_refuses_when_tree_is_clean(tmp_path):
    """工作树干净即拒收——增量编译会判无改动，旧产物被误当新产物。"""
    clean = tmp_path / "clean"
    clean.mkdir()
    _git(clean, "init", "-q", "-b", "main")
    (clean / "kernel.py").write_text("x = 1\n", encoding="utf-8")
    _git(clean, "add", "-A")
    _git(clean, "commit", "-qm", "init")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_fixtures(run_dir, clean)
    deps = ExecutorDeps(run_dir=run_dir, scripts=make_scripts())
    result = run_execute(deps)
    assert not result.ok
    assert "没有任何改动" in result.error


# ---------------------------------------------------------------- manual / dry-run


def test_manual_builtin_class_writes_plan_but_no_result(tmp_path):
    """CANN 内置类只拼命令写日志，不写产物——人工路径经交接流程接手。"""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_fixtures(run_dir, tmp_path, source="cann", dsl="ascendc")
    deps = ExecutorDeps(run_dir=run_dir)
    result = run_execute(deps)
    assert result.ok
    assert result.metrics["manual_required"] is True
    assert result.metrics["redeploy_class"] == rd.CLASS_CANN_BUILTIN
    assert not (run_dir / "round-1" / "redeploy_result.json").exists()
    log = (run_dir / "round-1" / "redeploy.log").read_text(encoding="utf-8")
    assert "resolve_cann_version.py" in log and "build.sh" in log
    assert "人工" in log, "日志要说明交人工的原因，而不是静默少做"


def test_standalone_project_shape_refines_the_class(tmp_path):
    """source_path 的仓形态带 build.sh + op_host/ 时细分为独立工程。"""
    ops_root = tmp_path / "ops-bincount"
    (ops_root / "op_host").mkdir(parents=True)
    (ops_root / "build.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_fixtures(
        run_dir,
        tmp_path,
        source="cann",
        dsl="ascendc",
        source_path=str(ops_root / "op_host" / "bincount.cpp"),
    )
    deps = ExecutorDeps(run_dir=run_dir)
    result = run_execute(deps)
    assert result.ok
    assert result.metrics["redeploy_class"] == rd.CLASS_STANDALONE_ASCENDC
    assert result.metrics["manual_required"] is True


def test_dry_run_flag_skips_execution_for_auto_class(tmp_path):
    """显式 dry_run 对自动类同样只拼命令——排障用，不碰服务不写产物。"""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    write_fixtures(run_dir, repo, source="vllm-ascend", dsl="triton")
    service = FakeRedeployService(run_dir)
    deps = ExecutorDeps(
        run_dir=run_dir, scripts=make_scripts(), services=service, http_json=http_ok()
    )
    result = run_execute(deps, {"dry_run": True})
    assert result.ok
    assert result.metrics["dry_run"] is True
    assert result.metrics["manual_required"] is False
    assert service.start_count == 0, "dry-run 不得重启服务"
    assert not (run_dir / "round-1" / "redeploy_result.json").exists()
    log = (run_dir / "round-1" / "redeploy.log").read_text(encoding="utf-8")
    assert "check_triton_cache.py" in log


# ---------------------------------------------------------------- 自动执行 + 三层验证


def _auto_deps(
    tmp_path, repo, *, jit_markers="", healthy=True, http=None, scripts=None,
    service=None,
):
    """出：python 层自动回灌全套假依赖（服务可注入替换形态）。"""
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    write_fixtures(run_dir, repo)
    service = service or FakeRedeployService(
        run_dir, healthy=healthy, jit_markers=jit_markers
    )
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=scripts or make_scripts(),
        services=service,
        http_json=http or http_ok(),
    )
    return deps, service


def test_python_layer_end_to_end_writes_verified_result(tmp_path, repo):
    """python 层全链（口一 27B r002 redeploy-0025 实锤后的形态）：maps 层对
    纯 .py 结构性测不到，载荷照记 False＋note「不适用非未通过」，但合成键集
    按类别分派为两键（binary 进程新起＋冒烟无回退）——maps 不参与合取，
    effective_verified 仍为真，产物过同一把 schema 尺（尺也按 redeploy_class
    分派；没分派的话这份 maps=False 的产物会被自洽校验拒掉）。"""
    deps, service = _auto_deps(tmp_path, repo)
    result = run_execute(deps)
    assert result.ok, result.error
    assert service.start_count == 1
    payload = json.loads(
        (deps.run_dir / "round-1" / "redeploy_result.json").read_text(encoding="utf-8")
    )
    assert payload["applied"] is True
    assert payload["redeploy_class"] == rd.CLASS_PYTHON_LAYER
    assert payload["verify_form"] == "python_layer"
    assert payload["effective_verified"] is True
    assert payload["verification"] == {
        "binary_mtime_ok": True,
        "maps_path_ok": False,
        "no_jit_fallback": True,
    }
    assert payload["producer"] == "executor"
    assert payload["source"] == "vllm"
    assert payload["service_port"] == 8000
    assert "checkout" in payload["rollback_path"]
    log = (deps.run_dir / "round-1" / "redeploy.log").read_text(encoding="utf-8")
    assert "无 maps 证据面" in log, "不适用要写明原因，不能混进「测到没有」"

    # 同一性：执行器产出过消费侧同一把尺，而不是"自己说自己合规"
    from msagent.tuner_orchestrator.state.schema import validate_redeploy_result

    errors, _ = validate_redeploy_result(
        payload, path="round-1/redeploy_result.json", round_no=1
    )
    assert errors == []


def test_verification_failure_still_writes_honest_result(tmp_path, repo):
    """验证失败照写产物（applied=true, effective_verified=false）——写成任务
    失败会把"改动已合入但未验证"这个危险事实从产物里抹掉。

    python 层（口一后）maps 不参与合取，失败注入面换成 binary 层：服务重启
    前后进程号未变（read_pid 与 start 同号）＝改动八成没被加载。"""
    service = FakeRedeployService(tmp_path / "run")
    service.read_pid = lambda: 9999  # 与 start 返回的 handle 同号：进程未新起
    deps, _ = _auto_deps(tmp_path, repo, service=service)
    result = run_execute(deps)
    assert result.ok, "验证未过不是任务失败：RD-3 真 RD-5 假由谓词路由到 ROLLBACK"
    payload = json.loads(
        (deps.run_dir / "round-1" / "redeploy_result.json").read_text(encoding="utf-8")
    )
    assert payload["applied"] is True
    assert payload["effective_verified"] is False
    assert payload["verification"]["binary_mtime_ok"] is False
    assert result.metrics["effective_verified"] is False


def test_jit_fallback_marker_fails_the_third_layer(tmp_path, repo, monkeypatch):
    """重启窗口内出现 207000 即第三层不通过——改动没被加载、回退到了 JIT 兜底。"""
    monkeypatch.setattr(rd, "_maps_contains", lambda pid, subs: (True, "fake maps"))
    deps, _ = _auto_deps(tmp_path, repo, jit_markers="ERROR 207000 custom op fallback\n")
    result = run_execute(deps)
    assert result.ok
    payload = json.loads(
        (deps.run_dir / "round-1" / "redeploy_result.json").read_text(encoding="utf-8")
    )
    assert payload["verification"]["no_jit_fallback"] is False
    assert payload["effective_verified"] is False


def test_smoke_failure_fails_the_third_layer(tmp_path, repo, monkeypatch):
    """冒烟请求失败即第三层不通过——"没测到"与"测到没有"同样挡住。"""
    monkeypatch.setattr(rd, "_maps_contains", lambda pid, subs: (True, "fake maps"))

    def http_500(method, url, payload, timeout):
        if method == "GET":
            return 200, '{"data": [{"id": "demo-model"}]}'
        return 500, "boom"

    deps, _ = _auto_deps(tmp_path, repo, http=http_500)
    result = run_execute(deps)
    assert result.ok
    payload = json.loads(
        (deps.run_dir / "round-1" / "redeploy_result.json").read_text(encoding="utf-8")
    )
    assert payload["verification"]["no_jit_fallback"] is False


def test_unhealthy_restart_stops_and_reports_environment(tmp_path, repo):
    """重启后服务不健康即判环境失败并停服——不带病写产物。"""
    deps, service = _auto_deps(tmp_path, repo, healthy=False)
    result = run_execute(deps)
    assert not result.ok
    assert result.error_class == "environment"
    assert "未能就绪" in result.error
    assert service.stop_count == 1
    assert not (deps.run_dir / "round-1" / "redeploy_result.json").exists()


def test_triton_cache_clean_failure_aborts_before_restart(tmp_path, repo):
    """清缓存失败即止——不清缓存的重启测的还是旧实现。"""
    deps, service = _auto_deps(
        tmp_path, repo, scripts=make_scripts(cache_clean_ok=False)
    )
    # 夹具默认 vllm+torch（python 层），这里要 triton 类
    write_fixtures(deps.run_dir, repo, source="vllm-ascend", dsl="triton")
    result = run_execute(deps)
    assert not result.ok
    assert result.error_class == "environment"
    assert "缓存" in result.error
    assert service.start_count == 0, "清缓存失败不该走到重启"
    assert not (deps.run_dir / "round-1" / "redeploy_result.json").exists()


def test_csrc_build_failure_is_a_build_error(tmp_path, repo):
    """csrc 编译失败单列 build 类——换候选能救，与环境问题（交人工）分界。"""
    deps, _ = _auto_deps(tmp_path, repo, scripts=make_scripts(bash_ok=False))
    write_fixtures(deps.run_dir, repo, source="vllm-ascend", dsl="ascendc")
    result = run_execute(deps)
    assert not result.ok
    assert result.error_class == "build_failed"
    assert not (deps.run_dir / "round-1" / "redeploy_result.json").exists()


def test_triton_auto_path_passes_cache_clean_command(tmp_path, repo, monkeypatch):
    """triton 自动链真派清缓存命令（经 ScriptRunner 的 skill 通道）。"""
    monkeypatch.setattr(rd, "_maps_contains", lambda pid, subs: (True, "fake maps"))
    records: list[list[str]] = []
    deps, _ = _auto_deps(tmp_path, repo, scripts=make_scripts(records))
    write_fixtures(deps.run_dir, repo, source="vllm-ascend", dsl="triton")
    result = run_execute(deps)
    assert result.ok, result.error
    assert any(
        "check_triton_cache.py" in " ".join(cmd) and "--clean" in cmd for cmd in records
    )


def test_triton_python_form_dispatches_verification_like_python_layer(tmp_path, repo):
    """triton kernel 的载体是 .py（真机 1.95 round-4 REDEPLOY 三连熔断的判读
    根因，11-05 形态/类别解耦刀）：**部署步序仍按类别走**（清 JIT 缓存照做——
    旧缓存会挡重新编译），**生效证据面按形态走**——maps 对纯 .py True/False
    都不构成证据（17 裁 c1 同一条根）、JIT 缓存扫描按算子名过滤而缓存路径按
    kernel 函数名落盘，结构上都测不到；与 python_layer 同款两键合取，
    effective_verified 可为真，产物过同一把 schema 尺（尺按 verify_form 分派）。
    """
    deps, service = _auto_deps(tmp_path, repo)
    write_fixtures(deps.run_dir, repo, source="vllm-ascend", dsl="triton")
    result = run_execute(deps)
    assert result.ok, result.error
    assert service.start_count == 1
    payload = json.loads(
        (deps.run_dir / "round-1" / "redeploy_result.json").read_text(encoding="utf-8")
    )
    assert payload["redeploy_class"] == rd.CLASS_TRITON_KERNEL
    assert payload["verify_form"] == "python_layer"
    assert payload["effective_verified"] is True
    assert payload["verification"] == {
        "binary_mtime_ok": True,
        "maps_path_ok": False,
        "no_jit_fallback": True,
    }
    assert result.metrics["verify_form"] == "python_layer"
    log = (deps.run_dir / "round-1" / "redeploy.log").read_text(encoding="utf-8")
    assert "check_triton_cache.py" in log, "部署步序仍按类别：清 JIT 缓存照做"
    assert "JIT 缓存新条目扫描对该形态不适用" in log, (
        "不适用要写明原因，不能混进「测到没有」"
    )
    from msagent.tuner_orchestrator.state.schema import validate_redeploy_result

    errors, _ = validate_redeploy_result(
        payload, path="round-1/redeploy_result.json", round_no=1
    )
    assert errors == []


def test_triton_compiled_form_keeps_three_layer_evidence(tmp_path, repo, monkeypatch):
    """triton 形态树改动带编译产物（.py 之外还改了 .so）：形态判 compiled、
    证据面仍是三层——maps 与 JIT 缓存新条目扫描照旧参与合取。分派不是放水：
    有编译载体就有 maps 证据面。
    """
    (repo / "kernel.so").write_bytes(b"\x00\x01")
    _git(repo, "add", "kernel.so")
    _git(repo, "commit", "-qm", "so base", "--", "kernel.so")
    (repo / "kernel.so").write_bytes(b"\x00\x02")
    monkeypatch.setattr(rd, "_maps_contains", lambda pid, subs: (True, "fake maps"))
    monkeypatch.setattr(
        rd, "_fresh_files", lambda roots, op, ts: [Path("/cache/demo_kernel.cce")]
    )
    deps, _ = _auto_deps(tmp_path, repo)
    write_fixtures(deps.run_dir, repo, source="vllm-ascend", dsl="triton")
    result = run_execute(deps)
    assert result.ok, result.error
    payload = json.loads(
        (deps.run_dir / "round-1" / "redeploy_result.json").read_text(encoding="utf-8")
    )
    assert payload["redeploy_class"] == rd.CLASS_TRITON_KERNEL
    assert payload["verify_form"] == "compiled"
    assert payload["verification"]["maps_path_ok"] is True
    assert payload["effective_verified"] is True


def test_csrc_python_form_dispatches_verification_like_python_layer(tmp_path, repo):
    """csrc 类别×纯 .py 载体（真机 1.95 round-3 ConcatD 实锤、11-08 刀）：
    声明 dsl=ascendc 不锁载体——**部署步序仍按类别走**（build_aclnn 照做），
    **生效证据面按形态走**（两键合取、maps 层结构性不适用），声明不一致进
    note 交回执勘误。产物过同一把 schema 尺（尺按 verify_form 分派）。
    """
    deps, service = _auto_deps(tmp_path, repo)
    write_fixtures(deps.run_dir, repo, source="vllm-ascend", dsl="ascendc")
    result = run_execute(deps)
    assert result.ok, result.error
    assert service.start_count == 1
    payload = json.loads(
        (deps.run_dir / "round-1" / "redeploy_result.json").read_text(encoding="utf-8")
    )
    assert payload["redeploy_class"] == rd.CLASS_VLLM_ASCEND_CSRC
    assert payload["verify_form"] == "python_layer"
    assert payload["effective_verified"] is True
    assert payload["verification"] == {
        "binary_mtime_ok": True,
        "maps_path_ok": False,
        "no_jit_fallback": True,
    }
    assert result.metrics["verify_form"] == "python_layer"
    log = (deps.run_dir / "round-1" / "redeploy.log").read_text(encoding="utf-8")
    assert "声明 dsl=ascendc 与实际 .py 载体不一致" in log, (
        "声明与载体不一致要写明并指回执勘误，不能静默按声明验"
    )
    assert "后重启服务（实际改动纯 .py 无编译产物" in payload["rollback_path"], (
        "回退路径文案随形态走：纯 .py 载体不该指人去重编"
    )
    from msagent.tuner_orchestrator.state.schema import validate_redeploy_result

    errors, _ = validate_redeploy_result(
        payload, path="round-1/redeploy_result.json", round_no=1
    )
    assert errors == []


def test_csrc_compiled_form_keeps_three_layer_evidence(tmp_path, repo, monkeypatch):
    """csrc 树改动带真载体（csrc/ 域 .cc 源码，混 .py 改动同判）：形态判
    compiled、证据面仍是三层——maps 与仓内构建扫描照旧参与合取。分派不是
    放水：真 csrc 编辑的主路径不受本刀影响。
    """
    (repo / "csrc").mkdir()
    (repo / "csrc" / "op_host.cc").write_text(
        "int run() { return 1; }\n", encoding="utf-8"
    )
    _git(repo, "add", "csrc/op_host.cc")
    _git(repo, "commit", "-qm", "cc base", "--", "csrc/op_host.cc")
    (repo / "csrc" / "op_host.cc").write_text(
        "int run() { return 2; }\n", encoding="utf-8"
    )
    monkeypatch.setattr(rd, "_maps_contains", lambda pid, subs: (True, "fake maps"))
    monkeypatch.setattr(
        rd, "_fresh_files", lambda roots, op, ts: [Path("/repo/build/demo_kernel.so")]
    )
    deps, _ = _auto_deps(tmp_path, repo)
    write_fixtures(deps.run_dir, repo, source="vllm-ascend", dsl="ascendc")
    result = run_execute(deps)
    assert result.ok, result.error
    payload = json.loads(
        (deps.run_dir / "round-1" / "redeploy_result.json").read_text(encoding="utf-8")
    )
    assert payload["redeploy_class"] == rd.CLASS_VLLM_ASCEND_CSRC
    assert payload["verify_form"] == "compiled"
    assert payload["verification"]["maps_path_ok"] is True
    assert payload["effective_verified"] is True


def test_csrc_python_form_ignores_untracked_build_junk(tmp_path, repo):
    """untracked 的 .so 多为本地构建残渣（build/ 未被 .gitignore 时 git
    status 会列出）——不作 csrc 载体：纯 .py 编辑被残渣翻回 compiled 形态
    就复发了 ConcatD 病形，且与 rollback 面（只扫已跟踪改动）同 diff 异判。
    """
    (repo / "build").mkdir()
    (repo / "build" / "demo_kernel.so").write_bytes(b"\x00\x01")
    deps, _ = _auto_deps(tmp_path, repo)
    write_fixtures(deps.run_dir, repo, source="vllm-ascend", dsl="ascendc")
    result = run_execute(deps)
    assert result.ok, result.error
    payload = json.loads(
        (deps.run_dir / "round-1" / "redeploy_result.json").read_text(encoding="utf-8")
    )
    assert payload["verify_form"] == "python_layer"


def test_csrc_compiled_form_counts_untracked_new_source(tmp_path, repo, monkeypatch):
    """agent 新建的 csrc 源文件（untracked）是真载体——编译步会把它编进
    去，compiled 形态的三层证据面都要在（untracked 不全是残渣，源码面要认）。
    """
    (repo / "csrc").mkdir()
    (repo / "csrc" / "new_kernel.cc").write_text(
        "int k() { return 1; }\n", encoding="utf-8"
    )
    monkeypatch.setattr(rd, "_maps_contains", lambda pid, subs: (True, "fake maps"))
    monkeypatch.setattr(
        rd, "_fresh_files", lambda roots, op, ts: [Path("/repo/build/demo_kernel.so")]
    )
    deps, _ = _auto_deps(tmp_path, repo)
    write_fixtures(deps.run_dir, repo, source="vllm-ascend", dsl="ascendc")
    result = run_execute(deps)
    assert result.ok, result.error
    payload = json.loads(
        (deps.run_dir / "round-1" / "redeploy_result.json").read_text(encoding="utf-8")
    )
    assert payload["verify_form"] == "compiled"
    assert payload["effective_verified"] is True


# ---------------------------------------------------------------- 观测小件


def test_serve_log_window_requires_restart_marker(tmp_path):
    """无重启标记划不出窗口——旧日志的干净/肮脏都不能算到本次头上。"""
    log = tmp_path / "serve.log"
    log.write_text("old noise ERROR 207000\n", encoding="utf-8")
    assert rd._serve_log_since_restart(log) is None
    log.write_text(
        "old ERROR 207000\n=== start t1 ===\nclean run\n", encoding="utf-8"
    )
    assert "clean run" in rd._serve_log_since_restart(log)
    assert "old" not in rd._serve_log_since_restart(log)


def test_maps_contains_reports_unreachable_pid():
    """读不到 /proc/<pid>/maps 即不通过并说明——"没测到"不是"测到没有"。"""
    ok, note = rd._maps_contains(4_000_000, ["/opt/repo"])
    assert ok is False
    assert "读不到" in note


def test_fresh_files_filters_by_mtime_and_name(tmp_path):
    """只认回灌起点之后且路径含算子名的文件。"""
    root = tmp_path / "cache"
    root.mkdir()
    fresh_hit = root / "demo_kernel.cce"
    fresh_miss = root / "other.cce"
    fresh_hit.write_text("new", encoding="utf-8")
    fresh_miss.write_text("new", encoding="utf-8")
    stale = root / "old_demo_kernel.cce"
    stale.write_text("old", encoding="utf-8")
    import os as _os

    before = fresh_hit.stat().st_mtime - 120
    _os.utime(stale, (before, before))
    found = rd._fresh_files([root], "demo_kernel", fresh_hit.stat().st_mtime - 60)
    assert [p.name for p in found] == ["demo_kernel.cce"]


def test_fresh_files_scan_is_bounded(tmp_path, monkeypatch):
    """扫描有护栏上限：超限即停，该层如实记 False 而不是无限扫下去。"""
    root = tmp_path / "big"
    root.mkdir()
    for i in range(5):
        (root / f"f{i}.cce").write_text("x", encoding="utf-8")
    # 护栏常量随实现搬到 rebuild 模块（刀8：矩阵单一实现），补丁跟着打新家
    from msagent.tuner_orchestrator.executors import rebuild as rb

    monkeypatch.setattr(rb, "MAX_SCAN_ENTRIES", 2)
    found = rd._fresh_files([root], "f", 0)
    assert len(found) <= 2


def test_triton_cache_dirs_respect_env(tmp_path, monkeypatch):
    """TRITON_CACHE_DIR 环境变量优先——与 check_triton_cache.py 同一张表。"""
    custom = tmp_path / "custom-cache"
    custom.mkdir()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(custom))
    assert str(custom) in [str(d) for d in rd._triton_cache_dirs()]


# ---------------------------------------------------------------- 规划接线


def _plan_context(tmp_path, *, done=None, inputs=None, resolved=None):
    """出：REDEPLOY 的规划上下文（进度由 done 预置，与协调器测试同一手法）。"""
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir(exist_ok=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    seq = 0
    for kind, count in done or []:
        for _ in range(count):
            seq += 1
            task_id = f"r001-{kind}-{seq:04d}"
            store.insert_task(
                {
                    "task_id": task_id,
                    "kind": kind,
                    "phase": pm.REDEPLOY,
                    "round_no": 1,
                    "state": "queued",
                    "idempotency_key": task_id,
                }
            )
            store.update_task(task_id, state="succeeded")
    context = handlers.PlanContext(
        store,
        phase=pm.REDEPLOY,
        round_no=1,
        inputs=inputs or {},
        resolved=resolved if resolved is not None else RESOLVED,
    )
    return context, store


def test_redeploy_handler_dispatches_when_product_absent(tmp_path):
    """产物不在且未执行过 → 派 redeploy.execute，运行期事实取 resolved。"""
    context, store = _plan_context(
        tmp_path,
        inputs={"redeploy_result_present": False},
        resolved={**RESOLVED, "vllm_ascend_root": "/ws/vllm-ascend"},
    )
    try:
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["redeploy.execute"]
        params = tasks[0].params
        assert params["round_no"] == 1
        assert params["repo_dir"] == "/ws/vllm-ascend"
        assert params["serve_command"] == RESOLVED["serve_command"]
        assert params["soc"] == "a2"
        assert set(tasks[0].requires_resources) == {"service", "worktree"}
        assert set(tasks[0].side_effects) == {"service_lifecycle", "workspace_write"}
    finally:
        store.close()


def test_redeploy_handler_waits_when_product_present(tmp_path):
    """产物已在（无论谁写）→ 不派，交 RD 门禁判定。"""
    context, store = _plan_context(
        tmp_path, inputs={"redeploy_result_present": True}
    )
    try:
        assert handlers.plan_tasks(context) == []
    finally:
        store.close()


def test_redeploy_handler_stops_after_dry_run_success(tmp_path):
    """manual/dry-run 成功后不再重复派——反复派只会反复 dry-run。"""
    context, store = _plan_context(
        tmp_path,
        done=[("redeploy.execute", 1)],
        inputs={"redeploy_result_present": False},
    )
    try:
        assert handlers.plan_tasks(context) == []
    finally:
        store.close()


# ---------------------------------------------------------------- 协调器回路


def test_redeploy_executor_closes_the_loop_in_one_tick(tmp_path, repo, monkeypatch):
    """交接分支先派执行器：产物落盘后同一 tick 内吸收、判定、放行到整网复验。

    这条用例钉的是接线，不是执行器细节——每个环节的单测全绿而接线缺一处，
    整条路照样走不通。
    """
    monkeypatch.setattr(rd, "_maps_contains", lambda pid, subs: (True, "fake maps"))
    from msagent.tuner_orchestrator.coordinator import Coordinator

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir(exist_ok=True)
    dataset = tmp_path / "golden.jsonl"
    dataset.write_text('{"prompt": "hi"}\n', encoding="utf-8")
    service = FakeRedeployService(run_dir)
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=make_scripts(),
        services=service,
        http_post=lambda url, timeout: 200,
        http_json=http_ok(),
        service_probe=lambda port: True,
    )
    params = {
        "intent": {"mode": "full_loop", "goal": {"target_gain_pct": 5}},
        "intent_mode": "full_loop",
        "custom_dataset_path": str(dataset),
    }
    write_fixtures(run_dir, repo)  # vllm+torch → python 层自动回灌
    coordinator = Coordinator(run_dir, "tuner-demo", params=params, deps=deps)
    try:
        coordinator.machine.state.phase = pm.REDEPLOY
        outcome = coordinator.tick()
        assert outcome.tasks, "交接分支应先派执行器而不是直接交接"
        assert outcome.transition == f"{pm.REDEPLOY} → {pm.E2E_VALIDATE}"
        assert (run_dir / "round-1" / "redeploy_result.json").is_file()
        assert (run_dir / "state" / "effective_state.json").is_file()
    finally:
        coordinator.close()


def test_redeploy_executor_failure_falls_back_to_handoff(tmp_path, monkeypatch):
    """执行器走不通（缺判定事实）时滑落回交接路径——AI 会话仍是合法兜底。"""
    monkeypatch.setattr(rd, "_maps_contains", lambda pid, subs: (True, "fake maps"))
    from msagent.tuner_orchestrator.coordinator import Coordinator

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir(exist_ok=True)
    (run_dir / "round-1").mkdir(parents=True)  # 没有 hotspots.json：缺 selected
    (run_dir / "baseline").mkdir()
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=make_scripts(),
        services=FakeRedeployService(run_dir),
        http_post=lambda url, timeout: 200,
        service_probe=lambda port: True,
    )
    coordinator = Coordinator(
        run_dir,
        "tuner-demo",
        params={"intent": {"mode": "full_loop"}, "intent_mode": "full_loop"},
        deps=deps,
    )
    try:
        coordinator.machine.state.phase = pm.REDEPLOY
        outcome = coordinator.tick()
        assert outcome.tasks, "执行器先试过（其失败已入账）"
        assert outcome.stop_reason == "handoff"
        assert "redeploy_result.json" in outcome.detail
    finally:
        coordinator.close()
