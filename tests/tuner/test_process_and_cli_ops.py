"""detached 进程管理、CLI 人面操作与 facade 退役哨兵的契约测试。

SB1-5 后本文件的宪章三块：①``process.py`` 的 spawn/探活/停机（**真子进程**
——经 ``python -m tuner.bootstrap.app`` 自举真实 CLI，子进程自举路径
与日志重定向只有真跑才验得出；facade 退役后 ``spawn_detached`` 现役无生产
调用方，测试就是它的活契约，候未来 CLI ``--detach`` 形态收编）；②CLI 人面
操作——approve 落审批、pause/stop 停机闸、code-id 探针范围；③facade 退役
哨兵——三件工具（tuner_run/tuner_status/tuner_approve）摘注册留档
（``tools/internal/tuner.py`` 零导入者）、Tuner.yml 与两代前台说明物理
删除，「无暗消费面」的收口验收条作为测试钉死。

facade 工具面的契约测试（参数→旗标组装、status 视图键、factory
``impl:tuner:*`` 装配）随注册面一并退役：被测物已不在注册面里，测试钉一
个不存在的装配只会长绿成噪音；三件的组装逻辑原文留在 tools/internal/
tuner.py 留档。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tuner import process
from tuner.state.store import StateStore

from test_cli import dispatch, seed_run

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
_DEFAULT_CONFIGS = _REPO_ROOT / "resources" / "configs" / "default"


def _spawn_and_wait(argv: list[str], run_dir: Path, timeout: float = 30.0) -> str:
    """出：spawn 真子进程跑完后的日志内容（超时即断言失败）。"""
    info = process.spawn_detached(argv, run_dir=run_dir)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not process.run_process_alive(run_dir):
            break
        time.sleep(0.2)
    else:
        process.terminate_run(run_dir)
        pytest.fail(f"子进程 {timeout}s 未退出：argv={argv}")
    return info.log_path.read_text(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------- process.py


def test_spawn_runs_real_cli_and_logs_output(tmp_path: Path):
    """spawn 经 ``python -m`` 自举真实 CLI：子进程退出、输出进 run 目录日志。

    code-id 是最快的只读子命令——它真跑通就证明自举路径（同一解释器、同一
    份安装、模块带 ``__main__`` 守卫）与日志重定向都成立。
    """
    run_dir = tmp_path / "r"
    log = _spawn_and_wait(["tuner", "code-id"], run_dir)
    assert "tuner_orchestrator" in log or "code" in log.lower()


def test_module_entry_point_serves_installed_environments(tmp_path: Path):
    """``python -m tuner …``＝安装态环境的正式入口（run.py 是裸检出引导器，
    不进 wheel——装好的环境此前没有文档化入口）。判据走行为：从仓库外
    cwd 起 code-id 子命令，退出码 0 且 stdout 可解析为含 code_id 的 JSON。"""
    proc = subprocess.run(
        [sys.executable, "-m", "tuner", "code-id", "--json"],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["code_id"]


def test_cli_errors_survive_a_non_utf8_console(tmp_path: Path):
    """GBK 控制台（Windows 中文缺省）下错误消息与退出码都不能丢。

    真机实测的坑：``print_error`` 的 ``❌`` 前缀编不进 GBK → strict 模式抛
    UnicodeEncodeError → 被 ``cli()`` 的兜底 except 吞成退出码 1：人看不到
    错因，外部脚本把「参数错误（2）」读成「运行失败（1）」。判据走真子进程
    （PYTHONIOENCODING=gbk 复刻该终端）：退出码仍是契约的 2，且中文错因在场。
    """
    env = {**os.environ, "PYTHONIOENCODING": "gbk"}
    proc = subprocess.run(
        [sys.executable, "-m", "tuner"],  # 动词缺席＝用法错误
        capture_output=True,
        cwd=str(tmp_path),
        env=env,
    )
    assert proc.returncode == 2, proc.stderr
    text = (proc.stdout + proc.stderr).decode("gbk", errors="replace")
    assert "请指定子命令" in text


def test_detached_new_run_child_really_enters_the_coordinator(tmp_path: Path):
    """真子进程腿：新建 ``--detach`` run 的子进程必须真进协调器。

    真机 115 实锤的坑：父侧为起子进程先建目录＋装监控壳（目录由此非空），
    子进程若重判「新建」的空目录门就当场拒跑——新建 detach run 100% 必炸，
    且父侧已打印「已转投后台 pid=…」，看着像成功。本腿让子进程**真跑**
    （夹具假替 spawn_detached 看不见这个坑，那正是它长期藏住的原因）：
    判据＝控制态库落地（证明进了 Coordinator）且日志无「目录已非空」。
    """
    run_dir = tmp_path / "tuner-detach-child"
    run_dir.mkdir()
    # 复刻父侧动作：装监控壳把目录弄「脏」（这是坑的前提）
    (run_dir / ".claude" / "skills" / "tuner").mkdir(parents=True)
    (run_dir / ".claude" / "skills" / "tuner" / "SKILL.md").write_text(
        "fixture", encoding="utf-8"
    )
    log = _spawn_and_wait(
        [
            "tuner", "run", "--model", "Qwen-fixture",
            "--run-dir", str(run_dir.resolve()),
            "--detached-child", "--max-ticks", "1", "--dry-run",
        ],
        run_dir,
        timeout=90.0,
    )
    assert "run 目录已非空" not in log, log[-2000:]
    assert (run_dir / "state" / "coordinator.db").is_file(), (
        f"子进程没进协调器（控制态库缺席）；日志尾：{log[-2000:]}"
    )


def test_detached_new_run_without_the_child_flag_still_guards_a_dirty_dir(
    tmp_path: Path,
):
    """负向腿：没有续体标记时空目录门照旧生效——「脏目录当新建跑」仍被拒，
    修法只给 detach 续体开门，不是把门拆了。

    判据取**控制态库是否落地**而非日志文案：拒文走渲染层，文案与编码随
    平台漂（Windows 上重定向 stdout 曾把中文拒文整条吞掉、日志零字节），
    而「有没有进协调器」是平台中立的行为事实。
    """
    run_dir = tmp_path / "tuner-dirty"
    run_dir.mkdir()
    (run_dir / "leftover.txt").write_text("x", encoding="utf-8")
    _spawn_and_wait(
        [
            "tuner", "run", "--model", "Qwen-fixture",
            "--run-dir", str(run_dir.resolve()), "--dry-run",
        ],
        run_dir,
        timeout=90.0,
    )
    assert not (run_dir / "state" / "coordinator.db").exists(), (
        "空目录门没拦住：脏目录被当新建 run 跑进了协调器"
    )


def test_detached_child_log_is_never_silently_empty(tmp_path: Path):
    """日志编码腿：子进程的拒文必须真落进 run.log。

    Windows 实测：stdout 重定向到 UTF-8 日志时，子进程按控制台代码页编码
    ❌ 与中文会抛编码异常并被渲染层吞掉，run.log 落成零字节——父侧已报
    「已转投后台」，操作者只剩一个退出码可看。spawn 侧钉 PYTHONIOENCODING
    即封住这条。
    """
    run_dir = tmp_path / "tuner-logenc"
    run_dir.mkdir()
    (run_dir / "leftover.txt").write_text("x", encoding="utf-8")
    log = _spawn_and_wait(
        [
            "tuner", "run", "--model", "Qwen-fixture",
            "--run-dir", str(run_dir.resolve()), "--dry-run",
        ],
        run_dir,
        timeout=90.0,
    )
    assert log.strip(), "run.log 零字节——拒文被编码层吞了"
    # 片段判而非整句判：渲染层按宽度折行（实测会在「run 」与「目录已非空」
    # 之间插换行），整句断言是在钉渲染宽度而不是钉行为
    assert "目录已非空" in log, log[-2000:]


def test_spawn_records_pid_and_metadata(tmp_path: Path):
    """spawn 落 ``run.pid`` 与 ``run.proc.json``：元数据与返回值一致，复盘有账。"""
    run_dir = tmp_path / "r"
    info = process.spawn_detached(["tuner", "code-id"], run_dir=run_dir)
    assert int((run_dir / "run.pid").read_text(encoding="utf-8").strip()) == info.pid
    meta = json.loads((run_dir / "run.proc.json").read_text(encoding="utf-8"))
    assert meta["pid"] == info.pid
    assert meta["argv"] == ["tuner", "code-id"]
    assert meta["started_at"]
    process.terminate_run(run_dir)  # 清场：不让子进程跨用例存活


def test_spawn_alive_then_exited(tmp_path: Path):
    """探活的两态：进程在跑为 True，退出后为 False（正常结束也是"不在了"）。"""
    run_dir = tmp_path / "r"
    sleeper = subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        (run_dir / "logs").mkdir(parents=True)
        (run_dir / "run.pid").write_text(f"{sleeper.pid}\n", encoding="utf-8")
        assert process.run_process_alive(run_dir) is True
        sleeper.terminate()
        sleeper.wait(timeout=10)
        assert process.run_process_alive(run_dir) is False
    finally:
        if sleeper.poll() is None:  # pragma: no cover - 清场兜底
            sleeper.kill()


def test_terminate_run_stops_a_live_process(tmp_path: Path):
    """停机闸对非子进程也有效：detached 进程没有可继承终端，这是唯一停止路。"""
    run_dir = tmp_path / "r"
    sleeper = subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "run.pid").write_text(f"{sleeper.pid}\n", encoding="utf-8")
    try:
        assert process.run_process_alive(run_dir) is True
        assert process.terminate_run(run_dir) is True
        assert process.run_process_alive(run_dir) is False
    finally:
        if sleeper.poll() is None:  # pragma: no cover - 清场兜底
            sleeper.kill()


# ---------------------------------------------------------------- facade 退役哨兵


def test_facade_tools_have_no_living_consumers():
    """无暗消费面（SB1-5 收口验收条）：三件工具的注册面已全数摘除。

    留档模块 tools/internal/tuner.py 之外，src 里不允许有任何一行再引用
    它的导入路径或 TUNER_FACADE 常量——复活必有 import，import 必被这里抓
    （工具名以纯文字出现在历史注释/文档串里不算消费；消费必有 import）。
    """
    archive = _SRC_ROOT / "msagent" / "tools" / "internal" / "tuner.py"
    banned = ("tools.internal.tuner", "tools.internal import tuner", "TUNER_FACADE")
    checked = 0
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts or path == archive:
            continue
        checked += 1
        text = path.read_text(encoding="utf-8")
        for needle in banned:
            assert needle not in text, f"{path} 还在引用 {needle}——facade 退役被绕过"
    assert checked > 0, "src 扫描面为空——哨兵失明，检查 _SRC_ROOT"


def test_facade_config_and_prompts_are_gone():
    """Tuner.yml 与两代前台说明（Tuner.md / TunerController.md）物理删除。

    facade 的配置与说明没有任何别的检查面会抓漂移——单一事实源靠删除兜
    底，谁想复活谁先红在这里。
    """
    assert not (_DEFAULT_CONFIGS / "agents" / "Tuner.yml").exists()
    assert not (_DEFAULT_CONFIGS / "prompts" / "agents" / "Tuner.md").exists()
    assert not (_DEFAULT_CONFIGS / "prompts" / "agents" / "TunerController.md").exists()


# ---------------------------------------------------------------- code-id 探针


def test_code_id_expect_reaches_the_whole_installed_package():
    """``code-id --expect`` 探整个装好的 msagent 包，不只 ``tuner_orchestrator`` 子包。

    探照灯曾只照子包：工具瘦身把 facade 标记放进 ``tools/internal`` 与
    ``agents`` 下，它们假阴性——字符串装进包里、探针报 FAIL，验证方只能
    grep 手工补验（真机首装验出）。此测试拿子包外的真实标记钉住：探针
    范围与 code_id 身份同覆盖。标记现住在 cli/bootstrap/legacy.py 的
    CODE_ID_CANARY_MARKER（原址退役档 tools/internal 已随工作台删除）。
    """
    assert dispatch(["tuner", "code-id", "--expect", "CODE_ID_CANARY_MARKER"]) == 0


# ---------------------------------------------------------------- CLI pause / stop


def _sleeper() -> subprocess.Popen:
    """出：一个睡 30s 的子进程（run 持有进程的替身）。"""
    return subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def test_cli_pause_reports_honestly_without_a_live_process(tmp_path: Path, capsys):
    """没有在跑的 run 进程：退出码 1、报上次的停止原因，不落请求文件。

    暂停请求给的是活进程；已停的 run 落一个没人消费的请求，只会绊住
    下一次 resume。
    """
    run_dir = seed_run(tmp_path)
    store = StateStore(run_dir, run_dir.name)
    store.update_run(stop_reason="handoff")
    store.close()

    assert dispatch(["tuner", "pause", str(run_dir)]) == 1
    captured = capsys.readouterr()
    assert "没有在跑的 run 进程" in captured.out + captured.err
    assert "handoff" in captured.out + captured.err
    assert not (run_dir / "state" / "pause.request").exists()


def test_cli_pause_writes_the_request_for_a_live_process(tmp_path: Path, capsys):
    """活进程：落归属该 pid 的请求文件，输出说清生效时机与续跑入口。"""
    run_dir = seed_run(tmp_path)
    sleeper = _sleeper()
    try:
        (run_dir / "run.pid").write_text(f"{sleeper.pid}\n", encoding="utf-8")
        assert dispatch(["tuner", "pause", str(run_dir)]) == 0
        captured = capsys.readouterr()
        assert "已请求暂停" in captured.out + captured.err
        assert "tick" in captured.out + captured.err  # 生效时机说清是边界不是立即
        data = json.loads(
            (run_dir / "state" / "pause.request").read_text(encoding="utf-8")
        )
        assert data["pid"] == sleeper.pid
    finally:
        if sleeper.poll() is None:  # pragma: no cover - 清场兜底
            sleeper.kill()


def test_cli_stop_terminates_a_live_process(tmp_path: Path, capsys):
    """``stop`` 是硬停机闸：进程终止、退出码 0，善后口径如实说（不假装优雅）。"""
    run_dir = seed_run(tmp_path)
    sleeper = _sleeper()
    try:
        (run_dir / "run.pid").write_text(f"{sleeper.pid}\n", encoding="utf-8")
        assert process.run_process_alive(run_dir) is True
        assert dispatch(["tuner", "stop", str(run_dir)]) == 0
        assert process.run_process_alive(run_dir) is False
        captured = capsys.readouterr()
        assert "善后" in captured.out + captured.err
        assert "resume" in captured.out + captured.err
    finally:
        if sleeper.poll() is None:  # pragma: no cover - 清场兜底
            sleeper.kill()


def test_cli_stop_reports_without_a_live_process(tmp_path: Path, capsys):
    """没有在跑的进程：退出码 1——与 pause 同款诚实，不给错觉。"""
    run_dir = seed_run(tmp_path)
    assert dispatch(["tuner", "stop", str(run_dir)]) == 1
    captured = capsys.readouterr()
    assert "没有在跑的 run 进程" in captured.out + captured.err
