"""观测真机的实际状态，供生效态对账。

**这是批次 3 补的那个缺口。** ``state/effective.py::compare()`` 早就把四组指纹的
逐组比对与三值判定（一致 / 可重建 / 无法判定）写完了，还有单测——**但没有任何代码
去采集它的第二个参数**。它注释里写着"由 Reconciler 采集"，而 Reconciler 的规则表里
没有这一条；唯一的调用点是 ``rollback.execute`` 的可选 ``probe`` 参数，而生产代码里
没人传过它。于是：

* 账本（``state/effective_state.json``）记着"现在应该是哪一份"，而没人去量实际是哪一份
* 回退执行完之后不校验回退是否生效，还在指标里写"跳过"

这是今天第三个同形的缺陷（前两个是产物 hash 校验、DECIDE 的判定路由）：**函数写好了、
有单测、生产路径上一个调用点都没有。**

四组指纹各自怎么量：

=================  ==========================================================
代码态             ``git rev-parse HEAD`` + ``git diff`` 的摘要
服务态             本 run 的 ``serve.pid`` 与服务登记里的端口
二进制态           对账本记过的每个路径算 sha256（顺带记 mtime 供排查）
度量口径           基线 ``bench_lock`` 的指纹
=================  ==========================================================

**半应用 patch 的检测用一个共享的标记路径。** 应用 diff 的那一步（批次 4 的
``executors/patch.py``）在开始前落标记、完成后删除；观测侧看到标记还在就报
``patch_half_applied``。标记路径在本模块定义一次，两侧都从这里取——今天刚因为
"转录器读 ``port`` 而契约写 ``service_port``"交过一次学费，不再让两处各写一个名字。

**量不到的一律留 None，不填默认值。** ``compare()`` 对 None 的处置是"该项不比"，
而填一个默认值会让"没量到"变成"量到了且不符"或"量到了且一致"——前者误报，后者更糟。
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.state.artifacts import sha256_of
from msagent.tuner_orchestrator.state.effective import EffectiveState, fingerprint_dict

__all__ = [
    "PATCH_APPLY_MARKER",
    "observe",
    "patch_half_applied",
]

# 应用 diff 期间的在途标记（相对 run 目录）。**产出方与消费方共用这一个常量**：
# 批次 4 的 patch 执行器在开始应用前落它、成功或回滚后删它；本模块据它是否存在
# 判"半应用"。
PATCH_APPLY_MARKER = "state/patch_apply.inprogress"

_GIT_TIMEOUT_SEC = 20


def observe(
    run_dir: Path,
    *,
    repo_dir: str | Path | None = None,
    recorded: EffectiveState | None = None,
    bench_lock: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """量一遍真机的实际状态。

    入：``run_dir`` run 目录；``repo_dir`` 代码仓目录（给 None 则代码态留空，
    由 ``compare`` 当作"该项不比"）；``recorded`` 账本（**只用来确定要量哪些二进制**
    ——账本没记过的文件我们不知道它该是什么，量了也无从比对）；``bench_lock`` 基线
    锁定的压测口径。
    出：``compare()`` 期望形状的字典。

    **不抛异常**：观测是诊断，它自己失败不该中断 tick。任何一项量不到就留 None。
    """
    actual: dict[str, Any] = {
        "commit": None,
        "diff_sha256": None,
        "diff_sha256_raw": None,
        "service_pid": None,
        "port": None,
        "binary": [],
        "bench_lock_sha256": None,
        "patch_half_applied": patch_half_applied(run_dir),
    }

    if repo_dir:
        actual["commit"] = _git_output(repo_dir, ["rev-parse", "HEAD"])
        diff = _git_output(repo_dir, ["diff"], allow_empty=True)
        if diff is not None:
            # 空 diff 也要给出摘要而不是 None：**"工作树是干净的"是一个观测结果**，
            # 而 None 表示"没量到"。两者在 compare 里的处置不同。
            actual["diff_sha256"] = fingerprint_dict({"diff": diff})
            # 两种写账人两种口径（10-31 1.95 实锤）：执行器与 observe 自身记
            # fingerprint_dict 包装口径，AI 会话交接天然给 diff 文件原样 sha256sum。
            # 都算都带，compare 侧任一吻合即一致——两种口径都是对全部内容的等强度
            # 承诺，容双口径不弱化漂移检测，只消除写账人差异造成的假阳性。
            actual["diff_sha256_raw"] = hashlib.sha256(
                diff.encode("utf-8")
            ).hexdigest()

    pid, port = _service_identity(run_dir)
    actual["service_pid"] = pid
    actual["port"] = port

    if recorded is not None:
        actual["binary"] = _binary_digests(recorded)

    if bench_lock is not None:
        # **``{}`` 与 ``None`` 不是一回事**：前者是"量到了，当前没有锁定口径"，
        # 后者是"没量"。账本里空口径记的也是 ``fingerprint_dict({})`` 这个非空摘要，
        # 故此处对空字典同样算摘要——写成 ``if bench_lock:`` 会让空口径的账本永远
        # 对不上（期望一个摘要、实际 None），把一个正常状态报成不符。
        actual["bench_lock_sha256"] = fingerprint_dict(bench_lock)

    return actual


def patch_half_applied(run_dir: Path) -> bool:
    """入：``run_dir`` run 目录。出：是否有一次 patch 应用处于在途状态。

    判据是标记文件还在。它由应用方在开始前落、在成功或回滚后删，故"还在"等于
    "上一次应用没走完"——这是最危险的情形，因为此时代码态是未知的，而不是错的。
    """
    try:
        return (Path(run_dir) / PATCH_APPLY_MARKER).is_file()
    except OSError:
        return False


def _git_output(
    repo_dir: str | Path, args: list[str], *, allow_empty: bool = False
) -> str | None:
    """入：``repo_dir`` 仓目录、``args`` git 子命令、``allow_empty`` 空输出是否算成功。
    出：标准输出（去尾部空白）；失败或（不允许空时）空输出为 None。
    """
    try:
        completed = subprocess.run(  # noqa: S603 - 固定的只读 git 查询
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    out = (completed.stdout or "").strip()
    return out if (out or allow_empty) else None


def _service_identity(run_dir: Path) -> tuple[int | None, int | None]:
    """入：``run_dir`` run 目录。出：``(服务进程号, 端口)``，量不到的为 None。

    只读本 run 自己落的 PID 文件与服务登记——禁止按 argv 模式匹配去找服务进程
    （控制面自身的命令行里就带 vllm 字样，那样会把自己认成服务）。
    """
    import json

    pid: int | None = None
    port: int | None = None
    try:
        pid = int((Path(run_dir) / "baseline" / "serve.pid").read_text("utf-8").strip())
    except (OSError, ValueError):
        pid = None
    try:
        lease = json.loads(
            (Path(run_dir) / "baseline" / "service_lease.json").read_text("utf-8")
        )
        value = lease.get("port") if isinstance(lease, dict) else None
        port = int(value) if isinstance(value, (int, float)) else None
    except (OSError, ValueError, TypeError):
        port = None
    return (pid if pid and pid > 0 else None), port


def _binary_digests(recorded: EffectiveState) -> list[dict[str, Any]]:
    """入：``recorded`` 账本。出：账本记过的每个二进制的实际摘要。

    **只量账本记过的路径。** 账本没记过的文件我们不知道它该是什么，量了也无从比对；
    而"去扫一遍整个目录"会把无关文件的变化报成不符。

    文件不存在时该项摘要留 None——``compare`` 会因与记录不等而判不符，这正确：
    记过的二进制不见了，确实是现场变了。
    """
    digests: list[dict[str, Any]] = []
    for item in recorded.binary or []:
        path = str((item or {}).get("path") or "")
        if not path:
            continue
        target = Path(path)
        entry: dict[str, Any] = {"path": path, "sha256": None, "mtime": None}
        try:
            if target.is_file():
                entry["sha256"] = sha256_of(target)
                entry["mtime"] = target.stat().st_mtime
        except OSError:
            pass
        digests.append(entry)
    return digests
