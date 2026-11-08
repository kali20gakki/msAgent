"""回灌的执行器（REDEPLOY 阶段）——批次 5：五类来源矩阵 + 三层生效验证。

**写侧替换，不是新契约。** 本执行器写的 ``round-N/redeploy_result.json`` 与 AI
回传是同一文件、同一 schema、同一批消费方（RD 门禁的冻结、``_absorb_handoff``
的转录、``validate_redeploy_result`` 的校验）——消费侧读的始终是那份文件，不
关心谁写的，人工回灌依旧是合法路径（双轨）。开工前扫描的五条结论落在本模块：

一、**双产出方要先后规则，不能"谁后写谁算"。** 执行器动笔之前若文件已在
（人工先回灌），拒绝执行并报告冲突，由人工裁决哪个成立——静默覆盖任何一方
都会让另一方的判断凭空消失。产物带 ``producer`` 字段（``executor`` /
``handoff``），事后可查这份结论出自哪条通道。

二、**三层的每一层都有独立于"执行器说了算"的观测。** 写的人与判的人合一后，
"三项全真才允许 effective_verified=true" 那条校验对执行器产出退化为恒真——故
验收落点在观测本身：``binary_mtime_ok`` 扫真实 mtime、``maps_path_ok`` 读
``/proc/<pid>/maps``、``no_jit_fallback`` 发一次冒烟请求再查 serve.log。执行器
只是把观测拼成结论，不是结论的来源。**观测不到即不通过**（与 ``_service_stable``
"缺指标判不稳定"同一条纪律）：三层是 AND，"没测到"与"测到没有"必须同样挡住。

三、**验证失败照写产物，不藏进任务错误。** ``applied=true`` 而
``effective_verified=false`` 时照常落盘——RD-3 真 RD-5 假，阶段会走 ROLLBACK，
那正是"验证没过就回退"的正确处置；写成任务失败反而把"改动已合入但未验证"
这个危险的事实从产物里抹掉了。

四、**五类来源的判定事实来自归因侧**（hotspots.json 里 selected 候选的
``source``/``dsl``），缺这个事实时不猜——报"无法判定来源类别"交人工，与 soc
取不到时的处置同一条纪律。

五、**两类只 dry-run。** 独立 AscendC 工程与 CANN 内置是全矩阵里最重的两条
路径（克仓、编译、可能改全局 ``opp/vendors``），自动执行的收益远小于把环境
弄脏的代价——执行器为它们拼好命令写进 redeploy.log 后即交人工，按
ascend-op-rebuild 的流程回灌并回传产物。这是分配风险，不是能力缺失。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.executors.base import (
    ERROR_BUILD,
    ERROR_CONTRACT,
    ERROR_ENVIRONMENT,
    ExecutorDeps,
    artifact,
    failed,
    succeeded,
    torch_npu_candidates,
    probe_torch_npu,
)
from msagent.tuner_orchestrator.tasks.model import RunnerContext, TaskResult

# 五类来源、自动/manual 分档、soc→arch 映射与命令矩阵自刀8起抽到 rebuild 模块
# ——预量重建环（测量前编译进栈）与本模块（REDEPLOY 回灌）是同一张矩阵的两张
# 脸，实现只留一份。此处 re-export 保住既有 ``rd.CLASS_*`` 等引用面（测试与
# rollback 按此名取）。
from msagent.tuner_orchestrator.executors.rebuild import (
    AUTO_CLASSES,
    CLASS_CANN_BUILTIN,
    CLASS_PYTHON_LAYER,
    CLASS_STANDALONE_ASCENDC,
    CLASS_TRITON_KERNEL,
    CLASS_VLLM_ASCEND_CSRC,
    MANUAL_CLASSES,
    SOC_FAMILY,
)
from msagent.tuner_orchestrator.executors.rebuild import (
    build_aclnn_argv,
    build_ops_pkg_argv,
    fresh_files as _fresh_files,
    jit_clean_argv,
)

__all__ = [
    "AUTO_CLASSES",
    "CLASS_CANN_BUILTIN",
    "CLASS_PYTHON_LAYER",
    "CLASS_STANDALONE_ASCENDC",
    "CLASS_TRITON_KERNEL",
    "CLASS_VLLM_ASCEND_CSRC",
    "MANUAL_CLASSES",
    "classify",
    "execute",
    "plan_steps",
    "register",
    "smoke_check",
]

# 五类回灌来源与 soc→arch 映射的定义在 rebuild 模块（见上方 import 处的说明）；
# 分档语义不变：自动执行的类里 manual 两类只 dry-run（见模块 docstring 第五条）。

# serve.log 里 JIT 回退的错误标记（三层验证的第三层查的就是它们）。重启后的
# 首轮请求出现任意一个，都说明新算子没被加载、回退到了 JIT 兜底——改动没生效。
JIT_FALLBACK_MARKERS = ("207000", "Custom hand fail")

# 服务重启的默认等待上限（模型加载通常需数分钟；与 rollback 同款缺省）
_HEALTH_TIMEOUT_SEC = 900.0

# 冒烟请求的上限：清缓存后的首轮请求会触发 JIT 编译，比常规请求慢得多
_SMOKE_TIMEOUT_SEC = 300.0

# csrc 链源码后缀（AscendC/C++ 域）——形态分派 csrc 支的载体事实的源码面。
# 编译产物面不在此列（判据与理由见 _csrc_carrier docstring）
_CSRC_SOURCE_SUFFIXES = (".cc", ".cpp", ".cxx", ".c", ".h", ".hpp", ".cu", ".cuh")


def _csrc_carrier(name: str) -> bool:
    """出：改动名是否落在 csrc 链的源码面（csrc/ 路径域或 C++ 源后缀）。

    编译产物后缀（.so/.o…）不在此判：untracked 的产物多为本地构建残渣
    （build/ 未被 .gitignore 时 git status 会列出），当载体会把纯 .py 编辑
    误判回 compiled 形态、与 rollback 面（只扫已跟踪改动）同 diff 异判；
    已跟踪改动里的产物后缀在 execute 里就地并入（那才是 diff 真带编译
    产物——triton 提交缓存件同款形态）。
    """
    norm = str(name).replace("\\", "/")
    suffix = Path(norm).suffix.lower()
    return (
        norm.startswith("csrc/")
        or "/csrc/" in norm
        or suffix in _CSRC_SOURCE_SUFFIXES
    )


def classify(source: Any, dsl: Any) -> tuple[str, str]:
    """按 selected 候选的 source/dsl 定回灌类别。

    入：``source``（vllm-ascend | vllm | cann）、``dsl``（ascendc | triton | torch）。
    出：``(类别, 说明)``；判不出时类别为空串、说明给出原因，由调用方拦下交人工。

    两字段语义不同，矩阵按各自己的语义排：

    * ``dsl`` 是**改面工具链承诺**（proposal 选中执行器的字段语义：选中即承诺
      用哪条工具链改，编译与回灌路径都据它走），决定回灌走哪条链路——部署步
      序按它走、验证形态不按它走（真机 ConcatD 实锤：声明 ascendc×实际纯 .py
      改动，证据面按树面载体分派，见 execute 的 python_form 与 _csrc_carrier）；
    * ``source`` 是**算子定义所在**（归因事实），决定编译目标与授权面，但不
      锁死改面方言——CANN 算子库里的算子同样可以有 torch/triton 层的改法
      （真机 1.95 round-6 Cast 工件即 source=cann×dsl=torch 且带 source_path：
      归因钉在 CANN、改面走 torch 层重启即生效，照旧矩阵会把这个合法形态
      当字段写错拒掉）。

    组合不合法不猜——与 soc 取不到时的处置同一条纪律。vllm×ascendc 的拒绝
    保留：vllm 主仓没有 AscendC 域，那是两个字段真矛盾，不是语义重排能解的。
    """
    src = str(source or "").strip()
    dialect = str(dsl or "").strip()
    if not src or not dialect:
        return "", (
            f"候选缺 source/dsl 判定事实（source={source!r}, dsl={dsl!r}）——"
            "无法判定来源类别，回灌路径不能猜。请核对 hotspots.json 里 selected "
            "候选的两项字段"
        )
    if dialect not in ("ascendc", "triton", "torch"):
        return "", f"不认识的 dsl={dialect!r}——词表外不猜"
    if src == "cann":
        if dialect == "ascendc":
            # 独立工程与内置算子的 build 命令同型（build.sh --pkg），差别在仓的形态；
            # 细分在 execute 里按 source_path 的实测形态做，这里先给出大类
            return CLASS_CANN_BUILTIN, "CANN 算子库（ops-*）链路"
        if dialect == "torch":
            return (
                CLASS_PYTHON_LAYER,
                "CANN 算子的 Python 层改动（dsl=torch：改面走 torch 工具链）："
                "纯 .py 改动无编译产物，重启服务即生效",
            )
        return (
            CLASS_TRITON_KERNEL,
            "CANN 算子的 Triton kernel 改动（dsl=triton：改面走 triton 工具链）："
            "清 JIT 缓存 + 重启",
        )
    if src in ("vllm", "vllm-ascend"):
        if dialect == "ascendc":
            if src != "vllm-ascend":
                return "", (
                    f"source={src!r} 配 dsl=ascendc——vllm 主仓没有 AscendC 域，"
                    "AscendC 实现只在 vllm-ascend/csrc 或 CANN 仓里"
                )
            return CLASS_VLLM_ASCEND_CSRC, "vllm-ascend csrc/（AscendC）链路"
        if dialect == "triton":
            return CLASS_TRITON_KERNEL, "Triton kernel：清 JIT 缓存 + 重启"
        return CLASS_PYTHON_LAYER, f"{src} 的 Python 层改动：重启即生效"
    return "", f"不认识的 source={src!r}——词表外不猜"


def plan_steps(
    cls: str,
    *,
    op: str,
    repo: str,
    arch: str,
) -> list[dict[str, Any]]:
    """出某类来源的回灌步骤序列（纯拼装，不执行）。

    入：``cls`` 类别、``op`` 算子名、``repo`` 代码仓根、``arch`` 编译架构
    （家族级，如 ascend910b）。出：步骤列表，每项含 ``step``（步骤名）、
    ``argv``（外部命令，``<skill>`` 为 skill 根的占位；内部动作为 None）、
    ``note``（这一步在干什么、为什么必须）。

    命令矩阵与 ascend-op-rebuild 的两条链路一一对应。dry-run 与真执行共用这一份
    拼装——拼装逻辑写两遍，就会漂成"plan 里说的和执行的不是一件事"。
    """
    steps: list[dict[str, Any]] = [
        {
            "step": "verify_change",
            "argv": None,
            "note": f"确认工作树带着 {op} 的改动（改动不在源码树就不编译——增量"
            "编译会判无改动，旧产物被误当新产物）",
        }
    ]
    if cls == CLASS_PYTHON_LAYER:
        steps.append(
            {
                "step": "restart_service",
                "argv": None,
                "note": "纯 .py 改动无编译产物，重启服务加载新实现",
            }
        )
    elif cls == CLASS_TRITON_KERNEL:
        steps.append(
            {
                "step": "clean_jit_cache",
                "argv": jit_clean_argv(),
                "note": "清 Triton-Ascend JIT 缓存——不清则旧 CCE 二进制污染重编译、"
                "改动不生效且不报错（--yes 跳过交互确认，脚本自身可非交互运行）",
            }
        )
        steps.append(
            {
                "step": "restart_service",
                "argv": None,
                "note": "重启服务，首轮请求重新 JIT 编译新 kernel",
            }
        )
    elif cls == CLASS_VLLM_ASCEND_CSRC:
        steps.append(
            {
                "step": "build_aclnn",
                "argv": build_aclnn_argv(repo, arch),
                "note": "csrc 增量重编（首选，快；完整重建 pip install -e . 兜底）——"
                "产物落在 Python 包内",
            }
        )
        steps.append(
            {
                "step": "restart_service",
                "argv": None,
                "note": "重启服务加载新算子库",
            }
        )
    else:  # standalone_ascendc / cann_builtin
        steps.append(
            {
                "step": "resolve_cann_version",
                "argv": [
                    "python3",
                    "<skill>/ascend-op-rebuild/scripts/resolve_cann_version.py",
                ],
                "note": "读本机 CANN 版本并匹配 ops-* 配套分支（精确/模糊/无匹配"
                "三档防呆，禁用 master）",
            }
        )
        steps.append(
            {
                "step": "build_ops_pkg",
                "argv": build_ops_pkg_argv(op, arch),
                "note": "单算子编译出 CANN 自定义算子 .run 包（cwd 为 ops-* 仓根）",
            }
        )
        steps.append(
            {
                "step": "install_pkg",
                "argv": None,
                "note": ".run 包隔离安装（--install-path）——装全局 opp/vendors 影响"
                "该环境所有进程，必须先向用户说明并确认",
            }
        )
        steps.append(
            {
                "step": "restart_service",
                "argv": None,
                "note": "重启服务（环境变量指向隔离安装目录）",
            }
        )
    steps.append(
        {
            "step": "verify_effective",
            "argv": None,
            "note": "三层生效验证：产物 mtime / /proc/<pid>/maps / 首轮无 JIT 回退",
        }
    )
    return steps


def _json_or_none(path: Path) -> Any:
    """入：``path`` JSON 文件。出：解析结果；不可读或非 JSON 时为 None。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _selected_candidate(run_dir: Path, round_no: int) -> dict[str, Any] | None:
    """入：run 目录与轮号。出：hotspots.json 里 status=selected 的候选。

    一个 selected 是归因侧的既有契约（一轮只允许一个）；取不到或多个都返回
    None，由调用方按"缺判定事实"处置——不取第一个凑数。
    """
    hotspots = _json_or_none(run_dir / f"round-{round_no}" / "hotspots.json")
    if not isinstance(hotspots, dict):
        return None
    candidates = [c for c in hotspots.get("candidates") or [] if isinstance(c, dict)]
    selected = [c for c in candidates if c.get("status") == "selected"]
    return selected[0] if len(selected) == 1 else None


def _is_standalone_project(path: str) -> bool:
    """入：候选的 source_path。出：是否带 build.sh 的独立 AscendC 工程。

    判据是 ascend-op-rebuild 第 1 步的定位规则：仓库根下有 ``build.sh`` 且含
    ``op_host/``——这是 git 与目录形态的事实，不是路径约定。向上找的过程里撞到
    ``.git`` 或 ``csrc/`` 即止：那是 vllm-ascend 形态的仓根，再往上就出工程了。
    """
    if not path:
        return False
    root = Path(path)
    while root != root.parent:
        if (root / "build.sh").is_file() and (root / "op_host").is_dir():
            return True
        if (root / ".git").exists() or (root / "csrc").is_dir():
            return False
        root = root.parent
    return False


# _fresh_files 自刀8起搬到 rebuild.fresh_files（预量重建环与回灌共用），上面
# import 时已别名回 ``_fresh_files`` 保住既有引用面


def _triton_cache_dirs() -> list[Path]:
    """Triton-Ascend JIT 缓存的可能位置（与 check_triton_cache.py 同一张表）。"""
    dirs: list[Path] = []
    env = os.environ.get("TRITON_CACHE_DIR")
    if env:
        dirs.append(Path(env).expanduser())
    dirs.append(Path.home() / ".triton" / "cache")
    dirs.append(Path.home() / ".cache" / "triton-ascend")
    return [d for d in dirs if d.is_dir()]


def maps_layer(pid: int, substrings: list[str]) -> tuple[str, str]:
    """读 ``/proc/<pid>/maps``，看加载路径是否落在期望的实现里（三态）。

    入：``pid`` 服务进程号、``substrings`` 期望出现的路径片段（命中任一即可）。
    出：``("pass" | "fail" | "unavailable", 说明)``。**"没测到"与"测到没有"分开**：
    /proc 读不到是观测通道不在（unavailable），读到了而期望路径不在场才是确定
    的未通过（fail）。期望片段列表为空时同样 unavailable——没有期望就无所谓
    命中，那是部署事实没派生出期望路径，不是实现真的不在跑。
    """
    try:
        maps = Path(f"/proc/{pid}/maps").read_text(encoding="utf-8")
    except OSError as exc:
        return "unavailable", f"读不到 /proc/{pid}/maps（{exc}）——该层无从验证"
    fragments = [s for s in substrings if s]
    if not fragments:
        return "unavailable", "无期望路径片段可查（部署事实未派生出期望），该层无从验证"
    for fragment in fragments:
        if fragment in maps:
            return "pass", f"maps 含 {fragment}"
    present = "、".join(fragments)
    return "fail", f"maps 中未见期望的加载路径：{present}"


def _maps_contains(pid: int, substrings: list[str]) -> tuple[bool, str]:
    """``maps_layer`` 的布尔折叠（redeploy 三层验证的既有口径，行为不变）。

    入出参同 :func:`maps_layer`，出折为 ``(是否命中, 说明)``——redeploy 的
    verification 载荷按布尔记层结果，"没测到"与"测到没有"在该面同样挡住
    （RD-3/RD-5 据假走回退，不区分是哪种假）。三态消费方（rollback 复验）
    直接用 :func:`maps_layer`。
    """
    status, note = maps_layer(pid, substrings)
    return status == "pass", note


def _serve_log_since_restart(log_path: Path) -> str | None:
    """serve.log 里最近一次重启标记之后的文本。

    入：``log_path`` 服务日志路径。出：重启之后的文本；日志缺失或没有重启标记
    （无法划窗口）时为 None——窗口划不出就不能把旧日志的错误算到本次头上，
    也不能反过来把旧日志的干净当成本次的干净。
    """
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    marker = text.rfind("=== start ")
    if marker < 0:
        return None
    return text[marker:]


def _smoke_parts(
    deps: ExecutorDeps, *, port: int, model_name: str, log_path: Path
) -> dict[str, Any]:
    """冒烟 + serve.log 窗口检查的**结构化**结果（三态消费方用）。

    入参与 :func:`smoke_check` 相同。出：字典——``request_issued``（冒烟 POST
    是否发出去了）、``status_code``（POST 返回码；未发出为 None）、
    ``log_window``（重启标记之后的日志文本；划不出为 None）、``jit_markers``
    （窗口里命中的 JIT 回退标记）、``resolved_name``（实际使用的模型名）、
    ``note``（人读说明，文案与 ``smoke_check`` 逐字一致）。

    拆这一层的动因：rollback 复验的三态判定要区分"发不出/窗口划不出"（观测
    通道不在）与"发出去了而非 200 / 窗口里有回退标记"（确定的未通过）——
    布尔结果丢掉了这个区分，靠解析 note 文本分辨则会随文案漂移。
    """
    note = ""
    request_issued = False
    status_code: int | None = None
    resolved_name = str(model_name or "")
    if deps.http_json is not None:
        code, body = deps.http_json(
            "GET", f"http://127.0.0.1:{port}/v1/models", None, _SMOKE_TIMEOUT_SEC
        )
        if code == 200 and not resolved_name:
            try:
                data = json.loads(body)
                resolved_name = str((((data or {}).get("data") or [{}])[0]).get("id") or "")
            except (ValueError, IndexError, AttributeError):
                resolved_name = ""
        if resolved_name:
            status_code, _ = deps.http_json(
                "POST",
                f"http://127.0.0.1:{port}/v1/completions",
                {"model": resolved_name, "prompt": "hi", "max_tokens": 1, "temperature": 0},
                _SMOKE_TIMEOUT_SEC,
            )
            request_issued = True
            note = f"冒烟请求（model={resolved_name}）→ HTTP {status_code}"
        else:
            note = "取不到 model 名（/v1/models 未返回可用 id）——冒烟请求发不出"
    else:
        note = "HTTP 通道不可用——冒烟请求发不出"
    log_window = _serve_log_since_restart(log_path)
    if log_window is None:
        note += "；serve.log 无重启标记，验证窗口划不出"
        jit_markers: list[str] = []
    else:
        jit_markers = [m for m in JIT_FALLBACK_MARKERS if m in log_window]
        if jit_markers:
            note += f"；serve.log 出现 JIT 回退标记：{'、'.join(jit_markers)}"
    return {
        "request_issued": request_issued,
        "status_code": status_code,
        "log_window": log_window,
        "jit_markers": jit_markers,
        "resolved_name": resolved_name,
        "note": note,
    }


def smoke_check(
    deps: ExecutorDeps, *, port: int, model_name: str, log_path: Path
) -> tuple[bool, str, str]:
    """冒烟一次，再查 serve.log 无 JIT 回退标记（三层生效验证的第三层）。

    入：``deps`` 共用依赖、``port`` 服务端口、``model_name`` 已知模型名（空则先问
    ``/v1/models``）、``log_path`` 服务日志路径。出：``(第三层是否通过, 实际使用的
    模型名, 说明)``。

    与 :func:`maps_layer` 同一条纪律：冒烟发不出、日志窗口划不出，都算**没测到**
    ——没测到与测到没有同样挡住。这层观测与方向无关（部署新实现与回退旧实现都靠它
    确认"当前进程跑的是什么"），故从 ``execute`` 抽出供 rollback 的复验共用。
    结构化判据（发没发出、窗口划没划出）见 :func:`_smoke_parts`，本函数是它的
    布尔折叠——redeploy 的 verification 载荷按布尔记层结果，行为不变。
    """
    parts = _smoke_parts(deps, port=port, model_name=model_name, log_path=log_path)
    ok = (
        parts["request_issued"]
        and parts["status_code"] == 200
        and parts["log_window"] is not None
        and not parts["jit_markers"]
    )
    return ok, parts["resolved_name"], parts["note"]


def _vllm_ascend_pkg_dir(deps: ExecutorDeps, resolved: dict[str, Any]) -> str:
    """定位 vllm_ascend 包目录（二进制的落点与 maps 的期望路径都要它）。

    用装着 torch_npu 的解释器问 import——**不能用当前进程的解释器**（控制面
    装在隔离环境里，那里没有 vllm_ascend）。定位不到返回空串，相关观测按
    "量不到"处置，不猜路径。
    """
    code = "import vllm_ascend, os; print(os.path.dirname(vllm_ascend.__file__))"
    for interpreter in torch_npu_candidates(resolved):
        if not probe_torch_npu(deps, interpreter):
            continue
        returncode, stdout, _ = deps.scripts._executor(  # noqa: SLF001 - 探测非 skill 脚本
            [interpreter, "-c", code], cwd=None, env=None, timeout=120
        )
        location = (stdout or "").strip().splitlines()[-1].strip() if stdout else ""
        if returncode == 0 and location:
            return location
    return ""


def _log_steps(log_path: Path, cls: str, steps: list[dict[str, Any]], note: str) -> None:
    """把步骤序列与说明追加进 redeploy.log（RD-2 的产出方，dry-run 亦写）。"""
    lines = [
        f"\n=== redeploy（{cls}）{time.strftime('%Y-%m-%d %H:%M:%S')} ===",
        f"# {note}",
    ]
    for item in steps:
        argv = (
            " ".join(str(a) for a in item["argv"])
            if item.get("argv")
            else "（控制面内部动作）"
        )
        lines.append(f"[{item['step']}] {argv}")
        lines.append(f"    {item['note']}")
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write("\n".join(lines) + "\n")
    except OSError:
        pass  # 日志写不进不阻止主流程；RD-2 会如实反映它的缺失


def execute(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """执行回灌：按候选来源选链路，编译/清缓存/重启后做三层生效验证。

    入：``context.task.params`` 支持 ``round_no``（定位产物目录）、``repo_dir``
    （代码仓根，缺省取配置解析的 ``vllm_ascend_root``）、``serve_command``/
    ``port``/``env``/``model_name``/``soc``（重启与冒烟用，缺省取已解析配置）、
    ``dry_run``（只拼命令写日志，不执行且不写产物）。
    出：成功时产物为 ``round-N/redeploy_result.json`` 与 ``round-N/redeploy.log``；
    manual 两类与 dry-run 成功时只写日志（指标带 ``manual_required``/``dry_run``），
    交人工按 ascend-op-rebuild 流程回灌后回传产物。
    """
    params: dict[str, Any] = context.task.params
    round_no = int(params.get("round_no") or 0)
    if round_no <= 0:
        return failed(
            "缺少轮号，无法定位回灌产物目录"
            "——派发参数里带上 round_no 后重提",
            ERROR_CONTRACT,
        )

    round_dir = deps.run_dir / f"round-{round_no}"
    result_path = round_dir / "redeploy_result.json"
    log_path = round_dir / "redeploy.log"

    # 结论一：双产出方冲突——文件已在（人工先回灌）就拒绝执行，不抢写
    if result_path.exists():
        existing = _json_or_none(result_path)
        producer = (
            str(existing.get("producer") or "handoff")
            if isinstance(existing, dict)
            else "未知"
        )
        return failed(
            f"round-{round_no}/redeploy_result.json 已在（producer={producer}）——"
            "人工回传与执行器两个产出方不可相互覆盖，谁的结论成立由人工裁决。"
            "若确认弃用现有产物，先移走该文件再重派本任务",
            ERROR_CONTRACT,
        )

    # 结论四：来源判定事实来自归因侧，缺了不猜
    candidate = _selected_candidate(deps.run_dir, round_no)
    if candidate is None:
        return failed(
            f"round-{round_no}/hotspots.json 里取不到唯一的 selected 候选——"
            "回灌来源（source/dsl）是它的判定事实，缺了不猜，请先核对归因产物",
            ERROR_CONTRACT,
        )
    op = str(candidate.get("op") or "")
    if not op:
        return failed(
            "selected 候选缺算子名（op）——无从定位产物与编译目标；"
            "先核对归因产物补齐 op 后重提",
            ERROR_CONTRACT,
        )

    cls, cls_detail = classify(candidate.get("source"), candidate.get("dsl"))
    if not cls:
        return failed(
            cls_detail + "——按报错修正候选的 source/dsl 后重提", ERROR_CONTRACT
        )
    # 独立 AscendC 工程的细分：source_path 的仓形态带 build.sh + op_host 即是
    if cls == CLASS_CANN_BUILTIN and _is_standalone_project(
        str(candidate.get("source_path") or "")
    ):
        cls = CLASS_STANDALONE_ASCENDC

    resolved = _json_or_none(deps.run_dir / "baseline" / "resolved.json")
    if not isinstance(resolved, dict):
        resolved = {}

    repo = str(params.get("repo_dir") or resolved.get("vllm_ascend_root") or "")
    if not repo:
        return failed(
            "取不到代码仓根（配置解析的 vllm_ascend_root 与任务参数都没有）——"
            "改动不在可定位的源码树里，回灌无从做起；"
            "在 e2e 配置里写明 vllm_ascend_root"
            "（或派发参数带上 repo_dir）后重提",
            ERROR_CONTRACT,
        )

    soc = str(params.get("soc") or resolved.get("soc") or "").strip()
    arch = SOC_FAMILY.get(soc, "")
    needs_arch = cls in (
        CLASS_VLLM_ASCEND_CSRC,
        CLASS_STANDALONE_ASCENDC,
        CLASS_CANN_BUILTIN,
    )
    if needs_arch and not arch:
        known = "、".join(f"{k}→{v}" for k, v in SOC_FAMILY.items())
        return failed(
            f"芯片代际 {soc!r} 换算不出编译架构（已知映射：{known}）——同一块芯片"
            "各仓叫法不同，拿错会静默按默认代际编译，不猜。请在 e2e_config.yaml "
            "写明 soc（按已知映射）后重跑",
            ERROR_CONTRACT,
        )

    steps = plan_steps(cls, op=op, repo=repo, arch=arch)

    # dry-run（显式要求，或 manual 两类的固有行为）：拼好命令写日志即止
    if params.get("dry_run") or cls in MANUAL_CLASSES:
        manual = cls in MANUAL_CLASSES and not params.get("dry_run")
        reason = (
            "dry-run（显式要求）：只拼命令不执行，不写 redeploy_result.json"
            if not manual
            else "该类来源未开自动执行（独立工程/CANN 内置是全矩阵最重的路径，"
            "自动执行的收益远小于把环境弄脏的代价）——请按 ascend-op-rebuild "
            "流程人工回灌，完成后回传 redeploy_result.json（回传契约未撤）"
        )
        _log_steps(log_path, cls, steps, reason)
        return succeeded(
            artifacts=[
                artifact(log_path.relative_to(deps.run_dir).as_posix(), "redeploy")
            ],
            metrics={
                "redeploy_class": cls,
                "dry_run": True,
                "manual_required": manual,
                "steps": [item["step"] for item in steps],
            },
        )

    # ---------------- 自动执行（python / triton / csrc 三类） ----------------
    from msagent.tuner_orchestrator.executors import patch as pt

    start_ts = time.time()

    # 步骤 1：改动在源码树里（不在就不编译——增量编译判无改动，旧产物被误当新产物）
    kind, root = pt.classify_tree(deps, repo)
    if kind in (pt.TREE_MISSING, pt.TREE_NOT_GIT):
        return failed(
            f"{repo} 不是可回灌的 git 工作树（{root}）——改动与回退都无从谈起",
            ERROR_ENVIRONMENT,
            # 失败行同样带结构化诊断（③：失败时层明细不丢——0057/0058 那类
            # 排障只能靠猜的教训）：走到哪步、按哪类链路、计划序列是什么
            metrics={"redeploy_class": cls, "failed_step": "verify_change",
                     "steps": [item["step"] for item in steps]},
        )
    status = pt.tree_status(deps, repo)
    if not (status.modified or status.untracked):
        return failed(
            f"工作树没有任何改动——调优的 diff 不在 {repo} 里（可能在别的 checkout "
            "或没保存）。此时编译会判无改动、旧产物被误当新产物，故不继续。"
            "先定位改动实际落在哪",
            ERROR_ENVIRONMENT,
            metrics={"redeploy_class": cls, "failed_step": "verify_change",
                     "steps": [item["step"] for item in steps]},
        )

    # 生效证据面按**形态**分派、部署步序仍按**类别**走（11-05 刀：形态与类别
    # 解耦）。真机 1.95 round-4 REDEPLOY 熔断的判读根因：triton kernel 的载体
    # 是 .py——旧判据只认类别，CLASS_TRITON_KERNEL 恒跑三键合取，而 maps 与
    # JIT 缓存扫描对 .py 载体结构性测不到（maps 对纯 .py True/False 都不构成
    # 证据＝17 裁 c1 同一条根；缓存路径按 kernel 函数名落盘、扫描按算子名
    # 过滤，冒烟单请求也不保证触到该 kernel）——结构性零证据被合取成"未生效"。
    # 判据＝类别声明 × 树面事实：python_layer 类别即声明 .py 载体（c1 裁定
    # 原样保留）；triton 的类别声明不含载体形态，按已跟踪改动有无编译产物
    # 后缀判（与 rollback 形态判定同一份 COMPILED_SUFFIXES 口径——回退面、
    # 回灌面同判据）。csrc 支 11-05 时按「声明即载体」假设恒走 compiled——
    # 真机 1.95 round-3 ConcatD 证伪（声明 dsl=ascendc、实际改动纯 .py：
    # gdn.py＋patch_qwen3_5.py）：同一棵树同一个 diff，rollback 面按树事实判
    # python 形态、本面按声明判 compiled——binary 层扫不到新产物＋maps 层结构
    # 性测不到，45.6% op 级正增益候选被结构性零证据合取成"未生效"、整轮烧掉。
    # 修正＝csrc 支同样按树面载体事实判（csrc/ 路径域∪C++ 源后缀∪已跟踪改动
    # 的编译产物，见 _csrc_carrier），声明与载体不一致按载体走、声明面进 note
    # 交回执勘误（27B round-6 Cast 的 source×dsl 交叉合法同一条事实优先哲学）。
    # 带编译载体则三层照旧——分派不是放水，有 .so 就有 maps 证据面
    compiled_present = any(
        Path(name).suffix.lower() in pt.COMPILED_SUFFIXES for name in status.modified
    )
    csrc_carrier_present = (
        any(
            Path(name).suffix.lower() in pt.COMPILED_SUFFIXES or _csrc_carrier(name)
            for name in status.modified
        )
        or any(_csrc_carrier(name) for name in status.untracked)
    )
    python_form = (
        cls == CLASS_PYTHON_LAYER
        or (cls == CLASS_TRITON_KERNEL and not compiled_present)
        or (cls == CLASS_VLLM_ASCEND_CSRC and not csrc_carrier_present)
    )
    verify_form = "python_layer" if python_form else "compiled"

    # 步骤 2（triton）：清 JIT 缓存
    if cls == CLASS_TRITON_KERNEL:
        result = deps.scripts.run(
            "vllm-operator-e2e-test",
            "check_triton_cache.py",
            ["--clean", "--yes"],
            timeout_sec=300,
            log_path=log_path,
        )
        if not result.ok:
            return failed(
                f"清 Triton JIT 缓存失败：{result.error_summary()}——不清缓存则旧 "
                "CCE 二进制污染重编译，改动不生效且不报错",
                ERROR_ENVIRONMENT,
                metrics={"redeploy_class": cls, "failed_step": "clean_jit_cache",
                         "steps": [item["step"] for item in steps]},
            )

    # 步骤 2（csrc）：增量重编（命令矩阵出自 rebuild.build_aclnn_argv，与预量
    # 重建环同一份实现）
    if cls == CLASS_VLLM_ASCEND_CSRC:
        build = deps.scripts.run_command(
            build_aclnn_argv(repo, arch),
            cwd=Path(repo),
            timeout_sec=1800,
        )
        if not build.ok:
            return failed(
                f"csrc 增量重编失败：{build.error_summary()}"
                "——按编译日志修正源码后重提；环境缺件则交人工",
                ERROR_BUILD,
                metrics={"redeploy_class": cls, "failed_step": "build_aclnn",
                         "steps": [item["step"] for item in steps]},
            )

    # 步骤 3：重启服务（旧进程仍加载着旧实现，不重启测的还是旧代码）
    manager = deps.service_manager()
    old_pid = manager.read_pid()
    serve_command = params.get("serve_command") or resolved.get("serve_command")
    port = int(params.get("port") or resolved.get("port") or 0)
    if not isinstance(serve_command, list) or not serve_command or port <= 0:
        return failed(
            "重启服务缺启动命令或端口（resolved 的 serve_command/port）——"
            "不重启则服务加载的还是旧实现；"
            "在 e2e 配置里写明 serve_command 与 port 后重提",
            ERROR_CONTRACT,
        )
    if manager.is_running():
        manager.stop()
    handle = manager.start(
        list(serve_command),
        port=port,
        env=resolved.get("env") if isinstance(resolved.get("env"), dict) else None,
    )
    health_timeout = float(
        params.get("health_timeout_sec", _HEALTH_TIMEOUT_SEC)
    )
    if not manager.wait_healthy(port, timeout_sec=health_timeout):
        manager.stop()
        return failed(
            f"回灌后服务未能就绪（窗口 {health_timeout:.0f}s），已终止",
            ERROR_ENVIRONMENT,
            # ③ 同款：失败行带层明细。窗口值一并落指标——大模型冷加载可远超
            # 缺省 900s（真机 27B 实测 931s），排障时先要看的就是"窗口给够了吗"
            metrics={
                "redeploy_class": cls,
                "failed_step": "restart_service",
                "health_timeout_sec": health_timeout,
                "steps": [item["step"] for item in steps],
            },
        )

    # 步骤 4：三层生效验证——每层都是独立观测，执行器只拼结论。
    # **冒烟在前**：Triton 的新缓存条目正是首轮请求触发的 JIT 编译写出的，
    # 先扫后冒烟会扫不到该层的证据。
    notes: list[str] = []
    verification: dict[str, bool] = {}

    # 第三层 no_jit_fallback：一次冒烟请求后 serve.log（重启之后那段）无 JIT 回退标记
    model_name = str(
        params.get("model_name")
        or resolved.get("model_name")
        or resolved.get("served_model_name")
        or resolved.get("model")
        or ""
    )
    verification["no_jit_fallback"], _resolved_name, smoke_note = smoke_check(
        deps, port=port, model_name=model_name, log_path=manager.log_path
    )
    notes.append(smoke_note)

    # 第一层 binary_mtime_ok：生效载体新鲜。逐类各有一条独立证据：triton 查
    # JIT 缓存新条目；csrc 查仓内构建目录与包内 op_impl 的新文件；python 形态
    # 无编译产物，以"服务进程是回灌之后新起的"为证。
    binaries: list[dict[str, Any]] = []
    pkg_dir = _vllm_ascend_pkg_dir(deps, resolved)
    if python_form:
        verification["binary_mtime_ok"] = bool(handle.pid) and (
            old_pid is None or handle.pid != old_pid
        )
        if cls == CLASS_TRITON_KERNEL:
            notes.append(
                "triton 改动为 .py 载体（python 形态）：以服务进程为回灌后新起为"
                f"该层证据（old_pid={old_pid} → new_pid={handle.pid}）；JIT 缓存新"
                "条目扫描对该形态不适用——缓存路径按 kernel 函数名落盘、扫描按算"
                "子名过滤，冒烟单请求也不保证触到该 kernel，结构性扫不到＝零证据"
            )
        elif cls == CLASS_VLLM_ASCEND_CSRC:
            notes.append(
                "csrc 类别但树面改动无 csrc 载体（纯 .py，python 形态）：以服务"
                f"进程为回灌后新起为该层证据（old_pid={old_pid} → new_pid="
                f"{handle.pid}）；提案声明 dsl=ascendc 与实际 .py 载体不一致——"
                "本次按载体形态验证（不猜声明），声明面请在收口回执里勘误；编译"
                "步照类别保留（增量判无改动即快速通过，不构成负担）"
            )
        else:
            notes.append(
                "python 层无编译产物：以服务进程为回灌后新起为该层证据"
                f"（old_pid={old_pid} → new_pid={handle.pid}）"
            )
    else:
        if cls == CLASS_TRITON_KERNEL:
            roots = _triton_cache_dirs()
        else:
            roots = [Path(repo) / "csrc", Path(repo) / "build"]
            if pkg_dir:
                roots.append(Path(pkg_dir) / "op_impl")
        fresh = _fresh_files(roots, op, start_ts)
        verification["binary_mtime_ok"] = bool(fresh)
        notes.append(
            f"扫描 {[str(r) for r in roots]} 中 mtime≥回灌起点且路径含 {op!r} 的文件："
            f"{len(fresh)} 个"
        )
        from msagent.tuner_orchestrator.state.artifacts import sha256_of

        for path in fresh[:20]:
            entry: dict[str, Any] = {"path": str(path)}
            try:
                entry["mtime"] = path.stat().st_mtime
                entry["sha256"] = sha256_of(path)
            except OSError:
                pass
            binaries.append(entry)

    # 第二层 maps_path_ok：/proc/<pid>/maps 指向本 run 的实现（包目录或源码仓）。
    # python 形态例外（27B r002 redeploy-0025 实锤、17 裁 c1；11-05 起
    # triton 的 .py 载体同入）：纯 .py 不经 mmap，「新 .py 生效」这个事实在
    # maps 里没有证据面——期望片段给出后 maps 可读而片段结构性永不出现，
    # fail＝「结构性测不到」混进「测到没有」（maps_layer 的 unavailable 只
    # 覆盖 maps 读不到/期望空两种）。该形态生效机制全在重启里（classify 注释
    # 自证），重启被 binary 层证实、响应被冒烟（第三层载体）证实——maps 层对
    # 它 True/False 都不构成证据＝结构性噪声层。载荷照记 False（三键必落布尔
    # 契约不动、审计面可见），note 写明「不适用」非未通过，合成键集在下方
    # 按形态分派时摘除它——与 binary 层的 python 形态适配同一条纪律：按形态
    # 换证据面，不是少验
    if python_form:
        verification["maps_path_ok"] = False
        notes.append(
            "python 形态无 maps 证据面：纯 .py 载体不经 mmap，该层对本形态不适用"
            f"（pkg_dir={pkg_dir or '未解析'}，repo={repo}）——生效证据＝"
            "binary 层进程新起＋冒烟响应"
        )
    else:
        verification["maps_path_ok"], maps_note = _maps_contains(
            handle.pid, [pkg_dir, repo]
        )
        notes.append(f"maps 检查（期望含 {pkg_dir or repo}）：{maps_note}")

    # 合成键集按形态分派：python 形态的生效证据链＝binary（进程新起）＋冒烟
    # （无回退），maps 面不参与合取；编译形态三键照旧。schema 的
    # effective_verified 自洽校验按产物内 verify_form 同款分派（手写产物缺该键
    # 时按 redeploy_class、再缺保守退回三键合取）——写侧与校验侧同判据，
    # 单源在形态字段
    verify_keys = (
        ("binary_mtime_ok", "no_jit_fallback")
        if python_form
        else ("binary_mtime_ok", "maps_path_ok", "no_jit_fallback")
    )
    effective_verified = all(
        verification.get(key) is True for key in verify_keys
    )

    # 结论三：验证失败照写产物（applied=true, effective_verified=false）——
    # RD-3 真 RD-5 假会走 ROLLBACK，这正是"验证没过就回退"的处置
    from msagent.tuner_orchestrator.state import observe, schema

    observed = observe.observe(deps.run_dir, repo_dir=repo)
    rollback_path = {
        CLASS_PYTHON_LAYER: f"git -C {repo} checkout -- . 后重启服务（.py 改动无编译产物）",
        CLASS_TRITON_KERNEL: f"git -C {repo} checkout -- . 后重启服务（首轮重新 JIT 编译）",
        CLASS_VLLM_ASCEND_CSRC: f"git -C {repo} checkout -- . 后重编（csrc/build_aclnn.sh）并重启服务",
    }.get(cls, "见 ascend-op-rebuild 关键纪律（隔离安装删目录 / 全局安装恢复备份）")
    if cls == CLASS_VLLM_ASCEND_CSRC and python_form:
        # 声明 csrc 而载体纯 .py：回退不需要重编（rollback 面按树事实判、与
        # 本面同判据）——文案随形态走，别把人指去不必要的重编
        rollback_path = (
            f"git -C {repo} checkout -- . 后重启服务（实际改动纯 .py 无编译产物、"
            "无需重编；声明 dsl=ascendc 与载体不一致，回执请勘误声明面）"
        )
    payload = {
        "round": round_no,
        "applied": True,
        "effective_verified": effective_verified,
        "source": candidate.get("source"),
        "rollback_path": rollback_path,
        "verification": verification,
        "producer": "executor",
        "redeploy_class": cls,
        "verify_form": verify_form,
        "repo": repo,
        "commit": observed.get("commit"),
        "diff_sha256": observed.get("diff_sha256"),
        "service_pid": handle.pid,
        "service_port": port,
        "binaries": binaries,
    }

    # 写侧自检：执行器产出也过同一把 schema 尺——不合规的产物写出去，等于把
    # 校验的分量从"拦住错误"降级成"拦住别人"
    errors, _ = schema.validate_redeploy_result(
        payload, path=f"round-{round_no}/redeploy_result.json", round_no=round_no
    )
    if errors:
        return failed(
            "执行器拼出的回灌产物不合规（写侧自检）："
            + "；".join(str(e) for e in errors)
            + "——执行器自拼不合规属编排缺陷，交人工修好后重跑",
            ERROR_CONTRACT,
        )

    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _log_steps(
        log_path,
        cls,
        steps,
        "已执行；三层验证："
        + "；".join(f"{k}={v}" for k, v in verification.items())
        + "（"
        + "；".join(notes)
        + "）",
    )

    rel = result_path.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[
            artifact(rel, "redeploy"),
            artifact(log_path.relative_to(deps.run_dir).as_posix(), "redeploy"),
        ],
        metrics={
            "redeploy_class": cls,
            "verify_form": verify_form,
            "effective_verified": effective_verified,
            **verification,
        },
        evidence=[
            {"path": rel, "fields": ["applied", "effective_verified", "verification"]}
        ],
    )


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register("redeploy.execute", lambda ctx: execute(ctx, deps))
