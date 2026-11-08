"""预量重建环（刀8）：测量前把当前编辑树编译成算子包——读数才是新栈的。

病灶（27B run 档）：agent 改的是 CANN ops-nn 的 op_host 路由谓词（C++），而测量
执行器面没有任何编译步骤——16-19s 的读数盖的是装机那份预编译遗留件，perf-0047
的 -0.034% 幻影由此而来。Python 改动新进程即生效，C++/kernel 改动必须编译成算子
包、隔离安装、测量子进程加载新二进制——skill 时代有这条链（ascend-op-rebuild 的
「每轮 diff 之后重编译」），编排迁移只接了 REDEPLOY 的账，没接测量的账。本模块
把链补在测量之前。

目标不变式：凡 op.accuracy / op.perf 的读数，按构造测的是「当前编辑树编译出的
算子」；纯 Python 编辑例外（新进程即生效，无需编译）。

**挂点在函数边界，不在参数里猜。** 两个测量执行器里各调一次 :func:`ensure_rebuilt`
（指纹之后、测量子进程之前）；baseline 不挂（基线测的就是装机原栈）。要不要重建由
diff 触面文件集判：全 .py 跳过、有非 .py 触面才进重建路径——「改了什么文件」是
diff 的事实，从参数形态推断会错。

**命令矩阵与 REDEPLOY 面共用本模块这一份实现**（禁止第二份拷贝：拼装逻辑写两遍
就会漂成"plan 里说的和执行的不是一件事"）。两条链：

- vllm-ascend csrc（:func:`build_aclnn_argv`，增量约 40s）：产物自动装进包内
  ``vllm_ascend/_cann_ops_custom/vendors/``，editable 安装下测量子进程直接
  import 新算子、运行时自 prepend OPP 路径——**无需环境注入**；
- CANN ops-* / 独立 AscendC（:func:`build_ops_pkg_argv`，首次约 12min、增量约
  2min）：.run 包隔离安装（``--install-path`` 到轮产物目录），测量子进程经
  ``ASCEND_CUSTOM_OPP_PATH`` / ``LD_LIBRARY_PATH`` 前置注入加载。裸 env 前缀
  只对 vllm v1 多进程服务的 worker 不可靠（spawn 竞态，须 sitecustomize），测量
  子进程是直接 exec——plain env 即达（skill 档 cann-ops.md 的分工）。两类在
  REDEPLOY 面只 dry-run（弄脏全局的代价大于收益），在预量重建面自动执行：
  27B 病灶正是 ops-* 仓，而隔离安装把生效范围收敛到测量进程本身，风险分配的前提
  已经不同。

**stamp 幂等。** 同指纹且产物在→跳过（EV-1 重派、同轮双通道复测，零重复编译）；
指纹变→必重编；产物丢失→重编。stamp 落 ``rounds/<i>/rebuild_stamp.json``，过程
账落同目录 ``rebuild.log``（命令＋输出尾＋产物时间戳＋安装路径）。注入环境每次按
安装目录现算，不落盘缓存——周围环境变了还拿旧拼接，会把别人的路径顶掉。

**fail-loud，不静默降级。** 编译失败／认不出编辑树形态→任务失败（build_failed
族），拒文带编译日志尾与「修你的编辑再触发测量」的出路；测量预算不烧（run_test
只数实际执行的测量——重建失败没测到数，``failure_stage=rebuild`` 不计数）。
REJECT 判读「涉 kernel/binary 须确认进栈才可归因」的例外自本刀起退役：进栈由
构造保证，不再靠判读侧人工确认。

**Step 2 增量：单算子级参考对齐门（:func:`ensure_aligned`）。** kernel/C++ 轮在
重建成功后、测量子进程前另过数值门——与重建同一任务行、两本账。按 scope 冻结
的 ``shapes_topn`` 跑两腿：reference 腿用语义参考实现（torch/torch_npu 原生
等价 API，SKILL.md Step 2 口径——**不是原栈**：csrc 链按构造复现不出原栈，编译
产物装进包内即覆盖，语义参考才是可复现的对齐锚），candidate 腿调编译进栈后的
NPU kernel。判据照 skill 原文：Cosine Similarity > 0.999 **或** MAE < dtype
容差（:data:`_DTYPE_TOLERANCE`，出典 compare-result-analyzer 的
``_verify_core``）。两腿契约经环境变量传（``ALIGN_LEG``/``ALIGN_OUTPUT``/
``ALIGN_SHAPES``/``ALIGN_SEED``——同 seed 同 shape 才可比）；candidate 腿注入
重建环境、reference 腿不注入（语义参考不依赖被测栈）。对齐不过是 fail-loud 的
先导门：accuracy_mismatch 族（``failure_stage=alignment`` 同样不烧测量预算），
拒文带最差 shape 的读数与「修编辑重测」的出路。结论落
``rounds/<i>/alignment.json``（带指纹，幂等：同指纹已有结论不重跑两腿）；两腿
原始产物 ``alignment_ref.json``/``alignment_cand.json`` 落同目录备查。纯 .py 轮
与无编辑轮照旧跳过；baseline 不挂门（门量的是候选对语义参考的偏差，基线无编辑
可指）。作弊边界照录：align_command 与 benchmark_command 同一信任模型（提案给、
控制面执行、产物可对账），机器不设反作弊——兜底靠审计链，不靠猜疑。

**Step 3 增量：生效门（:func:`ensure_effective`，11-04 批）。** 重建环解决「编没
编」，生效门解决「编了之后测量进程加载的是不是它」——M1 病灶（27B 复选弧）：改
common 内核代码编出 libopapi_nn.so，vendor 份经 ASCEND_CUSTOM_OPP_PATH 预载命中
了名字，而 op_api 主派件没换，读数盖旧栈。探针＝cand 对齐腿带 LD_DEBUG=files 先行
一跑（**一腿两判**：加载账核生效、腿产物供对齐门按指纹＋腿契约复用，零额外测量），
加载账（stderr 的 file= 行）核对 scope 冻结的 effectiveness 声明（{artifact, check}，
op.plan 给、随基线冻进 scope，换它＝换口径）。词表 basename／path_suffix 两式
（path_suffix 按路径部件收尾，钉得住「新装那一份」）；any-hit 假绿在词表层面不存在
（只认申报件自身的 file 行）；csrc/cann_builtin 两类缺声明 fail-loud（必填集）。判负
＝env_or_build 族（``failure_stage=effectiveness``，预算不烧；协调器消费面直出
REJECT_ENV_OR_BUILD，拒文带期望件与加载账摘录）；探针腿自身没跑成按 alignment 阶段
报（量具面病，不烧候选）。结论落 ``effectiveness.json``（幂等键＝指纹＋声明＋腿契约，
旧绿不吃）。

边界（照录）：编辑树与轮 patch 的一致性沿用既有时效绑定口径——重建与盖章同源
（同一份指纹、同一棵树），指纹口径固有的盲区（干净树测量的 None 章、提交后同轮
再改码的窗口）原样继承，不在本刀面；服务重启不在本刀面（那是 REDEPLOY 的账）；
基线侧不注入——两侧仅差新算子产物，口径可控。
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.executors.base import (
    ERROR_ACCURACY,
    ERROR_BUILD,
    ERROR_CONTRACT,
    ExecutorDeps,
)

__all__ = [
    "ALIGN_LEG_ENV",
    "ALIGN_OUTPUT_ENV",
    "ALIGN_SEED",
    "ALIGN_SEED_ENV",
    "ALIGN_SHAPES_ENV",
    "ALIGN_TIMEOUT_SEC",
    "AUTO_CLASSES",
    "BUILD_TIMEOUT_SEC",
    "CLASS_CANN_BUILTIN",
    "CLASS_PYTHON_LAYER",
    "CLASS_STANDALONE_ASCENDC",
    "CLASS_TRITON_KERNEL",
    "CLASS_VLLM_ASCEND_CSRC",
    "EFFECTIVENESS_CHECKS",
    "EFFECTIVENESS_REQUIRED_CLASSES",
    "EFFECTIVENESS_STAGE",
    "INSTALL_TIMEOUT_SEC",
    "LD_DEBUG_ENV",
    "LD_DEBUG_VALUE",
    "MANUAL_CLASSES",
    "SOC_FAMILY",
    "EditFacts",
    "RebuildOutcome",
    "build_aclnn_argv",
    "build_ops_pkg_argv",
    "classify_tree_form",
    "edit_facts",
    "ensure_aligned",
    "ensure_effective",
    "ensure_rebuilt",
    "fresh_files",
    "jit_clean_argv",
]

# 五类来源（自 redeploy 抽出的单一矩阵——REDEPLOY 与预量重建两张脸共用）。
CLASS_PYTHON_LAYER = "python_layer"  # vllm / vllm-ascend 的 .py 改动：重启即生效
CLASS_TRITON_KERNEL = "triton_kernel"  # vllm-ascend Triton kernel：清 JIT 缓存 + 重启
CLASS_VLLM_ASCEND_CSRC = "vllm_ascend_csrc"  # vllm-ascend csrc/（AscendC）：增量重编
CLASS_STANDALONE_ASCENDC = "standalone_ascendc"  # 独立 AscendC 工程（仓外）：打包安装
CLASS_CANN_BUILTIN = "cann_builtin"  # CANN 内置算子（ops-*）：最重路径

# 自动执行的类（REDEPLOY 面的口径：manual 两类只 dry-run——见模块 docstring，预量
# 重建面对这两类同样自动执行，隔离安装收敛了风险）
AUTO_CLASSES = frozenset(
    {CLASS_PYTHON_LAYER, CLASS_TRITON_KERNEL, CLASS_VLLM_ASCEND_CSRC}
)
MANUAL_CLASSES = frozenset({CLASS_STANDALONE_ASCENDC, CLASS_CANN_BUILTIN})

# 芯片代际（e2e_config 的 soc）→ 编译架构（build_aclnn.sh / build.sh 的 --soc）。
# **同一块芯片各仓叫法不同**：配置里是代际（a2/a3），编译脚本要家族级名
# （ascend910b）。拿错的表现不是报错，是工具按默认代际编译出一份装不上的包。
# 未知代际不猜，列出已知映射交人工（与 redeploy 同款纪律）。
SOC_FAMILY: dict[str, str] = {
    "a2": "ascend910b",
    "a3": "ascend910_93",
    "310p": "ascend310p",
}

# 重建与安装各自的超时：编译链自带（不挤占测量的 1800s——派发层对任务的超时是
# 事后判，总口径须把这段算进去，见 run_test._build_task）
BUILD_TIMEOUT_SEC = 1800.0
INSTALL_TIMEOUT_SEC = 300.0

# fresh_files 的扫描护栏：site-packages 一类根目录可能非常大，超限即停（该层
# 验证会如实判失败，而不是无限扫下去）
MAX_SCAN_ENTRIES = 20000

# 判算子工程形态时找 op_host/ 的限深与目录数上限（真机 cann-ops-nn 把算子按
# 类目分层：matmul/<op>/op_host 在第三级，根下只有类目目录）
OP_HOST_MAX_DEPTH = 3
OP_HOST_MAX_DIRS = 4000

# 隔离安装目录名（轮产物目录下；回退＝删目录，不碰全局 opp/vendors）
_OPP_INSTALL_DIR = "rebuild-opp"

# 对齐腿各自的超时：shape_topn 是 top 几个 shape 的点测，900s 足够宽。与
# BUILD_TIMEOUT_SEC 同一族纪律——任务总超时须把它算进去（accuracy 9000 /
# perf 7200，见 run_test._build_task）
ALIGN_TIMEOUT_SEC = 900.0

# 两腿同 seed：随机张量的生成起点一致才可比（skill golden 流「固定 seed」同款
# 纪律）。取常量而非随指纹变——重跑同一轮不因 seed 漂移两腿各自对不上
ALIGN_SEED = 20261103

# 对齐腿契约的环境变量（命令本体经 scope 冻结的 align_command 传入，参数走
# 环境不走命令行——shape 清单是嵌套 JSON，拼进命令行是引号地狱）
ALIGN_LEG_ENV = "ALIGN_LEG"  # reference | candidate：腿身份
ALIGN_OUTPUT_ENV = "ALIGN_OUTPUT"  # 本腿落盘 JSON 的路径
ALIGN_SHAPES_ENV = "ALIGN_SHAPES"  # scope 冻结的 shapes_topn（JSON 原样）
ALIGN_SEED_ENV = "ALIGN_SEED"  # 随机张量 seed（两腿同值）

# 生效门（11-04 批）：编辑产物在测量进程加载账的命中核验。判据经 scope 冻结的
# ``effectiveness`` 声明（{artifact, check}，op.plan 给、随基线冻进 scope）；
# 探针＝cand 对齐腿带 LD_DEBUG=files 先行一跑——腿照跑、产物照落（对齐门按
# 指纹＋腿契约复用），加载账从 stderr 的 ``file=`` 行取。M1 病灶（27B 复选弧）：
# 改 common 内核代码编出 libopapi_nn.so，vendor 份经 ASCEND_CUSTOM_OPP_PATH
# 预载命中了名字，而 op_api 主派件根本没换——读数盖旧栈。只认申报件自身的
# file 行、申报形态由 plan 教学面引导 path_suffix（隔离安装根确定，后缀能钉住
# 「新装那份」），any-hit 假绿在词表层面不存在
LD_DEBUG_ENV = "LD_DEBUG"
LD_DEBUG_VALUE = "files"
EFFECTIVENESS_STAGE = "effectiveness"
EFFECTIVENESS_DOC = "effectiveness.json"
EFFECTIVENESS_CHECKS = ("basename", "path_suffix")
# 这两类编译链的产物走系统加载器（csrc 装包内、ops-* 隔离安装后注入），静默
# 不加载的盲区就在它们身上——effectiveness 缺席＝fail-loud 拒收（提案面判不了
# 编辑树的编译形态，形态判定在树上，故必填性在此拦，与 align_command 的必填性
# 同一条「执行器 fail-loud 指路重提」先例）。triton（JIT 装载）/独立 AscendC
# 不在必填集：声明了照跑探针，没声明不拦
EFFECTIVENESS_REQUIRED_CLASSES = frozenset(
    {CLASS_VLLM_ASCEND_CSRC, CLASS_CANN_BUILTIN}
)

# 判据容差按输出 dtype 取（atol 供 MAE 判据）。出典（atol 列逐值同源）：
# skills/accuracy/compare-result-analyzer/scripts/_verify_core.py:574-579 的
# _DTYPE_TOLERANCE（原文 (atol, rtol) 成对——rtol 服侍 allclose 式判读，本门
# 的 Cosine/MAE 两元判据只消费 atol，故只取该列）；operator-accuracy-suite-
# generator 的 FALLBACK_DTYPE_TOLERANCE 同值同构。skill 判据原文（SKILL.md:126
# / e2e-accuracy-verify.md:29）：Cosine Similarity > 0.999 或 MAE < 1e-4——
# 「1e-4」即 float32 行的 atol，dtype 自适应即按本表取
_DTYPE_TOLERANCE: dict[str, float] = {
    "torch.float64": 1e-9,
    "torch.float32": 1e-4,
    "torch.float16": 1e-3,
    "torch.bfloat16": 5e-3,
}

# 腿没报 dtype（或报了表外串）时的容差回落：skill 原文的字面值 1e-4
# （generator 的 FALLBACK 同值）
_DEFAULT_ALIGN_ATOL = 1e-4


# ------------------------------------------------------------ 命令矩阵


def build_aclnn_argv(repo: str, arch: str) -> list[str]:
    """csrc 增量重编的命令行（cwd 为 vllm-ascend 仓根；产物自动装进包内）。"""
    return ["bash", f"{repo}/csrc/build_aclnn.sh", repo, arch]


def build_ops_pkg_argv(op: str, arch: str) -> list[str]:
    """ops-* / 独立工程出单算子 .run 包的命令行（cwd 为仓根）。"""
    return ["bash", "build.sh", "--pkg", f"--soc={arch}", f"--ops={op}"]


def jit_clean_argv() -> list[str]:
    """清 Triton-Ascend JIT 缓存的命令行（REDEPLOY 面 triton 类使用）。

    预量重建面不触发它：triton kernel 是 .py 触面，按触面判据走 python_only
    跳过——矩阵里保留这条命令是抽取保真（单一实现，两张脸各取所需）。
    """
    return [
        "python3",
        "<skill>/vllm-operator-e2e-test/scripts/check_triton_cache.py",
        "--clean",
        "--yes",
    ]


def _has_op_host(root: Path) -> bool:
    """出：仓内（限深）有没有 ``op_host/`` 目录——算子工程的结构事实。

    旧判据要求 ``op_host`` 就在仓根下。真机 27B 直测推翻了这个布局假设：
    ``cann-ops-nn`` 把算子按类目分层（``matmul/<op>/op_host``、``loss/<op>/
    op_host``），**根下只有类目目录与 build.sh**——于是形态判不出来，重建环在
    「编辑树认不出编译形态」处拒收，而那棵树明明是个标准算子仓。

    限深扫目录而不是认类目名（matmul/、loss/…）：类目名是约定，``op_host``
    是算子工程的结构事实——与 :func:`classify_tree_form` 「判事实不判路径约定」
    同一条纪律。撞到即止，并设目录数上限：大仓的全量 rglob 不该由判形态这一步付。
    """
    frontier = [root]
    scanned = 0
    for _depth in range(OP_HOST_MAX_DEPTH):
        nxt: list[Path] = []
        for path in frontier:
            try:
                entries = [item for item in path.iterdir() if item.is_dir()]
            except OSError:
                continue
            for entry in entries:
                scanned += 1
                if scanned > OP_HOST_MAX_DIRS:
                    return False
                if entry.name == "op_host":
                    return True
                if entry.name.startswith("."):
                    continue
                nxt.append(entry)
        frontier = nxt
        if not frontier:
            break
    return False


def classify_tree_form(tree: Path | str) -> tuple[str, Path]:
    """入：``tree`` 编辑树路径。出：``(编译链路类别, 命中的仓根)``；认不出类别为空串。

    判据是 git 与目录形态的事实，不是路径约定（与 redeploy 判独立工程的
    ``_is_standalone_project`` 同一条纪律）：根下有 ``csrc/build_aclnn.sh`` 即
    vllm-ascend 形态；有 ``build.sh`` 且仓内（限深，见 :func:`_has_op_host`）
    有 ``op_host/`` 即算子包形态（``ops-`` 前缀分内置/独立——两条的命令矩阵同
    型，差别只在仓的形态）。向上找的过程里撞到 ``.git`` 或 ``csrc/`` 即止：那是
    另一种形态的仓根，再往上就出工程了。
    """
    root = Path(tree)
    while root != root.parent:
        if (root / "csrc" / "build_aclnn.sh").is_file():
            return CLASS_VLLM_ASCEND_CSRC, root
        if (root / "build.sh").is_file() and _has_op_host(root):
            if root.name.startswith("ops-"):
                return CLASS_CANN_BUILTIN, root
            return CLASS_STANDALONE_ASCENDC, root
        if (root / ".git").exists() or (root / "csrc").is_dir():
            return "", Path(tree)
        root = root.parent
    return "", Path(tree)


def fresh_files(roots: list[Path], name_part: str, since_ts: float) -> list[Path]:
    """在若干根目录下找 mtime 不早于 ``since_ts`` 且路径含 ``name_part`` 的文件。

    入：``roots`` 待扫根目录（不存在的跳过）、``name_part`` 路径须包含的算子名、
    ``since_ts`` 时间下限（编译起点时刻）。出：命中的文件列表。

    扫描带护栏上限：site-packages 一类根目录可能非常大，超限即停——该层验证
    会如实判空（观测不到即不通过），而不是无限扫下去。
    """
    found: list[Path] = []
    scanned = 0
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            scanned += 1
            if scanned > MAX_SCAN_ENTRIES:
                return found
            try:
                if path.is_file() and path.stat().st_mtime >= since_ts:
                    if name_part in str(path):
                        found.append(path)
            except OSError:
                continue
    return found


# ------------------------------------------------------------ 编辑事实


@dataclass
class EditFacts:
    """一次测量要归属的那份编辑的事实。

    ``fingerprint`` 与测量执行器盖章用同一个值（同源同算法，见 :func:`edit_facts`）；
    ``tree`` 为编辑落点（轮记录的 tree 或工作树选树的结果）；``touched`` 为触面
    文件（diff 头的 b/ 侧＋未入 diff 的新增文件）——重建与否按它判；``created``
    为其中的新建文件子集（轮通道与 edit.json 的 ``untracked_not_in_diff`` 同源、
    工作树通道与 generate_diff 的 untracked 同源；stamp 随账落这个拆分，退役
    清理按名单删新建件）；``source``
    记录事实来自轮产物（round）还是工作树现抄（worktree）；``unattributed`` 为
    **看得见却归属不了的带改动的仓**（run 目录内有多棵，选树按"不猜"弃选）——
    它非空时重建环拒收而不是按"无编辑"跳过：真有编辑而测量照跑，盖的是旧栈。
    """

    fingerprint: str | None = None
    tree: str = ""
    touched: list[str] = field(default_factory=list)
    created: list[str] = field(default_factory=list)
    source: str = ""
    unattributed: list[str] = field(default_factory=list)


# git 统一 diff 的文件头（b/ 侧即修改/新增/重命名后磁盘上的路径；删除文件的
# b/ 侧与 a/ 同路径）
_DIFF_HEADER_RE = re.compile(r"^diff --git a/(.+) b/(.+)$")


def _diff_touched(diff_text: str) -> list[str]:
    """入：``diff_text`` 统一 diff 全文。出：触面文件清单（按文件头逐个取）。"""
    files: list[str] = []
    for line in diff_text.splitlines():
        if not line.startswith("diff --git "):
            continue
        body = line[len("diff --git ") :]
        if body.startswith('"'):
            # 路径带空格等特殊字符时 git 给整段加引号（C 方言）：取最后一段引
            # 号内的 b/ 侧
            quoted = re.findall(r'"([^"]*)"', body)
            if quoted:
                name = quoted[-1]
                files.append(name[2:] if name.startswith("b/") else name)
                continue
        match = _DIFF_HEADER_RE.match(line)
        if match:
            files.append(match.group(2))
    return files


def _json_or(path: Path) -> Any:
    """入：``path`` JSON 文件。出：解析结果；不可读或非 JSON 时为 None。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def edit_facts(deps: ExecutorDeps, round_dir: Path | str) -> EditFacts:
    """出：本次测量要归属的编辑事实（指纹与执行器盖章同源同值）。

    双源与 perf/accuracy 盖章的回落同一顺序：先读轮产物（提交后的机器通道：
    ``patch.diff``＋``edit.json``），patch 缺席再从工作树现抄（run_test 的会话内
    通道：选树→生 diff）——两处的指纹值按构造相等（``om.edit_fingerprint`` 同入
    同算法），盖章与重建判定不会各说各话。

    **测量通道没有可声称的编辑树可带**，所以这里不传 ``claimed``：声称这个值的
    两条通道含义不同——op.edit 的 ``work_dir`` 是提案自带的编辑树，run_test 触发
    拿到的 ``cwd`` 来自 ``plan.json`` 的 ``work_dir``＝量具的工作目录。27B 形态
    下两者结构上就是两样东西（bench 在工程仓下跑、编辑在 ``<run>/cann-src`` 的
    克隆仓里），把 cwd 当声称的编辑树核验必败，且失败文案会说一句假话。编辑树
    由 :func:`patch.discover_edit_trees` 按位置发现（判据与第三棵树同口径）。

    这一步错了的后果两面（真机 27B 两个 run 卡死同一点）：提交侧 op.edit 永判
    contract_violation「缺同指纹精度记录」（它带 claimed 核验、看得见真改动，
    于是两条通道对同一棵树一个可见一个不可见，契约与能力面互锁）；更危险的
    一面是本模块按 ``touched`` 空走 ``no_edit`` 跳过重建而测量照跑，**旧栈读数
    被当新栈归属**。故取不到事实时把「看得见却归属不了的仓」一并带出
    （``unattributed``）——有改动而归属不了时重建环拒收，不走静默跳过。
    """
    base = Path(round_dir)
    try:
        diff = (base / "patch.diff").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        diff = None
    if diff is not None:
        from msagent.tuner_orchestrator.phases import op_machine as om

        edit = _json_or(base / "edit.json")
        edit = edit if isinstance(edit, dict) else {}
        untracked = [str(name) for name in edit.get("untracked_not_in_diff") or []]
        return EditFacts(
            fingerprint=om.edit_fingerprint(diff, untracked),
            tree=str(edit.get("tree") or ""),
            touched=_diff_touched(diff) + untracked,
            created=untracked,
            source="round",
        )
    from msagent.tuner_orchestrator.executors import patch as pt

    tree, _note = pt.resolve_edit_tree(deps, discover=True)
    if not tree:
        return EditFacts(source="worktree", unattributed=pt.discover_edit_trees(deps))
    generated = pt.generate_diff(deps, tree)
    if not generated.ok:
        # 选中的树上没有可取的 diff：真的没编辑，还是有编辑而选树弃选了（run
        # 目录内多棵带改动的仓，"不猜"）——两者在这里长得一样，必须分开
        return EditFacts(source="worktree", unattributed=pt.discover_edit_trees(deps))
    from msagent.tuner_orchestrator.phases import op_machine as om

    return EditFacts(
        fingerprint=om.edit_fingerprint(generated.diff, generated.untracked),
        tree=tree,
        touched=_diff_touched(generated.diff) + list(generated.untracked or []),
        created=list(generated.untracked or []),
        source="worktree",
    )


# ------------------------------------------------------------ 重建环


@dataclass
class RebuildOutcome:
    """一次预量重建的结果（测量执行器把它并进任务结果）。

    ``ok`` 为假时 ``error``/``error_class`` 是拒文（带编译日志尾与出路），
    ``metrics`` 带 ``measured=False``＋``failure_stage=rebuild``（run_test 据此
    不烧测量预算）；为真时 ``env`` 是测量子进程要前置注入的环境变量（ops 链；
    csrc/跳过为 None——产物装在包内，运行时自 prepend），``metrics`` 带
    rebuilt / rebuild_class / install_path / rebuild_skip_reason。
    """

    ok: bool
    error: str = ""
    error_class: str = ERROR_BUILD
    env: dict[str, str] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


def _fail(
    error: str, *, error_class: str = ERROR_BUILD, **metrics: Any
) -> RebuildOutcome:
    """出：失败结果（统一带 measured=False＋failure_stage=rebuild 供预算判据收窄）。"""
    return RebuildOutcome(
        ok=False,
        error=error,
        error_class=error_class,
        metrics={"measured": False, "failure_stage": "rebuild", **metrics},
    )


def _append_log(path: Path, text: str) -> None:
    """追加一段过程账到 ``rebuild.log``（目录不存在则建）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text)


def _log_command(
    path: Path, argv: list[str], result: Any, *, stage: str
) -> None:
    """把一条编译/安装命令连同输出尾记进过程账。"""
    tail = (result.stderr or result.stdout or "").strip()[-2000:]
    _append_log(
        path,
        f"[{stage}] $ {' '.join(str(item) for item in argv)}\n"
        f"[exit {result.returncode}]\n{tail}\n\n",
    )


def _vendor_dirs(install_path: str | Path | None) -> list[Path]:
    """入：隔离安装目录。出：其下 ``vendors/<vendor>_<lib>`` 目录清单。"""
    if not install_path:
        return []
    vendors = Path(install_path) / "vendors"
    if not vendors.is_dir():
        return []
    return [path for path in sorted(vendors.iterdir()) if path.is_dir()]


def _opp_env(install_path: str | Path | None) -> dict[str, str] | None:
    """入：隔离安装目录（现装或 stamp 记录的）。出：测量子进程的前置注入环境。

    ``ASCEND_CUSTOM_OPP_PATH`` 前置（自定义算子包优先级高于内置，同名 OpType
    可覆盖）＋ ``LD_LIBRARY_PATH`` 前置（单算子 aclnn 还需 op_api 动态库路径）
    ——与 skill 档 cann-ops.md 的注入同款。与既有值的拼接每次现算：注入值落在
    stamp 里缓存，周围环境变了会把别人的路径顶掉。无 vendors 目录（csrc 链/
    未安装）为 None。
    """
    dirs = _vendor_dirs(install_path)
    if not dirs:
        return None
    opp = ":".join(str(item) for item in dirs)
    existing_opp = os.environ.get("ASCEND_CUSTOM_OPP_PATH") or ""
    lib = ":".join(str(item / "op_api" / "lib") for item in dirs)
    existing_lib = os.environ.get("LD_LIBRARY_PATH") or ""
    return {
        "ASCEND_CUSTOM_OPP_PATH": f"{opp}:{existing_opp}" if existing_opp else opp,
        "LD_LIBRARY_PATH": f"{lib}:{existing_lib}" if existing_lib else lib,
    }


def _fresh_run_file(tree: Path, since_ts: float) -> Path | None:
    """出：``build_out`` 下 mtime 不早于 ``since_ts`` 的最新 .run 产物；无则 None。"""
    build_out = tree / "build_out"
    if not build_out.is_dir():
        return None
    newest: tuple[Path, float] | None = None
    for path in build_out.glob("*.run"):
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        if mtime >= since_ts and (newest is None or mtime > newest[1]):
            newest = (path, mtime)
    return newest[0] if newest else None


def ensure_rebuilt(
    deps: ExecutorDeps,
    round_dir: Path | str,
    *,
    facts: EditFacts,
    op: str,
    soc: str = "",
    compile_target: str = "",
) -> RebuildOutcome:
    """把 ``facts`` 指认的编辑编译进栈，出测量可用的注入环境与记账。

    入：``deps``、``round_dir`` 轮产物目录（stamp/日志/隔离安装的落点）、
    ``facts`` 编辑事实（:func:`edit_facts`）、``op`` 算子名（csrc 新鲜度扫描与
    ``--ops`` 目标）、``soc`` 芯片代际（缺省回落配置解析的 resolved）、
    ``compile_target`` 编译目标（scope 冻结的声明，生效门批件——编辑落 common
    代码而热点算子名换算不出编译目标时由 op.plan 显式给；缺省回落 ``op``，
    csrc 新鲜度扫描与 ``--ops`` 实参都按编译目标走：产物名含的是编译目标的名）。
    出：:class:`RebuildOutcome`。

    判定顺序即拒收顺序：无可归属编辑→跳过（与盖章的 None 同一语义：无从归属按
    未测处理，测量照跑——基线/无编辑轮的读数仍有意义）；全 .py 触面→跳过
    （python_only：新进程即生效）；其余认不出树形态→拒（读数不能按新栈归属，
    拒文指路）。同指纹且产物在→跳过重建（stamp 幂等；编译目标也入键——同一份
    编辑换了编译目标，旧目标的产物不算数）。
    """
    base = Path(round_dir)
    if facts.unattributed:
        # 看得见改动却归属不了：选树按"不猜"弃选（run 目录内多棵带改动的仓）。
        # 这一支不能并进 no_edit——"真的没编辑"与"有编辑但不知是哪一棵"的处置
        # 相反：前者测量照跑（基线/无编辑轮的读数仍有意义），后者照跑就是把旧
        # 栈读数记在新编辑账上，**而且无声**。宁可拒收并把候选说清楚
        return _fail(
            "run 目录内有带改动的 git 仓（"
            + "、".join(facts.unattributed[:5])
            + "），但归属不到本次测量——控制面不猜是哪一棵。读数若照跑，盖的是"
            "未重建的旧栈而账记在新编辑上。由提案点明编辑树（op.edit 的 "
            "work_dir）后重派；run 目录内只有一棵带改动的仓时控制面自己认得出",
            error_class=ERROR_CONTRACT,
        )
    if facts.fingerprint is None:
        return RebuildOutcome(
            ok=True,
            metrics={"rebuilt": False, "rebuild_skip_reason": "no_edit"},
        )
    if not facts.touched:
        # 触面来源分两条通道，文案须说对是哪一条：worktree 源（run_test 会话内）
        # 也套用「轮产物 patch.diff」的措辞＝对世界说假话，排障只能靠猜（与
        # patch.py 的 0032 教训同族——那次失败文案只说「磁盘上没有任何改动」）
        where = (
            f"轮产物 patch.diff（{base / 'patch.diff'}）"
            if facts.source == "round"
            else f"工作树现抄的 diff（选中的树：{facts.tree or '一棵都没选出'}）"
        )
        return _fail(
            f"{where} 有指纹而触面解析为空（无 diff --git 文件头）——重建与否判"
            "不了，读数不能按新栈归属。核对编辑落点与 patch 形态后重派",
            error_class=ERROR_CONTRACT,
        )
    if all(name.endswith(".py") for name in facts.touched):
        return RebuildOutcome(
            ok=True,
            metrics={"rebuilt": False, "rebuild_skip_reason": "python_only"},
        )
    non_py = [name for name in facts.touched if not name.endswith(".py")]
    diagnostics = {"rebuild_touched_non_py": non_py[:5]}
    tree = Path(facts.tree) if facts.tree else None
    if tree is None or not tree.is_dir():
        return _fail(
            f"编辑触面含非 .py 文件（{'、'.join(non_py[:5])}），须先编译进栈才能"
            "测量，而编辑树定位不到（轮产物 edit.json 缺 tree 键、或该目录不在）"
            "——读数不能按新栈归属。核对编辑落点后重提",
            error_class=ERROR_CONTRACT,
            **diagnostics,
        )
    cls, root = classify_tree_form(tree)
    if not cls:
        return _fail(
            f"编辑树 {tree} 认不出编译形态（根下既无 csrc/build_aclnn.sh、也无 "
            f"build.sh＋op_host）——非 .py 触面（{'、'.join(non_py[:5])}）无从"
            "编译，读数不能按新栈归属。把改动落进可编译的工程（vllm-ascend "
            "csrc / ops-* / 独立 AscendC）再触发测量",
            error_class=ERROR_CONTRACT,
            rebuild_class="",
            **diagnostics,
        )

    soc = str(soc or "").strip()
    if not soc:
        resolved = _json_or(deps.run_dir / "baseline" / "resolved.json")
        soc = str((resolved or {}).get("soc") or "").strip() if resolved else ""
    arch = SOC_FAMILY.get(soc, "")
    if not arch:
        known = "、".join(f"{key}→{value}" for key, value in SOC_FAMILY.items())
        return _fail(
            f"芯片代际 {soc!r} 换算不出编译架构（已知映射：{known}）——同一块"
            "芯片各仓叫法不同，拿错会静默按默认代际编译出装不上的包，不猜。请在"
            " e2e_config.yaml 写明 soc（按已知映射）后重跑",
            error_class=ERROR_CONTRACT,
            rebuild_class=cls,
        )

    log_path = base / "rebuild.log"
    stamp_path = base / "rebuild_stamp.json"
    stamp = _json_or(stamp_path)
    target = str(compile_target or "").strip() or op
    if (
        isinstance(stamp, dict)
        and stamp.get("fingerprint") == facts.fingerprint
        and stamp.get("class") == cls
        and stamp.get("compile_target") == target
        and all(Path(item).exists() for item in stamp.get("artifacts") or [])
    ):
        # 同指纹且产物在：跳过重建（EV-1 重派/同轮双通道复测零重复编译）。注入
        # 环境按安装目录现取——stamp 只记路径不记环境值
        install_path = stamp.get("install_path")
        metrics: dict[str, Any] = {
            "rebuilt": False,
            "rebuild_skip_reason": "fresh_stamp",
            "rebuild_class": cls,
        }
        if install_path:
            metrics["install_path"] = str(install_path)
        _append_log(log_path, f"[skip] 指纹一致且产物在，跳过重建（class={cls}）\n\n")
        return RebuildOutcome(ok=True, env=_opp_env(install_path), metrics=metrics)

    base.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if cls == CLASS_VLLM_ASCEND_CSRC:
        argv = build_aclnn_argv(str(root), arch)
        build = deps.scripts.run_command(
            argv, cwd=root, timeout_sec=BUILD_TIMEOUT_SEC
        )
        _log_command(log_path, argv, build, stage="build_aclnn")
        if not build.ok:
            return _fail(
                f"csrc 增量重编失败：{build.error_summary()}——读数不能按新栈"
                f"归属。修你的编辑（按上方日志尾，完整日志 {base / 'rebuild.log'}）"
                "再触发测量；环境缺件则交人工",
                rebuild_class=cls,
                rebuild_failed_stage="build_aclnn",
            )
        roots = [
            root / "csrc",
            root / "build",
            root / "vllm_ascend" / "_cann_ops_custom",
        ]
        fresh = fresh_files(roots, target, started)
        if not fresh:
            return _fail(
                f"csrc 重编退出码 0 但产物不新鲜（扫描 {'、'.join(str(item) for item in roots)} "
                f"中 mtime≥编译起点且路径含 {target!r} 的文件为零个）——编译判了无"
                f"改动，读数还是旧栈的。确认改动真的落在 {root}（增量编译只认"
                "源码树里的改动；非代码文件的非 .py 触面也会走到这里）",
                rebuild_class=cls,
                rebuild_failed_stage="verify_artifacts",
            )
        # 账本全量（账本完整性刀）：fresh[:20] 截断曾让 retire --purge 只收前
        # 20 项、整包产物残余留场靠人工（170606 真机读数：20 项照删、数百文件
        # 残余）。stamp 是账、rebuild.log 的产物行是日志——日志另有 20 条上限
        # （可读性），两回事
        artifacts = fresh
        install_path: str | None = None
        env = None
    else:  # cann_builtin / standalone_ascendc：同一条 build.sh --pkg 链
        argv = build_ops_pkg_argv(target, arch)
        build = deps.scripts.run_command(
            argv, cwd=root, timeout_sec=BUILD_TIMEOUT_SEC
        )
        _log_command(log_path, argv, build, stage="build_ops_pkg")
        if not build.ok:
            return _fail(
                f"算子包编译失败：{build.error_summary()}——读数不能按新栈归属。"
                f"修你的编辑（按上方日志尾，完整日志 {base / 'rebuild.log'}）再"
                "触发测量；环境缺件则交人工",
                rebuild_class=cls,
                rebuild_failed_stage="build_ops_pkg",
            )
        run_file = _fresh_run_file(root, started)
        if run_file is None:
            return _fail(
                f"build.sh 退出码 0 但 {root / 'build_out'} 无新 .run 产物——"
                "产物在、新鲜度不在，读数不能按新栈归属。核对 build_out 与编译"
                "日志后重派",
                rebuild_class=cls,
                rebuild_failed_stage="verify_artifacts",
            )
        # 隔离安装目录是上一个指纹的产物：重装前清掉（.run 包不支持卸载，而本
        # 目录是本 run 自建的，删了只影响旧指纹的复用——那正是要废弃的）
        install_dir = base / _OPP_INSTALL_DIR
        if install_dir.exists():
            shutil.rmtree(install_dir, ignore_errors=True)
        install_argv = ["bash", str(run_file), f"--install-path={install_dir}"]
        install = deps.scripts.run_command(
            install_argv, cwd=root, timeout_sec=INSTALL_TIMEOUT_SEC
        )
        _log_command(log_path, install_argv, install, stage="install_pkg")
        if not install.ok:
            return _fail(
                f"算子包隔离安装失败：{install.error_summary()}——读数不能按新栈"
                f"归属。完整日志 {base / 'rebuild.log'}；重装前先核对"
                f" {install_dir} 的现场",
                rebuild_class=cls,
                rebuild_failed_stage="install_pkg",
            )
        vendors = _vendor_dirs(install_dir)
        if not vendors:
            return _fail(
                f"安装完成但 {install_dir} 下无 vendors/<vendor>_<lib> 目录——"
                "注入无从指起，读数不能按新栈归属。核对 .run 包的安装布局后重派",
                rebuild_class=cls,
                rebuild_failed_stage="verify_install",
            )
        env = _opp_env(install_dir)
        install_path = str(install_dir)
        artifacts = vendors

    stamp_payload = {
        "fingerprint": facts.fingerprint,
        "class": cls,
        "op": op,
        "compile_target": target,
        "install_path": install_path,
        "artifacts": [str(item) for item in artifacts],
        "built_at": time.time(),
        "source": facts.source,
        # 编辑账（账本完整性刀）：提交前死/退役的 run 没有 patch.diff/
        # edit.json（工作树现抄通道不落轮产物），这三键是它唯一的树账——
        # retire 据此收走编辑遗留（170606 形状）。touched 含新建件（与
        # facts 同构），created 是其中的新建子集（退役删件按名单）。老
        # stamp 无这三键，消费侧按缺席降级、不猜
        "tree": facts.tree,
        "touched": list(facts.touched),
        "created": list(facts.created),
    }
    stamp_path.write_text(
        json.dumps(stamp_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = ["[done] 产物："]
    for item in artifacts[:20]:  # 日志只示前 20 条（可读性）；账本在 stamp 记全量
        try:
            lines.append(f"  {item}（mtime {time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(item.stat().st_mtime))}）")
        except OSError:
            lines.append(f"  {item}（mtime 取不到）")
    if install_path:
        lines.append(f"安装：{install_path}")
    _append_log(log_path, "\n".join(lines) + "\n\n")
    metrics = {"rebuilt": True, "rebuild_class": cls}
    if install_path:
        metrics["install_path"] = install_path
    return RebuildOutcome(ok=True, env=env, metrics=metrics)


# ------------------------------------------------------------ 参考对齐门


def _alignment_fail(
    error: str, *, error_class: str = ERROR_ACCURACY, **metrics: Any
) -> RebuildOutcome:
    """出：对齐门的失败结果（统一带 measured=False＋failure_stage=alignment）。"""
    return RebuildOutcome(
        ok=False,
        error=error,
        error_class=error_class,
        metrics={"measured": False, "failure_stage": "alignment", **metrics},
    )


def _effectiveness_fail(
    error: str, *, error_class: str = ERROR_BUILD, **metrics: Any
) -> RebuildOutcome:
    """出：生效门的失败结果（统一带 measured=False＋failure_stage=effectiveness）。

    预算面与 rebuild/alignment 同族（run_test 不烧测量预算——门没过就没测到数）；
    路由面按 env_or_build 处置（协调器消费面直出 REJECT_ENV_OR_BUILD）。判负
    （账里没命中申报件）走 ERROR_BUILD（环境/编译族、可复活）；声明形态/顺序
    断裂走 ERROR_CONTRACT（修法在提案侧）。
    """
    return RebuildOutcome(
        ok=False,
        error=error,
        error_class=error_class,
        metrics={"measured": False, "failure_stage": EFFECTIVENESS_STAGE, **metrics},
    )


def _flatten(values: Any) -> list[float]:
    """腿产物里的输出张量（嵌套 JSON 数组/标量）→ 平铺的 float 列表。"""
    if isinstance(values, bool) or values is None:
        return []
    if isinstance(values, (int, float)):
        return [float(values)]
    if isinstance(values, list):
        flat: list[float] = []
        for item in values:
            flat.extend(_flatten(item))
        return flat
    return []


def _compare_output(ref: Any, cand: Any, dtype: str) -> dict[str, Any]:
    """一对输出张量的对齐读数：cosine／MAE／NaN/Inf 位型，容差按 dtype 取。

    判据照 skill 原文：``cosine > 0.999 或 mae < atol(dtype)``——**或**不是
    「且」（SKILL.md:126）：幅值大的输出 MAE 天然松、cosine 补形状一致性，
    两条路各救一半的合法数值噪声。NaN/Inf 位型是独立先决：两边非有限位的
    **位置**须逐位一致（都干净、或脏在同一处），有限位上才算 cosine/MAE——
    一边 NaN 一边不是，数值比较没有意义。
    """
    ref_flat = _flatten(ref)
    cand_flat = _flatten(cand)
    atol = _DTYPE_TOLERANCE.get(str(dtype or ""))
    if atol is None:
        atol = _DEFAULT_ALIGN_ATOL
    report: dict[str, Any] = {"atol": atol}
    if len(ref_flat) != len(cand_flat):
        report.update(
            passed=False,
            reason="output_arity",
            ref_n=len(ref_flat),
            cand_n=len(cand_flat),
        )
        return report
    ref_bad = {i for i, v in enumerate(ref_flat) if not math.isfinite(v)}
    cand_bad = {i for i, v in enumerate(cand_flat) if not math.isfinite(v)}
    report["nan_inf_match"] = ref_bad == cand_bad
    report["nonfinite"] = len(ref_bad)
    finite = [
        i for i in range(len(ref_flat)) if i not in ref_bad and i not in cand_bad
    ]
    report["finite_n"] = len(finite)
    cosine: float | None = None
    mae: float | None = None
    if finite:
        dot = sum(ref_flat[i] * cand_flat[i] for i in finite)
        norm_ref = math.sqrt(sum(ref_flat[i] ** 2 for i in finite))
        norm_cand = math.sqrt(sum(cand_flat[i] ** 2 for i in finite))
        if norm_ref > 0.0 and norm_cand > 0.0:
            cosine = dot / (norm_ref * norm_cand)
        mae = sum(abs(ref_flat[i] - cand_flat[i]) for i in finite) / len(finite)
    report["cosine"] = cosine
    report["mae"] = mae
    report["passed"] = report["nan_inf_match"] and (
        (cosine is not None and cosine > 0.999) or (mae is not None and mae < atol)
    )
    return report


def _run_align_leg(
    deps: ExecutorDeps,
    argv: list[str],
    *,
    leg: str,
    output_path: Path,
    shapes_json: str,
    base_env: dict[str, str] | None,
    cwd: str | None,
    log_path: Path,
    stage: str | None = None,
) -> tuple[Any, str, str, str]:
    """跑一条对齐腿并回读其 ``ALIGN_OUTPUT`` JSON。

    出：``(产物, 失败摘要, 失败类, stderr)``——产物为解析后的 JSON（腿没落盘或
    落了非 JSON 时为 None）；失败类 ``command``（退出码非 0／超时——量具或环境
    面）或 ``output``（退出码 0 但没守 ALIGN_OUTPUT 契约）。stderr 原样带回——
    生效探针的加载账（LD_DEBUG=files 的 ``file=`` 行）就在里面，量具腿用不上但
    不取白不取。过程账进 rebuild.log（``stage`` 缺省按腿名，探针腿自报家门）。
    """
    env = dict(base_env) if base_env else dict(os.environ)
    env.update(
        {
            ALIGN_LEG_ENV: leg,
            ALIGN_OUTPUT_ENV: str(output_path),
            ALIGN_SHAPES_ENV: shapes_json,
            ALIGN_SEED_ENV: str(ALIGN_SEED),
        }
    )
    result = deps.scripts.run_command(
        argv, cwd=cwd, env=env, timeout_sec=ALIGN_TIMEOUT_SEC
    )
    _log_command(log_path, argv, result, stage=stage or f"align_{leg}")
    if not result.ok:
        return None, result.error_summary(), "command", result.stderr or ""
    doc = _json_or(output_path)
    if not isinstance(doc, dict):
        tail = (result.stderr or result.stdout or "").strip()[-400:]
        return (
            None,
            f"退出码 0 但 {output_path.name} 缺席或不是 JSON 对象"
            + (f"（输出尾：{tail}）" if tail else ""),
            "output",
            result.stderr or "",
        )
    return doc, "", "", result.stderr or ""


def ensure_aligned(
    deps: ExecutorDeps,
    round_dir: Path | str,
    *,
    facts: EditFacts,
    op: str,
    scope: dict[str, Any] | None,
    ref_env: dict[str, str] | None,
    cand_env: dict[str, str] | None,
    cwd: str | None = None,
) -> RebuildOutcome:
    """kernel/C++ 轮测量前的数值门：候选栈对语义参考实现逐 shape 对齐。

    入：``deps``、``round_dir`` 轮产物目录（腿产物/结论的落点）、``facts``
    编辑事实（与 :func:`ensure_rebuilt` 同一份——跳过判定同构）、``op`` 算子名、
    ``scope`` 基线冻下的口径（取 ``shapes_topn`` 与 ``align_command``）、
    ``ref_env``/``cand_env`` 两腿的基础环境（测量执行器用 ``_device_env`` 构好
    传入：reference 腿不注入重建环境、candidate 腿注入）、``cwd`` 腿的工作目录。
    出：:class:`RebuildOutcome`。

    **挂点在 ensure_rebuilt 成功之后、测量子进程之前**（调用方顺序即任务行顺
    序：重建→对齐→测量）。跳过判定与重建同构：无可归属编辑、纯 .py 触面照旧
    跳过（数值验证走既有 op.accuracy 路径）。同指纹且 alignment.json 在→跳过
    两腿（幂等：EV-1 重派不重跑数值）。scope 缺席／shape 空／无 align_command
    →fail-loud 拒收指路（先跑基线／重提 op.plan 补口径）。

    腿产物契约（align_command 须遵守，经环境变量告知）：读 ``ALIGN_LEG`` 知腿
    身份、按 ``ALIGN_SHAPES``（scope 的 shapes_topn 原样）逐 shape 生成同 seed
    （``ALIGN_SEED``）的随机输入、把各 shape 的输出张量以
    ``{"results": [{"shape": …, "dtype": …, "outputs": [嵌套数值数组]}]}``
    写到 ``ALIGN_OUTPUT``。reference 腿用 torch/torch_npu 原生等价实现算参考值，
    candidate 腿调被测 kernel。
    """
    base = Path(round_dir)
    if facts.fingerprint is None:
        return RebuildOutcome(
            ok=True, metrics={"aligned": False, "alignment_skip_reason": "no_edit"}
        )
    if all(name.endswith(".py") for name in facts.touched):
        return RebuildOutcome(
            ok=True,
            metrics={"aligned": False, "alignment_skip_reason": "python_only"},
        )
    record_path = base / "alignment.json"
    record = _json_or(record_path)
    if isinstance(record, dict) and record.get("fingerprint") == facts.fingerprint:
        # 同指纹已有结论：不重跑两腿（alignment.json 只在通过时落盘，在即结论）
        _append_log(
            base / "rebuild.log", "[skip] 对齐结论在（指纹一致），跳过两腿\n\n"
        )
        return RebuildOutcome(
            ok=True,
            metrics={"aligned": True, "alignment_skip_reason": "fresh_alignment"},
        )
    if scope is None:
        return _alignment_fail(
            f"对齐门要 scope 冻结的 shapes_topn 与 align_command，而 scope.json 读不到"
            f"（{base.parent.parent / 'scope.json'}）——先跑 op.baseline 把口径冻进"
            " scope 后重派",
            error_class=ERROR_CONTRACT,
        )
    shapes = scope.get("shapes_topn")
    if not isinstance(shapes, list) or not shapes:
        return _alignment_fail(
            "scope 冻结的 shapes_topn 缺席或为空——对齐没有可比的 shape 面（门的"
            " shape 与归因同源：无 shape 即无对齐，不设默认/烟测 shape 顶账）。重跑"
            " op.baseline 把归因实际调用的 shape 冻进 scope 后重派",
            error_class=ERROR_CONTRACT,
        )
    command = scope.get("align_command")
    if command is None or command == "" or command == []:
        return _alignment_fail(
            "kernel/C++ 触面的测量须过参考对齐门，而 scope.json 无 align_command"
            "——数值门没有命令可跑。重提 op.plan 补上 align_command（两腿契约：读"
            " ALIGN_LEG/ALIGN_OUTPUT/ALIGN_SHAPES/ALIGN_SEED 环境变量；reference 腿"
            " 用 torch/torch_npu 原生等价实现，candidate 腿调被测 kernel；把各 shape"
            " 的输出张量以 JSON 写到 ALIGN_OUTPUT）——控制面会拨回重测基线把新口径"
            " 冻进 scope",
            error_class=ERROR_CONTRACT,
        )
    if isinstance(command, str):
        argv = ["bash", "-c", command]
    elif isinstance(command, list) and command:
        argv = [str(item) for item in command]
    else:
        return _alignment_fail(
            f"scope 冻结的 align_command 形态认不出（{command!r}）——须为命令行字符"
            "串或字符串列表。重提 op.plan 修正后重派",
            error_class=ERROR_CONTRACT,
        )

    base.mkdir(parents=True, exist_ok=True)
    shapes_json = json.dumps(shapes, ensure_ascii=False)
    ref_path = base / "alignment_ref.json"
    cand_path = base / "alignment_cand.json"
    # 生效门联动（生效门刀）：scope 声明了 effectiveness 而结论件缺席/失配——
    # 执行顺序断了（探针须先于对齐门跑且判过命中），fail-loud 走 effectiveness
    # 阶段（路由面按 env_or_build 处置），不得当作没声明静默跑两腿：那会让
    # 「声明了要核生效」的轮次退化回无门形态。失配同理——换过 artifact、check
    # 或 shapes/命令的旧绿不吃（幂等键含声明与腿契约，见 :func:`ensure_effective`）
    reuse_cand = False
    declared = scope.get("effectiveness")
    if declared is not None:
        eff_doc = _json_or(base / EFFECTIVENESS_DOC)
        contract = {"shapes": shapes, "seed": ALIGN_SEED, "command": argv}
        if not isinstance(eff_doc, dict):
            return _effectiveness_fail(
                "scope 冻结的 effectiveness 生效判据没有结论件（effectiveness.json"
                " 不在）——生效探针须先于对齐门跑且判过命中才有腿产物可复用，执行"
                "顺序断了不猜。重派本任务，生效探针随测量执行器自动先行",
                error_class=ERROR_CONTRACT,
            )
        if (
            eff_doc.get("fingerprint") != facts.fingerprint
            or eff_doc.get("artifact") != declared.get("artifact")
            or eff_doc.get("check") != declared.get("check")
            or eff_doc.get("contract") != contract
        ):
            return _effectiveness_fail(
                "effectiveness.json 与当前声明/腿契约不一致（换过 artifact、check"
                " 或 shapes/命令）——旧绿不吃：生效结论跟声明与腿契约走，重派本"
                "任务让探针按新口径重跑",
                error_class=ERROR_CONTRACT,
            )
        reuse_cand = True
    for stale in (ref_path, *(() if reuse_cand else (cand_path,))):
        # 旧指纹的腿产物按新指纹作废：不清会让「腿没写输出」的拒收漏判——腿读不
        # 到输出会自建，但旧文件在就把上一轮的数当本轮的比了。candidate 腿在复用
        # 时不清：那份就是生效探针刚跑出来的，清了复用就空转
        if stale.exists():
            stale.unlink()
    log_path = base / "rebuild.log"
    ref_doc: Any = None
    cand_doc: Any = None
    for leg, output_path, base_env in (
        ("reference", ref_path, ref_env),
        ("candidate", cand_path, cand_env),
    ):
        if leg == "candidate" and reuse_cand:
            cached = _json_or(cand_path)
            if isinstance(cached, dict):
                cand_doc = cached
                _append_log(
                    log_path,
                    "[skip] candidate 腿复用生效探针产物（指纹＋腿契约一致）\n\n",
                )
                continue
            # 探针产物被外力清了：补跑该腿——生效结论仍在（判过命中），数值门
            # 只是要一份可比输出
        doc, error, kind, _ledger = _run_align_leg(
            deps,
            argv,
            leg=leg,
            output_path=output_path,
            shapes_json=shapes_json,
            base_env=base_env,
            cwd=cwd,
            log_path=log_path,
        )
        if doc is None:
            # 腿崩＝量具/环境面（与基准命令跑不动同族，归连败账）；没守输出契约
            # ＝提案的 harness 没实现两腿接口——两条的修法不同，分开报
            return _alignment_fail(
                f"参考对齐 {leg} 腿没跑成：{error}——读数没有数值门背书，不能按"
                f"新栈归属。完整过程账 {log_path}；修 align_command（或其调用的"
                " harness/环境）后重测",
                error_class=ERROR_BUILD if kind == "command" else ERROR_CONTRACT,
                alignment_failed_stage=f"{leg}_leg",
            )
        if leg == "reference":
            ref_doc = doc
        else:
            cand_doc = doc

    ref_results = ref_doc.get("results")
    cand_results = cand_doc.get("results")
    for name, results in (("reference", ref_results), ("candidate", cand_results)):
        if not isinstance(results, list) or not results:
            return _alignment_fail(
                f"{name} 腿产物的 results 缺席或为空（ALIGN_OUTPUT 契约要每 shape "
                "一行：shape/dtype/outputs）——数值门读不到可比的输出。修 "
                "align_command 的落盘形态后重测",
                error_class=ERROR_CONTRACT,
                alignment_failed_stage=f"{name}_leg",
            )
    if len(ref_results) != len(cand_results):
        return _alignment_fail(
            f"两腿的 results 行数不一致（reference {len(ref_results)} 行、"
            f"candidate {len(cand_results)} 行）——同 ALIGN_SHAPES 同 seed 跑出来"
            "的行数必一致，不一致说明 harness 没按契约迭代 shape 清单。修 "
            "align_command 后重测",
            error_class=ERROR_CONTRACT,
            alignment_failed_stage="compare",
        )

    shape_reports: list[dict[str, Any]] = []
    for index, (ref_row, cand_row) in enumerate(zip(ref_results, cand_results)):
        ref_row = ref_row if isinstance(ref_row, dict) else {}
        cand_row = cand_row if isinstance(cand_row, dict) else {}
        shape = str(ref_row.get("shape") or cand_row.get("shape") or f"#{index}")
        if str(ref_row.get("shape")) != str(cand_row.get("shape")):
            return _alignment_fail(
                f"两腿第 {index} 行的 shape 不一致（reference 报 {ref_row.get('shape')!r}、"
                f"candidate 报 {cand_row.get('shape')!r}）——同 ALIGN_SHAPES 跑出来"
                "的 shape 清单必一致。修 align_command 后重测",
                error_class=ERROR_CONTRACT,
                alignment_failed_stage="compare",
            )
        ref_outputs = ref_row.get("outputs")
        cand_outputs = cand_row.get("outputs")
        if not isinstance(ref_outputs, list) or not isinstance(cand_outputs, list):
            return _alignment_fail(
                f"shape {shape} 的腿产物缺 outputs 数组（ALIGN_OUTPUT 契约）——"
                "数值门读不到可比的输出。修 align_command 的落盘形态后重测",
                error_class=ERROR_CONTRACT,
                alignment_failed_stage="compare",
            )
        dtype = str(ref_row.get("dtype") or "")
        if len(ref_outputs) != len(cand_outputs):
            shape_reports.append(
                {
                    "shape": shape,
                    "dtype": dtype,
                    "passed": False,
                    "reason": "output_arity",
                    "ref_outputs": len(ref_outputs),
                    "cand_outputs": len(cand_outputs),
                }
            )
            continue
        outputs = [
            _compare_output(ref_out, cand_out, dtype)
            for ref_out, cand_out in zip(ref_outputs, cand_outputs)
        ]
        shape_reports.append(
            {
                "shape": shape,
                "dtype": dtype,
                "outputs": outputs,
                "passed": all(row["passed"] for row in outputs),
            }
        )

    failures = [row for row in shape_reports if not row["passed"]]
    if failures:
        worst = failures[0]
        if worst.get("reason") == "output_arity":
            detail = (
                f"输出个数不一致（reference {worst['ref_outputs']} 个、candidate "
                f"{worst['cand_outputs']} 个）"
            )
        else:
            bad = next(
                (row for row in worst["outputs"] if not row["passed"]), None
            )
            detail = "判据（cosine > 0.999 或 MAE < dtype 容差）未过"
            if bad is not None:
                if bad.get("reason") == "output_arity":
                    detail = "输出元素数不一致"
                else:
                    parts = []
                    if bad.get("cosine") is not None:
                        parts.append(f"cosine={bad['cosine']:.6g}")
                    if bad.get("mae") is not None:
                        parts.append(f"mae={bad['mae']:.6g}")
                    if parts:
                        detail = (
                            "、".join(parts) + f"（容差 atol={bad['atol']:.6g}）"
                        )
                    if not bad.get("nan_inf_match", True):
                        detail += "；且 NaN/Inf 位型不一致"
        return _alignment_fail(
            f"参考对齐未过（首个不过的 shape {worst['shape']}：{detail}）——候选栈"
            "对该 shape 的输出偏离语义参考实现超出判据。两腿完整产物在 "
            f"{ref_path.name} / {cand_path.name}，对读后修编辑再触发测量；判据口径"
            "见 SKILL.md Step 2（Cosine Similarity > 0.999 或 MAE < dtype 容差）",
            alignment_shapes=len(shape_reports),
            alignment_failed_stage="compare",
        )

    record_payload = {
        "fingerprint": facts.fingerprint,
        "op": op,
        "seed": ALIGN_SEED,
        "command": command if isinstance(command, str) else list(command),
        "shapes": shapes,
        "results": shape_reports,
        "passed": True,
        "cand_leg_reused": reuse_cand,
    }
    record_path.write_text(
        json.dumps(record_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _append_log(
        log_path, f"[done] 对齐通过（{len(shape_reports)} shape）\n\n"
    )
    metrics: dict[str, Any] = {
        "aligned": True,
        "alignment_shapes": len(shape_reports),
    }
    if reuse_cand:
        metrics["cand_leg_reused"] = True
    return RebuildOutcome(ok=True, metrics=metrics)


# ------------------------------------------------------------ 生效门


_LEDGER_LINE_RE = re.compile(r"^\s*(?:\d+:\s*)?file=(\S+)")


def _load_ledger(stderr: str | None) -> list[str]:
    """入：腿进程 stderr（带 LD_DEBUG=files）。出：加载账——``file=`` 行的路径
    清单（去重保序）。动态加载器把每个解析过的共享件都打一行 ``file=``，这就是
    「测量进程真的加载了什么」的机器事实；加载账只认它，不猜不补。

    glibc 实机形态每行带 PID 前缀（``    616461:\\tfile=libx.so [0]; …``，
    1.95 真机 LD_DEBUG=files 直证）——正则的 ``(?:\\d+:\\s*)?`` 段吃它；无前缀
    形态（旧夹具/部分平台）照旧命中。
    """
    paths: list[str] = []
    for line in (stderr or "").splitlines():
        match = _LEDGER_LINE_RE.match(line)
        if match and match.group(1) not in paths:
            paths.append(match.group(1))
    return paths


def _ledger_hit(paths: list[str], artifact: str, check: str) -> str | None:
    """入：加载账、申报件、匹配规则。出：命中的账内路径；未中 None。

    词表（``EFFECTIVENESS_CHECKS``）：``basename``＝账内行文件名全等（松——
    同名件在哪个路径都算）；``path_suffix``＝账内路径以申报后缀**按路径部件**
    收尾（严——``/x/mylib.so`` 顶不了 ``/x/lib.so`` 的后缀；隔离安装根确定时
    它能钉住「新装那一份」）。any-hit 假绿在词表层面不存在：只认申报件自身的
    file 行，账里加载了别的件命中不了申报件（M1 病灶：vendor 同名份预载命中
    名字而主派件没换——申报 path_suffix 钉主派件即判负）。
    """
    if check == "basename":
        for path in paths:
            if os.path.basename(path) == artifact:
                return path
        return None
    for path in paths:
        if path == artifact or path.endswith("/" + artifact):
            return path
    return None


def ensure_effective(
    deps: ExecutorDeps,
    round_dir: Path | str,
    *,
    facts: EditFacts,
    op: str,
    scope: dict[str, Any] | None,
    cand_env: dict[str, str] | None,
    cwd: str | None = None,
) -> RebuildOutcome:
    """生效门：测量前核验编辑产物真的被测量进程加载——编译成功不等于生效。

    病灶（27B 复选弧 M1）：改 common 内核代码编出 libopapi_nn.so，vendor 份经
    ASCEND_CUSTOM_OPP_PATH 预载命中了名字，而 op_api 主派件根本没换——重建环
    全绿、读数盖旧栈。本门把「生效」从树归属章（那是「哪棵树编的」）推进到
    加载账事实（这是「测量进程加载了什么」）：探针＝cand 对齐腿带 LD_DEBUG=files
    先行一跑，加载账（stderr 的 ``file=`` 行）核对 scope 冻结的
    ``effectiveness`` 声明（{artifact, check}，op.plan 给、随基线冻进 scope）。

    挂点在 :func:`ensure_rebuilt` 成功之后、:func:`ensure_aligned` 之前（两个
    测量执行器各调一次）。跳过判定与重建同构：无可归属编辑、纯 .py 触面照旧
    跳过；scope 未声明 effectiveness 时仅 csrc/cann_builtin 两类 fail-loud
    （必填集 ``EFFECTIVENESS_REQUIRED_CLASSES``——提案面判不了编辑树的编译
    形态，形态判定在树上，必填性在此拦，与 align_command 的必填性同一条执行器
    fail-loud 先例），其余类跳过不拦（声明了才探）。shapes/align_command 缺席
    时让位（对齐门紧随其后会对同一缺口给出更具体的拒文，不重复第二份）。

    出：命中→结论落 ``effectiveness.json``（幂等键＝指纹＋声明＋腿契约——换过
    artifact/check/shapes/命令的旧绿不吃）、cand 腿产物留盘供对齐门复用（对齐门
    只补 reference 腿，一腿两判零额外测量）；未命中→拒收（拒文带期望件与实际
    加载账摘录＝复活素材）、结论件与探针腿产物一并清掉（失败无绿可复用）；
    探针腿自身没跑成（崩/没守输出契约）→ 按 alignment 阶段失败——那是量具面
    的病，修好重测即可，**不**烧候选（候选烧在「腿跑成了而账里没有申报件」）。

    perf 基准腿永不带 LD_DEBUG（量具不失真）：探针环境只进这一条 cand 腿，
    测量子进程与基准测量照旧。
    """
    base = Path(round_dir)
    if facts.fingerprint is None:
        return RebuildOutcome(
            ok=True,
            metrics={
                "effective": False,
                "effectiveness_skip_reason": "no_edit",
            },
        )
    if all(name.endswith(".py") for name in facts.touched):
        return RebuildOutcome(
            ok=True,
            metrics={
                "effective": False,
                "effectiveness_skip_reason": "python_only",
            },
        )
    tree = Path(facts.tree) if facts.tree else None
    if tree is not None and tree.is_dir():
        cls, _root = classify_tree_form(tree)
    else:
        cls = ""
    declared = scope.get("effectiveness") if isinstance(scope, dict) else None
    shapes = scope.get("shapes_topn") if isinstance(scope, dict) else None
    command = scope.get("align_command") if isinstance(scope, dict) else None
    # 腿就绪判据（与 ensure_aligned 的 fail-loud 条件同源）：shapes/命令齐才有
    # 可跑的探针腿。没就绪时让位——对齐门紧随其后会对同一缺口给出更具体的拒文
    # （先跑基线/重提 op.plan），不在此重复第二份
    leg_ready = bool(shapes) and isinstance(shapes, list) and (
        command is not None
        and command != ""
        and command != []
        and (not isinstance(command, list) or bool(command))
    )
    if declared is None:
        if leg_ready and cls in EFFECTIVENESS_REQUIRED_CLASSES:
            return _effectiveness_fail(
                f"编辑树编译链（{cls}）的产物走系统加载器，编译成功不等于生效，"
                "而 op.plan 未声明生效判据（effectiveness）——静默放行就是把"
                "「装没装进去」当「生效了」（M1 病灶：vendor 同名份预载命中名字，"
                "主派件没换，读数盖旧栈）。重提 op.plan 补 "
                "effectiveness={artifact: 期望命中加载账的件, check: "
                "basename|path_suffix}（csrc／ops-* 隔离安装根确定，建议 "
                "path_suffix 钉住安装根下的那份，别让同名 vendor 份顶账）后重派"
                "（基线按新口径重冻 scope）",
                error_class=ERROR_CONTRACT,
            )
        return RebuildOutcome(
            ok=True,
            metrics={
                "effective": False,
                "effectiveness_skip_reason": (
                    "no_align_leg" if not leg_ready else "not_declared"
                ),
            },
        )
    artifact = declared.get("artifact") if isinstance(declared, dict) else None
    check = declared.get("check") if isinstance(declared, dict) else None
    if (
        not isinstance(artifact, str)
        or not artifact.strip()
        or artifact != artifact.strip()
        or check not in EFFECTIVENESS_CHECKS
    ):
        return _effectiveness_fail(
            f"scope 冻结的 effectiveness 形态不合法（{declared!r}）——须为 "
            "{artifact: 非空件名（不带首尾空白）, check: basename|path_suffix}。"
            "重提 op.plan 修正后重派（基线按新口径重冻 scope）",
            error_class=ERROR_CONTRACT,
        )
    if not leg_ready:
        # 声明在而腿没就绪：探针无从跑起，让位给对齐门的拒文（shapes/命令的
        # 修法指路在那一侧），声明本身已过形态关、不是本门的病灶
        return RebuildOutcome(
            ok=True,
            metrics={
                "effective": False,
                "effectiveness_skip_reason": "no_align_leg",
            },
        )
    if isinstance(command, str):
        argv = ["bash", "-c", command]
    elif isinstance(command, list) and command:
        argv = [str(item) for item in command]
    else:
        return RebuildOutcome(
            ok=True,
            metrics={
                "effective": False,
                "effectiveness_skip_reason": "no_align_leg",
            },
        )

    shapes_json = json.dumps(shapes, ensure_ascii=False)
    contract = {"shapes": shapes, "seed": ALIGN_SEED, "command": argv}
    doc_path = base / EFFECTIVENESS_DOC
    record = _json_or(doc_path)
    if (
        isinstance(record, dict)
        and record.get("fingerprint") == facts.fingerprint
        and record.get("artifact") == artifact
        and record.get("check") == check
        and record.get("contract") == contract
    ):
        _append_log(
            base / "rebuild.log",
            "[skip] 生效结论在（指纹＋声明＋腿契约一致），跳过探针\n\n",
        )
        return RebuildOutcome(
            ok=True,
            metrics={"effective": True, "effectiveness_skip_reason": "fresh"},
        )

    base.mkdir(parents=True, exist_ok=True)
    log_path = base / "rebuild.log"
    output_path = base / "alignment_cand.json"
    probe_env = dict(cand_env) if cand_env else dict(os.environ)
    probe_env[LD_DEBUG_ENV] = LD_DEBUG_VALUE
    leg_doc, error, kind, ledger_text = _run_align_leg(
        deps,
        argv,
        leg="candidate",
        output_path=output_path,
        shapes_json=shapes_json,
        base_env=probe_env,
        cwd=cwd,
        log_path=log_path,
        stage="effective_probe",
    )
    if leg_doc is None:
        # 探针腿没跑成＝量具/harness 面（与对齐腿崩同族）——修好重测即可，不是
        # 生效判决：按 alignment 阶段报，不烧候选
        return _alignment_fail(
            f"生效探针（candidate 腿）没跑成：{error}——生效门没判、读数没有数值"
            f"门背书。完整过程账 {log_path}；修 align_command（或其调用的 "
            "harness/环境）后重测",
            error_class=ERROR_BUILD if kind == "command" else ERROR_CONTRACT,
            alignment_failed_stage="effective_probe",
        )
    ledger = _load_ledger(ledger_text)
    hit = _ledger_hit(ledger, artifact, check)
    if hit is None:
        # 判负：结论件与探针腿产物一并清——失败无绿可复用（对齐门的复用判据要
        # 结论件在场，路由面也会在本任务失败处截住，这里清是留干净现场）
        for stale in (doc_path, output_path):
            if stale.exists():
                stale.unlink()
        shown = ledger[:8]
        ledger_note = (
            "；".join(shown) if shown else "（账为空——LD_DEBUG 没打出 file= 行）"
        )
        return _effectiveness_fail(
            f"生效门判负：编辑声明的生效件 {artifact!r}（check={check}）未在测量"
            "进程加载账命中——编译成功不等于生效，此刻测到的读数盖的是旧栈。实际"
            f"加载账（前 {len(shown)} 条）：{ledger_note}。核对三处后带新证据重提"
            "（env_or_build 拒因可复活）：①申报件与 check 是否钉对了那份（vendor "
            "同名份会顶账，用 path_suffix 钉安装根下的主派件）；②产物真装进测量"
            "进程可见的路径没有（ASCEND_CUSTOM_OPP_PATH／隔离安装根／csrc 包内 "
            "vendors）；③编辑是否真落在会编进该件的源码上（改了没人编进去的文件"
            "＝编译成功也不生效）",
            expected_artifact=artifact,
            check=check,
            ledger=ledger[:20],
        )
    record_payload = {
        "fingerprint": facts.fingerprint,
        "op": op,
        "artifact": artifact,
        "check": check,
        "contract": contract,
        "hit": hit,
        "ledger": ledger[:50],
        "passed": True,
        "at": time.time(),
    }
    doc_path.write_text(
        json.dumps(record_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _append_log(log_path, f"[done] 生效门命中：{hit}\n\n")
    return RebuildOutcome(
        ok=True,
        metrics={"effective": True, "matched_artifact": hit},
    )
