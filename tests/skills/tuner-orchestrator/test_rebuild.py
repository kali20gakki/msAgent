"""预量重建环（刀8）：测量前把当前编辑树编译进栈——读数才是新栈的。

27B 病灶的回归面：agent 改 CANN ops-nn 的 op_host 路由谓词（C++），测量执行器
面没有编译步骤，16-19s 的读数盖的是装机那份预编译遗留件（perf-0047 -0.034%
幻影）。本文件钉五组事实：

一、**触面判据**：全 .py 触面跳过（python_only，新进程即生效）、无可归属编辑
跳过（no_edit，与盖章 None 同一语义）——纯 python 是例外不是漏洞；
二、**两条编译链的矩阵与注入**：ops-* 出 .run 包、隔离安装、
ASCEND_CUSTOM_OPP_PATH 前置注入测量子进程；csrc 产物装包内、无需注入；独立
AscendC 工程按树形态细分；
三、**stamp 幂等**：同指纹且产物在跳过（双通道复测零重复编译），指纹变或产物
丢失必重编；盖章与重建同源（stamp 的指纹＝om.round_edit_fingerprint）；
四、**fail-loud**：编译失败＝build_failed 族、拒文带日志尾与「修你的编辑」
出路、metrics 带 failure_stage=rebuild（预算收窄的判据在 test_run_test）；
五、**挂点纪律**：baseline 不挂环（基线测的就是装机原栈）；
六、**参考对齐门（Step 2 增量）**：kernel/C++ 轮重建成功后、测量子进程前过
两腿数值门——reference 腿（语义参考）不注入、candidate 腿注入重建环境，判据
Cosine > 0.999 或 MAE < dtype 容差；未过＝accuracy_mismatch 族（预算判据在
test_run_test），同指纹有结论不重跑两腿（幂等），scope 缺 shapes_topn/
align_command 拒收指路；
七、**生效门（生效门批件）**：探针＝candidate 对齐腿带 LD_DEBUG=files 先行
一跑，加载账（stderr ``file=`` 行）核对 scope 冻的 effectiveness 申报——命中
落结论件、cand 腿产物交对齐门复用（一腿两判）；未命中＝env_or_build 族
（failure_stage=effectiveness，可复活）；csrc/cann_builtin 未声明 fail-loud；
探针腿崩＝alignment 族（量具面病，不烧候选）；LD_DEBUG 只进探针腿。

编译链全假件（build.sh／.run 安装器／build_aclnn.sh 按命令形态应答并铺产物），
Windows 可跑——真机编译行为属装机验收面，不在单测面。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.executors import operator as op_exec
from msagent.tuner_orchestrator.executors import rebuild as rb
from msagent.tuner_orchestrator.executors.base import (
    ERROR_BUILD,
    ERROR_CONTRACT,
    ExecutorDeps,
)
from msagent.tuner_orchestrator.phases import op_machine as om

from test_executors import FakeScripts, make_context, make_deps

OP = "Demo"

# 生效门默认申报（生效门批件）：kernel 类测试 scope 的缺省声明——BuildScripts
# 的默认加载账带同名件（探针命中），判负/词表用例自带覆盖。只读，勿原地改
_DEFAULT_EFFECTIVENESS: dict[str, str] = {
    "artifact": "libdemo_op.so",
    "check": "basename",
}


def _stamp_future(path: Path) -> None:
    """给假件产物盖未来时间戳——新鲜度判据是 mtime≥编译起点，Windows 定时器
    粒度（约 15.6ms）与文件系统 mtime 的边界抖动会让「刚写下的文件」偶发落在
    起点之前；真机编译以分钟计无此问题，假件用未来戳把边界钉死。"""
    future = time.time() + 60
    os.utime(path, (future, future))


# ---------------------------------------------------------------- 脚手架


class BuildScripts(FakeScripts):
    """按命令形态应答的假编译环境（含对齐两腿假件，刀8 Step 2）。

    ``build.sh`` 出新 .run 包、``.run`` 安装器铺 vendors、``build_aclnn.sh`` 铺
    包内产物（路径含算子名——新鲜度扫描的判据）；git 走假 git 的可信默认；其余
    按测量命令回带耗时的输出。env 逐次记录——注入断言靠它（``env=`` 是整体
    替换，进没进测量子进程只有这里看得见）。

    对齐腿按 env 里的 ``ALIGN_LEG`` 认（命令本体与测量命令无法从形态区分，腿
    身份是唯一判据）：默认两腿写同一份值（对齐过），``align_values`` 按腿改值
    （不匹配用例），``align_exit``/``align_write``/``align_raw``/``align_docs``
    模拟腿崩/没落盘/非 JSON/自定义产物四种契约破坏。腿的 env 逐次记进
    ``align_calls``——两腿注入差异的断言靠它。

    生效探针（生效门批件）：env 带 ``LD_DEBUG`` 的腿是探针——stderr 回带
    ``file=`` 加载账（LD_DEBUG=files 的真实输出形态＝glibc 每行带 PID 前缀，
    真机 1.95 直证；曾以无前缀合成形态喂账致夹具盲区——正则同步翻真）。默认
    账带默认申报件（探针命中），``eff_ledger`` 覆盖（vendor 顶账判负等用例）。
    """

    def __init__(
        self,
        *,
        build_ok: bool = True,
        behaviors: dict[str, Any] | None = None,
        align_values: dict[str, list[float]] | None = None,
        align_exit: int = 0,
        align_write: bool = True,
        align_raw: str | None = None,
        align_docs: dict[str, Any] | None = None,
        eff_ledger: list[str] | None = None,
        csrc_products: int = 1,
    ) -> None:
        super().__init__(behaviors or {})
        self.build_ok = build_ok
        self.align_values = align_values or {}
        self.align_exit = align_exit
        self.align_write = align_write
        self.align_raw = align_raw
        self.align_docs = align_docs or {}
        self.eff_ledger = eff_ledger
        self.csrc_products = csrc_products
        self.envs: list[dict[str, str] | None] = []
        self.build_calls: list[list[str]] = []
        self.install_calls: list[list[str]] = []
        self.align_calls: list[dict[str, str]] = []

    def _executor(
        self, command: list[str], *, cwd: Any, env: Any, timeout: Any
    ) -> tuple[int, str, str]:
        command = list(command)
        self.calls.append(("<direct>", command))
        self.envs.append(dict(env) if env else None)
        if isinstance(env, dict) and rb.ALIGN_LEG_ENV in env:
            leg = str(env[rb.ALIGN_LEG_ENV])
            self.align_calls.append(dict(env))
            if self.align_exit:
                return self.align_exit, "", "align harness crashed (stack dumped)"
            if self.align_write:
                if self.align_raw is not None:
                    payload = self.align_raw
                elif leg in self.align_docs:
                    payload = json.dumps(self.align_docs[leg])
                else:
                    values = self.align_values.get(leg) or [1.0, 2.0, 3.0, 4.0]
                    shapes = json.loads(str(env[rb.ALIGN_SHAPES_ENV]))
                    payload = json.dumps(
                        {
                            "results": [
                                {
                                    "shape": str(
                                        row[0]
                                        if isinstance(row, (list, tuple))
                                        else row
                                    ),
                                    "dtype": "torch.float16",
                                    "outputs": [list(values)],
                                }
                                for row in shapes
                            ]
                        }
                    )
                Path(str(env[rb.ALIGN_OUTPUT_ENV])).write_text(
                    payload, encoding="utf-8"
                )
            stderr = ""
            if rb.LD_DEBUG_ENV in env:
                paths = self.eff_ledger
                if paths is None:
                    paths = [
                        "/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/"
                        "custom_nn_demo/op_api/lib/libdemo_op.so"
                    ]
                # glibc 实机形态：每行 PID 前缀（1.95 真机 LD_DEBUG=files 直证）
                stderr = "\n".join(
                    f"    4242:\tfile={p} [0];  generating link map"
                    for p in paths
                )
            return 0, "aligned", stderr
        if command[:2] == ["bash", "build.sh"]:
            self.build_calls.append(command)
            if not self.build_ok:
                return 1, "", "cc1: error: unrecognized command line option '-Wno-oops'"
            run = Path(cwd) / "build_out" / "cann-ops-nn-custom_demo_linux-aarch64.run"
            run.parent.mkdir(parents=True, exist_ok=True)
            run.write_text("pkg", encoding="utf-8")
            _stamp_future(run)
            return 0, "built", ""
        if command[0] == "bash" and len(command) > 1 and str(command[1]).endswith(".run"):
            self.install_calls.append(command)
            install = next(
                item.split("=", 1)[1]
                for item in command
                if str(item).startswith("--install-path=")
            )
            vendors = Path(install) / "vendors" / "custom_nn_demo"
            vendors.mkdir(parents=True, exist_ok=True)
            return 0, "installed", ""
        if len(command) > 1 and "build_aclnn.sh" in str(command[1]):
            self.build_calls.append(command)
            if not self.build_ok:
                return 2, "", "make: *** [kernel] Error 1"
            base = (
                Path(cwd)
                / "vllm_ascend"
                / "_cann_ops_custom"
                / "vendors"
                / "custom_transformer"
                / OP
            )
            base.mkdir(parents=True, exist_ok=True)
            # csrc_products＞1 时多铺几件（路径都含算子名）：钉「stamp 记全量
            # 产物」的账本完整性面——fresh[:20] 截断年代 25 件只记账 20 件
            products = [base / f"kernel_{OP}.so"] + [
                base / f"gen_extra_{i}.o" for i in range(self.csrc_products - 1)
            ]
            for fresh in products:
                fresh.write_text("so", encoding="utf-8")
                _stamp_future(fresh)
            return 0, "built", ""
        if command[0] == "git":
            return self._fake_git(command)
        return 0, "kernel_avg_us=42.0\n", ""


def _fake_result_saver(args: list[str], output_path: Any) -> tuple[int, str, str]:
    """按 result_saver 契约落结果件——perf 的收益计算要读回它写的数。"""
    data: dict[str, str] = {}
    index = 0
    while index + 1 < len(args):
        if str(args[index]).startswith("--"):
            data[str(args[index])[2:]] = str(args[index + 1])
            index += 2
        else:
            index += 1
    variant = data.get("variant", "seed")
    out = Path(data["output"]) / f"{variant}_event_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "op": data.get("op"),
                "variant": variant,
                "kernel_avg_us": float(data.get("kernel-avg-us", 0)),
            }
        ),
        encoding="utf-8",
    )
    return 0, "saved", ""


def _ops_tree(tmp_path: Path, name: str = "ops-nn") -> Path:
    """出：CANN ops-* 形态的编辑树（build.sh＋op_host）。"""
    tree = tmp_path / "trees" / name
    (tree / "op_host").mkdir(parents=True)
    (tree / "build.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    return tree


def _csrc_tree(tmp_path: Path) -> Path:
    """出：vllm-ascend 形态的编辑树（csrc/build_aclnn.sh）。"""
    tree = tmp_path / "trees" / "vllm-ascend"
    (tree / "csrc").mkdir(parents=True)
    (tree / "csrc" / "build_aclnn.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    return tree


def _seed_round(
    run_dir: Path,
    *,
    tree: Path | None,
    touched: str = "ops-nn/op_host/demo.cc",
    op: str = OP,
    edit_round: int = 1,
) -> Path:
    """出：摆好 patch.diff＋edit.json 的轮产物目录（提交后的机器通道形态）。"""
    rd = run_dir / "round-1" / "tuning" / op / "rounds" / str(edit_round)
    rd.mkdir(parents=True, exist_ok=True)
    edit: dict[str, Any] = {"variable": "v1", "untracked_not_in_diff": []}
    if tree is not None:
        edit["tree"] = str(tree)
    (rd / "patch.diff").write_text(
        f"diff --git a/{touched} b/{touched}\n", encoding="utf-8"
    )
    (rd / "edit.json").write_text(json.dumps(edit), encoding="utf-8")
    return rd


def _seed_resolved(run_dir: Path, *, root: Path) -> None:
    """摆配置解析产物：soc 代际＋仓根（无 torch_npu_python——import 交叉验证放行）。"""
    path = run_dir / "baseline" / "resolved.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"soc": "a2", "vllm_ascend_root": str(root), "npu_devices": "0"}),
        encoding="utf-8",
    )


def _run_accuracy(deps: ExecutorDeps, *, tree: Path) -> Any:
    return op_exec.accuracy(
        make_context(
            "op.accuracy",
            {
                "op": OP,
                "round_no": 1,
                "edit_round": 1,
                "command": ["python", "acc.py"],
                "cwd": str(tree),
                "npu_devices": "0",
            },
        ),
        deps,
    )


def _seed_scope(
    run_dir: Path,
    *,
    tree: Path,
    align_command: Any = ("python", "align.py"),
    effectiveness: Any = _DEFAULT_EFFECTIVENESS,
) -> Path:
    """摆基线冻下的 scope.json（对齐门读 shapes_topn 与 align_command 两键）。

    ``align_command=None`` 时该键不落盘——「scope 在而无对齐命令」的拒收面用。
    ``effectiveness`` 默认带申报（kernel 类必填，生效门批件）——传 None 得
    「未声明」形态（必填 fail-loud／非必填跳过用）。
    """
    base = run_dir / "round-1" / "tuning" / OP
    base.mkdir(parents=True, exist_ok=True)
    scope: dict[str, Any] = {
        "shapes_topn": [["8,157", "int64"]],
        "soc": "a2",
        "cwd": str(tree),
        "benchmark_command": ["python", "bench.py"],
        "timing_regex": r"kernel_avg_us=([0-9.]+)",
        "timing_direction": "lower",
    }
    if align_command is not None:
        scope["align_command"] = list(align_command)
    if effectiveness is not None:
        scope["effectiveness"] = dict(effectiveness)
    (base / "scope.json").write_text(json.dumps(scope), encoding="utf-8")
    return base


# ---------------------------------------------------------------- 触面判据


def test_python_only_touched_files_skip_the_ring(tmp_path):
    """全 .py 触面不编译：新进程即生效，重建环按构造跳过。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts())
    _seed_resolved(deps.run_dir, root=tree)
    rd = _seed_round(deps.run_dir, tree=tree, touched="vllm/engine/layernorm.py")

    result = _run_accuracy(deps, tree=tree)

    assert result.ok, result.error
    assert result.metrics["rebuild_skip_reason"] == "python_only"
    assert result.metrics["rebuilt"] is False
    assert deps.scripts.build_calls == []  # 没碰编译链
    assert deps.scripts.align_calls == []  # 对齐门同构跳过（数值走既有精度测试）
    assert not (rd / "rebuild_stamp.json").exists()  # 跳过不落 stamp


def test_no_edit_to_attribute_skips_the_ring(tmp_path):
    """无可归属编辑（无 patch、工作树干净）跳过——与盖章 None 同一语义。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(tmp_path, FakeScripts())
    _seed_resolved(deps.run_dir, root=tree)

    result = _run_accuracy(deps, tree=tree)

    assert result.ok, result.error
    assert result.metrics["rebuild_skip_reason"] == "no_edit"
    assert result.metrics["rebuilt"] is False


def test_a_patch_without_file_headers_fails_loud(tmp_path):
    """有指纹而触面解析为空：重建与否判不了，拒收并指路。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts())
    _seed_resolved(deps.run_dir, root=tree)
    rd = _seed_round(deps.run_dir, tree=tree)
    (rd / "patch.diff").write_text("diff a\n", encoding="utf-8")

    result = _run_accuracy(deps, tree=tree)

    assert result.status == "failed" and result.error_class == ERROR_CONTRACT
    assert "触面解析为空" in result.error
    assert result.metrics["failure_stage"] == "rebuild"
    assert deps.scripts.build_calls == []


# ---------------------------------------------------------------- 编译链与注入


def test_ops_edit_is_rebuilt_and_injected_into_the_measurement(tmp_path):
    """ops-* 触面：出包、隔离安装、OPP 路径前置进测量子进程；stamp 同源盖章。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts())
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    rd = _seed_round(deps.run_dir, tree=tree)

    result = _run_accuracy(deps, tree=tree)

    assert result.ok, result.error
    assert result.metrics["rebuilt"] is True
    assert result.metrics["rebuild_class"] == "cann_builtin"
    assert result.metrics["install_path"].endswith("rebuild-opp")
    # 命令矩阵：build.sh --pkg 按 soc 家族级名出单算子包，.run 隔离安装到轮产物
    assert deps.scripts.build_calls == [
        ["bash", "build.sh", "--pkg", "--soc=ascend910b", f"--ops={OP}"]
    ]
    assert len(deps.scripts.install_calls) == 1
    assert deps.scripts.install_calls[0][0] == "bash"
    assert deps.scripts.install_calls[0][-1].endswith(f"--install-path={rd / 'rebuild-opp'}")
    # 对齐两腿（Step 2）＋生效探针先行（生效门批件）：探针＝candidate 腿带
    # LD_DEBUG 先跑一跑出加载账，对齐门复用其产物——align_calls 序＝
    # [探针(candidate), reference]；reference 不注入、candidate 注入——cand 腿
    # 与测量子进程看同一份栈；同 seed 同 shapes 才可比
    assert [c[rb.ALIGN_LEG_ENV] for c in deps.scripts.align_calls] == [
        "candidate",
        "reference",
    ]
    probe_env, ref_env = deps.scripts.align_calls
    cand_env = probe_env
    assert probe_env[rb.LD_DEBUG_ENV] == "files"  # 探针自带加载账抓取
    assert rb.LD_DEBUG_ENV not in ref_env  # 语义参考不带探针
    assert ref_env[rb.ALIGN_OUTPUT_ENV].endswith("alignment_ref.json")
    assert cand_env[rb.ALIGN_OUTPUT_ENV].endswith("alignment_cand.json")
    assert "ASCEND_CUSTOM_OPP_PATH" not in ref_env  # 语义参考不依赖被测栈
    assert "rebuild-opp" in cand_env["ASCEND_CUSTOM_OPP_PATH"]
    assert ref_env[rb.ALIGN_SEED_ENV] == cand_env[rb.ALIGN_SEED_ENV] == str(rb.ALIGN_SEED)
    assert json.loads(ref_env[rb.ALIGN_SHAPES_ENV]) == [["8,157", "int64"]]
    assert result.metrics["aligned"] is True
    assert result.metrics["alignment_shapes"] == 1
    # 结论件带指纹（幂等键）：与盖章/stamp 同源
    record = json.loads((rd / "alignment.json").read_text(encoding="utf-8"))
    assert record["passed"] is True
    assert record["fingerprint"] == om.round_edit_fingerprint(rd)
    assert record["results"][0]["shape"] == "8,157"
    # 注入进了测量子进程（env= 整体替换，进没进只有 envs 看得见）
    measure_env = deps.scripts.envs[-1]
    assert measure_env is not None
    assert "rebuild-opp" in measure_env["ASCEND_CUSTOM_OPP_PATH"]
    assert "custom_nn_demo" in measure_env["ASCEND_CUSTOM_OPP_PATH"]
    assert measure_env["ASCEND_RT_VISIBLE_DEVICES"] == "0"  # 卡注入不受影响
    # stamp 与盖章同源：指纹＝om.round_edit_fingerprint，产物账在
    stamp = json.loads((rd / "rebuild_stamp.json").read_text(encoding="utf-8"))
    assert stamp["fingerprint"] == om.round_edit_fingerprint(rd)
    assert stamp["class"] == "cann_builtin"
    assert all(Path(item).exists() for item in stamp["artifacts"])
    # 过程账：命令＋安装路径都在
    log = (rd / "rebuild.log").read_text(encoding="utf-8")
    assert "[build_ops_pkg]" in log and "[install_pkg]" in log and "[done]" in log


def test_csrc_edit_is_rebuilt_without_injection(tmp_path):
    """csrc 触面：产物装进 Python 包内、运行时自 prepend——无需环境注入。"""
    tree = _csrc_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts())
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    _seed_round(deps.run_dir, tree=tree, touched="csrc/kernel_demo.cc")

    result = _run_accuracy(deps, tree=tree)

    assert result.ok, result.error
    assert result.metrics["rebuild_class"] == "vllm_ascend_csrc"
    assert result.metrics["rebuilt"] is True
    assert "install_path" not in result.metrics  # 没有隔离安装这回事
    assert len(deps.scripts.build_calls) == 1
    assert deps.scripts.build_calls[0][1].endswith("csrc/build_aclnn.sh")
    # csrc 的两腿都不注入：产物装包内、运行时自 prepend，cand 腿与测量子进程
    # 看到的已经是同一份栈；探针先行（生效门批件）
    assert len(deps.scripts.align_calls) == 2
    assert all(
        "ASCEND_CUSTOM_OPP_PATH" not in c for c in deps.scripts.align_calls
    )
    assert deps.scripts.align_calls[0][rb.LD_DEBUG_ENV] == "files"  # 探针腿
    assert result.metrics["aligned"] is True
    measure_env = deps.scripts.envs[-1]
    assert measure_env is not None
    assert "ASCEND_CUSTOM_OPP_PATH" not in measure_env  # 包内产物不注入
    assert measure_env["ASCEND_RT_VISIBLE_DEVICES"] == "0"


def test_stamp_ledgers_every_artifact_and_carries_the_edit_account(tmp_path):
    """stamp 是账不是日志（账本完整性刀）。产物面：记全量——``fresh[:20]``
    截断年代 25 件只记账 20 件，retire ``--purge`` 按 stamp 收账收不干净
    （170606 真机读数：20 项照删、数百文件残余靠人工 rm）。编辑面：
    ``tree``/``touched``/``created`` 三键随 stamp 持久——提交前死/退役的
    run 没有 patch.diff/edit.json，这三键是它唯一的树账。rebuild.log 的
    产物行另持 20 条上限（可读性），账与日志两回事。
    """
    tree = _csrc_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts(csrc_products=25))
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    rd = _seed_round(deps.run_dir, tree=tree, touched="csrc/kernel_demo.cc")

    result = _run_accuracy(deps, tree=tree)

    assert result.ok, result.error
    stamp = json.loads((rd / "rebuild_stamp.json").read_text(encoding="utf-8"))
    assert len(stamp["artifacts"]) == 25  # 全量记账：截断年代这里只有 20
    assert stamp["tree"] == str(tree)
    assert stamp["touched"] == ["csrc/kernel_demo.cc"]
    assert stamp["created"] == []  # round 通道：untracked_not_in_diff 空单


def test_stamp_carries_created_files_for_the_worktree_channel(tmp_path):
    """工作树现抄通道（run_test 会话内、编辑未提交）的编辑账也随 stamp 持久：
    ``touched`` 是合并面（含新建件）、``created`` 是其中的新建子集——retire
    据此放行已跟踪改动、按名单删新建件。该通道没有 edit.json，stamp 三键是
    它唯一的树账（170606 形状：csrc 编辑遗留堵下一个 run 的净树门）。
    """
    tree = _csrc_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts())
    _seed_resolved(deps.run_dir, root=tree)
    facts = rb.EditFacts(
        fingerprint="fp-ledger",
        tree=str(tree),
        touched=["csrc/kernel_demo.cc", "csrc/new_gen.py"],
        created=["csrc/new_gen.py"],
        source="worktree",
    )
    rd = deps.run_dir / "round-1" / "tuning" / OP / "rounds" / "1"
    rd.mkdir(parents=True)

    outcome = rb.ensure_rebuilt(deps, rd, facts=facts, op=OP)

    assert outcome.ok, outcome.error
    stamp = json.loads((rd / "rebuild_stamp.json").read_text(encoding="utf-8"))
    assert stamp["source"] == "worktree"
    assert stamp["tree"] == str(tree)
    assert stamp["touched"] == ["csrc/kernel_demo.cc", "csrc/new_gen.py"]
    assert stamp["created"] == ["csrc/new_gen.py"]


def test_standalone_project_is_classified_by_tree_form(tmp_path):
    """独立 AscendC 工程（build.sh＋op_host 而非 ops- 前缀）单独一类。"""
    tree = _ops_tree(tmp_path, name="ascendc-demo")
    deps = make_deps(tmp_path, BuildScripts())
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    _seed_round(deps.run_dir, tree=tree, touched="op_host/demo_tiling.cc")

    result = _run_accuracy(deps, tree=tree)

    assert result.ok, result.error
    assert result.metrics["rebuild_class"] == "standalone_ascendc"
    assert result.metrics["rebuilt"] is True
    assert result.metrics["aligned"] is True


def test_an_unclassifiable_tree_fails_loud(tmp_path):
    """认不出编译形态（无 build.sh/op_host/csrc）：拒收并指出路。"""
    tree = tmp_path / "trees" / "plain"
    tree.mkdir(parents=True)
    deps = make_deps(tmp_path, BuildScripts())
    _seed_resolved(deps.run_dir, root=tree)
    _seed_round(deps.run_dir, tree=tree, touched="src/kernel.cc")

    result = _run_accuracy(deps, tree=tree)

    assert result.status == "failed" and result.error_class == ERROR_CONTRACT
    assert "认不出编译形态" in result.error
    assert "可编译的工程" in result.error  # 出路在拒文里
    assert result.metrics["failure_stage"] == "rebuild"
    assert deps.scripts.build_calls == []


# ---------------------------------------------------------------- stamp 幂等


def test_a_fresh_stamp_short_circuits_the_second_channel(tmp_path):
    """同指纹且产物在：双通道复测零重复编译，注入照进（stamp 只记路径不记环境值）。

    对齐门同指纹幂等（Step 2）：accuracy 通道跑过两腿落了结论，perf 通道同指纹
    复测不重跑两腿——数值结论与编译产物一样按指纹复用。
    """
    tree = _ops_tree(tmp_path)
    scripts = BuildScripts(behaviors={"result_saver.py": _fake_result_saver})
    deps = make_deps(tmp_path, scripts)
    _seed_resolved(deps.run_dir, root=tree)
    rd = _seed_round(deps.run_dir, tree=tree)
    base = rd.parent.parent
    # perf 的口径与基线读数（收益计算读回 result 件）；shapes/align 是对齐门读的
    (base / "scope.json").write_text(
        json.dumps(
            {
                "timing": {"method": "npu_event", "warmup": 7, "repeat": 70},
                "soc": "a2",
                "mode": "board",
                "benchmark_command": ["python", "bench.py"],
                "timing_regex": r"kernel_avg_us=([0-9.]+)",
                "cwd": str(tree),
                "shapes_topn": [["8,157", "int64"]],
                "align_command": ["python", "align.py"],
                "effectiveness": dict(_DEFAULT_EFFECTIVENESS),
            }
        ),
        encoding="utf-8",
    )
    (base / "baseline").mkdir(parents=True, exist_ok=True)
    (base / "baseline" / "baseline_event_20261021T010000Z.json").write_text(
        json.dumps({"op": OP, "variant": "baseline", "kernel_avg_us": 100.0}),
        encoding="utf-8",
    )

    first = _run_accuracy(deps, tree=tree)
    assert first.ok, first.error
    assert first.metrics["rebuilt"] is True
    assert first.metrics["aligned"] is True
    build_count = len(scripts.build_calls)
    align_count = len(scripts.align_calls)
    assert build_count == 1
    assert align_count == 2

    second = op_exec.perf(
        make_context(
            "op.perf",
            {"op": OP, "round_no": 1, "edit_round": 1, "cwd": str(tree)},
        ),
        deps,
    )
    assert second.ok, second.error
    # stamp 命中：没再编译，但注入照进测量子进程
    assert second.metrics["rebuilt"] is False
    assert second.metrics["rebuild_skip_reason"] == "fresh_stamp"
    assert second.metrics["rebuild_class"] == "cann_builtin"
    # 对齐结论同样命中：同指纹不重跑两腿
    assert second.metrics["aligned"] is True
    assert second.metrics["alignment_skip_reason"] == "fresh_alignment"
    assert len(scripts.build_calls) == build_count
    assert len(scripts.align_calls) == align_count
    perf_env = scripts.envs[-1]
    assert perf_env is not None
    assert "rebuild-opp" in perf_env["ASCEND_CUSTOM_OPP_PATH"]
    # perf 全链真跑：读数经 result_saver 落盘、收益算得出
    assert second.metrics["speedup_pct"] == 58.0


def test_a_changed_fingerprint_rebuilds(tmp_path):
    """指纹变（同轮再落盘新编辑）：必重编——旧产物不能顶新编辑的读数。

    对齐门同判：指纹变＝新编辑，两腿重跑（旧数值结论不能顶新编辑的读数）。
    """
    tree = _ops_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts())
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    rd = _seed_round(deps.run_dir, tree=tree)

    first = _run_accuracy(deps, tree=tree)
    assert first.ok and first.metrics["rebuilt"] is True

    (rd / "patch.diff").write_text(
        "diff --git a/ops-nn/op_host/demo.cc b/ops-nn/op_host/demo.cc\n"
        "+ predicate flip\n",
        encoding="utf-8",
    )
    second = _run_accuracy(deps, tree=tree)
    assert second.ok, second.error
    assert second.metrics["rebuilt"] is True
    assert len(deps.scripts.build_calls) == 2  # 重编了
    assert len(deps.scripts.align_calls) == 4  # 两腿也重跑了
    stamp = json.loads((rd / "rebuild_stamp.json").read_text(encoding="utf-8"))
    assert stamp["fingerprint"] == om.round_edit_fingerprint(rd)  # 章翻新
    record = json.loads((rd / "alignment.json").read_text(encoding="utf-8"))
    assert record["fingerprint"] == om.round_edit_fingerprint(rd)  # 结论同翻新


def test_lost_artifacts_force_a_rebuild(tmp_path):
    """产物丢失（安装目录被清）：stamp 不认——重编重装。

    对齐结论仍认（指纹没变）：alignment.json 键的是编辑指纹，不是安装目录——
    重装出来的是同指纹的同产物，数值结论照旧成立。
    """
    tree = _ops_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts())
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    rd = _seed_round(deps.run_dir, tree=tree)

    first = _run_accuracy(deps, tree=tree)
    assert first.ok and first.metrics["rebuilt"] is True

    import shutil

    shutil.rmtree(rd / "rebuild-opp")
    second = _run_accuracy(deps, tree=tree)
    assert second.ok, second.error
    assert second.metrics["rebuilt"] is True
    assert len(deps.scripts.build_calls) == 2
    assert len(deps.scripts.install_calls) == 2
    assert len(deps.scripts.align_calls) == 2  # 两腿没重跑（指纹没变）


# ---------------------------------------------------------------- fail-loud


def test_a_failed_build_fails_loud_with_the_log_tail(tmp_path):
    """编译失败＝build_failed 族：拒文带日志尾与「修你的编辑」出路，预算不烧的
    判据（failure_stage=rebuild）在 metrics 里。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts(build_ok=False))
    _seed_resolved(deps.run_dir, root=tree)
    rd = _seed_round(deps.run_dir, tree=tree)

    result = _run_accuracy(deps, tree=tree)

    assert result.status == "failed" and result.error_class == ERROR_BUILD
    assert "cc1: error" in result.error  # 编译日志尾进了拒文
    assert "修你的编辑" in result.error  # 出路在
    assert "rebuild.log" in result.error  # 完整日志的指路在
    assert result.metrics == {
        "measured": False,
        "failure_stage": "rebuild",
        "rebuild_class": "cann_builtin",
        "rebuild_failed_stage": "build_ops_pkg",
    }
    log = (rd / "rebuild.log").read_text(encoding="utf-8")
    assert "[build_ops_pkg]" in log and "cc1: error" in log


# ---------------------------------------------------------------- 参考对齐门


def test_an_alignment_mismatch_fails_loud(tmp_path):
    """对齐未过＝accuracy_mismatch 族：拒文带最差 shape 读数与两腿产物指路，
    测量子进程没起（预算不烧的执行器侧事实），结论件不落（未过没有结论）。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(
        tmp_path,
        BuildScripts(
            align_values={"reference": [1.0, 2.0, 3.0, 4.0], "candidate": [1.0, 2.0, 3.0, 5.0]}
        ),
    )
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    rd = _seed_round(deps.run_dir, tree=tree)

    result = _run_accuracy(deps, tree=tree)

    assert result.status == "failed"
    assert result.error_class == "accuracy_mismatch"
    assert result.metrics == {
        "measured": False,
        "failure_stage": "alignment",
        "alignment_shapes": 1,
        "alignment_failed_stage": "compare",
    }
    assert "8,157" in result.error  # 最差 shape 在拒文里
    assert "cosine=" in result.error and "mae=" in result.error  # 读数在
    assert "alignment_ref.json" in result.error  # 两腿产物指路在
    assert "修编辑" in result.error  # 出路在
    # 测量子进程没起：envs 止步于 build/install/两腿（没有第 5 条）
    assert len(deps.scripts.envs) == 4
    # 两腿产物在（对读备查）、结论件不在（未过没有结论）
    assert (rd / "alignment_ref.json").is_file()
    assert (rd / "alignment_cand.json").is_file()
    assert not (rd / "alignment.json").exists()


def test_the_or_judgment_accepts_a_consistent_shape_change(tmp_path):
    """判据是「或」（SKILL.md:126）：整体缩放（cosine=1、MAE 爆表）过门——幅值
    偏差由 cosine 侧放行，两条路各救一半的合法数值噪声。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(
        tmp_path,
        BuildScripts(
            align_values={"reference": [1.0, 2.0, 3.0, 4.0], "candidate": [10.0, 20.0, 30.0, 40.0]}
        ),
    )
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    _seed_round(deps.run_dir, tree=tree)

    result = _run_accuracy(deps, tree=tree)

    assert result.ok, result.error
    assert result.metrics["aligned"] is True


def test_nan_inf_bit_pattern_mismatch_fails_the_gate(tmp_path):
    """NaN/Inf 位型是独立先决：一边 NaN 一边不是，数值比较没有意义——cosine=1
    也不过门。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(
        tmp_path,
        BuildScripts(
            align_values={"reference": [1.0, 2.0], "candidate": [1.0, float("nan")]}
        ),
    )
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    _seed_round(deps.run_dir, tree=tree)

    result = _run_accuracy(deps, tree=tree)

    assert result.status == "failed"
    assert result.error_class == "accuracy_mismatch"
    assert "NaN/Inf 位型不一致" in result.error


def test_alignment_without_scope_fails_loud(tmp_path):
    """kernel 类轮而 scope 缺席：对齐没有口径可读——拒收并指路先跑基线。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts())
    _seed_resolved(deps.run_dir, root=tree)
    _seed_round(deps.run_dir, tree=tree)

    result = _run_accuracy(deps, tree=tree)

    assert result.status == "failed" and result.error_class == ERROR_CONTRACT
    assert "scope.json 读不到" in result.error
    assert "先跑 op.baseline" in result.error
    assert result.metrics["failure_stage"] == "alignment"
    assert deps.scripts.align_calls == []


def test_scope_without_align_command_fails_loud(tmp_path):
    """scope 在而无 align_command（老盘升级形态）：kernel 类测量在门前被拦，
    拒文指路重提 op.plan——不设默认命令顶账。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts())
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree, align_command=None)
    _seed_round(deps.run_dir, tree=tree)

    result = _run_accuracy(deps, tree=tree)

    assert result.status == "failed" and result.error_class == ERROR_CONTRACT
    assert "无 align_command" in result.error
    assert "重提 op.plan" in result.error
    assert "ALIGN_LEG" in result.error  # 两腿契约随拒文告知
    assert result.metrics["failure_stage"] == "alignment"
    assert deps.scripts.align_calls == []


def test_an_alignment_leg_crash_is_build_family(tmp_path):
    """腿崩（退出码非 0）＝量具/环境面：build_failed 族（与基准命令跑不动同族，
    归连败账），拒文指路修 align_command 或环境。生效门批件下先跑的探针腿崩
    也同族同报——量具面的病不烧候选，stage 自报 effective_probe。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts(align_exit=3))
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    _seed_round(deps.run_dir, tree=tree)

    result = _run_accuracy(deps, tree=tree)

    assert result.status == "failed" and result.error_class == ERROR_BUILD
    assert "生效探针" in result.error
    assert "candidate 腿" in result.error
    assert "align harness crashed" in result.error  # 腿的日志尾进了拒文
    assert result.metrics == {
        "measured": False,
        "failure_stage": "alignment",
        "alignment_failed_stage": "effective_probe",
    }


def test_an_alignment_leg_that_ignores_the_output_contract_fails_loud(tmp_path):
    """腿退出码 0 但没落 ALIGN_OUTPUT：没守两腿契约＝contract_violation（提案的
    harness 没实现接口，修法在提案侧，与腿崩分开报）。生效门批件下先跑的探针
    腿同样受契约约束——探针腿没落盘即在此被拦。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts(align_write=False))
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    _seed_round(deps.run_dir, tree=tree)

    result = _run_accuracy(deps, tree=tree)

    assert result.status == "failed" and result.error_class == ERROR_CONTRACT
    assert "缺席或不是 JSON 对象" in result.error
    assert result.metrics["alignment_failed_stage"] == "effective_probe"


def test_leg_reports_that_disagree_on_shape_count_is_a_contract_failure(tmp_path):
    """两腿 results 行数不一致：harness 没按 ALIGN_SHAPES 迭代——契约面拒收。"""
    tree = _ops_tree(tmp_path)
    row = {"shape": "8,157", "dtype": "torch.float16", "outputs": [[1.0, 2.0]]}
    deps = make_deps(
        tmp_path,
        BuildScripts(
            align_docs={
                "reference": {"results": [row, dict(row, shape="16,314")]},
                "candidate": {"results": [row]},
            }
        ),
    )
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    _seed_round(deps.run_dir, tree=tree)

    result = _run_accuracy(deps, tree=tree)

    assert result.status == "failed" and result.error_class == ERROR_CONTRACT
    assert "行数不一致" in result.error
    assert result.metrics["alignment_failed_stage"] == "compare"


def test_alignment_is_idempotent_within_a_fingerprint(tmp_path):
    """同指纹重派（EV-1）：两腿不重跑、结论复用——数值结论与编译产物同按指纹
    幂等。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts())
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    _seed_round(deps.run_dir, tree=tree)

    first = _run_accuracy(deps, tree=tree)
    assert first.ok and first.metrics["aligned"] is True

    second = _run_accuracy(deps, tree=tree)
    assert second.ok, second.error
    assert second.metrics["aligned"] is True
    assert second.metrics["alignment_skip_reason"] == "fresh_alignment"
    assert len(deps.scripts.align_calls) == 2  # 两腿只在第一次跑
    rd = deps.run_dir / "round-1" / "tuning" / OP / "rounds" / "1"
    text = (rd / "rebuild.log").read_text(encoding="utf-8")
    assert "对齐结论在（指纹一致），跳过两腿" in text  # 幂等跳过有账


# ---------------------------------------------------------------- 挂点纪律


def test_baseline_is_not_hooked(tmp_path):
    """基线不挂环不挂门：基线测的就是装机原栈，触面再非 .py 也不编译不对齐。"""
    tree = _ops_tree(tmp_path)
    scripts = BuildScripts(behaviors={"result_saver.py": _fake_result_saver})
    deps = make_deps(tmp_path, scripts)
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    _seed_round(deps.run_dir, tree=tree)

    result = op_exec.baseline(
        make_context(
            "op.baseline",
            {
                "op": OP,
                "round_no": 1,
                "shapes_topn": [["8,157", "int64"]],
                "soc": "a2",
                "benchmark_command": ["python", "bench.py"],
                "timing_regex": r"kernel_avg_us=([0-9.]+)",
                "cwd": str(tree),
            },
        ),
        deps,
    )

    assert result.ok, result.error
    assert scripts.build_calls == []  # 环没挂在基线上
    assert scripts.align_calls == []  # 门也没挂在基线上（基线无编辑可指）


def test_device_env_merges_injections_with_the_full_table():
    """_device_env 的合并语义：注入必须带完整环境表——env= 是整体替换，返回
    None 会把注入静默丢掉，测量读的还是旧栈（可见卡教训的反向重演）。"""
    # 无卡无注入：继承（None）
    assert op_exec._device_env({}) is None
    # 注入而无卡：完整表——PATH 都在，不是只剩注入键
    env = op_exec._device_env({}, {"ASCEND_CUSTOM_OPP_PATH": "/x/vendors/custom_nn"})
    assert env is not None
    assert env["ASCEND_CUSTOM_OPP_PATH"] == "/x/vendors/custom_nn"
    assert "PATH" in env
    # 卡＋注入：两样都在
    env = op_exec._device_env(
        {"npu_devices": "0"}, {"ASCEND_CUSTOM_OPP_PATH": "/x/vendors/custom_nn"}
    )
    assert env["ASCEND_RT_VISIBLE_DEVICES"] == "0"
    assert env["ASCEND_CUSTOM_OPP_PATH"] == "/x/vendors/custom_nn"
    # 只卡：原行为不变
    env = op_exec._device_env({"npu_devices": "0"})
    assert env["ASCEND_RT_VISIBLE_DEVICES"] == "0"
    assert "ASCEND_CUSTOM_OPP_PATH" not in env


def test_empty_touched_refusal_names_the_channel_it_came_from(tmp_path):
    """触面为空的拒文须说对事实来自哪条通道（0032 同族：别对世界说假话）。

    worktree 源（run_test 会话内现抄）此前也套用「轮产物 patch.diff」的措辞——
    那句话指着一个根本不存在的文件，排障的人只能靠猜。两条通道的拒文各说各话
    是合理的，说错对方的事实不是。
    """
    deps = make_deps(tmp_path)
    facts = rb.EditFacts(
        fingerprint="abc123", tree=str(tmp_path), touched=[], source="worktree"
    )

    outcome = rb.ensure_rebuilt(deps, tmp_path / "rounds" / "1", facts=facts, op=OP)

    assert not outcome.ok
    assert outcome.error_class == ERROR_CONTRACT
    assert "工作树现抄" in outcome.error
    assert "patch.diff" not in outcome.error  # 不指一个不存在的文件
    assert outcome.metrics["failure_stage"] == "rebuild"


def test_unattributed_dirty_repos_are_refused_not_silently_skipped(tmp_path):
    """看得见改动却归属不了＝拒收，不能并进 no_edit（27B 病灶的无声那一面）。

    "真的没编辑"与"有编辑但不知是哪一棵"处置相反：前者测量照跑（基线轮的读数
    仍有意义），后者照跑就是把未重建的旧栈读数记在新编辑账上，而且不报错——
    正是预量重建环要防的那件事。拒文须把候选说清楚，排障才有下一步。
    """
    deps = make_deps(tmp_path)
    facts = rb.EditFacts(
        source="worktree",
        unattributed=[str(tmp_path / "cann-src" / "ops-nn"), str(tmp_path / "other")],
    )

    outcome = rb.ensure_rebuilt(deps, tmp_path / "rounds" / "1", facts=facts, op=OP)

    assert not outcome.ok
    assert outcome.error_class == ERROR_CONTRACT
    assert "ops-nn" in outcome.error
    assert "other" in outcome.error
    assert "不猜" in outcome.error
    assert outcome.metrics["failure_stage"] == "rebuild"
    assert outcome.metrics["measured"] is False


def test_layered_operator_repo_is_recognised_as_a_package_form(tmp_path):
    """算子按类目分层的仓也判得出形态（真机 cann-ops-nn 直测）。

    旧判据要求 op_host 就在仓根下。真机 ops-nn 的布局是 matmul/<op>/op_host——
    根下只有类目目录与 build.sh，于是形态判不出来，重建环在「认不出编译形态」
    处拒收一棵标准算子仓。限深扫目录（不认类目名：类目是约定、op_host 是结构
    事实）。
    """
    root = tmp_path / "ops-nn"
    (root / "matmul" / "mat_mul_v3" / "op_host").mkdir(parents=True)
    (root / "activation" / "gelu" / "op_kernel").mkdir(parents=True)
    (root / "build.sh").write_text("#!/bin/bash\n", encoding="utf-8")

    cls, hit = rb.classify_tree_form(root)

    assert cls == rb.CLASS_CANN_BUILTIN
    assert hit == root


def test_a_repo_without_any_op_host_is_still_unrecognised(tmp_path):
    """没有 op_host 的仓仍判不出形态：放宽的是深度，不是判据本身。"""
    root = tmp_path / "ops-nn"
    (root / "matmul" / "mat_mul_v3" / "src").mkdir(parents=True)
    (root / "build.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (root / ".git").mkdir()

    cls, _hit = rb.classify_tree_form(root)

    assert cls == ""


def test_op_host_deeper_than_the_bound_is_not_searched(tmp_path):
    """超出限深的 op_host 不算命中：扫描有界，判不出就如实判不出。"""
    root = tmp_path / "ops-nn"
    (root / "a" / "b" / "c" / "op_host").mkdir(parents=True)
    (root / "build.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (root / ".git").mkdir()

    cls, _hit = rb.classify_tree_form(root)

    assert cls == ""


# ------------------------------------------------------------ 生效门（生效门批件）


def test_effectiveness_probe_hits_and_candidate_leg_is_reused(tmp_path):
    """探针命中全链：LD_DEBUG 只进探针腿、结论件带声明与腿契约、对齐门复用
    cand 腿产物零重复跑、测量子进程不带 LD_DEBUG（量具不失真）。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts())
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    rd = _seed_round(deps.run_dir, tree=tree)

    result = _run_accuracy(deps, tree=tree)

    assert result.ok, result.error
    assert result.metrics["effective"] is True
    assert result.metrics["matched_artifact"].endswith("libdemo_op.so")
    # 结论件：幂等键三件套＋命中路径＋加载账摘录（存路径不是行）
    doc = json.loads((rd / "effectiveness.json").read_text(encoding="utf-8"))
    assert doc["fingerprint"] == om.round_edit_fingerprint(rd)
    assert doc["artifact"] == "libdemo_op.so" and doc["check"] == "basename"
    assert doc["passed"] is True and doc["op"] == OP
    assert doc["hit"].endswith("libdemo_op.so")
    assert doc["ledger"] and doc["ledger"][0].endswith("libdemo_op.so")
    # 对齐门复用探针产物：cand 腿没重跑（两腿序＝[探针, reference]）
    record = json.loads((rd / "alignment.json").read_text(encoding="utf-8"))
    assert record["cand_leg_reused"] is True
    # LD_DEBUG 只进探针：reference 腿与测量子进程都没有
    probe_env, ref_env = deps.scripts.align_calls
    assert probe_env[rb.LD_DEBUG_ENV] == "files"
    assert rb.LD_DEBUG_ENV not in ref_env
    measure_env = deps.scripts.envs[-1]
    assert measure_env is not None and rb.LD_DEBUG_ENV not in measure_env
    # 过程账自报家门
    log = (rd / "rebuild.log").read_text(encoding="utf-8")
    assert "effective_probe" in log and "生效门命中" in log


def test_effectiveness_miss_is_env_or_build_with_revival_material(tmp_path):
    """M1 病灶回归：vendor 同名份顶账、主派件没换——path_suffix 申报判负。
    拒文带期望件＋实际加载账摘录＋三条核对出路（env_or_build 可复活）；结论件
    与探针产物清场（失败无绿可复用）、测量子进程没起。"""
    tree = _ops_tree(tmp_path)
    vendor_only = [
        "/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/"
        "custom_nn_demo/libopapi_nn.so"
    ]
    deps = make_deps(tmp_path, BuildScripts(eff_ledger=vendor_only))
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(
        deps.run_dir,
        tree=tree,
        effectiveness={
            "artifact": "op_api/lib/libopapi_nn.so",
            "check": "path_suffix",
        },
    )
    rd = _seed_round(deps.run_dir, tree=tree)

    result = _run_accuracy(deps, tree=tree)

    assert result.status == "failed" and result.error_class == ERROR_BUILD
    assert "生效门判负" in result.error
    assert "op_api/lib/libopapi_nn.so" in result.error  # 期望件在
    assert "opp/vendors" in result.error  # 实际加载账摘录在
    assert "path_suffix" in result.error and "vendor" in result.error  # 出路在
    metrics = result.metrics
    assert metrics["measured"] is False
    assert metrics["failure_stage"] == "effectiveness"
    assert metrics["expected_artifact"] == "op_api/lib/libopapi_nn.so"
    assert metrics["check"] == "path_suffix"
    assert metrics["ledger"] == vendor_only
    # 失败无绿可复用：结论件与探针腿产物清场；测量没起（envs=build+install+探针）
    assert not (rd / "effectiveness.json").exists()
    assert not (rd / "alignment_cand.json").exists()
    assert not (rd / "alignment.json").exists()
    assert len(deps.scripts.envs) == 3


def test_basename_declaration_hits_the_vendor_path_it_names(tmp_path):
    """basename 是松词表：申报了它，vendor 同名份命中也算数——判什么由申报
    决定，机器不替 agent 加严（要钉死安装根用 path_suffix，教学与动作描述
    都指了路）。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(
        tmp_path,
        BuildScripts(
            eff_ledger=[
                "/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/"
                "custom_nn_demo/libopapi_nn.so"
            ]
        ),
    )
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(
        deps.run_dir,
        tree=tree,
        effectiveness={"artifact": "libopapi_nn.so", "check": "basename"},
    )
    _seed_round(deps.run_dir, tree=tree)

    result = _run_accuracy(deps, tree=tree)

    assert result.ok, result.error
    assert result.metrics["effective"] is True
    assert result.metrics["matched_artifact"].endswith("libopapi_nn.so")


def test_effectiveness_is_idempotent_within_fingerprint_and_declaration(tmp_path):
    """同指纹＋同声明＋同腿契约：探针不重跑（fresh），对齐门 cand 腿照旧
    复用——与编译 stamp/对齐幂等同一族。"""
    tree = _ops_tree(tmp_path)
    scripts = BuildScripts(behaviors={"result_saver.py": _fake_result_saver})
    deps = make_deps(tmp_path, scripts)
    _seed_resolved(deps.run_dir, root=tree)
    rd = _seed_round(deps.run_dir, tree=tree)
    base = rd.parent.parent
    # perf 的口径与基线读数（收益计算读回 result 件）；effectiveness 随 scope 冻
    (base / "scope.json").write_text(
        json.dumps(
            {
                "timing": {"method": "npu_event", "warmup": 7, "repeat": 70},
                "soc": "a2",
                "mode": "board",
                "benchmark_command": ["python", "bench.py"],
                "timing_regex": r"kernel_avg_us=([0-9.]+)",
                "cwd": str(tree),
                "shapes_topn": [["8,157", "int64"]],
                "align_command": ["python", "align.py"],
                "effectiveness": dict(_DEFAULT_EFFECTIVENESS),
            }
        ),
        encoding="utf-8",
    )
    (base / "baseline").mkdir(parents=True, exist_ok=True)
    (base / "baseline" / "baseline_event_20261021T010000Z.json").write_text(
        json.dumps({"op": OP, "variant": "baseline", "kernel_avg_us": 100.0}),
        encoding="utf-8",
    )

    first = _run_accuracy(deps, tree=tree)
    assert first.ok, first.error
    assert first.metrics["effective"] is True
    probe_runs = len(scripts.align_calls)

    second = op_exec.perf(
        make_context(
            "op.perf",
            {"op": OP, "round_no": 1, "edit_round": 1, "cwd": str(tree)},
        ),
        deps,
    )
    assert second.ok, second.error
    assert second.metrics["effective"] is True
    assert second.metrics["effectiveness_skip_reason"] == "fresh"
    assert len(scripts.align_calls) == probe_runs  # 探针没重跑
    log = (rd / "rebuild.log").read_text(encoding="utf-8")
    assert "生效结论在" in log  # 幂等跳过有账


def test_effectiveness_reprobes_when_declaration_changes(tmp_path):
    """幂等键含声明：换 artifact——旧绿不吃，探针按新申报重跑（对齐门失配
    守卫的双保险面：旧结论对不上的声明不能蹭旧绿）。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(
        tmp_path,
        BuildScripts(
            eff_ledger=[
                "/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/"
                "custom_nn_demo/op_api/lib/libdemo_op.so",
                "/srv/rebuild-opp/vendors/custom_nn_demo/op_api/lib/libother_op.so",
            ]
        ),
    )
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    _seed_round(deps.run_dir, tree=tree)

    first = _run_accuracy(deps, tree=tree)
    assert first.ok and first.metrics["effective"] is True
    assert first.metrics["matched_artifact"].endswith("libdemo_op.so")

    _seed_scope(
        deps.run_dir,
        tree=tree,
        effectiveness={"artifact": "libother_op.so", "check": "basename"},
    )
    second = _run_accuracy(deps, tree=tree)
    assert second.ok, second.error
    assert second.metrics["effective"] is True
    assert second.metrics["matched_artifact"].endswith("libother_op.so")
    assert "effectiveness_skip_reason" not in second.metrics  # 探针重跑了
    assert len(deps.scripts.align_calls) == 3  # [探针+ref] + 新探针


def test_kernel_class_without_declaration_fails_loud(tmp_path):
    """cann_builtin 必填：腿就绪而未声明 effectiveness——契约错拦在探针前，
    拒文带 M1 病灶与申报教学；编译已跑（形态判定在树上、必填性在生效门），
    探针没起。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts())
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree, effectiveness=None)
    _seed_round(deps.run_dir, tree=tree)

    result = _run_accuracy(deps, tree=tree)

    assert result.status == "failed" and result.error_class == ERROR_CONTRACT
    assert "未声明生效判据" in result.error
    assert "M1 病灶" in result.error
    assert "basename|path_suffix" in result.error
    assert result.metrics["failure_stage"] == "effectiveness"
    assert result.metrics["measured"] is False
    assert len(deps.scripts.build_calls) == 1  # 编译先跑（顺序：重建→生效门）
    assert deps.scripts.align_calls == []  # 探针没起


def test_non_kernel_class_without_declaration_skips(tmp_path):
    """standalone 类不在必填集：未声明＝跳过不拦（声明了才探）。"""
    tree = _ops_tree(tmp_path, name="ascendc-demo")
    deps = make_deps(tmp_path, BuildScripts())
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree, effectiveness=None)
    _seed_round(deps.run_dir, tree=tree, touched="op_host/demo_tiling.cc")

    result = _run_accuracy(deps, tree=tree)

    assert result.ok, result.error
    assert result.metrics["effective"] is False
    assert result.metrics["effectiveness_skip_reason"] == "not_declared"


def test_ensure_aligned_guard_rejects_when_effectiveness_doc_missing(tmp_path):
    """守卫面：scope 声明了 effectiveness 而结论件不在——对齐门直接拒
    （effectiveness 阶段、契约族），不得当作没声明静默跑两腿（那会让「声明了
    要核生效」的轮次退化回无门形态）。"""
    tree = _ops_tree(tmp_path)
    deps = make_deps(tmp_path, BuildScripts())
    _seed_resolved(deps.run_dir, root=tree)
    _seed_scope(deps.run_dir, tree=tree)
    rd = _seed_round(deps.run_dir, tree=tree)
    scope_path = deps.run_dir / "round-1" / "tuning" / OP / "scope.json"
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    facts = rb.edit_facts(deps, rd)
    assert facts.fingerprint is not None

    outcome = rb.ensure_aligned(
        deps,
        rd,
        facts=facts,
        op=OP,
        scope=scope,
        ref_env={},
        cand_env={},
        cwd=str(tree),
    )

    assert outcome.ok is False
    assert outcome.error_class == ERROR_CONTRACT
    assert outcome.metrics["failure_stage"] == "effectiveness"
    assert "effectiveness.json" in outcome.error
    assert "重派本任务" in outcome.error


def test_ledger_parsing_and_hit_wordlist_semantics():
    """加载账解析与词表单测：``file=`` 行取路径、去重保序；basename＝文件名
    全等；path_suffix＝按路径部件收尾（整路径相等也命中，部件断裂不命中）。"""
    stderr = "\n".join(
        [
            "      file=/a/libx.so [0]; generating link map",
            "file=/b/liby.so",
            "not a ledger line",
            "file=/a/libx.so",
        ]
    )
    assert rb._load_ledger(stderr) == ["/a/libx.so", "/b/liby.so"]
    assert rb._load_ledger("") == []
    assert rb._load_ledger(None) == []

    paths = [
        "/usr/local/opp/vendors/demo/libopapi_nn.so",
        "/srv/rebuild-opp/vendors/custom_nn_demo/op_api/lib/libopapi_nn.so",
    ]
    assert rb._ledger_hit(paths, "libopapi_nn.so", "basename") == paths[0]
    assert (
        rb._ledger_hit(paths, "op_api/lib/libopapi_nn.so", "path_suffix")
        == paths[1]
    )
    # 整路径相等也命中；部件断裂（/endors 顶 /vendors）不命中
    assert rb._ledger_hit([paths[1]], paths[1], "path_suffix") == paths[1]
    assert (
        rb._ledger_hit(paths, "endors/demo/libopapi_nn.so", "path_suffix") is None
    )
    assert rb._ledger_hit(paths, "libmissing.so", "basename") is None


def test_ledger_parses_glibc_pid_prefixed_lines():
    """glibc 实机形态双向对照：LD_DEBUG=files 每行带 PID 前缀
    （``    616461:\\tfile=libx.so [0];  needed by ls [0]``，1.95 真机直证）。
    旧正则 ``^\\s*file=`` 吃不了前缀→加载账恒空→生效门结构性失明（真机
    round-5 首个 csrc 轮 0019 判负、ledger=[] 实锤）；本用例钉真形解析，
    无前缀旧形由上一用例守住（防回归双向都在）。
    """
    stderr = "\n".join(
        [
            "    616461:\tfile=libselinux.so.1 [0];  needed by ls [0]",
            "    616461:\tfile=libselinux.so.1 [0];  generating link map",
            "    616461:\t",
            "    616461:\tcalling init: /lib/aarch64-linux-gnu/libc.so.6 [0]",
            "    616461:\tfile=/srv/rebuild-opp/vendors/custom_nn_demo/"
            "op_api/lib/libopapi_nn.so [0];  generating link map",
            "    616461:\tcalling fini: /lib/aarch64-linux-gnu/librt.so.1 [0]",
            "not a ledger line",
        ]
    )
    assert rb._load_ledger(stderr) == [
        "libselinux.so.1",
        "/srv/rebuild-opp/vendors/custom_nn_demo/op_api/lib/libopapi_nn.so",
    ]
    # 词表照旧工作：path_suffix 钉「新装那一份」
    hit = rb._ledger_hit(
        rb._load_ledger(stderr), "op_api/lib/libopapi_nn.so", "path_suffix"
    )
    assert hit == (
        "/srv/rebuild-opp/vendors/custom_nn_demo/op_api/lib/libopapi_nn.so"
    )
