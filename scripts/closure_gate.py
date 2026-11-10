"""阶段收口门脚本（v7 重构 S0-5 交付，开发计划 §4.1 收口门七条的机器面）。

用法（repo 根）::

    python scripts/closure_gate.py [--prod-touches <生产触碰路径> ...]

一条命令跑门 ①–⑤；⑥（commit 面＋刀账）与 ⑦（17 验收）是人工面，脚本打
提示并显式标 MANUAL。退出码 0＝全过，1＝有门红（CI 可用）。

- 门 ① 全量回归：``pytest tests --ignore=tests/whl_validator``。族外零新增＝
  失败集合必须落在**已知预存失败集**内（tests/ut/core/test_storage_layout.py
  的 4 恒败＋1 摆动，11-11 S0 收口期全量跑＋单文件跑双源逐名定谳）。唯一
  例外＝语料在场性 canary 的**自拆式豁免**：库内确无 active 语料时豁免其红
  （那是门②的管辖面）；语料入库后豁免自动失效，canary 再红＝真事故。
- 门 ② characterization：``pytest tests/characterization``。**语料在场性是
  门的一部分**——登记表 active 语料为 0 时红（空语料的绿毫无意义），语料
  入库（S0-1）后此门才可能绿。
- 门 ③ 伪件全弧冒烟：``pytest tests/skills/tuner-orchestrator/test_full_arc_
  smoke.py``（⑥e 双级判弃→换候选→新轮 / AT-4 禁令自环 / 回退继续宏周期）。
- 门 ④ 迁移链全 fixture：``pytest tests/migration``（S0＝恒等链零写副作用；
  真实迁移落位后逐 fixture 断言游标/轮次/history/产物指针不变式）。
- 门 ⑤ 旧路径零 diff 或声明变化面：生产树（src/）改动集必须 ⊆ 本阶段声明
  的触碰清单（--prod-touches，缺省=S0 的两张件）。声明清单外的生产改动＝
  未声明行为变化，红。

已知预存失败集**只在门 ① 内豁免**；其余门的失败无豁免面。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# 门 ① 的族外零新增基线。新增失败＝红；从集合里消失＝顺手修好，不算红
# （但值得在报告里提一笔）。名单＝11-11 S0 收口期全量跑＋单文件跑双源
# **逐名定谳**（首版名单凭记忆写、五名无一实存——已知失败集必须实测落名，
# 此为教训注）：4 恒败（旧版目录报错文案断言×3＋符号链接拒收面×1，Windows
# 面）＋1 摆动（并发初始化 os.replace 的 WinError 5 竞态，家族败数 4↔5 随
# 它走）。
KNOWN_PRESET_FAILURES = {
    "tests/ut/core/test_storage_layout.py::test_legacy_error_requires_removing_the_whole_directory",
    "tests/ut/core/test_storage_layout.py::test_rejects_mixed_layout_without_writing",
    "tests/ut/core/test_storage_layout.py::test_mixed_layout_warning_lists_all_legacy_entries_and_user_skills_risk",
    "tests/ut/core/test_storage_layout.py::test_rejects_symlink_for_managed_directory",
    "tests/ut/core/test_storage_layout.py::test_concurrent_initialization_produces_complete_metadata",
}

# 门 ⑤ 缺省触碰清单＝S0 的声明面（新基架模块＋store 探针钩，一行＋注释）。
# 后续阶段收口时以 --prod-touches 传入本阶段自己的清单。
DEFAULT_PROD_TOUCHES = (
    "src/msagent/tuner_orchestrator/state/migration.py",
    "src/msagent/tuner_orchestrator/state/store.py",
)


def _run_pytest(args: list[str]) -> tuple[int, list[str]]:
    """出：``(退出码, 失败用例清单)``。失败清单逐行取自 short test summary。"""
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *args,
            "-q",
            "--no-header",
            "-p",
            "no:cacheprovider",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    failures: list[str] = []
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if line.startswith("FAILED "):
            failures.append(line.split("FAILED ", 1)[1].strip())
    return proc.returncode, failures


# 门①的设计期红钉豁免（**自拆式**）：语料在场性 canary 在 S0-1 语料入库前必红
# ——空语料的 characterization 绿毫无意义（门②的管辖面），但不该连带门①（回归
# 信号）一起红。豁免**仅在语料库确无 active 语料时成立**（读登记面事实，不猜）；
# 语料入库后豁免自动失效，canary 再红＝真事故（登记表坏了/语料被误删）。
_CORPUS_CANARY = (
    "tests/characterization/test_replay_characterization.py"
    "::test_corpus_registry_has_active_fixture"
)


def _corpus_canary_exempt() -> bool:
    """出：canary 当前是否可豁免（＝登记面确无 active 语料）。

    登记面读不了（import 失败/异常）一律**不豁免**——豁免面宁可少不可多。
    """
    charz_dir = REPO_ROOT / "tests" / "characterization"
    sys.path.insert(0, str(charz_dir))
    try:
        import corpus_registry  # noqa: PLC0415
    except Exception:
        return False
    finally:
        sys.path.remove(str(charz_dir))
    try:
        return not corpus_registry.active_fixtures()
    except Exception:
        return False


def _gate_full_regression() -> tuple[bool, str]:
    code, failures = _run_pytest(["tests", "--ignore=tests/whl_validator"])
    if code == 0:
        return True, "全量回归零失败（预存失败集顺手清了，报告里提一笔）"
    unexpected = [f for f in failures if f not in KNOWN_PRESET_FAILURES]
    canary_note = ""
    if _CORPUS_CANARY in unexpected and _corpus_canary_exempt():
        unexpected = [f for f in unexpected if f != _CORPUS_CANARY]
        canary_note = "；含语料在场性 canary 红钉（S0-1 未毕的设计态豁免，语料入库自动失效）"
    if not unexpected:
        return (
            True,
            f"全量回归失败 {len(failures)} 项，全部属预存失败集（族外零新增）"
            + canary_note,
        )
    return (
        False,
        f"族外新增失败 {len(unexpected)} 项：\n      "
        + "\n      ".join(unexpected[:20]),
    )


def _gate_characterization() -> tuple[bool, str]:
    code, failures = _run_pytest(["tests/characterization"])
    if code == 0:
        return True, "characterization 全绿（含语料在场性＋结构不变式）"
    joined = "\n      ".join(failures[:10]) or f"pytest 退出码 {code}"
    return (
        False,
        "characterization 有红——语料未入库（S0-1 未毕）或判定行为漂移：\n      "
        + joined,
    )


def _gate_full_arc_smoke() -> tuple[bool, str]:
    code, failures = _run_pytest(
        ["tests/skills/tuner-orchestrator/test_full_arc_smoke.py"]
    )
    if code == 0:
        return True, "伪件全弧冒烟绿（⑥e 换轮 / AT-4 禁令 / 回退宏周期）"
    joined = "\n      ".join(failures[:10]) or f"pytest 退出码 {code}"
    return False, "全弧冒烟有红（弧断了这里先红——安全网主信号）：\n      " + joined


def _gate_migration() -> tuple[bool, str]:
    code, failures = _run_pytest(["tests/migration"])
    if code == 0:
        return True, "迁移链全 fixture 绿（含登记面↔盘面对账）"
    joined = "\n      ".join(failures[:10]) or f"pytest 退出码 {code}"
    return False, "迁移链测试有红：\n      " + joined


def _gate_prod_touches(declared: tuple[str, ...]) -> tuple[bool, str]:
    """门 ⑤：git 工作区里 src/ 的改动集 ⊆ 声明清单。

    比对用 git status（含未跟踪新文件——新模块也是生产触碰，漏声明同样红）。
    门跑在 commit 前后都行：commit 后 status 干净，此门退化为「无未声明
    残留」，声明确认面移交 ⑥ 的人工审。
    """
    proc = subprocess.run(
        ["git", "status", "--porcelain", "--", "src/"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        return False, f"git status 失败：{(proc.stderr or '').strip()[:200]}"
    changed: set[str] = set()
    for line in (proc.stdout or "").splitlines():
        if not line.strip():
            continue
        # porcelain 行＝「XY <path>」（XY 两列状态＋一空格）——不能先 strip：
        # 未暂存改动的 X 列是空格（" M src/..."），剥了前导空格会把路径切头
        path = line[3:].strip().strip('"')
        changed.add(path.replace("\\", "/"))
    undeclared = sorted(changed - set(declared))
    if undeclared:
        return (
            False,
            "未声明的生产改动（门 ⑤：旧路径零 diff 或显式声明，二选一）：\n      "
            + "\n      ".join(undeclared),
        )
    return (
        True,
        f"生产触碰 ⊆ 声明清单（{len(declared)} 件）；commit 面与刀账走门 ⑥ 人核",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="v7 阶段收口门（①–⑤ 自动）")
    parser.add_argument(
        "--prod-touches",
        nargs="*",
        default=list(DEFAULT_PROD_TOUCHES),
        help="本阶段声明的生产触碰路径（门 ⑤ 的白名单）",
    )
    parser.add_argument(
        "--skip-slow",
        action="store_true",
        help="跳过门 ① 全量回归（约 4 分钟；快速面迭代用，收口跑必须全量）",
    )
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    gates: list[tuple[str, tuple[bool, str] | None]] = []
    if args.skip_slow:
        gates.append(("1-全量回归（--skip-slow：本跑跳过）", None))
    else:
        gates.append(("1-全量回归（族外零新增）", _gate_full_regression()))
    gates.extend(
        [
            ("2-characterization（语料在场＋golden）", _gate_characterization()),
            ("3-伪件全弧冒烟", _gate_full_arc_smoke()),
            ("4-迁移链全 fixture", _gate_migration()),
            (
                "5-旧路径零 diff / 声明变化面",
                _gate_prod_touches(tuple(args.prod_touches)),
            ),
        ]
    )

    print("=" * 64)
    print("v7 stage closure gate (S0 scaffold, plan 4.1)")
    print("=" * 64)
    all_ok = True
    for name, result in gates:
        if result is None:
            print(f"[SKIP] {name}")
            continue
        ok, detail = result
        all_ok = all_ok and ok
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}")
        print(f"       {detail}")
    print("-" * 64)
    print("[MANUAL] 6-commit 面＋刀账：落码毕自 commit 报 hash（先 commit 后验收）；")
    print("         刀账（刀号/动因/触碰面）进阶段报告；装机单 hash 真源化。")
    print("[MANUAL] 7-17 验收：投递验证窗（8095050d 谱系）做 commit 面验收；")
    print("         c1 不碰机器，装机/真机全走验证窗。")
    print("=" * 64)
    verdict = "ALL AUTOMATED GATES GREEN" if all_ok else "SOME GATES RED"
    print(verdict)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
