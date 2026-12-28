#!/usr/bin/env python3
"""对比两轮（或多轮）AISBench predictions，产出 golden_compare.json。

供 D（精度基线）与 Q（复验）阶段使用，判定口径与控制面 Q 阶段
（tuner_orchestrator，E2E_VALIDATE）锁定的 golden 底座法一致：

- 单配对模式（--baseline 1 份）：逐请求字面一致率，passed 按 match_rate 阈值
  判定，与 e2e_projection_report.py 的口径同款（>=100% 一致 pass、<99% fail、
  [99,100) 未知不写 passed）。此前单配对不写 passed 而下游把它折叠成 False，
  一轮字面全对也被记成精度回归（115 E2E 停泊链的一环）。
- 底座法模式（--baseline >= 2 份）：该服务栈 temp 0 同 seed 也无法逐字 100%
  复现（batch 组合数值微扰），判定基准是 **Baseline 自身轮间一致率底座**：
  先算 baseline 轮两两互比的一致率分布（底座），再算 optimized 对各 baseline
  轮的一致率，**中位数 >= 底座下沿（min）判 pass**；低于底座下沿不得单次
  判否——先加采样轮次或扩大 prompt 集，复测仍稳定低于才判回归。
- --optimized 可重复传入（多份复测采样）：每份 optimized 对每个 baseline 各
  比一次，聚合口径＝配对全集的中位数；mismatch_count 取最差配对（此前只有
  截断示例而无真值计数，执行器读该键恒 null）。

predictions 文件来自 gen_aisbench_cmd.py --mode golden 的
<work_dir>/<时间戳>/predictions/<abbr>/*.json。字段名以 AISBench 实际落盘
为准做过兼容（列表/字典、prediction/pred/output 等键名），对不上时先核对
一次真实 predictions 文件再改提取逻辑。

用法:
  # 底座法（推荐）：baseline 跑 3 轮互比建底座，optimized 对各轮比
  python3 scripts/compare_aisbench_predictions.py \\
      --baseline r1.json --baseline r2.json --baseline r3.json \\
      --optimized opt.json --output e2e_accuracy/golden_compare.json

  # 多份复测采样：每份 optimized 各比一轮，取配对全集中位数
  python3 scripts/compare_aisbench_predictions.py \\
      --baseline r1.json --baseline r2.json \\
      --optimized opt1.json --optimized opt2.json \\
      --output e2e_accuracy/golden_compare.json

  # 单配对：快速核对两轮输出
  python3 scripts/compare_aisbench_predictions.py \\
      --baseline base.json --optimized opt.json --output golden_compare.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

# 单条 prediction 的候选键（按优先级）
PREDICTION_KEYS = ("prediction", "pred", "output", "response", "generated_text", "text")


def _parse_records(path: Path) -> object:
    """解析 predictions 文件，兼容整体 JSON 与逐行 JSON（jsonl）两种落盘形态。

    入：``path`` predictions 文件路径。出：解析结果——jsonl 返回记录列表，
    整体 JSON 返回其原结构。

    AISBench 的两条推理轨落盘格式不同：本地轨（OpenICLInferTask）写单个 JSON
    对象/列表，API 轨（OpenICLApiInferTask）逐行写 jsonl。扩展名也随之不同
    （.json / .jsonl），故此处按内容判定而非按扩展名。
    """
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    records = []
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{path} 第 {lineno} 行既非合法 JSON 行、整体也非合法 JSON：{exc}"
            ) from exc
    if not records:
        raise ValueError(f"{path} 为空或不含任何 JSON 记录")
    # 按 id 排序：逐请求配对依赖顺序稳定，而并发写入的 jsonl 行序不保证与请求序一致
    if all(isinstance(r, dict) and isinstance(r.get("id"), int) for r in records):
        records.sort(key=lambda r: r["id"])
    return records


def load_predictions(path: Path) -> list[str | None]:
    """加载一份 predictions，鲁棒提取逐请求输出文本列表（**位置保全**）。

    入：``path`` predictions 文件（.json 或 .jsonl）。出：按请求顺序排列的
    输出文本；**不可提取的记录占位 None 而非丢弃**。

    逐请求配对依赖两侧位置对齐，单侧静默丢一条＝后续整段左移错位：一个
    数据问题（该帧没有可比对的产出）被放大成一串假 mismatch＋末帧
    ``<missing>``（1.95 27B round-6 实锤：baseline 帧空串被当不可提取丢弃，
    8 帧级错位假象，账面一致率 37.5% 而逐位真值 81.25%）。空串是真实的
    生成结果（服务对该 prompt 零产出），原样保留参与比对；键缺席/值非串
    才是「记录在、产出不可提取」＝None 占位，展示面由 pair_match 分家标记。
    """
    obj = _parse_records(path)

    def from_record(rec) -> str | None:
        if isinstance(rec, str):
            return rec
        if isinstance(rec, dict):
            for key in PREDICTION_KEYS:
                v = rec.get(key)
                if isinstance(v, str):
                    return v
        return None

    preds: list[str | None] = []
    if isinstance(obj, list):
        for rec in obj:
            preds.append(from_record(rec))
    elif isinstance(obj, dict):
        if obj and all(isinstance(v, str) for v in obj.values()):
            # dict[str, str]：按 key 排序保证确定性
            preds = [obj[k] for k in sorted(obj)]
        else:
            for rec in obj.values():
                if isinstance(rec, list):
                    preds.extend(from_record(item) for item in rec)
    if not preds:
        raise ValueError(
            f"无法从 {path} 提取 prediction（既非记录列表也非字符串字典）；"
            f"请先核对一次真实 predictions 落盘格式")
    return preds


# 越界哨兵：列表没这条记录（对齐面缺额）。与 None（记录在、产出不可提取）
# 是两种不同的缺——前者比都没得比，后者是数据面旗，报告里分家展示。
_ABSENT = object()


def _display(raw: object) -> str:
    """入：该帧原值（str / None 不可提取 / ``_ABSENT`` 越界）。出：mismatch
    明细的展示文本。空串显示 ``<empty>``——真实生成结果（零产出），与键缺席
    （``<unextractable>``）、越界（``<missing>``）三态分家，读报告的人才能
    分清「数据有问题」还是「真的回归了」。
    """
    if raw is _ABSENT:
        return "<missing>"
    if raw is None:
        return "<unextractable>"
    if raw == "":
        return "<empty>"
    return str(raw)[:160]


def pair_match(a: list[str | None], b: list[str | None]) -> dict:
    """逐请求字面一致率（strip 后全等）；长度不等按长侧计、缺额计不一致。

    None 占位（记录在、产出不可提取）与越界缺额都计不一致，但与空串的
    处置不同：双侧同为空串＝字面一致（两轮都零产出，一致就是一致）；
    空串对非空＝真生成差（一侧零产出另一侧有产出），如实计数。
    """
    total = max(len(a), len(b))
    matched = 0
    mismatches: list[dict] = []
    for i in range(total):
        ra = a[i] if i < len(a) else _ABSENT
        rb = b[i] if i < len(b) else _ABSENT
        va = ra.strip() if isinstance(ra, str) else None
        vb = rb.strip() if isinstance(rb, str) else None
        if va is not None and vb is not None and va == vb:
            matched += 1
        else:
            mismatches.append({
                "index": i,
                "baseline": _display(ra),
                "other": _display(rb),
            })
    return {
        "total": total,
        "matched": matched,
        "match_rate": round(matched / total * 100.0, 2) if total else None,
        "mismatches": mismatches,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare AISBench predictions (golden)")
    parser.add_argument("--baseline", required=True, action="append",
                        help="baseline predictions JSON（底座法需 >=2 份，可重复传入）")
    parser.add_argument("--optimized", action="append", default=None,
                        help="optimized predictions JSON（复验侧；可重复传入＝多份复测采样）")
    parser.add_argument("--output", required=True, help="golden_compare.json 落盘路径")
    parser.add_argument("--max-mismatch-show", type=int, default=10,
                        help="输出中保留的 mismatch 明细条数（默认 10）")
    args = parser.parse_args()

    try:
        baselines = [load_predictions(Path(p)) for p in args.baseline]
    except (ValueError, json.JSONDecodeError) as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return 1
    optimized = []
    for p in args.optimized or []:
        try:
            optimized.append(load_predictions(Path(p)))
        except (ValueError, json.JSONDecodeError) as e:
            print(f"[ERROR] {e}", file=sys.stderr)
            return 1

    report: dict = {
        "source": "ais_bench_predictions",
        "baseline_files": args.baseline,
        "optimized_files": args.optimized or [],
        "total": len(baselines[0]),
    }

    # 不可提取占位计数（数据面旗，装载层点名）：此前静默丢弃既制造配对错位，
    # 又让「该侧有帧没有可比对产出」在报告里完全不可见——底座法下若各轮
    # baseline 同位同丢，连底座互比都测不出这个洞。
    unextractable: dict[str, int] = {}
    for idx, preds in enumerate(baselines):
        n = sum(1 for v in preds if v is None)
        if n:
            unextractable[f"baseline_r{idx + 1}"] = n
    for idx, preds in enumerate(optimized):
        n = sum(1 for v in preds if v is None)
        if n:
            unextractable[f"optimized_r{idx + 1}"] = n
    if unextractable:
        report["unextractable_counts"] = unextractable

    # baseline 轮间互比 = 底座分布
    pairwise_baseline = []
    baseline_mismatch_count = 0
    for i in range(len(baselines)):
        for j in range(i + 1, len(baselines)):
            r = pair_match(baselines[i], baselines[j])
            baseline_mismatch_count = max(baseline_mismatch_count, len(r["mismatches"]))
            pairwise_baseline.append({
                "pair": f"baseline_r{i + 1}_vs_r{j + 1}",
                "match_rate": r["match_rate"],
                "mismatch_count": len(r["mismatches"]),
            })
    report["baseline_pairwise"] = pairwise_baseline

    if not optimized:
        report["note"] = "仅建底座（无 optimized）；Q 阶段复验时再带 --optimized 对比"
        # 底座轮间自洽的 mismatch 真值计数（最差配对）
        report["mismatch_count"] = baseline_mismatch_count
        # 多轮长度可能不一致，取最大值保证 total 不低估
        report["total"] = max(len(b) for b in baselines)
    else:
        # 每份 optimized（复测采样）对每个 baseline 各比一次：聚合一致率＝配对
        # 全集的中位数；mismatch_count 取最差配对——此前只有截断示例而无真值
        # 计数，执行器读该键恒 null（115 E2E DECIDE 误判链的一环）
        opt_vs_base = []
        rates = []
        worst_count = 0
        worst_mismatches: list[dict] = []
        for k, opt in enumerate(optimized):
            for i, base in enumerate(baselines):
                r = pair_match(base, opt)
                opt_vs_base.append({
                    "pair": f"optimized_r{k + 1}_vs_baseline_r{i + 1}",
                    "match_rate": r["match_rate"],
                    "mismatch_count": len(r["mismatches"]),
                })
                if r["match_rate"] is not None:
                    rates.append(r["match_rate"])
                if len(r["mismatches"]) > worst_count:
                    worst_count = len(r["mismatches"])
                    worst_mismatches = r["mismatches"]
        report["optimized_vs_baseline"] = opt_vs_base
        report["mismatch_examples"] = worst_mismatches[:args.max_mismatch_show]
        report["mismatch_count"] = worst_count
        report["match_rate"] = round(statistics.median(rates), 2) if rates else None
        report["total"] = max(len(b) for b in baselines + optimized)

        if pairwise_baseline and rates:
            floor = min(x["match_rate"] for x in pairwise_baseline
                        if x["match_rate"] is not None)
            report["baseline_floor"] = floor
            # 底座法判定：优化后对基线的一致率中位数 >= 底座下沿（min）即无可归因回归；
            # 低于下沿不据此单次判否（passed=false 仅作提示，加采样复测后再定论）
            report["passed"] = report["match_rate"] >= floor
            if not report["passed"]:
                report["note"] = ("低于底座下沿：不得据此单次判否——先加采样轮次或扩大 "
                                  "prompt 集复测，仍稳定低于（或微基准精度同时失败）才判回归")
        else:
            # 单配对模式也落判定（115修 B）：阈值与 e2e_projection_report.py 的
            # match_rate 口径同款——>=100% 一致 pass、<99% fail、[99,100) 未知
            # （不写 passed，判定侧按缺省处理）。判定权归本脚本一处，下游只读
            rate = report["match_rate"]
            if rate is None:
                report["note"] = "单配对模式（baseline 仅 1 份，无底座）；无有效配对，判定不了"
            elif rate >= 100.0:
                report["passed"] = True
            elif rate < 99.0:
                report["passed"] = False
                report["note"] = ("单配对低于阈值：加采样轮次（--optimized 多份、或 "
                                  "--baseline 多份建底座）复测后再定论")
            else:
                report["note"] = ("单配对模式（baseline 仅 1 份，无底座）；match_rate 落在 "
                                  "[99,100) 判不了——加采样轮次后复测")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"Golden compare result saved: {out}")
    print(json.dumps({k: v for k, v in report.items()
                      if k in ("match_rate", "passed", "baseline_floor", "total",
                               "mismatch_count", "baseline_pairwise",
                               "optimized_vs_baseline")},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
