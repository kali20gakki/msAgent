#!/usr/bin/env python3
"""按 DSL 生成算子计时 harness。

复用 ops-performance-tuning/references/profile/benchmark-harness.md 的 aclrtEvent 模板，
按 DSL 生成可执行的计时脚本（Triton 用 torch.npu event；Ascend C 用 aclrtEvent C++）。
默认 --dry-run 只生成 harness 文件不执行。

用法:
  python3 scripts/gen_benchmark_harness.py \\
      --grid perf_grid.json \\
      --dsl triton \\
      --timing-method event \\
      --warmup 10 --repeat 100 \\
      --output perf_artifacts/matmul/harness/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TRITON_HARNESS_TEMPLATE = '''#!/usr/bin/env python3
"""Auto-generated perf harness for {op_type} (triton-ascend).
口径锁定：warmup={warmup}, repeat={repeat}, timing_method=event。前后两轮必须一致。
"""
import torch
import torch_npu

def benchmark(op, args, warmup={warmup}, repeat={repeat}):
    """stream 内多 launch 单 event 对计时，参考 benchmark-harness.md。"""
    for _ in range(warmup):
        op(*args)
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        op(*args)
    end.record()
    torch.npu.synchronize()
    ms = start.elapsed_time(end)
    us = ms * 1000.0 / repeat
    return us

CASES = {cases_json}

def main():
    results = []
    for c in CASES:
        shape = c["shape"]; dtype_str = c["dtype"]
        dtype = {{"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}}[dtype_str]
        # TODO: 在此构造 op 与 args（按算子语义）
        # op = <npu_op>; args = (input1, input2, ...)
        # us = benchmark(op, args)
        # results.append({{**c, "kernel_avg_us": us, "timing_method": "event"}})
        print(f"[planned] {{c['case_id']}} shape={{shape}} dtype={{dtype_str}}")
    # import json; print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
'''

ASCENDC_HARNESS_TEMPLATE = '''// Auto-generated perf harness for {op_type} (Ascend C).
// 口径锁定：warmup={warmup}, repeat={repeat}, timing_method=event (aclrtEvent)。
// 参考 benchmark-harness.md。
#include "acl/acl.h"
#include <cstdio>

int main() {{
    // TODO: init aclrt context/stream
    // aclrtStream stream; aclrtCreateStream(&stream);
    // aclrtEvent start, stop; aclrtCreateEvent(&start); aclrtCreateEvent(&stop);
    // for (int i = 0; i < {warmup}; ++i) {{ /* kernel launch */ }}
    // aclrtSynchronizeStream(stream);
    // aclrtRecordEvent(start, stream);
    // for (int i = 0; i < {repeat}; ++i) {{ /* kernel launch */ }}
    // aclrtRecordEvent(stop, stream);
    // aclrtSynchronizeStream(stream);
    // float ms = 0.f; aclrtEventElapsedTime(&ms, start, stop);
    // printf("[perf] kernel avg: %.2f us over %d iters (warmup %d)\\n",
    //        ms * 1000.0f / {repeat}, {repeat}, {warmup});
    printf("[planned] Ascend C harness generated, fill kernel launch calls\\n");
    return 0;
}}
'''


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate timing harness per DSL")
    parser.add_argument("--grid", required=True, help="gen_perf_grid.py 生成的 perf_grid.json")
    parser.add_argument("--dsl", required=True, choices=("triton", "ascendc", "catlass", "tilelang", "pypto", "shmem"),
                        help="算子 DSL，决定 harness 模板")
    parser.add_argument("--timing-method", default="event",
                        choices=("event", "multi_launch_event", "msprof_task_duration", "profiler_summary"),
                        help="计时方法（见 benchmark-harness.md）")
    parser.add_argument("--warmup", type=int, default=10, help="预热次数")
    parser.add_argument("--repeat", type=int, default=100, help="正式采样次数")
    parser.add_argument("--op-type", default="matmul", help="算子类型（写入 harness 注释）")
    parser.add_argument("--output", required=True, help="harness 输出目录")
    args = parser.parse_args()

    grid = json.loads(Path(args.grid).read_text(encoding="utf-8"))
    cases = grid.get("cases", [])
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases_json = json.dumps(cases, indent=2, ensure_ascii=False, default=str)

    if args.dsl == "triton":
        code = TRITON_HARNESS_TEMPLATE.format(
            op_type=args.op_type, warmup=args.warmup, repeat=args.repeat, cases_json=cases_json)
        ext = "py"
    elif args.dsl == "ascendc":
        code = ASCENDC_HARNESS_TEMPLATE.format(
            op_type=args.op_type, warmup=args.warmup, repeat=args.repeat)
        ext = "cpp"
    else:
        code = f"// Auto-generated perf harness for {args.op_type} ({args.dsl}).\n" \
               f"// TODO: 按 {args.dsl} 工程的 build/run 入口生成计时设施。\n" \
               f"// 参考 benchmark-harness.md 的 aclrtEvent 模板。\n"
        ext = "txt"

    harness_path = out_dir / f"benchmark_{args.dsl}.{ext}"
    harness_path.write_text(code, encoding="utf-8")
    print(f"Harness saved: {harness_path} ({len(cases)} cases, {args.dsl}, {args.timing_method})")
    print("  填充 TODO 标记的 op 构造与 launch 调用后即可执行。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
