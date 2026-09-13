#!/usr/bin/env python3
"""生成 vLLM bench serve 压测命令。

复用 msmodeling-optix-param-recommend 的命令模板，支持 golden（精度）和 perf（性能）两种模式，
固定 --temperature 0 排除采样随机性。默认 --dry-run 只打印命令不执行。

用法:
  # 生成精度验证命令（固定 prompt 集合，确定性生成）
  python3 scripts/gen_vllm_bench_cmd.py --mode golden --host 127.0.0.1 --port 8000 \\
      --model /data/models/Qwen3-8B --served-model-name qwen3-8b \\
      --num-prompts 50 --random-input-len 128 --random-output-len 32 \\
      --result-dir e2e_accuracy/baseline

  # 生成性能压测命令
  python3 scripts/gen_vllm_bench_cmd.py --mode perf --host 127.0.0.1 --port 8000 \\
      --model /data/models/Qwen3-8B --served-model-name qwen3-8b \\
      --num-prompts 200 --max-concurrency 16 \\
      --result-dir e2e_perf/baseline
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


def build_command(args: argparse.Namespace) -> list[str]:
    cmd = [
        "vllm", "bench", "serve",
        "--host", args.host,
        "--port", str(args.port),
        "--model", args.model,
        "--served-model-name", args.served_model_name,
        "--dataset-name", args.dataset_name,
        "--num-prompts", str(args.num_prompts),
        "--temperature", "0",
        "--result-dir", args.result_dir,
        "--save-result",
    ]
    if args.seed is not None:
        cmd += ["--seed", str(args.seed)]
    if args.result_filename:
        cmd += ["--result-filename", args.result_filename]
    if args.num_warmups is not None:
        # warmup 请求不计入结果；排除 JIT/KV 预热后再进采集窗口（e2e-perf-benchmark.md §3.1）
        cmd += ["--num-warmups", str(args.num_warmups)]
    if args.mode == "golden":
        # golden 对比需要逐请求输出（generated_texts），不带 --save-detailed 时
        # vllm bench 会从结果 JSON 中删除 generated_texts 字段，导致前后无法比对。
        cmd += ["--save-detailed"]
    if args.mode == "perf":
        if args.max_concurrency is not None:
            cmd += ["--max-concurrency", str(args.max_concurrency)]
        if args.request_rate is not None:
            cmd += ["--request-rate", str(args.request_rate)]
    if args.dataset_name == "random":
        if args.random_input_len is not None:
            cmd += ["--random-input-len", str(args.random_input_len)]
        if args.random_output_len is not None:
            cmd += ["--random-output-len", str(args.random_output_len)]
    # 采样参数透传：penalty 会触发 vllm-ascend 的 Triton penalties kernel，
    # 调优该 kernel 时前后两轮必须带同款 penalty 才能对上口径。
    if args.frequency_penalty is not None:
        cmd += ["--frequency-penalty", str(args.frequency_penalty)]
    if args.presence_penalty is not None:
        cmd += ["--presence-penalty", str(args.presence_penalty)]
    if args.repetition_penalty is not None:
        cmd += ["--repetition-penalty", str(args.repetition_penalty)]
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate vLLM bench serve command")
    parser.add_argument("--mode", required=True, choices=("golden", "perf"),
                        help="golden=精度验证（固定 prompt 确定性生成）；perf=性能压测")
    parser.add_argument("--host", default="127.0.0.1", help="vLLM 服务地址")
    parser.add_argument("--port", type=int, default=8000, help="vLLM 服务端口")
    parser.add_argument("--model", required=True, help="模型路径")
    parser.add_argument("--served-model-name", required=True, help="对外服务名")
    parser.add_argument("--dataset-name", default="random", help="数据集名（默认 random）")
    parser.add_argument("--num-prompts", type=int, default=50, help="prompt 数量")
    parser.add_argument("--max-concurrency", type=int, default=None, help="最大并发（perf 模式）")
    parser.add_argument("--request-rate", default=None, help="请求速率（perf 模式，inf=全速）")
    parser.add_argument("--random-input-len", type=int, default=None, help="随机输入长度（dataset=random）")
    parser.add_argument("--random-output-len", type=int, default=None, help="随机输出长度（dataset=random）")
    parser.add_argument("--frequency-penalty", type=float, default=None, help="采样频率惩罚（触发 Triton penalties kernel）")
    parser.add_argument("--presence-penalty", type=float, default=None, help="采样存在惩罚（触发 Triton penalties kernel）")
    parser.add_argument("--repetition-penalty", type=float, default=None, help="采样重复惩罚（触发 Triton penalties kernel）")
    parser.add_argument("--seed", type=int, default=0, help="随机种子，固定后前后两轮 prompt 完全一致（默认 0）")
    parser.add_argument("--num-warmups", type=int, default=None,
                        help="warmup 请求数（不采集、不计结果；profiling 采集轮建议 3，e2e-perf-benchmark.md §3.1）")
    parser.add_argument("--result-filename", default=None,
                        help="结果文件名（默认 golden_bench.json / perf_bench.json，便于前后两轮定位）")
    parser.add_argument("--result-dir", required=True, help="结果输出目录")
    parser.add_argument("--dry-run", action="store_true", default=True, help="只打印命令不执行（默认开）")
    parser.add_argument("--exec", dest="dry_run", action="store_false", help="实际执行命令")
    args = parser.parse_args()

    if not args.result_filename:
        args.result_filename = "golden_bench.json" if args.mode == "golden" else "perf_bench.json"

    Path(args.result_dir).mkdir(parents=True, exist_ok=True)
    cmd = build_command(args)

    cmd_str = " ".join(shlex.quote(c) for c in cmd)
    print(f"[{'dry-run' if args.dry_run else 'exec'}] {cmd_str}")

    if args.dry_run:
        print(f"\n# 复制以下命令手动执行，或加 --exec 自动执行：\n{cmd_str}")
        return 0

    proc = subprocess.run(cmd)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
