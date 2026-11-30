#!/usr/bin/env python3
"""生成 AISBench 测评命令（golden 精度 / perf 性能 / pressure 压力负载）。

本 skill 服务级基准的唯一入口（D 基线 / E profiling 负载 / Q 复验），三种模式：

- golden:   固定 golden prompts（自定义 qa 数据集 jsonl）+ temperature 0 + 固定 seed
            确定性生成，逐请求输出落盘 predictions/，供 compare_aisbench_predictions.py
            做前后对比（底座法）。精度模式可用非流式模型任务。
- perf:     synthetic_gen_string 合成数据集 + stable_stage 稳态口径（只统计并发达峰后
            的请求），输出 Output Token Throughput / TTFT / TPOT / ITL 等，供
            parse_aisbench_result.py 归一化。perf 模式强制流式模型任务。
            注意：synthetic_config（请求量 / 输入输出长度）只能写在数据集配置里，
            CLI 传不进去，因此本脚本渲染一份自定义配置文件再调用 ais_bench
            （官方推荐用法，不改动 AISBench 安装目录）。
- pressure: perf 配置 + --pressure --pressure-time <秒>，按固定时长持续轮询数据集
            发送请求，用作 E 阶段 profiler 采集窗口的稳态负载载体
            （pressure-time = 采集窗口 + 爬坡余量，见 model-profiling-analysis/SKILL.md）。

口径锁定（D 与 Q 前后两轮必须逐项一致）：
num_prompts / input_len / output_len / batch_size / request_rate /
temperature / seed / ignore_eos=True / summarizer=stable_stage。

默认 --dry-run 只打印命令（及渲染的配置文件）不执行；--exec 才真正运行。

用法:
  # golden 精度基线（golden 数据集格式见 assets/golden_prompts.example.jsonl）
  python3 scripts/gen_aisbench_cmd.py --mode golden --port 8000 \\
      --model-name qwen3-8b --custom-dataset-path golden_prompts.jsonl \\
      --work-dir e2e_accuracy/baseline

  # perf 性能基线（stable_stage 稳态口径）
  python3 scripts/gen_aisbench_cmd.py --mode perf --port 8000 \\
      --model-name qwen3-8b --num-prompts 200 --input-len 128 --output-len 32 \\
      --batch-size 16 --work-dir e2e_perf/baseline

  # pressure：E 阶段 profiler 采集窗口负载（窗口 60s + 爬坡 30s）
  python3 scripts/gen_aisbench_cmd.py --mode pressure --port 8000 \\
      --model-name qwen3-8b --pressure-time 90 --work-dir e2e_perf/profile_round

  # AISBench 装在独立环境时：
  python3 scripts/gen_aisbench_cmd.py --mode perf ... --env-cmd "conda activate ais_bench" --exec
"""

from __future__ import annotations

import json
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

# perf/pressure 模式渲染的自定义配置文件模板（stable_stage 稳态口径 + synthetic 数据集）。
# 结构对齐官方 multi_task_synthetic_zh_cn.py 范式；只改单任务所需字段。
CONFIG_TEMPLATE = '''\
# 由 gen_aisbench_cmd.py 自动渲染 — 勿手改；口径变更请改生成参数后重新渲染。
# 锁定口径: mode={mode} num_prompts={num_prompts} input_len={input_len} output_len={output_len}
#           batch_size={batch_size} request_rate={request_rate} temperature={temperature}
#           seed={seed} ignore_eos=True summarizer=stable_stage
from mmengine.config import read_base

from ais_bench.benchmark.partitioners import NaivePartitioner
from ais_bench.benchmark.runners.local import LocalRunner
from ais_bench.benchmark.tasks import OpenICLApiInferTask

with read_base():
    from ais_bench.benchmark.configs.summarizers.perf.stable_stage import summarizer
    from ais_bench.benchmark.configs.datasets.synthetic.synthetic_gen_string import synthetic_datasets
    from ais_bench.benchmark.configs.models.vllm_api.vllm_api_stream_chat import models as vllm_api_stream_chat

# synthetic_gen_string 的请求量 / 输入输出长度只能通过数据集 config 控制（CLI 不可传）。
# Input/Output 取 uniform Min=Max = 定长，等价 vllm bench 时代的 --random-input/output-len。
synthetic_config = {{
    "Type": "string",
    "RequestCount": {num_prompts},
    "StringConfig": {{
        "Input": {{"Method": "uniform", "Params": {{"MinValue": {input_len}, "MaxValue": {input_len}}}}},
        "Output": {{"Method": "uniform", "Params": {{"MinValue": {output_len}, "MaxValue": {output_len}}}}},
    }},
}}

datasets = []
for _ds in synthetic_datasets:
    _ds = dict(_ds)
    _ds["config"] = synthetic_config
    datasets.append(_ds)

models = vllm_api_stream_chat
models[0]["model"] = {model_name!r}
models[0]["path"] = {model_path!r}
models[0]["host_ip"] = {host!r}
models[0]["host_port"] = {port}
models[0]["max_out_len"] = {output_len}
models[0]["batch_size"] = {batch_size}
models[0]["request_rate"] = {request_rate}
# temperature 0 + 固定 seed：确定性采样；ignore_eos=True：输出必达 max_out_len（排除提前收尾的调度差异）
models[0]["generation_kwargs"] = dict(temperature={temperature}, seed={seed}, ignore_eos=True)

work_dir = {work_dir!r}

infer = dict(
    partitioner=dict(type=NaivePartitioner),
    runner=dict(type=LocalRunner, task=dict(type=OpenICLApiInferTask)),
)
'''

# golden 模式渲染的配置文件模板（自定义 qa 数据集 + temperature 0 / 固定 seed 确定性生成）。
# models 与 datasets 都在配置里：这版 AISBench 的位置参数 config 分支要求配置自带
# datasets，而 --custom-dataset-path 仅在未给 config 时生效，两者不能组合；--models
# 又只按配置名在其内置目录内匹配、不接受绝对路径文件。故与 perf 模式一致走位置参数。
# 连接参数（host_ip/host_port/model/max_out_len/generation_kwargs）是任务配置字段，
# 不是 ais_bench 的 CLI 参数。
#
# **模型配置经 read_base 引内置配置再覆盖字段，不直连实现模块**：实现模块的路径随
# 版本变动（有的版本在 models/vllm_custom_api.py，有的在 models/api_models/ 下），
# 而内置配置自带正确的 type 引用与 abbr/attr，故引它才与各版本解耦。perf 模式一直
# 这么做，从未因版本差异失败；golden 此前直连实现模块，为此连撞四道版本差异。
#
# **任务类必须用 OpenICLApiInferTask，不可换成 OpenICLInferTask**：AISBench 的推理
# 任务是双轨的——`OpenICLApiInferTask` 的 inferencer 按 `BaseApiInferencer` 构建并走
# async 路径，`OpenICLInferTask` 按 `BaseLocalInferencer` 构建且同步调用 generate。
# 服务型（API）模型的 generate 是 async 且多一个 output 参数，走本地轨必然抛
# TypeError，且该硬编码在任务实现内，配置层无法绕过。此处依赖该符号存在，故本模板
# 要求 AISBench 版本提供 `tasks/openicl_api_infer.py`；mmengine 的惰性导入在 build
# 阶段抛错，try/except 兜不住，无法做跨版本回退。
GOLDEN_CONFIG_TEMPLATE = '''# 由 gen_aisbench_cmd.py 自动渲染 — 勿手改；口径变更请改生成参数后重新渲染。
# 锁定口径: golden temperature={temperature} seed={seed} max_out_len={max_out_len}
#           batch_size={batch_size}（两侧固定；默认 1 降低 batch 组合数值微扰）
from mmengine.config import read_base

from ais_bench.benchmark.partitioners import NaivePartitioner
from ais_bench.benchmark.runners.local import LocalRunner
from ais_bench.benchmark.tasks import OpenICLApiInferTask

with read_base():
    from ais_bench.benchmark.configs.models.vllm_api.{model_task} import models as golden_models

# 覆盖连接参数与采样口径；abbr / attr / type 沿用内置配置（校验器的必填项由它提供）
models = golden_models
models[0]["model"] = {model_name!r}
models[0]["host_ip"] = {host!r}
models[0]["host_port"] = {port}
models[0]["max_out_len"] = {max_out_len}
models[0]["batch_size"] = {batch_size}
models[0]["request_rate"] = {request_rate}
# temperature 0 + 固定 seed：确定性采样，前后两轮逐请求可比。整体替换而非逐键更新，
# 以清掉内置默认里的 top_k / top_p / repetition_penalty——它们会引入非确定性。
models[0]["generation_kwargs"] = dict(temperature={temperature}, seed={seed})

# 结构即 make_custom_dataset_config 对 question/answer 型 jsonl 的产物（CustomDataset）。
# 数据集字段名必须是 question/answer（见 assets/golden_prompts.example.jsonl）。
datasets = [
    dict(
        abbr="golden",
        type="ais_bench.benchmark.datasets.custom.CustomDataset",
        path={custom_dataset_path!r},
        reader_cfg=dict(input_columns=["question"], output_column="answer"),
        infer_cfg=dict(
            prompt_template=dict(
                type="ais_bench.benchmark.openicl.icl_prompt_template.PromptTemplate",
                template="Question: {{question}}\\nAnswer:",
            ),
            retriever=dict(
                type="ais_bench.benchmark.openicl.icl_retriever.icl_zero_retriever.ZeroRetriever",
            ),
            inferencer=dict(
                type="ais_bench.benchmark.openicl.icl_inferencer.icl_gen_inferencer.GenInferencer",
            ),
        ),
        eval_cfg=dict(pred_role="BOT"),
    ),
]

infer = dict(
    partitioner=dict(type=NaivePartitioner),
    runner=dict(type=LocalRunner, task=dict(type=OpenICLApiInferTask)),
)

# AISBench 的配置完整性校验（TMAN-CFG-002）要求配置含 summarizer 段，且该段须含
# attr 字段（该版校验器的三条硬性要求：models[*].abbr、datasets[*].abbr、summarizer.attr）。
# perf 模板经 read_base 引入 stable_stage 汇总器（attr="performance"），故从未撞上；
# golden 此前漏了这一段。
# golden 走精度路径故 attr="accuracy"；只做推理（-m infer）时汇总器不被实例化
# （仅 all/eval/viz/perf/perf_viz 模式构建它），故无需 type 与 calculator。
# 内联而非 read_base 引入，是为了不依赖各版本内置汇总器配置的路径是否一致。
summarizer = dict(attr="accuracy", summary_groups=[])
'''


def build_golden_command(args: argparse.Namespace, config_path: Path) -> list[str]:
    """golden 模式：自定义 qa 数据集 + temperature 0/固定 seed 确定性生成，
    只做推理（-m infer），逐请求输出落盘 predictions/。

    与 perf 模式一致走位置参数 config：models 与 datasets 都在渲染的配置文件里。
    连接与采样口径是任务配置字段，不是 ais_bench 的 CLI 参数。
    """
    cmd = ["ais_bench", str(config_path), "-m", "infer", "--work-dir", args.work_dir]
    if args.num_prompts is not None:
        cmd += ["--num-prompts", str(args.num_prompts)]
    return cmd


def render_golden_config(args: argparse.Namespace, config_path: Path) -> None:
    """渲染 golden 配置文件（models + datasets）。

    入：``args`` 命令行参数、``config_path`` 落盘路径。出：无。
    数据集须为 question/answer 型 jsonl（格式见 assets/golden_prompts.example.jsonl）。
    ``model_task`` 为 AISBench 内置模型配置名（默认 vllm_api_general，非流式文本生成；
    对话式 golden prompt 可换 vllm_api_general_chat）。
    """
    config_path.write_text(
        GOLDEN_CONFIG_TEMPLATE.format(
            model_task=args.model_task,
            model_name=args.model_name,
            host=args.host,
            port=args.port,
            max_out_len=args.max_out_len,
            batch_size=args.batch_size,
            request_rate=args.request_rate,
            temperature=args.temperature,
            seed=args.seed,
            custom_dataset_path=str(Path(args.custom_dataset_path).resolve()),
        ),
        encoding="utf-8",
    )


def build_perf_command(args: argparse.Namespace, config_path: Path) -> list[str]:
    """perf/pressure 模式：渲染配置文件 + ais_bench <config> --mode perf。
    pressure 追加 --pressure --pressure-time（按固定时长持续供载）。"""
    cmd = ["ais_bench", str(config_path), "--mode", "perf"]
    # 仅在显式给定时传：该选项仅较新版 AISBench 支持，旧版会报 unrecognized arguments
    if args.num_warmups is not None:
        cmd += ["--num-warmups", str(args.num_warmups)]
    if args.mode == "pressure":
        cmd += ["--pressure", "--pressure-time", str(args.pressure_time)]
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate AISBench benchmark command")
    parser.add_argument("--mode", required=True, choices=("golden", "perf", "pressure"),
                        help="golden=精度验证（固定 prompt 确定性生成）；perf=性能压测"
                             "（stable_stage 稳态口径）；pressure=E 阶段 profiler 采集负载"
                             "（按 pressure-time 持续供载）")
    parser.add_argument("--host", default="127.0.0.1", help="推理服务地址")
    parser.add_argument("--port", type=int, default=8000, help="推理服务端口")
    parser.add_argument("--model-name", default=None,
                        help="服务端已加载模型名（resolved.json 的 served_model_name）")
    parser.add_argument("--model-path", default=None,
                        help="模型权重目录（须含 tokenizer_config.json）；perf/pressure 模式必填——"
                             "synthetic 数据集需经 tokenizer 编码（AISBench SyntheticDataset 约束）")

    # golden 模式参数
    parser.add_argument("--custom-dataset-path", default=None,
                        help="golden prompts 数据集路径（qa 类型 jsonl，格式见 "
                             "assets/golden_prompts.example.jsonl；golden 模式必填）")
    parser.add_argument("--model-task", default="vllm_api_general",
                        help="golden 模式模型任务（默认 vllm_api_general 非流式文本生成；"
                             "对话式 golden prompt 可换 vllm_api_general_chat）")
    parser.add_argument("--max-out-len", type=int, default=512,
                        help="golden 模式单请求最大输出 token 数（默认 512）")

    # perf/pressure 模式参数
    parser.add_argument("--num-prompts", type=int, default=None,
                        help="请求总数（perf/pressure 默认 200；golden 不传则用数据集全量）")
    parser.add_argument("--input-len", type=int, default=128,
                        help="合成数据集输入长度（uniform Min=Max，默认 128）")
    parser.add_argument("--output-len", type=int, default=32,
                        help="合成数据集输出长度（uniform Min=Max，默认 32；同时作为 max_out_len）")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="请求并发数（perf/pressure 默认 16；golden 默认 1 保证确定性）")
    parser.add_argument("--request-rate", type=float, default=0,
                        help="请求发送速率（0=一次性全发，压测满并发；默认 0）")
    parser.add_argument("--temperature", type=float, default=0,
                        help="采样温度（固定 0，默认 0；前后两轮不得更改）")
    parser.add_argument("--seed", type=int, default=0,
                        help="采样种子（固定 0，默认 0；前后两轮不得更改）")
    parser.add_argument("--num-warmups", type=int, default=None,
                        help="预热请求数（不计入结果）。缺省则不传该参数——该选项"
                             "仅较新版 AISBench 支持，旧版传入会报 unrecognized "
                             "arguments。预热不足会使首轮未进稳定平台期，稳态窗口"
                             "偏窄且吞吐被拉低")
    parser.add_argument("--pressure-time", type=int, default=None,
                        help="pressure 模式持续时长秒数（= 采集窗口 + 爬坡余量；"
                             "pressure 模式必填，<=86400）")

    parser.add_argument("--work-dir", required=True,
                        help="AISBench 输出根目录（每轮运行在其下建时间戳子目录）")
    parser.add_argument("--config-out", default=None,
                        help="渲染配置文件落盘路径（perf/pressure 模式；默认 "
                             "<work_dir>/aisbench_<mode>_config.py）")
    parser.add_argument("--env-cmd", default=None,
                        help="AISBench 环境激活命令（如 'conda activate ais_bench'；"
                             "缺省当前环境。建议先用 check_aisbench_env.py --env-cmd 复核）")
    parser.add_argument("--dry-run", action="store_true", default=True,
                        help="只打印命令与渲染配置不执行（默认开）")
    parser.add_argument("--exec", dest="dry_run", action="store_false",
                        help="实际执行命令")
    parser.add_argument("--brief", type=Path, help="可选 Kernel 任务书，用于记录实际执行进度")
    parser.add_argument("--run-root", type=Path, help="Kernel run 根目录；须与 --brief 一起提供")
    args = parser.parse_args()
    if bool(args.brief) != bool(args.run_root):
        parser.error("--brief and --run-root must be supplied together")

    context = None
    if args.brief:
        from domain_agents.kernel.context import KernelContext
        from domain_agents.common.model_service.inputs import from_brief, benchmark_inputs
        context = KernelContext.load(args.brief, args.run_root)
        recipe = Path(context.brief["baseline_reference"]["launch"]["recipe_ref"]).resolve()
        if not any(recipe == p or recipe.is_relative_to(p) for p in context.read_only):
            parser.error("benchmark recipe is not authorized for reading")
        frozen = from_brief(json.loads(recipe.read_text(encoding="utf-8")), context.brief)
        values = benchmark_inputs(frozen, args.mode)
        for key in ("host", "port", "model_name", "model_path", "model_task",
                    "input_len", "output_len", "num_prompts", "batch_size", "request_rate",
                    "temperature", "seed", "num_warmups", "custom_dataset_path", "max_out_len"):
            if key not in values or values[key] is None:
                continue
            option = "--" + key.replace("_", "-")
            supplied = any(token == option or token.startswith(option + "=") for token in sys.argv[1:])
            if supplied and str(getattr(args, key)) != str(values[key]):
                parser.error(f"{option} differs from frozen benchmark input")
            setattr(args, key, values[key])
    if not args.model_name:
        parser.error("--model-name is required without a frozen benchmark recipe")

    # 模式约束与默认值
    if args.mode == "golden":
        if not args.custom_dataset_path:
            print("[ERROR] golden 模式必须提供 --custom-dataset-path（qa jsonl）", file=sys.stderr)
            return 1
        if not Path(args.custom_dataset_path).exists():
            print(f"[ERROR] golden 数据集不存在: {args.custom_dataset_path}", file=sys.stderr)
            return 1
        # golden 默认并发 1：batch 组合数值微扰会破坏逐字复现（见本技能 SKILL.md）
        if args.batch_size is None:
            args.batch_size = 1
    else:
        if args.num_prompts is None:
            args.num_prompts = 200
        if args.batch_size is None:
            args.batch_size = 16
        if not args.model_path:
            print("[ERROR] perf/pressure 模式必须提供 --model-path（synthetic 数据集需 tokenizer 编码，"
                  "取 resolved.json 的 aisbench_args.model_path）", file=sys.stderr)
            return 1
        if not Path(args.model_path, "tokenizer_config.json").exists():
            print(f"[ERROR] --model-path 下找不到 tokenizer_config.json: {args.model_path}", file=sys.stderr)
            return 1
        if args.num_prompts < args.batch_size * 3:
            print(f"[WARN] num_prompts={args.num_prompts} 相对 batch_size={args.batch_size} 偏少，"
                  "可能达不到稳态（stable_stage 只统计并发达峰后的请求，建议 "
                  "num_prompts >= 3-5 x batch_size）", file=sys.stderr)
    if args.mode == "pressure" and not args.pressure_time:
        print("[ERROR] pressure 模式必须提供 --pressure-time（= 采集窗口秒数 + 爬坡余量，"
              "如窗口 60s 传 90）", file=sys.stderr)
        return 1

    # pressure 持续时长上限 86400 s（AISBench 约束），且须为正
    if args.mode == "pressure" and not (0 < args.pressure_time <= 86400):
        print(f"[ERROR] --pressure-time 须在 (0, 86400] 秒内，当前: {args.pressure_time}",
              file=sys.stderr)
        return 1

    work_dir = Path(args.work_dir)
    if context is not None:
        work_dir = context.writable(work_dir)
        if args.config_out:
            args.config_out = str(context.writable(args.config_out))
        if not args.dry_run:
            context.remaining()
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "golden":
        config_path = Path(args.config_out) if args.config_out else             work_dir / f"aisbench_{args.mode}_config.py"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        render_golden_config(args, config_path)
        cmd = build_golden_command(args, config_path)
    else:
        config_path = Path(args.config_out) if args.config_out else \
            work_dir / f"aisbench_{args.mode}_config.py"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(CONFIG_TEMPLATE.format(
            mode=args.mode, num_prompts=args.num_prompts,
            input_len=args.input_len, output_len=args.output_len,
            batch_size=args.batch_size, request_rate=args.request_rate,
            temperature=args.temperature, seed=args.seed,
            model_name=args.model_name, model_path=args.model_path,
            host=args.host, port=args.port,
            work_dir=str(work_dir)), encoding="utf-8")
        cmd = build_perf_command(args, config_path)

    cmd_str = " ".join(shlex.quote(c) for c in cmd)
    exec_cmd = cmd
    if args.env_cmd:
        exec_cmd = ["bash", "-lc", f"{args.env_cmd} && {cmd_str}"]
        cmd_str = f"{args.env_cmd} && {cmd_str}"

    print(f"[{'dry-run' if args.dry_run else 'exec'}] {cmd_str}")
    if config_path is not None:
        print(f"[config] rendered -> {config_path}")
    if args.mode == "golden":
        print("# 运行结束后逐请求输出在 <work_dir>/<时间戳>/predictions/<abbr>/*.json，"
              "记录命令输出中的 'Base path of result&log' 时间戳目录，"
              "用 compare_aisbench_predictions.py 做前后对比（底座法）。")
    elif args.mode == "perf":
        print("# 运行结束后结果在 <work_dir>/<时间戳>/performances/<abbr>/{*.csv,*.json}，"
              "记录 'Base path of result&log' 时间戳目录，"
              "用 parse_aisbench_result.py --run-dir <该目录> 归一化指标。")
    else:
        print("# pressure 负载与 /start_profile // /stop_profile 的时序配合见 "
              "model-profiling-analysis/SKILL.md；性能结果同样用 parse_aisbench_result.py 解析。")

    if args.dry_run:
        print(f"\n# 复制以下命令手动执行，或加 --exec 自动执行（AISBench 环境问题先用 "
              f"check_aisbench_env.py 排查）：\n{cmd_str}")
        return 0

    try:
        from contextlib import nullcontext

        operation = nullcontext({"ok": True})
        if context:
            from domain_agents.kernel.progress import model_operation

            operation = model_operation(context, f"AISBench {args.mode} command", mode=args.mode)
        with operation as outcome:
            proc = subprocess.run(exec_cmd)
            outcome["ok"] = proc.returncode == 0
    except FileNotFoundError as e:
        print(f"[ERROR] 执行失败，命令不存在: {e.filename}；"
              "AISBench 未安装或不在 PATH 时先跑 check_aisbench_env.py 排查"
              "（必要时配 --env-cmd）", file=sys.stderr)
        return 1
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
