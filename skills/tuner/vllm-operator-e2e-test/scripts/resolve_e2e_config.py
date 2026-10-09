#!/usr/bin/env python3
"""解析可选的 e2e_config.yaml，产出确定性的服务拉起与 bench 参数。

闭环多轮迭代时，用户把环境信息（模型路径/卡号/端口/工程根目录）写进工作目录的
e2e_config.yaml，agent 用本脚本解析，免去每轮对话重复输入。

优先级：对话中用户明确给出的值 > e2e_config.yaml > 本脚本默认值。

用法:
  # 解析（自动选卡 + 默认值 + 校验），stdout 输出 resolved JSON
  python3 scripts/resolve_e2e_config.py --config e2e_config.yaml

  # 指定卡号（跳过自动选卡）
  python3 scripts/resolve_e2e_config.py --config e2e_config.yaml --npu-devices 2,3

字段见 assets/e2e_config.example.yaml。model_path 必填且必须存在。
extra_serve_args：任意 vllm serve 附加参数透传（如 ["--enable-expert-parallel"] 或
["--compilation-config", '{"cudagraph_mode":"FULL"}']）。
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULTS = {
    "model_path": None,          # 必填，唯一没有默认值的字段
    "port": 8000,
    "tensor_parallel_size": 2,
    "npu_devices": "auto",
    "served_model_name": None,  # 默认从 model_path 派生
    "tokenizer": None,          # 默认 = model_path
    "vllm_ascend_root": None,
    "with_profiler_config": False,
    "profiler_output_dir": "./model_profiler/e2e_pf",
    "extra_serve_args": None,   # 任意 vllm serve 附加参数（社区优化项透传）
}

# AISBench 基准（golden 精度 / perf 性能 / pressure 负载）的默认口径。
# D 与 Q 阶段前后两轮必须逐项一致（闭环口径锁定），改任何一项都要两侧重跑。
DEFAULT_AISBENCH = {
    "env_cmd": "",              # AISBench 环境激活命令（如 "conda activate ais_bench"）；空 = 当前环境
    "work_dir": "./aisbench_out",
    "golden_dataset": "",       # golden prompts 数据集（qa 类型 jsonl）；空 = 无 golden，退回 loss 级对比
    "perf": {
        "num_prompts": 200,     # 每轮请求总数（>= 3-5 x batch_size 才能达到稳态）
        "input_len": 128,       # 合成数据集输入长度（uniform Min=Max 定长）
        "output_len": 32,       # 合成数据集输出长度（定长 + ignore_eos）
        "batch_size": 16,       # 请求并发数
        "request_rate": 0,      # 0 = 一次性全发（满并发压测）
        "seed": 0,              # 采样种子，前后两轮锁定
        "temperature": 0,       # 采样温度，固定 0
    },
}

DEFAULT_SERVE_ARGS = {
    "gpu_memory_utilization": 0.85,
    "max_model_len": 5120,
    "max_num_batched_tokens": 8192,
    "max_num_seqs": 8,
    "block_size": 16,
    "dtype": "auto",
}

FREE_CARD_THRESHOLD_MB = 8192  # HBM 占用低于此值视为空闲卡


def load_yaml(path: Path) -> dict:
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        print("[ERROR] 需要 pyyaml：pip install pyyaml", file=sys.stderr)
        sys.exit(1)
    if not path.exists():
        print(f"[ERROR] 配置文件不存在: {path}", file=sys.stderr)
        sys.exit(1)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        print(f"[ERROR] {path} 顶层必须是 mapping", file=sys.stderr)
        sys.exit(1)
    return cfg


def detect_free_cards(need: int, threshold_mb: int) -> list[int]:
    """解析 npu-smi info，按 HBM 占用挑空闲卡（升序取前 need 张）。"""
    if not shutil.which("npu-smi"):
        print("[ERROR] 找不到 npu-smi，无法自动选卡；请在配置里显式指定 npu_devices",
              file=sys.stderr)
        sys.exit(1)
    out = subprocess.run(["npu-smi", "info"], capture_output=True, text=True,
                         timeout=30).stdout
    # 每张卡两行：芯片行 + Bus-Id 行（含 HBM-Usage "xxx / 65536"）；卡号从 0 递增
    hbm = [int(m) for m in re.findall(r"(\d+)\s*/\s*65536", out)]
    free = [i for i, used in enumerate(hbm) if used <= threshold_mb]
    if len(free) < need:
        states = ", ".join(f"card{i}:{u}MB" for i, u in enumerate(hbm))
        print(f"[ERROR] 空闲卡不足：需要 {need} 张（阈值 {threshold_mb}MB），"
              f"当前各卡 HBM: {states}", file=sys.stderr)
        sys.exit(1)
    return sorted(free)[:need]


def build_serve_command(cfg: dict) -> list[str]:
    cmd = [
        "vllm", "serve", cfg["model_path"],
        "--served-model-name", cfg["served_model_name"],
        "--host", "127.0.0.1",
        "--port", str(cfg["port"]),
        "--dtype", cfg["serve_args"]["dtype"],
        "--tensor-parallel-size", str(cfg["tensor_parallel_size"]),
        "--gpu-memory-utilization", str(cfg["serve_args"]["gpu_memory_utilization"]),
        "--max-model-len", str(cfg["serve_args"]["max_model_len"]),
        "--max-num-batched-tokens", str(cfg["serve_args"]["max_num_batched_tokens"]),
        "--max-num-seqs", str(cfg["serve_args"]["max_num_seqs"]),
        "--block-size", str(cfg["serve_args"]["block_size"]),
    ]
    if cfg["with_profiler_config"]:
        profiler_cfg = {
            "profiler": "torch",
            "torch_profiler_dir": str(Path(cfg["profiler_output_dir"]).resolve()),
            "torch_profiler_with_stack": False,
            "torch_profiler_with_memory": False,
        }
        cmd += ["--profiler-config", json.dumps(profiler_cfg, ensure_ascii=False)]
    # 社区优化项透传：extra_serve_args 列表原样追加（如 ["--enable-expert-parallel"]
    # 或 ["--compilation-config", '{"cudagraph_mode":"FULL"}']）
    for arg in cfg.get("extra_serve_args") or []:
        cmd.append(str(arg))
    return cmd


def _as_model_dir(path_str: str) -> str:
    """tokenizer 若被配成文件路径，返回其所在目录；目录则原样返回。"""
    p = Path(path_str).expanduser()
    return str(p if p.is_dir() else p.parent)


def main() -> int:
    parser = argparse.ArgumentParser(description="Resolve e2e_config.yaml into serve/bench parameters")
    parser.add_argument("--config", default="e2e_config.yaml", help="配置文件路径（默认 ./e2e_config.yaml）")
    parser.add_argument("--npu-devices", default=None,
                        help="覆盖卡号（如 2,3；默认用配置文件值，auto 则自动选卡）")
    parser.add_argument("--port", type=int, default=None, help="覆盖端口")
    parser.add_argument("--free-threshold-mb", type=int, default=FREE_CARD_THRESHOLD_MB,
                        help=f"自动选卡的空闲判据：HBM 占用阈值 MB（默认 {FREE_CARD_THRESHOLD_MB}）")
    parser.add_argument("--output", default=None, help="resolved JSON 落盘路径（默认只打 stdout）")
    args = parser.parse_args()

    raw = load_yaml(Path(args.config))
    source = {k: ("file" if k in raw else "default") for k in DEFAULTS}

    cfg = {k: raw.get(k, v) for k, v in DEFAULTS.items()}
    if args.port is not None:
        cfg["port"] = args.port
        source["port"] = "cli"
    serve_args = dict(DEFAULT_SERVE_ARGS)
    serve_args.update(raw.get("serve_args") or {})
    cfg["serve_args"] = serve_args

    # AISBench 段：顶层字段与 perf 口径分别合并（嵌套 dict 不能整体覆盖默认值）
    raw_aisbench = raw.get("aisbench") or {}
    aisbench = dict(DEFAULT_AISBENCH)
    aisbench.update({k: v for k, v in raw_aisbench.items() if k != "perf"})
    aisbench["perf"] = {**DEFAULT_AISBENCH["perf"], **(raw_aisbench.get("perf") or {})}
    if aisbench["golden_dataset"]:
        gd = Path(aisbench["golden_dataset"]).expanduser()
        if not gd.exists():
            print(f"[ERROR] aisbench.golden_dataset 不存在: {gd}", file=sys.stderr)
            return 1
        aisbench["golden_dataset"] = str(gd)

    # 必填校验
    if not cfg.get("model_path"):
        print("[ERROR] model_path 必填（e2e_config.yaml 或对话中提供）", file=sys.stderr)
        return 1
    model_path = Path(cfg["model_path"]).expanduser()
    if not model_path.exists():
        print(f"[ERROR] model_path 不存在: {model_path}", file=sys.stderr)
        return 1
    cfg["model_path"] = str(model_path)

    # 卡号：cli > 配置显式 > auto（自动选卡）
    devices = args.npu_devices or cfg["npu_devices"]
    if str(devices).strip().lower() == "auto":
        cards = detect_free_cards(int(cfg["tensor_parallel_size"]), args.free_threshold_mb)
        cfg["npu_devices"] = ",".join(str(c) for c in cards)
        source["npu_devices"] = f"auto(picked {cfg['npu_devices']})"
    else:
        cfg["npu_devices"] = str(devices).replace(" ", "")
        if args.npu_devices:
            source["npu_devices"] = "cli"
        elif str(raw.get("npu_devices", "auto")).strip().lower() != "auto":
            source["npu_devices"] = "file"

    # 派生默认值
    if not cfg["served_model_name"]:
        # ModelScope snapshot 路径形如 .../Org--Model-Name/snapshots/master：
        # 从 basename 逐级向上找含 "--" 的目录名，剥前缀得到服务名（如 Qwen3.5-35B-A3B）
        name = model_path.name
        node = model_path
        for _ in range(3):
            if "--" in name:
                break
            node = node.parent
            name = node.name
        if "--" in name:
            name = name.split("--", 1)[1] or name
        cfg["served_model_name"] = name
    if not cfg["tokenizer"]:
        cfg["tokenizer"] = str(model_path)

    resolved = {
        "config_path": str(Path(args.config).resolve()),
        **cfg,
        "env": {"ASCEND_RT_VISIBLE_DEVICES": cfg["npu_devices"]},
        "serve_command": build_serve_command(cfg),
        # 服务连接信息（通用）
        "bench_args": {
            "host": "127.0.0.1",
            "port": cfg["port"],
            "model": cfg["model_path"],
            "served_model_name": cfg["served_model_name"],
            "tokenizer": cfg["tokenizer"],
        },
        # AISBench 基准参数（喂给 gen_aisbench_cmd.py：golden/perf/pressure 三模式）
        "aisbench_args": {
            "host": "127.0.0.1",
            "port": cfg["port"],
            "model_name": cfg["served_model_name"],
            # synthetic 数据集需 tokenizer 编码（SyntheticDataset 按 tokenizer_config.json 定位）；
            # tokenizer 可能被配成单个文件（如 tokenizer.json），归一到其所在目录
            "model_path": _as_model_dir(cfg["tokenizer"]),
            **aisbench,
        },
        "value_source": source,
    }

    text = json.dumps(resolved, indent=2, ensure_ascii=False)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"Resolved config saved: {out}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
