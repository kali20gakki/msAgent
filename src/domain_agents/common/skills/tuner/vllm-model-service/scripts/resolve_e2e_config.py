#!/usr/bin/env python3
"""解析可选的 e2e_config.yaml，产出确定性的服务拉起与调优参数。

闭环多轮迭代时，用户把环境信息（模型路径/卡号/端口/工程根目录）与调优口径
（循环控制 / bench 参数 / profiling 采集）写进工作目录的 e2e_config.yaml，
agent 用本脚本解析，免去每轮对话重复输入。

服务参数优先级：显式覆盖 > e2e_config.yaml > 本脚本默认值。
Kernel 非空目标覆盖本角色 brief 目标；null 沿用 brief，不改外层目标。
冒烟口径照妖镜：max_rounds < 3 / no_gain_rounds < 2 / perf_rounds < 3 /
num_prompts < 64 / window_seconds < 30 会告警（stderr + resolved JSON 的
warnings 字段）——0.5B 冒烟配置被逐字复制到正式 run 的血统（1.95/115 实锤：
max_rounds: 1 值熄火、run 在首个 E2E 判定轮即收口）靠这面镜子在源头照出。

配置段：
  顶层字段     模型路径/卡号/端口/serve 参数（B–C 阶段消费）
  kernel:      调优循环控制——goal_throughput_pct / max_rounds / no_gain_rounds /
               no_gain_pct / op_gain_threshold_pct（Kernel 从冻结配置读取；
               workflow-evaluate 按算子任务账消费；L0/O 阶段消费
               op_gain_threshold_pct 作为回灌门槛）
  bench:       D/E/Q 阶段 bench 口径——num_prompts / input_len / output_len / seed /
               max_concurrency / perf_rounds / num_warmups（temperature 固定 0 不开放）
  profiling:   E 阶段整网采集口径——window_seconds / warmup_rounds / loads
               （负载形状列表，至少覆盖 decode 型与 prefill 型）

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
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

DEFAULTS = {
    "model_path": None,          # 必填，唯一没有默认值的字段
    "port": 8000,
    "tensor_parallel_size": 2,
    "npu_devices": "auto",
    "served_model_name": None,  # 默认从 model_path 派生
    "tokenizer": None,          # 默认 = model_path
    "vllm_ascend_root": None,
    # 上游 vllm 仓根（可选）。算子 kernel 真身可在上游（vllm-ascend 只是平台接线层，
    # 如 block_table 的 _compute_slot_mapping_kernel 实现在 vllm/vllm/v1/worker/），
    # 编辑落上游时只有配了它控制面才核得到那棵树——不配则 op.edit 仍只认
    # vllm_ascend_root（与旧口径一致）。控制面不探测不猜：上游仓位置是环境事实
    "vllm_root": None,
    "with_profiler_config": False,
    "profiler_output_dir": "./model_profiler/e2e_pf",
    "extra_serve_args": None,   # 任意 vllm serve 附加参数（社区优化项透传）
    # 带 torch_npu 的解释器（离线解析 profiling 交付件要用）；不是环境入口。
    "torch_npu_python": "",
    # existing-container 的两个环境入口（全部为容器内绝对路径）：
    # - cli_runtime：CLI 控制面，复用 msagent（缺省 sys.executable）
    # - aisbench_env：部署与评测共用的镜像环境（python / environment）
    # 旧 runtime / serving / aisbench.tester 与 aisbench.python / env_cmd 已删除。
    # 缺失项记入 resolved.environment.unverified；生产入口会拒绝缺失。
    "envs": {},
    # 芯片代际（a2/a3/a5），result_saver 的 --soc 必填项要用。**型号串推不出代际**
    # （如 910B4 属于哪一代不能从串里看出来），故必须显式配置或由提案给出依据，
    # 控制面不猜——猜错会把结果记在错的代际上，而那不报错。
    "soc": "",
}

# AISBench 基准（golden 精度 / perf 性能 / pressure 负载）的默认口径。
# D 与 Q 阶段前后两轮必须逐项一致（闭环口径锁定），改任何一项都要两侧重跑。
DEFAULT_AISBENCH = {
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

# Kernel 内部控制；冻结后由 Kernel 读取，不向其他 role 设置优化轮帽或目标。
DEFAULT_KERNEL_ARGS = {
    "goal_throughput_pct": None,    # Kernel 吞吐提升目标；None=使用 brief 的目标
    "max_rounds": None,             # 本次 Kernel 算子优化任务上限；None=不限制
    "no_gain_rounds": 3,            # 连续 N 个完成的算子任务无整网提升；null=不启用
    "no_gain_pct": 2.0,             # 增量收益低于该 % 视为无进展
    "op_gain_threshold_pct": 0.0,   # 算子级收益回灌门槛（%）：净收益 > 该值才回灌模型复测；
                                     # 默认 0 = 只要有正向收益（>0%）即回灌，负/零收益不回灌
    "accuracy_suite_error_codes": [],  # 套件自身错误退出码（#50 config 回退通道，如 [3]）：
                                     # plan 未声明 accuracy_suite_error_codes 时按此口径判
                                     # 套件自爆＝测量无效（不烧 edit_round 逼换机制）
    "cann_auto_clone": True,        # G 阶段 TOP1 为 CANN 候选时自动克隆配套源码（预授权，免询问）。
                                     # ② grant 停点（10-30 拍板）默认翻 True：默认形态走源码获取时序
                                     # 分支②直接克隆，无人值守不被 CANN 候选打断；置 false＝TOP1 撞
                                     # CANN 时机器停泊报人（BLOCKED_CANN_GRANT_MISSING）等真人回灌
                                     # hotspots.json 的 cann_clone_grant。缺省只在源头——旧 resolved.json
                                     # 冻结面保持旧值，「新默认只对装后新 run 生效」由此实现
    "candidate_readmission_ban": True,  # ③ 准入禁令（10-30 拍板）：正式阶段上一轮 rejected 的
                                     # 算子不得作为下一轮 selected（env_or_build 拒因例外可复活）。
                                     # 默认开；调试期在 e2e_config.yaml kernel 节置 false 关掉
    "health_timeout_sec": None,       # ② 服务就绪等待窗口（秒）。None=自校准（成功 service.start
                                     # 实测耗时×2，下限 900 上限 3600）；给数即固定窗口。
                                     # 27B 冷加载实测 931s 超 900 缺省——大模型给显式值或靠自校准
    "baseline_max_age_hours": None,   # ④ 基线新鲜度门（小时）：基线测得比这旧，本轮判不可比。
                                     # 缺省 None=关门（11-07 候裁③「和skill保持一致」：skill 线
                                     # 无新鲜度概念，一个 run 一个基线到底）；显式正数才开门
    "env_tolerances": {},             # ④ 环境容差覆盖（key→允许差值），只认容差表已有键
                                     # （npu_temp_max_c/host_loadavg_1m/npu_hbm_used_mb/
                                     # service_rss_mb）；值非数值的条目忽略并记进产物 unknown
}

# D/E/Q 阶段 bench 口径（调优循环与判定脚本消费；temperature 固定 0 不开放）
DEFAULT_BENCH_ARGS = {
    "num_prompts": 64,       # golden/perf 的 prompt 数
    "input_len": 128,        # 基准负载输入长度
    "output_len": 128,       # 基准负载输出长度
    "seed": 0,               # 前后两轮必须一致
    "max_concurrency": 8,    # perf 并发
    "perf_rounds": 3,        # perf 重复轮数（取中位；判定口径要求 ≥3）
    "num_warmups": 3,        # warmup 请求数（不计结果）
}

# 整网 profiling 采集口径（model-profiling-analysis/SKILL.md）
DEFAULT_PROFILING_ARGS = {
    "window_seconds": 60,    # 采集窗口时长；推荐 30–120，>300 禁止
    "warmup_rounds": 3,      # 采集前 warmup 轮次
    "loads": [               # 负载形状（至少覆盖 decode 型与 prefill 型）
        {"name": "decode_128", "input_len": 128, "output_len": 128},
        {"name": "prefill_2048", "input_len": 2048, "output_len": 512},
    ],
}

FREE_CARD_THRESHOLD_MB = 8192  # HBM 占用低于此值视为空闲卡

# 告警双通道（11-06 刀）：stderr（人在终端能看见）之外，落进 resolved JSON 的
# warnings 字段——编排器模式下本脚本由 env.resolve 机器派发，stderr 无人读，
# 告警必须随产物落盘才能被复盘面看到。main() 入口清空（幂等，重复调用不累积）。
WARNINGS: list[str] = []


def _warn(msg: str) -> None:
    WARNINGS.append(msg)
    print(f"[WARN] {msg}", file=sys.stderr)


def _merge_section(raw: dict, key: str, defaults: dict) -> tuple[dict, str]:
    """合并嵌套配置段：yaml 覆盖默认值，返回 (merged, source)。"""
    user = raw.get(key, {})
    if user is None:
        user = {}
    if not isinstance(user, dict):
        print(f"[ERROR] {key} 必须是 mapping", file=sys.stderr)
        sys.exit(1)
    merged = dict(defaults)
    merged.update(user)
    return merged, ("file" if user else "default")


ENVIRONMENT_SCHEMA = "environment/2"


def _declared_aisbench_python(raw: dict) -> str:
    """出：yaml 的 ``envs.aisbench_env.python``；未声明时为空串。

    在 deployment 校验之前使用，让 model-service 配方的 serving_python 与两入口
    契约保持一致；不存在旧 ``serving`` / ``aisbench.tester`` 回退。
    """
    envs = raw.get("envs") if isinstance(raw.get("envs"), dict) else {}
    entry = envs.get("aisbench_env") if isinstance(envs.get("aisbench_env"), dict) else {}
    return str(entry.get("python") or "").strip()


def _absolute(value: str | None, name: str, errors: list[str]) -> str:
    """出：合法的 POSIX 绝对路径；否则记错误并返回空串。"""
    text = str(value or "").strip()
    if not text or not PurePosixPath(text).is_absolute():
        errors.append(name + " 必须是 POSIX 绝对路径")
        return ""
    return text


def _resolve_environment(cfg: dict, aisbench: dict) -> dict | None:
    """出：``environment/2`` 声明；结构错误时返回 None（主入口报错退出）。

    环境只有两个入口：``envs.cli_runtime``（复用 msagent）与 ``envs.aisbench_env``
    （部署与评测共用）。旧 ``runtime`` / ``serving`` / ``aisbench.tester`` 槽位
    以及 ``aisbench.python`` / ``aisbench.env_cmd`` 均已删除，出现即报错。
    缺失 ``envs.aisbench_env.python`` 写进 ``unverified``，生产入口会拒绝。
    """
    errors: list[str] = []
    if "envs" in cfg and not isinstance(cfg["envs"], dict):
        errors.append("envs 必须是对象")
    for legacy in ("runtime", "serving"):
        if legacy in cfg:
            errors.append(legacy + " 已删除；环境入口只允许 envs.cli_runtime / envs.aisbench_env")
    if isinstance(aisbench, dict):
        for legacy in ("python", "env_cmd", "tester"):
            if legacy in aisbench:
                errors.append("aisbench." + legacy + " 已删除；解释器统一取 envs.aisbench_env")
    envs_cfg = cfg.get("envs") if isinstance(cfg.get("envs"), dict) else {}
    cli_cfg = envs_cfg.get("cli_runtime") if isinstance(envs_cfg.get("cli_runtime"), dict) else {}
    ab_cfg = envs_cfg.get("aisbench_env") if isinstance(envs_cfg.get("aisbench_env"), dict) else {}
    if envs_cfg:
        unknown = sorted(set(envs_cfg) - {"cli_runtime", "aisbench_env"})
        if unknown:
            errors.append("envs 只允许 cli_runtime 与 aisbench_env：多余 " + ",".join(unknown))
        for name, value in envs_cfg.items():
            if not isinstance(value, dict):
                errors.append("envs." + str(name) + " 必须是对象")

    cli_value = str(cli_cfg.get("python") or "").strip()
    ab_value = str(ab_cfg.get("python") or "").strip()
    source = "yaml" if envs_cfg else "default"

    # cli_runtime 缺省就是当前控制进程解释器。
    cli = _absolute(cli_value, "envs.cli_runtime.python", errors) if cli_value else sys.executable
    ab = _absolute(ab_value, "envs.aisbench_env.python", errors) if ab_value else ""

    profiles: dict[str, dict] = {"cli_runtime": {"python": cli}}
    unverified: list[str] = []
    if ab:
        executable = str(PurePosixPath(ab).with_name("ais_bench"))
        entry = {"python": ab, "aisbench": executable}
        environment = ab_cfg.get("environment")
        if environment is not None:
            if (not isinstance(environment, dict)
                    or any(not isinstance(key, str) or not isinstance(value, str)
                           for key, value in environment.items())):
                errors.append("envs.aisbench_env.environment 必须是字符串映射")
            else:
                entry["environment"] = dict(environment)
        profiles["aisbench_env"] = entry
    else:
        unverified.append("envs.aisbench_env.python")
    if errors:
        print("[ERROR] environment: " + "; ".join(errors), file=sys.stderr)
        return None
    return {"schema_version": ENVIRONMENT_SCHEMA, "source": source,
            "profiles": profiles, "unverified": unverified}


def _validate_kernel(tuning: dict) -> None:
    import math
    for key in ("max_rounds", "no_gain_rounds"):
        value = tuning[key]
        if value is not None and (type(value) is not int or value < 1):
            print(f"[ERROR] kernel.{key} must be a positive integer or null", file=sys.stderr)
            sys.exit(1)
    for key in ("goal_throughput_pct", "no_gain_pct", "op_gain_threshold_pct"):
        value = tuning[key]
        if value is None and key != "no_gain_pct":
            continue
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0
                or (key == "goal_throughput_pct" and value == 0)):
            print(f"[ERROR] invalid kernel.{key}", file=sys.stderr)
            sys.exit(1)
    # 冒烟口径照妖镜（11-06 刀）：0.5B 冒烟的 max_rounds: 1 被逐字复制进 27B/30B
    # 正式配置（1.95/115 两机七份 yaml 实锤），run 在首个 E2E 判定轮即 stop_max_rounds
    # 收口、机制未穷尽即关账。只照不拦：冒烟本身是合法用途，拦了连冒烟都跑不了。
    # 缺省已改 None（不限制）——告警只对「显式配了小值」的形态有意义
    if tuning["max_rounds"] is not None and tuning["max_rounds"] < 3:
        _warn(f"kernel.max_rounds={tuning['max_rounds']} < 3：冒烟口径——E2E 判定轮"
              f"1-2 轮即触发 stop_max_rounds 收口，多机制候选未穷尽即关账。"
              f"正式 run 推荐 ≥3（缺省不设上限）；这是 Kernel 内算子任务上限，"
              f"不同于编排器 --max-rounds 的域调用上限")
    if tuning["no_gain_rounds"] is not None and tuning["no_gain_rounds"] < 2:
        _warn(f"kernel.no_gain_rounds={tuning['no_gain_rounds']} < 2：单轮无增益即触发"
              f"stop_no_gain 收口——量具噪声带内的真收益没有翻本轮。"
              f"正式 run 推荐 ≥2（脚本默认 3）")
    if not isinstance(tuning["candidate_readmission_ban"], bool):
        print("[ERROR] kernel.candidate_readmission_ban 必须是 true/false（默认 true）", file=sys.stderr)
        sys.exit(1)
    if not isinstance(tuning["cann_auto_clone"], bool):
        print("[ERROR] kernel.cann_auto_clone 必须是 true/false", file=sys.stderr)
        sys.exit(1)
    # 套件自爆退出码（#50 config 回退通道）：人写 config 没有 proposal 反馈环，
    # typo 只能在这拦——读侧静默降级会把「配错了」隐形成「未配置」，套件自爆
    # 又会被记成精度未通过照烧轮（r27 形态）。空清单＝未声明，不在此报错
    codes = tuning["accuracy_suite_error_codes"]
    if codes and (
        not isinstance(codes, list)
        or any(isinstance(c, bool) or not isinstance(c, int) for c in codes)
    ):
        print("[ERROR] kernel.accuracy_suite_error_codes 必须是非空整数清单"
              "（套件自身错误退出码，如 [3]）", file=sys.stderr)
        sys.exit(1)
    # ② ②/④ 三键（10-31 拍板刀批）：typo 在这拦——读侧静默降级会把「配错了」
    # 隐形成「未配置」（与 accuracy_suite_error_codes 同一条纪律）
    health = tuning["health_timeout_sec"]
    if health is not None and (
        isinstance(health, bool) or not isinstance(health, (int, float)) or health <= 0
    ):
        print("[ERROR] kernel.health_timeout_sec 必须是正数（秒）或 null（=自校准）",
              file=sys.stderr)
        sys.exit(1)
    max_age = tuning["baseline_max_age_hours"]
    if max_age is not None and (
        isinstance(max_age, bool) or not isinstance(max_age, (int, float)) or max_age <= 0
    ):
        print("[ERROR] kernel.baseline_max_age_hours 必须是正数（小时）或 null（=关门）",
              file=sys.stderr)
        sys.exit(1)
    tolerances = tuning["env_tolerances"]
    if tolerances and (
        not isinstance(tolerances, dict)
        or any(
            isinstance(v, bool) or not isinstance(v, (int, float))
            for v in tolerances.values()
        )
    ):
        print("[ERROR] kernel.env_tolerances 必须是 key→数值 的 mapping"
              "（只认容差表已有键：npu_temp_max_c/host_loadavg_1m/"
              "npu_hbm_used_mb/service_rss_mb）", file=sys.stderr)
        sys.exit(1)


def _validate_bench(bench: dict) -> None:
    if bench["num_prompts"] < 1 or bench["perf_rounds"] < 1:
        print("[ERROR] bench.num_prompts / bench.perf_rounds 必须 ≥ 1", file=sys.stderr)
        sys.exit(1)
    if bench["perf_rounds"] < 3:
        _warn(f"bench.perf_rounds={bench['perf_rounds']} < 3："
              f"中位数口径要求 ≥3 轮，Q 阶段对比噪声控制会变弱")
    if bench["num_prompts"] < 64:
        _warn(f"bench.num_prompts={bench['num_prompts']} < 64："
              f"golden 一致率置信区间过宽（n=32 时约 ±14pp），精度判定可靠性下降")


def _validate_profiling(profiling: dict) -> None:
    w = profiling["window_seconds"]
    if w > 300:
        print(f"[ERROR] profiling.window_seconds={w} > 300：禁止（数据量与解析时间线性膨胀，"
              f"model-profiling-analysis/SKILL.md）", file=sys.stderr)
        sys.exit(1)
    if w < 30:
        _warn(f"profiling.window_seconds={w} < 30：样本可能不足，推荐 30–120")
    loads = profiling.get("loads") or []
    if not loads or not isinstance(loads, list):
        print("[ERROR] profiling.loads 必须是非空列表（至少覆盖 decode 型与 prefill 型）",
              file=sys.stderr)
        sys.exit(1)
    for load in loads:
        if not isinstance(load, dict) or not load.get("name"):
            print(f"[ERROR] profiling.loads 条目必须是含 name/input_len/output_len 的 mapping: {load}",
                  file=sys.stderr)
            sys.exit(1)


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
        "--host", cfg.get("bind_host", "127.0.0.1"),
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
    parser.add_argument("--orchestration-mode", action="store_true",
                        help="仅解析部署与基准配置，不校验角色自有的 profiling 参数")
    parser.add_argument("--total-rounds", type=int, default=None, help="覆盖总业务轮数")
    parser.add_argument("--budget-minutes", type=float, default=None, help="覆盖任务总时间（分钟）")
    parser.add_argument("--token-budget", type=int, default=None,
                        help="覆盖本次 run 的 token 预算上限（input+output+thinking 累计口径）")
    parser.add_argument("--legacy-round-limits", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    WARNINGS.clear()  # 模块级收集器幂等（重复调用/测试同进程多跑不累积）
    raw = load_yaml(Path(args.config))
    deployment = raw.get("deployment")
    if deployment is not None:
        # 两入口是 serving 的唯一来源：先把它投影到 model-service 节点事实，
        # 再校验配方；否则 preflight 会探测旧的 deployment.nodes[].serving_python。
        declared = _declared_aisbench_python(raw)
        if declared and isinstance(deployment, dict):
            for node in deployment.get("nodes") or []:
                if not isinstance(node, dict):
                    continue
                previous = str(node.get("serving_python") or "").strip()
                if previous and previous != declared:
                    _warn("deployment.nodes." + str(node.get("id")) +
                          ".serving_python 与 envs.aisbench_env.python 不一致，已按两入口契约覆盖")
                node["serving_python"] = declared
                if node.get("container") and not node.get("python"):
                    node["python"] = declared
        from domain_agents.common.model_service.plan import validate_plan
        try:
            deployment = validate_plan(deployment)
        except ValueError as exc:
            print(f"[ERROR] deployment: {exc}", file=sys.stderr)
            return 1
        if args.npu_devices or args.port:
            print("[ERROR] deployment uses explicit per-node cards/ports; CLI scalar overrides are ambiguous", file=sys.stderr)
            return 1
    source = {k: ("file" if k in raw else "default") for k in DEFAULTS}

    cfg = {k: raw.get(k, v) for k, v in DEFAULTS.items()}
    # 旧槽位键已不在 DEFAULTS 里；显式给出时保留，由 _resolve_environment 报错拒绝。
    for legacy in ("runtime", "serving"):
        if legacy in raw:
            cfg[legacy] = raw[legacy]
    if args.port is not None:
        cfg["port"] = args.port
        source["port"] = "cli"
    serve_args = dict(DEFAULT_SERVE_ARGS)
    serve_args.update(raw.get("serve_args") or {})
    cfg["serve_args"] = serve_args
    if "kernel" in raw and "tuning" in raw:
        print("[ERROR] kernel 与旧 tuning 不能同时配置，请仅使用 kernel", file=sys.stderr)
        return 1
    legacy_kernel = "tuning" in raw
    if legacy_kernel:
        _warn("tuning 已更名为 kernel；请迁移 e2e_config.yaml，旧配置仍兼容读取")
    kernel_raw = dict(raw)
    if legacy_kernel:
        kernel_raw["kernel"] = raw["tuning"]
    kernel_args, kernel_src = _merge_section(kernel_raw, "kernel", DEFAULT_KERNEL_ARGS)
    round_config = None
    if args.legacy_round_limits and ("round_budget" in raw or args.total_rounds is not None):
        print("[ERROR] --max-rounds conflicts with round_budget/--total-rounds", file=sys.stderr)
        return 1
    # ``round_budget:`` 写成空值（YAML null）＝显式声明"不设预算"，不能当成
    # "配了预算"：旧写法 `"round_budget" in raw` 会把 null 送进 dict() 直接
    # TypeError（'NoneType' object is not iterable），GLM-4.7 的
    # e2e_config_glm47_single.yaml 正是这种写法（真机 11-26 复现）。
    if raw.get("round_budget") is not None or args.total_rounds is not None:
        try:
            from domain_agents.common.round_budget import config as round_options
        except ModuleNotFoundError:
            # The bundled skill can also be invoked by absolute path outside the repo cwd.
            import runpy
            round_options = runpy.run_path(str(Path(__file__).resolve().parents[4] / "round_budget.py"))["config"]
        try:
            round_raw = dict(raw.get("round_budget") or {})
            if args.total_rounds is not None:
                round_raw["total_rounds"] = args.total_rounds
            round_config = round_options(round_raw)
            if (kernel_raw.get("kernel") or {}).get("max_rounds") is not None:
                raise ValueError("round_budget conflicts with explicit kernel.max_rounds")
        except (ValueError, TypeError) as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 1
        kernel_args["max_rounds"] = None
    time_config = None
    if raw.get("time_budget") is not None or args.budget_minutes is not None:
        try:
            try:
                from domain_agents.common.budget import options as budget_options
            except ModuleNotFoundError:
                import runpy
                budget_options = runpy.run_path(str(Path(__file__).resolve().parents[4] / "budget.py"))["options"]
            time_raw = dict(raw.get("time_budget") or {})
            if args.budget_minutes is not None:
                time_raw["total_minutes"] = args.budget_minutes
            time_config = budget_options(time_raw, time=True)
        except (ValueError, TypeError) as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 1
    # token_budget 段与 round/time 同款纪律:YAML null = 显式不设;CLI 覆盖 YAML;
    # total_tokens 正整数,支持单位后缀 k/m(不区分大小写,"30k"/"2M"——与 CLI
    # --token-budget 同规则);计量口径与停牌/修订见 token_budget_design.md
    def _token_total(value):
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value if value > 0 else None
        if isinstance(value, str):
            text = value.strip()
            scale = 1
            if text and text[-1].lower() in ("k", "m"):
                scale = 1_000 if text[-1].lower() == "k" else 1_000_000
                text = text[:-1]
            if text.isdigit() and int(text) * scale > 0:
                return int(text) * scale
        return None

    token_config = None
    if raw.get("token_budget") is not None or args.token_budget is not None:
        token_raw = dict(raw.get("token_budget") or {})
        if args.token_budget is not None:
            token_raw["total_tokens"] = args.token_budget
        total = _token_total(token_raw.get("total_tokens"))
        if total is None:
            print(f"[ERROR] token_budget.total_tokens 应为正整数（可带 k/m 单位），实际为 "
                  f"{token_raw.get('total_tokens')!r}", file=sys.stderr)
            return 1
        unknown = set(token_raw) - {"total_tokens", "metric"}
        if unknown:
            print(f"[ERROR] token_budget 段不认识的键: {sorted(unknown)}", file=sys.stderr)
            return 1
        metric = token_raw.get("metric", "total")
        if metric not in ("io", "total"):
            print(f"[ERROR] token_budget.metric 只接受 io/total,实际为 {metric!r}", file=sys.stderr)
            return 1
        token_config = {"total_tokens": total, "metric": metric}
    _validate_kernel(kernel_args)
    bench_args, bench_src = _merge_section(raw, "bench", DEFAULT_BENCH_ARGS)
    _validate_bench(bench_args)
    profiling_args, profiling_src = _merge_section(raw, "profiling", DEFAULT_PROFILING_ARGS)
    if not args.orchestration_mode:
        _validate_profiling(profiling_args)

    # AISBench 段：顶层字段与 perf 口径分别合并（嵌套 dict 不能整体覆盖默认值）
    raw_aisbench = raw.get("aisbench") or {}
    aisbench = dict(DEFAULT_AISBENCH)
    aisbench.update({k: v for k, v in raw_aisbench.items() if k != "perf"})
    aisbench["perf"] = {**DEFAULT_AISBENCH["perf"], **(raw_aisbench.get("perf") or {})}
    # num_warmups 双段镜像（174249 雷定谳）：bench.num_warmups 与
    # aisbench_args.perf.num_warmups 是同一味药的两个落点——resolver 此前只
    # 往 bench 段写（DEFAULT_BENCH_ARGS 有缺省、user yaml 可覆盖），aisbench
    # 段没写 → §5b 渲染对账断言对任何 fresh run 100% 触发（spec 有值、
    # resolved 没值）。镜像规则：aisbench.perf 显式值优先；缺席时从 bench 段
    # 镜像（两段同义同值是既有惯例——bench_spec 的 spec 产物就是从 bench 段
    # 读的）。DEFAULT_AISBENCH["perf"] 不放死缺省：镜像保证「要么用户显式、
    # 要么与 bench 同源」，永不出现两段各说各话。
    if aisbench["perf"].get("num_warmups") is None:
        aisbench["perf"]["num_warmups"] = bench_args.get("num_warmups")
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
    if deployment is None and not model_path.exists():
        print(f"[ERROR] model_path 不存在: {model_path}", file=sys.stderr)
        return 1
    cfg["model_path"] = str(model_path) if deployment is None else str(raw["model_path"])
    if deployment is not None:
        for node in deployment["nodes"]:
            node.setdefault("model_path", str(raw["model_path"]))

    # 卡号：cli > 配置显式 > auto（自动选卡）
    devices = args.npu_devices or cfg["npu_devices"]
    if deployment is not None:
        first = next((n for n in deployment["nodes"] if n["cards"]), deployment["nodes"][0])
        devices = ",".join(map(str, first["cards"]))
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
        cfg["tokenizer"] = cfg["model_path"]

    optix = raw.get("optix", {})
    if not isinstance(optix, dict) or set(optix) - {
        "search_trials", "allow_concurrency_search", "forbidden_changes",
        "ttft_limit_ms", "tpot_limit_ms",
    }:
        print(
            "[ERROR] optix must contain only search_trials, allow_concurrency_search, "
            "forbidden_changes, ttft_limit_ms and tpot_limit_ms",
            file=sys.stderr,
        )
        return 1
    optix = {
        "search_trials": 15, "allow_concurrency_search": False, "forbidden_changes": [],
        "ttft_limit_ms": None, "tpot_limit_ms": None, **optix,
    }
    if optix["search_trials"] is not None and (
        type(optix["search_trials"]) is not int or optix["search_trials"] < 1
    ):
        print("[ERROR] optix.search_trials must be a positive integer or null", file=sys.stderr)
        return 1
    if type(optix["allow_concurrency_search"]) is not bool:
        print("[ERROR] optix.allow_concurrency_search must be a boolean", file=sys.stderr)
        return 1
    for key in ("ttft_limit_ms", "tpot_limit_ms"):
        value = optix[key]
        if value is not None and (
            type(value) not in (int, float) or isinstance(value, bool)
            or not math.isfinite(value) or value <= 0
        ):
            print(f"[ERROR] optix.{key} must be a positive number of milliseconds or null", file=sys.stderr)
            return 1
    if not isinstance(optix["forbidden_changes"], list) or any(
        not isinstance(name, str) or not name for name in optix["forbidden_changes"]
    ):
        print("[ERROR] optix.forbidden_changes must be a list of names", file=sys.stderr)
        return 1
    environment = _resolve_environment(cfg, aisbench)
    if environment is None:
        return 1
    resolved = {
        **({"round_budget": round_config} if round_config is not None else {}),
        **({"time_budget": time_config} if time_config is not None else {}),
        **({"token_budget": token_config} if token_config is not None else {}),
        "config_path": str(Path(args.config).resolve()),
        **cfg,
        "environment": environment,
        "serve_args": serve_args,
        "kernel": kernel_args,
        "knowledge": raw.get("knowledge", {}),
        "optix": optix,
        "bench": bench_args,
        "profiling": profiling_args,
        "env": {"ASCEND_RT_VISIBLE_DEVICES": cfg["npu_devices"]},
        "serve_command": build_serve_command(cfg) if deployment is None else [],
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
            "model_path": _as_model_dir(cfg["tokenizer"]) if deployment is None else cfg["tokenizer"],
            # 环境入口只在 environment.profiles 里；tester 段不再回灌成第三处声明。
            **{key: value for key, value in aisbench.items() if key != "tester"},
        },
        "value_source": {**source,
                         "round_budget": "cli" if args.total_rounds is not None else "file" if "round_budget" in raw else "default",
                         "token_budget": "cli" if args.token_budget is not None else "file" if "token_budget" in raw else "default",
                         "serve_args": "file" if raw.get("serve_args") else "default",
                         "kernel": kernel_src,
                         "bench": bench_src,
                         "profiling": profiling_src},
        # 冒烟口径/弱口径告警（11-06 刀）：stderr 之外的机器可见面——编排器
        # env.resolve 机器派发时无人盯终端，告警必须随产物落盘。空清单＝已检查、
        # 无告警（与「旧 resolver 无此字段」可区分）
        "warnings": list(WARNINGS),
    }
    if deployment is not None:
        # Opaque target paths never resolve against the controller's filesystem.
        endpoint = deployment["endpoint"]
        compute = next((s for s in deployment["services"] if s["role"] in {"prefill", "decode", "model", "head"}), deployment["services"][0])
        resolved.update({"deployment": deployment}, serve_command=list(compute["argv"]),
                        port=endpoint["port"], served_model_name=endpoint["model"],
                        env={}, npu_devices=",".join(map(str, first["cards"])))
        for name in ("bench_args", "aisbench_args"):
            resolved[name].update(host=endpoint["host"], port=endpoint["port"])
        resolved["bench_args"]["served_model_name"] = endpoint["model"]
        resolved["aisbench_args"]["model_name"] = endpoint["model"]
        # Tokenizer used by AISBench is a controller-side asset; it may differ
        # from the model path in the remote container.
        resolved["aisbench_args"]["model_path"] = str(aisbench.get("model_path") or cfg["tokenizer"])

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
