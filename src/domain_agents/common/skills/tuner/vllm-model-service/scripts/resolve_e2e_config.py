#!/usr/bin/env python3
"""Resolve the current e2e YAML contract. Kernel owns profiling configuration."""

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
    "accuracy_max_out_len": 8192,
    "perf": {
        "num_prompts": 240,     # 每轮请求总数（配置向导要求 >= 15 x batch_size）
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
    "max_model_len": 12288,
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
    "cann_auto_clone": True,        # G 阶段 TOP1 为 CANN 候选时自动克隆配套源码（预授权，免询问）。
                                     # ② grant 停点（10-30 拍板）默认翻 True：默认形态走源码获取时序
                                     # 分支②直接克隆，无人值守不被 CANN 候选打断；置 false＝TOP1 撞
                                     # CANN 时机器停泊报人（BLOCKED_CANN_GRANT_MISSING）等真人回灌
                                     # hotspots.json 的 cann_clone_grant。缺省只在源头——旧 resolved.json
                                     # 冻结面保持旧值，「新默认只对装后新 run 生效」由此实现
    "candidate_readmission_ban": True,  # ③ 准入禁令（10-30 拍板）：正式阶段上一轮 rejected 的
                                     # 算子不得作为下一轮 selected（env_or_build 拒因例外可复活）。
                                     # 默认开；调试期在 e2e_config.yaml kernel 节置 false 关掉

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
    for key in ("goal_throughput_pct", "no_gain_pct"):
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
                        help="解析部署与基准配置（保留调用接口）")
    parser.add_argument("--total-rounds", type=int, default=None, help="覆盖总业务轮数")
    parser.add_argument("--budget-minutes", type=float, default=None, help="覆盖任务总时间（分钟）")
    parser.add_argument("--token-budget", type=int, default=None,
                        help="覆盖本次 run 的 token 预算上限（input+output+thinking 累计口径）")
    parser.add_argument("--legacy-round-limits", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    WARNINGS.clear()  # 模块级收集器幂等（重复调用/测试同进程多跑不累积）
    raw = load_yaml(Path(args.config))
    # Validate USER fields before deriving internal node runtimes.
    src_root = str(Path(__file__).resolve().parents[6])
    if src_root not in sys.path:
        sys.path.insert(0, src_root)
    from tuner.setup.contract import field_issues
    issues = field_issues(raw)
    if issues:
        print("[ERROR] configuration: " + "; ".join(issues), file=sys.stderr)
        return 1
    deployment = raw.get("deployment")
    if deployment is not None:
        # 两入口是 serving 的唯一来源：先把它投影到 model-service 节点事实，
        # 再校验配方；否则 preflight 会探测旧的 deployment.nodes[].serving_python。
        declared = _declared_aisbench_python(raw)
        if declared and isinstance(deployment, dict):
            for node in deployment.get("nodes") or []:
                if not isinstance(node, dict):
                    continue
                node["serving_python"] = declared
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
    if args.port is not None:
        cfg["port"] = args.port
        source["port"] = "cli"
    serve_args = dict(DEFAULT_SERVE_ARGS)
    serve_args.update(raw.get("serve_args") or {})
    cfg["serve_args"] = serve_args
    kernel_raw = raw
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
    # AISBench 段：顶层字段与 perf 口径分别合并（嵌套 dict 不能整体覆盖默认值）
    raw_aisbench = raw.get("aisbench") or {}
    aisbench = dict(DEFAULT_AISBENCH)
    aisbench.update({k: v for k, v in raw_aisbench.items() if k != "perf"})
    aisbench["perf"] = {**DEFAULT_AISBENCH["perf"], **(raw_aisbench.get("perf") or {})}
    # Keep the resolved warmup count explicit for benchmark reconciliation.
    aisbench["perf"].setdefault("num_warmups", 3)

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
                         "kernel": kernel_src},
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
