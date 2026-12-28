"""run 级基准口径 spec（bench_spec.json）：冻结、引用与一致性对账。

量具口径（打多少、怎么打）以 aisbench 上游 case 名冻结为 run 级单源件——
brief 的 ``bench_protocol`` 只带 tool/tool_version/spec_file 引用，各域
brief 同引同 hash，域 agent 经 read_only_paths 读同一份。判定面旋钮
（warmup/measure 轮次、噪声带）与 profiling 压力面不进本件；服务地址随
serve 产物走（endpoint 由 resolved 给出），也不进。

键名对齐上游（formal_requests/input_tokens/output_tokens/concurrency/
shared_prefix_ratio……）；名映射只在冻结层做，既有 resolved.json 的现行
键零改动。spec 全段对域 agent 只读——改量具口径＝口径变更：基线重建＋
brief 重发（hash 变、旧引用作废）。
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from tuner.state.artifacts import atomic_write_json

__all__ = [
    "SPEC_REL",
    "build_bench_spec",
    "freeze",
    "read_perf",
    "sha256_of",
    "spec_reference",
]

SPEC_SCHEMA_VERSION = "1.0"
TOOL = "aisbench"
SPEC_REL = Path("bench_spec.json")

# 请求总数缺省（上游口径）：稳态口径（steady_state 恒真、本 spec 锁定）按
# 并发 ×15 起算，仅用户显式给了请求总数时不适用。冻结落盘后即为显式值。
_FORMAL_REQUESTS_FACTOR = 15
_GOLDEN_MAX_OUT_TOKENS = 512
_GOLDEN_MODEL_TASK = "vllm_api_general"


def sha256_of(path: Path) -> str:
    """出：文件内容 sha256（十六进制）——引用面的对账指纹。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _positive_int(value: Any, key: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(
            f"perf.{key} 缺失或非正整数（得到 {value!r}）"
            "——量具口径不完整，spec 不能冻结"
        )
    return value


def _optional_int(value: Any) -> int | None:
    """出：int 或 None——布尔与非整数都归 None（键缺席即不约束）。"""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def build_perf_section(aisbench: dict[str, Any]) -> dict[str, Any]:
    """出：perf 段（上游名）——D 基线／Q 复验／域 agent 自测共用的量具口径。"""
    perf = aisbench.get("perf") if isinstance(aisbench.get("perf"), dict) else {}
    concurrency = _positive_int(perf.get("batch_size"), "batch_size")
    input_tokens = _positive_int(perf.get("input_len"), "input_len")
    output_tokens = _positive_int(perf.get("output_len"), "output_len")
    formal = perf.get("num_prompts")
    if formal is None:
        formal = concurrency * _FORMAL_REQUESTS_FACTOR
    else:
        formal = _positive_int(formal, "num_prompts")
    section: dict[str, Any] = {
        "mode": "perf",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        # 前缀重复比例：0.0＝合成 string 变体（现行形态）；>0 时 wrapper 切
        # tokenid 变体（PrefixLen＝ratio×input_tokens）
        "shared_prefix_ratio": float(perf.get("shared_prefix_ratio") or 0.0),
        "concurrency": concurrency,
        "formal_requests": formal,
        "request_rate": float(perf.get("request_rate") or 0),
        "num_warmups": _optional_int(perf.get("num_warmups")),
        # 锁定三键：稳态口径（只统计并发达峰后的请求）、确定性采样、输出
        # 必达 max_out_len（排除提前收尾差异）
        "steady_state": True,
        "temperature": float(perf.get("temperature") or 0),
        "seed": _optional_int(perf.get("seed")) or 0,
        "ignore_eos": True,
        # 键先落（缺省 false）；测前清前缀缓存的注入面属缓存类实验的配套实现
        "reset_cache": False,
    }
    timeout = perf.get("timeout_sec")
    if isinstance(timeout, (int, float)) and not isinstance(timeout, bool):
        section["timeout_seconds"] = timeout
    return section


def workload_root(root: Path, workspace: Path, brief: dict[str, Any]) -> Path:
    """只认本轮内联转出的固定文件名，其余情况沿用 run 级口径。"""
    measurement = brief.get("measurement_protocol")
    protocol = measurement.get("bench_protocol") if isinstance(measurement, dict) else None
    ref = protocol.get("spec_file") if isinstance(protocol, dict) else None
    if isinstance(ref, dict) and ref.get("path") == str(workspace / SPEC_REL):
        return workspace
    return root


def read_perf(root: Path, resolved: dict[str, Any]) -> dict[str, Any]:
    """存量 run 可没有冻结件，复测与终测沿用装配 brief 时的配方口径。"""
    try:
        perf = json.loads((root / SPEC_REL).read_bytes())["perf"]
        if isinstance(perf, dict) and perf:
            return perf
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logging.getLogger(__name__).warning("bench_spec 不可用，沿用配方负载：%s", exc)
    return build_perf_section(resolved["aisbench_args"])


def build_golden_section(aisbench: dict[str, Any], seed: int) -> dict[str, Any]:
    """出：golden 段（精度底座口径）。golden 未配置时 dataset=None（退 loss 级对比）。"""
    golden = aisbench.get("golden") if isinstance(aisbench.get("golden"), dict) else {}
    dataset: dict[str, Any] | None = None
    configured = golden.get("dataset")
    if isinstance(configured, str) and configured.strip():
        path = Path(configured)
        if not path.is_file():
            raise ValueError(
                f"golden 数据集不在场：{configured}"
                "——spec 的引用面须可对账，不能冻结一个读不到的数据集"
            )
        dataset = {"path": configured, "sha256": sha256_of(path)}
    return {
        "mode": "golden",
        "dataset": dataset,
        "max_out_tokens": int(golden.get("max_out_len") or _GOLDEN_MAX_OUT_TOKENS),
        # 锁定：golden 并发固定 1——批组合数值微扰破坏逐字复现
        "batch": 1,
        "request_rate": float(golden.get("request_rate") or 0),
        "model_task": str(golden.get("model_task") or _GOLDEN_MODEL_TASK),
        "temperature": 0,
        "seed": seed,
    }


def build_bench_spec(resolved: dict[str, Any], tool_version: str) -> dict[str, Any]:
    """入：``resolved`` 已解析配置、``tool_version`` 装机面包版本。出：spec 全量。

    perf 段不完整（并发/输入/输出长度任一缺失或非法）＝ValueError——冻结
    fail-closed，不带残缺口径出去。
    """
    aisbench = resolved.get("aisbench_args")
    if not isinstance(aisbench, dict):
        aisbench = {}
    perf = build_perf_section(aisbench)
    return {
        "schema_version": SPEC_SCHEMA_VERSION,
        "tool": TOOL,
        "tool_version": str(tool_version),
        # 预留位，不启用：spec 即参数单源，开原生 config 直通＝双源
        "aisbench_config": None,
        "perf": perf,
        "golden": build_golden_section(aisbench, perf["seed"]),
    }


def freeze(resolved: dict[str, Any], run_dir: Path | str, tool_version: str) -> Path:
    """入：``resolved`` 已解析配置、``run_dir`` run 根、版本号。出：spec 落盘路径。

    同输入同内容——重跑（任务重试）覆写为逐字节同值，不产生口径漂移。
    """
    path = Path(run_dir) / SPEC_REL
    atomic_write_json(path, build_bench_spec(resolved, tool_version))
    return path


def spec_reference(spec_path: Path) -> dict[str, Any]:
    """出：brief 的 ``bench_protocol`` 引用形——tool/tool_version 取自 spec 本体，
    ``spec_file`` 带路径与内容 sha256（读方按 hash 对账）。"""
    data = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    return {
        "tool": str(data.get("tool") or TOOL),
        "tool_version": data.get("tool_version"),
        "spec_file": {
            "path": str(spec_path),
            "sha256": sha256_of(Path(spec_path)),
        },
    }
