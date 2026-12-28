"""量化底座交付：从 quant 回账件提取权重路径 → 独立核账 → 落 run 级稳定目录。

**定位**（11-25 用户裁：量化后的模型是"新底座"，后续所有 role 都在它上调优）：
quant 在链首交出一份量化权重，脊柱把它变成 run 级单源，后续每份
``handoff_brief.json`` 的模型身份都指向它。本模块是这件事的**唯一实现面**：

* **提取**——优先使用 ``change.env.QUANT_MODEL_PATH``，不可用时依次尝试
  ``artifacts`` 声明的路径。均不可用时沿用原始底座。
* **核账**（fail-closed，不信 agent 自报）——路径在工作区内、目录在场、
  含 ``config.json`` 与至少一个权重文件、``change.files`` 里量化配置的
  sha256 与盘上一致。
* **落点**——``<run_dir>/delivered/<slot>-c<macro>-r<invocation>/``：大文件
  hardlink（同盘零拷贝；跨盘降级 copy 并记 mode），小件 copy；保持源目录的
  相对层级（量化产物可能分子目录）；逐文件 sha 记账。
* **记账**——``state/delivered-model.json``（原子写、run 级单源）：resume 只读它；
  绝对路径与相对路径同记，run 目录整搬后按相对路径重锚。

**为什么落 run 级目录而不直接引用工作区**：域工作区是"某次调起的隔离目录"，
重试会新建 ``c0-r2``、退役会按账清理；下游要贯穿整条链用同一份底座。
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from tuner.state.artifacts import atomic_write_json, sha256_of

__all__ = [
    "Candidate",
    "DEFAULT_QUANTIZATION",
    "RECORD_REL",
    "STAGE_ROOT",
    "candidate_from",
    "load_base",
    "promote",
    "read_base_record",
    "quantization_from",
    "record_path",
]

# 记账件（相对 run 目录）
RECORD_REL = Path("state") / "delivered-model.json"
# 稳定落点根（相对 run 目录）
STAGE_ROOT = "delivered"

# 权重路径的传输约定键（quant 回账件的 change.env）
MODEL_PATH_ENV_KEYS = ("QUANT_MODEL_PATH",)

# 进稳定目录的文件：模型权重/配置/分词器小件；日志与其它后缀一律不搬。
_MODEL_SUFFIXES = frozenset(
    {
        ".safetensors",
        ".bin",
        ".pt",
        ".pth",
        ".gguf",
        ".json",
        ".txt",
        ".model",
        ".jinja",
        ".merges",
        ".vocab",
        ".tiktoken",
    }
)
# 权重后缀（核账与 tokenizer 判定分开看）
_WEIGHT_SUFFIXES = frozenset({".safetensors", ".bin", ".pt", ".pth", ".gguf"})
# 真正的分词器实体（只有 tokenizer_config.json 不足以独立分词）
_TOKENIZER_NAMES = frozenset(
    {
        "tokenizer.json",
        "tokenizer.model",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
    }
)
# 量化配置候选后缀（`change.files` 里挑它，不把权重分片误记成配置）
_CONFIG_SUFFIXES = frozenset({".yaml", ".yml", ".json"})
# 超过这个体量按"大件"处理（hardlink 优先）——与是否权重后缀无关的兜底
_LINK_THRESHOLD_BYTES = 1 << 20

# 量化加载方式的缺省声明（vLLM-Ascend 加载 W8A8 权重通常要显式给
# ``--quantization``）。部署面可用 ``resolved.quant.quantization`` 覆盖。
DEFAULT_QUANTIZATION = "ascend"


class DeliveryError(ValueError):
    """交付核账不过：调用方按"未交付"处理（回落 FP），不抛给 tick。"""


@dataclass(frozen=True)
class Candidate:
    """一份待落地的量化交付（已通过路径归属与形态核账）。"""

    source_dir: Path
    quant_config: Path | None
    quant_config_sha256: str | None
    quantization: str | None


def record_path(run_dir: Path | str) -> Path:
    """入：run 目录。出：底座记账件路径。"""
    return Path(run_dir) / RECORD_REL


def quantization_from(run_dir: Path | str) -> str:
    """入：run 目录。出：量化加载方式（resolved 覆盖 > 缺省 ``ascend``）。

    读不出 resolved/段缺席＝缺省——量化底座是"部署约定"，不因配置缺省而失败。
    """
    import json

    try:
        resolved = json.loads(
            (Path(run_dir) / "baseline" / "resolved.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError, RuntimeError):
        resolved = {}
    # resolved 目前不产 quant 段（resolver 无此键）；键一旦加上再在这里读。
    # 只读有产出的键是 test_artifact_contracts 的对账口径。
    return DEFAULT_QUANTIZATION


def _iter_model_files(root: Path) -> list[Path]:
    """出：源目录内要搬的模型文件（递归、跳过符号链接——不吃工作区外的字节）。"""
    return [
        item
        for item in sorted(root.rglob("*"))
        if item.is_file() and not item.is_symlink() and item.suffix.lower() in _MODEL_SUFFIXES
    ]


def _resolve_within(workspace: Path, raw: str) -> Path | None:
    """入：工作区、声明路径（绝对或相对）。出：工作区内的绝对路径；越界＝None。"""
    path = Path(raw)
    if not path.is_absolute():
        path = Path(workspace) / path
    try:
        resolved = path.resolve()
        resolved.relative_to(Path(workspace).resolve())
    except (OSError, ValueError):
        return None
    return resolved


def _pick_quant_config(
    workspace: Path, source: Path, change: dict[str, Any]
) -> tuple[tuple[Path, str] | None, str]:
    """出：``((配置路径, sha256) 或 None, 错误原因)``。

    只认 ``change.files`` 里**工作区内、配置后缀**的件（不是无脑取第一个——权重
    分片也在 files 里，误记成"量化配置"会让下游读错文件）；声明 sha 与盘上不符
    即整份拒收（integrity 优先）。
    """
    entries = change.get("files")
    if isinstance(entries, dict):
        entries = [entries]
    for entry in entries if isinstance(entries, list) else ():
        if not isinstance(entry, dict):
            continue
        raw = entry.get("path")
        if not isinstance(raw, str) or not raw.strip():
            continue
        path = _resolve_within(workspace, raw.strip())
        if path is None:
            path = _resolve_within(source, raw.strip())
        if path is None or not path.is_file() or path.suffix.lower() not in _CONFIG_SUFFIXES:
            continue
        actual = sha256_of(path)
        declared = entry.get("sha256")
        if isinstance(declared, str) and declared and declared.strip().lower() != actual:
            return None, (
                f"量化配置指纹不符：change.files 声明 {declared[:12]}…，"
                f"盘上 {actual[:12]}…（{path.name}）"
            )
        return (path, actual), ""
    return None, ""


def _candidate_at(
    workspace: Path,
    raw: str,
    change: dict[str, Any],
    quantization: str | None,
) -> tuple[Candidate | None, str]:
    """入：工作区、一条声明路径、change 段、量化方式。出：``(候选, 原因)``。"""
    source = _resolve_within(workspace, raw)
    if source is None:
        return None, f"权重路径不在本次工作区内：{raw}"
    if not source.is_dir():
        return None, f"权重路径不是目录：{source}"

    files = _iter_model_files(source)
    names = {item.name for item in files}
    if "config.json" not in names:
        return None, f"量化目录缺 config.json：{source}"
    if not any(item.suffix.lower() in _WEIGHT_SUFFIXES for item in files):
        return None, f"量化目录没有权重文件（*.safetensors/*.bin）：{source}"

    config, config_error = _pick_quant_config(workspace, source, change)
    if config_error:
        return None, config_error
    return (
        Candidate(
            source_dir=source,
            quant_config=config[0] if config else None,
            quant_config_sha256=config[1] if config else None,
            quantization=quantization,
        ),
        "",
    )


def _model_paths(proposal: dict[str, Any]):
    """Read the primary path first. A malformed fallback cannot invalidate it."""
    change = proposal.get("change") or {}
    env = change.get("env")
    if isinstance(env, dict):
        for key in MODEL_PATH_ENV_KEYS:
            value = env.get(key)
            if isinstance(value, str) and value.strip():
                yield value.strip()
    artifacts = proposal.get("artifacts")
    for item in artifacts if isinstance(artifacts, list) else [artifacts]:
        if isinstance(item, dict):
            item = item.get("path")
        if isinstance(item, str) and item.strip():
            yield item.strip()


def candidate_from(
    workspace: Path | str,
    proposals: Sequence[dict[str, Any]],
    *,
    quantization: str | None = None,
) -> tuple[Candidate | None, str]:
    """入：域工作区、回账件的提案列表（路径制已装载）。出：``(候选, 未交付原因)``。

    正结果恰一支 ``config_snapshot``；路径先试 env 键、再试 artifacts（**前者
    不可用时继续回退**，不因一条坏路径放弃另一条）。任何一步核账不过都返回原因串，
    调用方据此记"未交付"并回落 FP 底座（用户 11-25 D2 裁 A）。
    """
    proposal = next(
        (item for item in proposals if item.get("kind") == "config_snapshot"), None
    )
    if proposal is None:
        return None, "回账件没有 config_snapshot 提案"

    change = proposal.get("change") or {}
    reasons: list[str] = []
    seen = set()
    for raw in _model_paths(proposal):
        if raw in seen:
            continue
        seen.add(raw)
        try:
            candidate, reason = _candidate_at(workspace, raw, change, quantization)
        except (OSError, ValueError) as exc:
            reasons.append(f"权重路径不可读：{raw}（{exc}）")
            continue
        if candidate is not None:
            return candidate, ""
        reasons.append(reason)
    if not reasons:
        return None, "回账件未给权重路径（change.env.QUANT_MODEL_PATH / artifacts 皆缺席）"
    return None, "；".join(dict.fromkeys(reasons))


def _link_or_copy(source: Path, target: Path) -> str:
    """出：落地方式（``hardlink`` / ``copy``）——同盘免拷贝，跨盘降级。"""
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def promote(
    run_dir: Path | str,
    *,
    slot: str,
    macro_cycle: int,
    invocation: int,
    candidate: Candidate,
    origin: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """入：run 目录、调起坐标、已核账候选、来源账（result 路径等）。
    出：写盘后的记账内容（同时原子落到 ``state/delivered-model.json``）。

    **重建而非增量**：同一调起坐标可能重试并交出**不同**权重（或 agent 原地
    重写 ``quantized/``）；同名跳过会留下陈旧字节、且记账 sha 与实际内容不符。
    稳定目录是源目录的纯导出，整棵重建最便宜也最不会错（大件用 hardlink）。
    """
    run_dir = Path(run_dir)
    stage = run_dir / STAGE_ROOT / f"{slot}-c{int(macro_cycle)}-r{int(invocation)}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)

    files_sha: dict[str, str] = {}
    modes: set[str] = set()
    for item in _iter_model_files(candidate.source_dir):
        relative = item.relative_to(candidate.source_dir)
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        big = item.suffix.lower() in _WEIGHT_SUFFIXES or item.stat().st_size > _LINK_THRESHOLD_BYTES
        if big:
            modes.add(_link_or_copy(item, target))
        else:
            shutil.copy2(item, target)
            modes.add("copy")
        files_sha[relative.as_posix()] = sha256_of(target)

    if not files_sha:
        raise DeliveryError(f"稳定目录落地后为空：{stage}")

    tokenizer_included = any(
        Path(name).name in _TOKENIZER_NAMES for name in files_sha
    )
    mode = "mixed" if len(modes) > 1 else (modes.pop() if modes else "copy")
    record: dict[str, Any] = {
        "schema_version": 1,
        "slot": slot,
        "macro_cycle": int(macro_cycle),
        "invocation": int(invocation),
        "delivered_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(stage),
        "model_path_rel": stage.relative_to(run_dir).as_posix(),
        "source_path": str(candidate.source_dir),
        "quant_config": (
            {"path": str(candidate.quant_config), "sha256": candidate.quant_config_sha256}
            if candidate.quant_config is not None
            else None
        ),
        "quantization": candidate.quantization,
        "tokenizer_included": tokenizer_included,
        "artifact_mode": mode,
        "files_sha256": files_sha,
    }
    if origin:
        record["origin"] = dict(origin)
    atomic_write_json(record_path(run_dir), record)
    return record


def read_base_record(run_dir: Path | str) -> dict[str, Any] | None:
    """只读已收账的模型信息，按当前 run 重锚路径，不扫描权重目录。"""
    import json

    run_dir = Path(run_dir)
    try:
        data = json.loads(record_path(run_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None

    relative = data.get("model_path_rel")
    if isinstance(relative, str) and relative.strip():
        data["model_path"] = str(run_dir / relative)
    return data


def load_base(run_dir: Path | str) -> dict[str, Any] | None:
    """域任务书只绑定目录、配置及权重仍可用的量化模型。"""
    data = read_base_record(run_dir)
    if not data or not data.get("model_path"):
        return None
    path = Path(str(data["model_path"]))
    if not path.is_dir():
        return None
    if not (path / "config.json").is_file():
        return None
    if not any(
        item.is_file() and item.suffix.lower() in _WEIGHT_SUFFIXES
        for item in path.rglob("*")
    ):
        return None

    data["model_path"] = str(path)
    return data
