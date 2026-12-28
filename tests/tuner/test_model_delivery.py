"""量化底座交付与 brief 替换（11-25 R2）。

钉三件事：

1. **提取与核账**（:mod:`tuner.delivery`）——路径两形态、越界/缺件/指纹不符
   一律拒收并给原因（调用方据此回落 FP，不炸本轮收账）；
2. **稳定落点**——``<run_dir>/delivered/...`` + 逐文件 sha + 原子记账件；
3. **brief 替换**——``identity.model.path``／``launch.argv`` 模型 token／
   ``read_only_paths`` 三面同源，且过契约校验器；argv 找不到模型 token 或
   多节点部署时 fail-closed。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tuner import delivery
from tuner.domains import kernel_slot
from tuner.domains.brief import build_domain_brief
from tuner.domains.handoff import validate_domain_brief
from test_domain_brief_and_verify import RESOLVED, _sources
from test_kernel_slot import _seed_run


def _stage_payload(workspace: Path, *, tokenizer: bool = False) -> tuple[Path, Path]:
    """出：工作区里的一棵合法量化产物树 ``(权重目录, 量化配置)``。"""
    directory = workspace / "work" / "round_1" / "quantized"
    directory.mkdir(parents=True)
    (directory / "config.json").write_text('{"model_type": "qwen3"}\n', encoding="utf-8")
    (directory / "model-00001-of-00001.safetensors").write_bytes(b"\0" * 4096)
    (directory / "generation_config.json").write_text("{}\n", encoding="utf-8")
    if tokenizer:
        (directory / "tokenizer.json").write_text("{}\n", encoding="utf-8")
        (directory / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")
    config = workspace / "work" / "quant_config.yaml"
    config.write_text("apiversion: test\n", encoding="utf-8")
    return directory, config


def _proposal(directory: Path, config: Path, *, sha: str | None = None) -> dict:
    return {
        "id": "quant-w8a8",
        "kind": "config_snapshot",
        "change": {
            "env": {"QUANT_MODEL_PATH": str(directory)},
            "files": [{"path": str(config), "sha256": sha or delivery.sha256_of(config)}],
        },
        "artifacts": [str(directory)],
    }


# ---------------------------------------------------------------- 提取与核账


def test_candidate_accepts_both_path_channels(tmp_path):
    workspace = tmp_path / "domains" / "quant" / "c0-r1"
    directory, config = _stage_payload(workspace)

    candidate, reason = delivery.candidate_from(workspace, [_proposal(directory, config)])
    assert reason == ""
    assert candidate is not None
    assert candidate.source_dir == directory.resolve()

    # artifacts 形态：env 键缺席时回退 artifacts[0]
    artifacts_only = {
        "kind": "config_snapshot",
        "change": {"env": {}, "files": []},
        "artifacts": [str(directory)],
    }
    candidate2, reason2 = delivery.candidate_from(workspace, [artifacts_only])
    assert reason2 == ""
    assert candidate2 is not None and candidate2.source_dir == directory.resolve()


@pytest.mark.parametrize("artifacts", [
    "work/round_1/quantized", {"path": "work/round_1/quantized"},
    ["report.json", None, 4, {"path": []}, "work/round_1/quantized"],
    ["../outside", {"path": "work/round_1/quantized"}],
])
@pytest.mark.parametrize("files", ["normal", "missing", "object"])
def test_quant_promotes_usable_artifact_after_collect(tmp_path, artifacts, files):
    from types import SimpleNamespace
    from tuner.domains.result import load_result_proposals
    from tuner.executors.domain import _quant_model_delivery

    workspace = tmp_path / "domains/quant/c0-r1"
    directory, config = _stage_payload(workspace)
    proposal = _proposal(directory, config)
    proposal["change"]["env"] = {}
    proposal["artifacts"] = artifacts
    if files == "missing":
        proposal["change"] = {}
    elif files == "object":
        proposal["change"]["files"] = proposal["change"]["files"][0]
    (workspace / "proposal.json").write_text(json.dumps(proposal), encoding="utf-8")
    good, rejected = load_result_proposals(
        workspace, {"status": "completed", "proposals": ["proposal.json"]}, warnings=[], domain="quant")
    assert len(good) == 1 and not rejected
    result = _quant_model_delivery({"process": {"workspace_dir": str(workspace)}}, good,
                                   SimpleNamespace(run_dir=tmp_path))
    assert result["ok"], result
    assert delivery.load_base(tmp_path)["model_path"] == result["model_path"]


@pytest.mark.parametrize("artifacts", [{"path": "bad"}, 42, ["bad"], {"unexpected": []}])
def test_quant_prefers_usable_env_even_with_malformed_artifacts(tmp_path, artifacts):
    directory, config = _stage_payload(tmp_path)
    proposal = {**_proposal(directory, config), "artifacts": artifacts}
    candidate, reason = delivery.candidate_from(tmp_path, [proposal])
    assert not reason and candidate.source_dir == directory.resolve()


def test_candidate_rejects_escaped_paths_missing_shapes_and_bad_digests(tmp_path):
    workspace = tmp_path / "domains" / "quant" / "c0-r1"
    workspace.mkdir(parents=True)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "config.json").write_text("{}", encoding="utf-8")
    (outside / "w.safetensors").write_bytes(b"\0")

    candidate, reason = delivery.candidate_from(workspace, [_proposal(outside, outside / "config.json")])
    assert candidate is None and "工作区" in reason

    directory, config = _stage_payload(workspace)
    no_config = workspace / "broken"
    no_config.mkdir()
    (no_config / "w.safetensors").write_bytes(b"\0")
    candidate, reason = delivery.candidate_from(workspace, [_proposal(no_config, config)])
    assert candidate is None and "config.json" in reason

    no_weights = workspace / "weights_missing"
    no_weights.mkdir()
    (no_weights / "config.json").write_text("{}", encoding="utf-8")
    candidate, reason = delivery.candidate_from(workspace, [_proposal(no_weights, config)])
    assert candidate is None and "权重" in reason

    candidate, reason = delivery.candidate_from(
        workspace, [_proposal(directory, config, sha="0" * 64)]
    )
    assert candidate is None and "指纹" in reason


def test_candidate_requires_a_config_snapshot_proposal(tmp_path):
    workspace = tmp_path / "domains" / "quant" / "c0-r1"
    workspace.mkdir(parents=True)
    candidate, reason = delivery.candidate_from(workspace, [{"kind": "serving_flags"}])
    assert candidate is None and "config_snapshot" in reason


# ---------------------------------------------------------------- 稳定落点


def test_promote_lands_a_stable_stage_with_recorded_shas(tmp_path):
    run_dir = tmp_path / "tuner-demo"
    workspace = run_dir / "domains" / "quant" / "c0-r1"
    directory, config = _stage_payload(workspace, tokenizer=True)
    candidate, reason = delivery.candidate_from(workspace, [_proposal(directory, config)])
    assert reason == "" and candidate is not None

    record = delivery.promote(
        run_dir,
        slot="quant",
        macro_cycle=0,
        invocation=1,
        candidate=candidate,
        origin={"result_path": "domains/quant/c0-r1/result.json"},
    )
    stage = run_dir / "delivered" / "quant-c0-r1"
    assert record["model_path"] == str(stage)
    assert record["tokenizer_included"] is True
    assert record["artifact_mode"] in {"hardlink", "copy", "mixed"}
    assert set(record["files_sha256"]) >= {"config.json", "tokenizer.json"}
    for name, sha in record["files_sha256"].items():
        assert delivery.sha256_of(stage / name) == sha

    # 记账件是 run 级单源，load_base 读它
    on_disk = json.loads(delivery.record_path(run_dir).read_text(encoding="utf-8"))
    assert on_disk["model_path"] == str(stage)
    loaded = delivery.load_base(run_dir)
    assert loaded is not None and loaded["model_path"] == str(stage)

    # 幂等：再落一次不重复搬（同名跳过、sha 不变）
    again = delivery.promote(
        run_dir,
        slot="quant",
        macro_cycle=0,
        invocation=1,
        candidate=candidate,
    )
    assert again["files_sha256"] == record["files_sha256"]


def test_load_base_is_none_without_a_usable_record(tmp_path):
    run_dir = tmp_path / "tuner-demo"
    assert delivery.load_base(run_dir) is None

    # 记账件在、但目录为空（缺 config/权重）＝不可用，不能当成底座
    directory = run_dir / "delivered" / "quant-c0-r1"
    directory.mkdir(parents=True)
    delivery.atomic_write_json(
        delivery.record_path(run_dir), {"model_path": str(directory)}
    )
    assert delivery.load_base(run_dir) is None

    (directory / "config.json").write_text("{}", encoding="utf-8")
    assert delivery.load_base(run_dir) is None
    (directory / "model.safetensors").write_bytes(b"\0")
    assert delivery.load_base(run_dir) is not None

    # 目录被清掉＝底座不可用（回落 FP）
    for item in directory.iterdir():
        item.unlink()
    assert delivery.load_base(run_dir) is None


# ---------------------------------------------------------------- brief 替换


def _base(directory: Path, *, tokenizer_included: bool = True) -> dict:
    return {
        "model_path": str(directory),
        "quantization": "ascend",
        "tokenizer_included": tokenizer_included,
        "quant_config": {"path": str(directory.parent / "quant_config.yaml"), "sha256": "x"},
    }


def test_brief_swaps_model_identity_argv_and_read_only(tmp_path):
    directory = tmp_path / "delivered" / "quant-c0-r1"
    directory.mkdir(parents=True)
    brief = build_domain_brief(_sources(model_base=_base(directory)))

    assert brief["identity"]["model"]["path"] == str(directory)
    assert brief["identity"]["model"]["quantization"] == "ascend"
    assert str(directory) in brief["baseline_reference"]["launch"]["argv"]
    assert brief["baseline_reference"]["launch"]["argv"].count(RESOLVED["model_path"]) == 0
    assert str(directory) in brief["process"]["read_only_paths"]
    assert validate_domain_brief(brief, path="domains/handoff_brief.json") == []


def test_brief_fails_closed_when_the_argv_has_no_model_token(tmp_path):
    directory = tmp_path / "delivered" / "quant-c0-r1"
    directory.mkdir(parents=True)
    resolved = dict(RESOLVED)
    resolved["serve_command"] = ["vllm", "serve", "/somewhere/else", "--port", "8008"]
    with pytest.raises(ValueError, match="找不到模型 token"):
        build_domain_brief(_sources(resolved=resolved, model_base=_base(directory)))


def test_brief_rejects_malformed_multi_node_deployment(tmp_path):
    directory = tmp_path / "delivered" / "quant-c0-r1"
    directory.mkdir(parents=True)
    resolved = dict(RESOLVED)
    resolved["deployment"] = {"nodes": [{"host": "a"}], "services": [{"id": "m"}]}
    with pytest.raises(ValueError, match="schema_version"):
        build_domain_brief(_sources(resolved=resolved, model_base=_base(directory)))


def test_brief_injects_the_tokenizer_when_the_stage_lacks_it(tmp_path):
    directory = tmp_path / "delivered" / "quant-c0-r1"
    directory.mkdir(parents=True)
    brief = build_domain_brief(
        _sources(model_base=_base(directory, tokenizer_included=False))
    )
    argv = brief["baseline_reference"]["launch"]["argv"]
    assert "--tokenizer" in argv
    tokenizer = argv[argv.index("--tokenizer") + 1]
    # 分词器仍在原模型目录（不指向量化目录——那里没有）
    assert tokenizer == RESOLVED["model_path"]
    assert tokenizer in brief["process"]["read_only_paths"]


# ---------------------------------------------------------------- KERNEL 槽位


def test_kernel_brief_picks_up_the_delivered_base(tmp_path):
    run_dir = _seed_run(tmp_path)
    workspace = run_dir / "domains" / "quant" / "c0-r1"
    directory, config = _stage_payload(workspace)
    candidate, _ = delivery.candidate_from(
        workspace,
        [_proposal(directory, config)],
        quantization=delivery.quantization_from(run_dir),
    )
    assert candidate is not None
    delivery.promote(
        run_dir, slot="quant", macro_cycle=0, invocation=1, candidate=candidate
    )

    path = kernel_slot.materialize_kernel_brief(
        run_dir=run_dir,
        resolved=dict(RESOLVED),
        params={},
        macro_cycle=0,
        invocation_no=1,
        entry="first",
        code_id="x",
    )
    brief = json.loads(path.read_text(encoding="utf-8"))
    stage = run_dir / "delivered" / "quant-c0-r1"
    assert brief["identity"]["model"]["path"] == str(stage)
    assert brief["identity"]["model"]["quantization"] == "ascend"
    assert str(stage) in brief["baseline_reference"]["launch"]["argv"]
    assert str(stage) in brief["process"]["read_only_paths"]
    recipe = Path(brief["baseline_reference"]["launch"]["recipe_ref"])
    assert recipe.parent == run_dir / "state/execution"
    frozen = json.loads(recipe.read_text(encoding="utf-8"))
    assert frozen["model_path"] == str(stage)
    assert frozen["serve_command"] == brief["baseline_reference"]["launch"]["argv"]
    assert validate_domain_brief(brief, path="kernel/kernel_brief.json") == []


# ---------------------------------------------------------------- 边界与重建


def test_redelivery_at_the_same_coordinates_rebuilds_the_stage(tmp_path):
    """同一调起坐标重试并交出**不同**权重：稳定目录必须整体重建。

    同名跳过会留下旧字节，记账件却写着新的来源/指纹——下游拿着它起服就是
    静默用错模型（比"没有底座"更危险）。
    """
    run_dir = tmp_path / "tuner-demo"
    workspace = run_dir / "domains" / "quant" / "c0-r1"
    directory, config = _stage_payload(workspace)
    candidate, _ = delivery.candidate_from(workspace, [_proposal(directory, config)])
    first = delivery.promote(
        run_dir, slot="quant", macro_cycle=0, invocation=1, candidate=candidate
    )

    (directory / "config.json").write_text('{"model_type": "qwen3", "v": 2}\n', encoding="utf-8")
    candidate2, _ = delivery.candidate_from(workspace, [_proposal(directory, config)])
    second = delivery.promote(
        run_dir, slot="quant", macro_cycle=0, invocation=1, candidate=candidate2
    )

    stage = run_dir / "delivered" / "quant-c0-r1"
    assert second["files_sha256"]["config.json"] == delivery.sha256_of(
        directory / "config.json"
    )
    assert second["files_sha256"]["config.json"] != first["files_sha256"]["config.json"]
    assert delivery.sha256_of(stage / "config.json") == second["files_sha256"]["config.json"]


def test_candidate_falls_back_to_artifacts_when_the_env_path_is_bad(tmp_path):
    """env 键给了坏路径（指向不存在的目录）时继续回退 artifacts，而不是直接判未交付。"""
    workspace = tmp_path / "domains" / "quant" / "c0-r1"
    directory, config = _stage_payload(workspace)
    proposal = _proposal(directory, config)
    proposal["change"]["env"] = {"QUANT_MODEL_PATH": str(workspace / "nope")}
    candidate, reason = delivery.candidate_from(workspace, [proposal])
    assert reason == ""
    assert candidate is not None and candidate.source_dir == directory.resolve()


def test_candidate_handles_nested_weights_and_never_mistakes_a_shard_for_config(tmp_path):
    """量化产物可能分子目录。核账要递归找权重；量化配置只认配置后缀，
    不能把权重分片记成 quant_config（否则下游读到的是几十 GB 的 bin）。"""
    workspace = tmp_path / "domains" / "quant" / "c0-r1"
    nested = workspace / "work" / "round_1" / "quantized" / "shards"
    nested.mkdir(parents=True)
    (workspace / "work" / "round_1" / "quantized" / "config.json").write_text(
        '{"model_type": "qwen3"}\n', encoding="utf-8"
    )
    (nested / "model-00001-of-00002.safetensors").write_bytes(b"\0" * 4096)
    (nested / "model-00002-of-00002.safetensors").write_bytes(b"\0" * 4096)
    config = workspace / "work" / "quant_config.yaml"
    config.write_text("apiversion: test\n", encoding="utf-8")
    proposal = {
        "kind": "config_snapshot",
        "change": {
            "env": {"QUANT_MODEL_PATH": str(nested.parent)},
            "files": [
                {"path": str(nested / "model-00001-of-00002.safetensors")},
                {"path": str(config), "sha256": delivery.sha256_of(config)},
            ],
        },
        "artifacts": [str(nested.parent)],
    }
    candidate, reason = delivery.candidate_from(workspace, [proposal])
    assert reason == ""
    assert candidate is not None
    assert candidate.quant_config == config.resolve()

    record = delivery.promote(
        tmp_path / "tuner-demo",
        slot="quant",
        macro_cycle=0,
        invocation=1,
        candidate=candidate,
    )
    assert "shards/model-00001-of-00002.safetensors" in record["files_sha256"]
    assert "shards/config.json" not in record["files_sha256"]


def test_load_base_rejects_a_partially_deleted_stage(tmp_path):
    """记账件在、但目录缺 config/权重＝底座不可用（下游起服会以更难懂的方式失败）。"""
    run_dir = tmp_path / "tuner-demo"
    workspace = run_dir / "domains" / "quant" / "c0-r1"
    directory, config = _stage_payload(workspace)
    candidate, _ = delivery.candidate_from(workspace, [_proposal(directory, config)])
    record = delivery.promote(
        run_dir, slot="quant", macro_cycle=0, invocation=1, candidate=candidate
    )
    stage = Path(record["model_path"])
    assert delivery.load_base(run_dir) is not None

    for item in stage.iterdir():
        item.unlink()
    assert delivery.load_base(run_dir) is None


def test_final_report_names_the_quant_base(tmp_path):
    """终报必须说清"后续读数在哪个模型上量的"，以及未启用时的回落。"""
    from tuner.executors import report

    run_dir = tmp_path / "tuner-demo"
    workspace = run_dir / "domains" / "quant" / "c0-r1"
    directory, config = _stage_payload(workspace)
    candidate, _ = delivery.candidate_from(
        workspace, [_proposal(directory, config)], quantization="ascend"
    )
    assert candidate is not None
    delivery.promote(
        run_dir, slot="quant", macro_cycle=0, invocation=1, candidate=candidate
    )
    lines = "\n".join(report._quant_base_lines(run_dir))
    assert "量化底座" in lines
    assert "ascend" in lines
    assert "delivered/quant-c0-r1" in lines


def test_final_report_names_the_fallback_when_quant_delivered_nothing(tmp_path):
    from tuner.executors import report

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "domains" / "quant").mkdir(parents=True)
    lines = "\n".join(report._quant_base_lines(run_dir))
    assert "未启用" in lines
    # quant 根本没跑＝不提这一段
    other = tmp_path / "other"
    other.mkdir()
    assert report._quant_base_lines(other) == []


def test_brief_accepts_the_equality_form_of_the_model_flag(tmp_path):
    """配置写成 ``--model=<path>`` 也要能换（只认位置参数会 fail-closed 卡死 run）。"""
    directory = tmp_path / "delivered" / "quant-c0-r1"
    directory.mkdir(parents=True)
    resolved = dict(RESOLVED)
    resolved["serve_command"] = [
        "vllm",
        "serve",
        f"--model={RESOLVED['model_path']}",
        "--port",
        "8008",
    ]
    brief = build_domain_brief(_sources(resolved=resolved, model_base=_base(directory)))
    argv = brief["baseline_reference"]["launch"]["argv"]
    assert f"--model={directory}" in argv
    assert brief["identity"]["model"]["path"] == str(directory)


def test_brief_keeps_an_existing_tokenizer_flag_and_sets_quantization(tmp_path):
    """原 argv 已带 tokenizer（``=`` 形）＝不重复追加；量化旗标要落到 argv 且
    与原值不打架（identity 与起服面同源）。"""
    directory = tmp_path / "delivered" / "quant-c0-r1"
    directory.mkdir(parents=True)
    resolved = dict(RESOLVED)
    resolved["serve_command"] = [
        "vllm",
        "serve",
        RESOLVED["model_path"],
        f"--tokenizer={RESOLVED['model_path']}",
        "--quantization",
        "fp8",
        "--port",
        "8008",
    ]
    brief = build_domain_brief(
        _sources(
            resolved=resolved,
            model_base=_base(directory, tokenizer_included=False),
        )
    )
    argv = brief["baseline_reference"]["launch"]["argv"]
    assert argv.count(f"--tokenizer={RESOLVED['model_path']}") == 1
    assert "--tokenizer" not in argv  # 没有变成双旗标
    assert argv[argv.index("--quantization") + 1] == "ascend"
    assert brief["identity"]["model"]["quantization"] == "ascend"
