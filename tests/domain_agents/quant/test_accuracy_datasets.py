"""精度数据集随派单透传，quant 不另备一份任务表。"""

import json
from pathlib import Path

import pytest

from domain_agents.quant.mapping import MappingError, brief_to_goal


def _brief(tmp_path: Path, datasets=None, eval_mode=None) -> dict:
    model = tmp_path / "model"
    model.mkdir(parents=True)
    (model / "config.json").write_text(json.dumps({"model_type": "qwen"}), encoding="utf-8")
    brief = {
        "brief_id": "b1",
        "run_id": "r1",
        "identity": {"model": {"path": str(model), "name": "Qwen"}},
        "objective": {"constraints": {}},
    }
    if datasets is not None:
        brief["accuracy_datasets"] = datasets
    if eval_mode is not None:
        brief["eval_mode"] = eval_mode
    return brief


def test_unnamed_goal_is_a_single_gpqa(tmp_path):
    goal = brief_to_goal(_brief(tmp_path), tmp_path)
    assert goal["dataset"] == "gpqa"
    assert list(goal["accuracy_requirement"]["per_dataset"]) == ["gpqa"]
    assert goal["accuracy_datasets"] == [{"id": "gpqa", "task": "gpqa_gen_0_shot_str", "scope": "full"}]
    assert goal["eval_modes"] == ["acc"]


def test_unnamed_goal_keeps_base_completion_mode(tmp_path):
    brief = _brief(tmp_path)
    (tmp_path / "model" / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}), encoding="utf-8")
    goal = brief_to_goal(brief, tmp_path)
    assert goal["accuracy_datasets"][0]["api_mode"] == "completion"


def test_goal_carries_trust_remote_code_for_custom_tokenizer(tmp_path):
    brief = _brief(tmp_path)
    (tmp_path / "model" / "tokenizer_config.json").write_text(
        json.dumps({"auto_map": {"AutoTokenizer": ["tokenization_chatglm.ChatGLM4Tokenizer", None]}}),
        encoding="utf-8")
    goal = brief_to_goal(brief, tmp_path)
    assert goal["trust_remote_code"] is True

    plain = _brief(tmp_path / "plain")
    assert brief_to_goal(plain, tmp_path / "plain")["trust_remote_code"] is False


def test_named_task_can_carry_completion_api_mode(tmp_path):
    goal = brief_to_goal(_brief(tmp_path, [
        {"id": "gpqa", "task": "gpqa_gen_0_shot_str", "scope": "full", "api_mode": "completion"},
    ]), tmp_path)
    assert goal["accuracy_datasets"][0]["api_mode"] == "completion"


def test_named_task_is_copied_onto_the_order_fields(tmp_path):
    goal = brief_to_goal(
        _brief(tmp_path, [{"id": "future-set", "task": "future_task_added_by_aisbench"}]),
        tmp_path,
    )
    order = goal["accuracy_datasets"][0]
    assert order["id"] == "future-set"
    assert order["task"] == "future_task_added_by_aisbench"
    assert order["scope"] == "full"
    assert list(goal["accuracy_requirement"]["per_dataset"]) == ["future-set"]


def test_explicit_acc_keeps_the_default_dataset(tmp_path):
    goal = brief_to_goal(_brief(tmp_path, eval_mode="acc"), tmp_path)
    assert goal["eval_modes"] == ["acc"]
    assert goal["dataset"] == "gpqa"


def test_perf_mode_is_rejected(tmp_path):
    with pytest.raises(MappingError):
        brief_to_goal(_brief(tmp_path, eval_mode="perf"), tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(MappingError):
        brief_to_goal(_brief(other, eval_mode=["acc", "perf"]), other)


def test_unknown_eval_mode_is_rejected(tmp_path):
    with pytest.raises(MappingError):
        brief_to_goal(_brief(tmp_path, eval_mode="benchmark"), tmp_path)


def test_incomplete_named_dataset_is_rejected(tmp_path):
    with pytest.raises(MappingError):
        brief_to_goal(_brief(tmp_path, [{"id": "future-set"}]), tmp_path)
