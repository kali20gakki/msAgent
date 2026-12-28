import json

from domain_agents.common.model_service.accuracy_profile import (
    probe_chat_template,
    resolve_accuracy_profile,
    resolve_accuracy_task,
)


def test_probe_chat_template_is_soft(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    assert probe_chat_template(model) is None
    (model / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}), encoding="utf-8")
    assert probe_chat_template(model) is False
    (model / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ messages }}"}), encoding="utf-8")
    assert probe_chat_template(model) is True
    (model / "tokenizer_config.json").unlink()
    (model / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    assert probe_chat_template(model) is True
    (model / "tokenizer_config.json").write_text("{", encoding="utf-8")
    assert probe_chat_template(model) is True


def test_auto_mode_fallbacks_are_non_fatal():
    custom = resolve_accuracy_profile("auto", "auto", model_path="/missing/model")
    assert custom["accuracy_api_mode"] == "chat"
    assert custom["accuracy_task"] == "gpqa_gen_0_shot_cot_chat_prompt"
    assert custom["warnings"]

    completion = resolve_accuracy_profile("completion", "auto", model_path="/missing/model")
    assert completion["accuracy_api_mode"] == "completion"
    assert completion["accuracy_task"] == "gpqa_gen_0_shot_str"


def test_completion_mode_normalizes_chat_task_with_warning():
    task, warnings = resolve_accuracy_task("gpqa_gen_0_shot_cot_chat_prompt", "completion")
    assert task == "gpqa_gen_0_shot_str"
    assert warnings


def test_unknown_task_falls_back_without_raising():
    task, warnings = resolve_accuracy_task("future_unknown_task", "chat")
    assert task == "gpqa_gen_0_shot_cot_chat_prompt"
    assert warnings
