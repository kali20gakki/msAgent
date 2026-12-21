"""Behavioral invariants of YAML-only preparation, not live deployment tests."""
import copy
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from tuner.setup.config import build
from tuner.setup.cli import build_files, confirm, read
from tuner.setup.contract import field_issues, migrate

SKILL = Path(__file__).resolve().parents[2] / "skills/msagent-task-setup"


def test_skill_static_checks_match_runtime():
    from scripts.sync_setup_skill import bundle

    for name, expected in bundle():
        assert (SKILL / "scripts/msagent_setup" / name).read_text(encoding="utf-8") == expected, (
            "Run python scripts/sync_setup_skill.py after changing shared validation rules"
        )


def test_skill_references_resolve_inside_bundle():
    for doc in SKILL.rglob("*.md"):
        for ref in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if ref.startswith(("https://", "http://", "#")):
                continue
            path = (doc.parent / ref.partition("#")[0]).resolve()
            assert path.is_relative_to(SKILL) and path.is_file(), (doc, ref)
    for recipe in read_recipes():
        path = (SKILL / "references" / recipe["reference"]).resolve()
        assert path.is_relative_to(SKILL) and path.is_file()


def read_recipes():
    return json.loads((SKILL / "references/recipes.json").read_text(encoding="utf-8"))


def test_bench_references_pin_temperature():
    cases = list((SKILL / "references/bench/references/acc").glob("*/gpqa_diamond.json"))
    assert cases
    for path in cases:
        assert read(path)["generation_kwargs"]["temperature"] == 0, path
    for recipe in read_recipes():
        assert recipe["config"]["aisbench"]["perf"]["temperature"] == 0, recipe["id"]


@pytest.mark.parametrize("pd", [False, True])
def test_standalone_skill_without_checkout(tmp_path, pd):
    skill = shutil.copytree(SKILL, tmp_path / "isolated plugin", ignore=shutil.ignore_patterns("__pycache__"))
    work = tmp_path / "user workspace"
    work.mkdir()
    script = skill / "scripts/setup_config.py"
    data = pd_intent() if pd else intent()
    data["benchmark_scenario"] = "long_cot"
    data["config"]["aisbench"]["perf"] = {"input_len": 257}
    # 3×3 口径的测量预留是 90 分钟：总预算须容纳固定时段 + 测量 + 收尾
    data["config"]["time_budget"] = {"total_minutes": 200}
    data["config"]["optix"] = {"ttft_limit_ms": 1000, "tpot_limit_ms": 40.5 if pd else None}
    data["config"]["token_budget"] = {"total_tokens": "2M"}
    (work / "input.json").write_text(json.dumps(data), encoding="utf-8")

    def run(*args):
        # Reject even an editable installation and ignore PYTHONPATH and cwd.
        driver = (
            "import sys,runpy; sys.modules['tuner']=sys.modules['domain_agents']=None; "
            "sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"
        )
        process = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", "-c", driver, str(script), *args],
            cwd=work, capture_output=True, encoding="utf-8", timeout=30,
        )
        assert process.returncode == 0, (process.stdout, process.stderr)
        return json.loads(process.stdout)

    assert run("inspect", "--input", "input.json")["status"] == "complete"
    result = run("build", "--input", "input.json", "--output-dir", "review")
    assert result["status"] == "ready_for_review"
    folder = work / "review"
    review = (folder / "review.md").read_text(encoding="utf-8")
    assert (folder / "draft.yaml").read_text(encoding="utf-8") in review
    assert "## 可调整配置" in review and "optix.search_trials" in review
    assert not (folder / "e2e_config.yaml").exists()
    assert run("confirm", "--directory", "review", "--sha256", result["draft_sha256"])["status"] == "saved"
    assert (folder / "draft.yaml").read_bytes() == (folder / "e2e_config.yaml").read_bytes()
    cfg = read(folder / "e2e_config.yaml")
    assert ("deployment" in cfg) == pd
    for key, limit in data["config"]["optix"].items():
        assert cfg["optix"][key] == limit
    assert cfg["aisbench"]["perf"]["input_len"] == 257
    assert cfg["aisbench"]["perf"]["output_len"] == 512
    assert cfg["aisbench"]["perf"]["temperature"] == 0
    assert cfg["aisbench"]["accuracy_generation_kwargs"]["temperature"] == 0
    (work / "old.yaml").write_text("bench: {}\naisbench: {perf: {temperature: 1}}\n", encoding="utf-8")
    assert run("migrate", "--input", "old.yaml", "--output-dir", "migration")["changes"] == 2
    assert read(work / "migration/migrated.draft.yaml")["aisbench"]["perf"]["temperature"] == 0
    assert not (work / "migration/e2e_config.yaml").exists()


@pytest.mark.parametrize("key", ["runtime_verified", "resource_verified", "weights_complete", "model_readable"])
def test_text_is_not_verified_evidence(key):
    data = intent()
    data["facts"]["control"][key] = "false"
    assert build(data)["status"] == "needs_input"


def test_unverified_service_port_cannot_be_omitted():
    data = intent()
    del data["detected"]["port"]
    del data["facts"]["control"]["selected_port"]
    assert build(data)["status"] == "needs_input"


def intent():
    return {
        "topology": "colocated", "model_id": "GLM-4.7-Flash", "recipe_id": "glm-4.7-flash-single",
        "targets": [{"id": "control", "host": "selected", "self": True, "model_path": "/models/glm"}],
        "config": {"model_path": "/models/glm", "aisbench": {"gpqa_dataset_dir": "/data/gpqa"}},
        "detected": {"npu_devices": "0,1,2,3", "tensor_parallel_size": 4, "port": 18080,
                     "envs": {"cli_runtime": {"python": "/control/bin/python"}, "aisbench_env": {"python": "/serve/bin/python"}}},
        "prompt_budget": {"kind": "measured", "tokenizer_path": "/models/glm", "tokens": 3000, "basis": "GPQA/chat-template tokenizer maximum"},
        "facts": {"control": {"host": "selected", "container": {"self": True}, "model_path": "/models/glm", "model_id": "GLM-4.7-Flash", "weight_precision": "bfloat16", "model_context_limit": 131072, "model_readable": True, "weights_complete": True, "gpqa_dir": "/data/gpqa", "gpqa_rows": 198, "runtime_verified": True, "cli_runtime_python": "/control/bin/python", "tokenizer_path": "/models/glm", "tokenizer_readable": True, "aisbench_python": "/serve/bin/python", "resource_verified": True, "selected_cards": [0, 1, 2, 3], "selected_port": 18080, "vllm_ascend_version": "0.30.0", "soc": "a2", "captured_at": datetime.now(timezone.utc).isoformat()}}
    }


def test_temperature_recommendation_cannot_override_setup_policy(tmp_path):
    data = intent()
    data["recommendation"] = {"aisbench": {"perf": {"temperature": 1.0, "input_len": 256},
                                          "accuracy_generation_kwargs": {"temperature": 1, "top_p": 0.9}}}
    data["recommendation_basis"] = "model example"
    result = build_files(data, tmp_path)
    confirm(tmp_path, result["draft_sha256"])
    aisbench = read(tmp_path / "e2e_config.yaml")["aisbench"]
    assert aisbench["accuracy_generation_kwargs"] == {"temperature": 0, "top_p": 0.9}
    perf = aisbench["perf"]
    assert perf["temperature"] == 0 and perf["input_len"] == 256
    assert read(tmp_path / "config_sources.json")["aisbench.perf.temperature"]["value"] == 0


@pytest.mark.parametrize("section", ["perf", "accuracy_generation_kwargs"])
def test_explicit_nonzero_temperature_blocks_confirmation_and_preserves_intent(tmp_path, section):
    data = intent()
    data["config"]["aisbench"][section] = {"temperature": 1}
    result = build_files(data, tmp_path)
    assert result["status"] == "needs_input"
    assert read(tmp_path / "draft.yaml")["aisbench"][section]["temperature"] == 0
    assert read(tmp_path / "intent.json")["config"]["aisbench"][section]["temperature"] == 1
    with pytest.raises(ValueError, match=f"aisbench.{section}.temperature"):
        confirm(tmp_path, result["draft_sha256"])
    assert not (tmp_path / "e2e_config.yaml").exists()


@pytest.mark.parametrize("value", [True, 0, -1, "40", float("inf"), float("nan")])
def test_setup_rejects_invalid_latency_limits(value):
    for key in ("ttft_limit_ms", "tpot_limit_ms"):
        issues = field_issues({"optix": {key: value}})
        assert any(f"optix.{key}" in message for message in issues)


def test_setup_defaults_without_recipe_and_migrates_gpqa_sampling():
    data = intent()
    del data["recipe_id"]
    assert build(data)["config"]["aisbench"]["accuracy_max_out_len"] == 8192
    migrated, changes = migrate({"aisbench": {"accuracy_generation_kwargs": {"temperature": 1, "top_p": 0.9}}})
    assert migrated["aisbench"]["accuracy_generation_kwargs"] == {"temperature": 0, "top_p": 0.9}
    assert changes[0]["field"] == "aisbench.accuracy_generation_kwargs.temperature"


def test_accuracy_first_and_fifteen_batches():
    result = build(intent())
    assert result["status"] == "ready_for_review", result
    assert result["config"]["aisbench"]["accuracy_max_out_len"] == 8192
    assert result["config"]["aisbench"]["perf"]["num_prompts"] == 960
    assert result["config"]["serve_args"]["max_model_len"] >= 8192 + 3000 + 1024
    assert result["config"]["kernel"] == {"max_rounds": None, "no_gain_rounds": 3, "no_gain_pct": 0.0,
                                        "cann_auto_clone": True, "health_timeout_sec": 3600}
    assert result["config"]["optix"] == {"search_trials": 15, "allow_concurrency_search": True}


@pytest.mark.parametrize("change", ["short_acc", "few_requests", "short_context", "wrong_precision", "wrong_version", "weights_missing", "unknown_field", "wrong_host", "missing_gpqa", "unverified_runtime"])
def test_unsafe_or_incomplete_drafts_cannot_be_ready(change):
    data = intent()
    if change == "short_acc": data["config"]["aisbench"]["accuracy_max_out_len"] = 4096
    if change == "few_requests": data["config"]["aisbench"]["perf"] = {"num_prompts": 640}
    if change == "short_context": data["config"]["serve_args"] = {"max_model_len": 8192}
    if change == "wrong_precision": data["facts"]["control"]["weight_precision"] = "w8a8"
    if change == "wrong_version": data["facts"]["control"]["vllm_ascend_version"] = "0.23.0"
    if change == "weights_missing": data["facts"]["control"]["weights_complete"] = False
    if change == "unknown_field": data["config"]["aisbench"]["made_up"] = 1
    if change == "wrong_host": data["facts"]["control"]["host"] = "another-server"
    if change == "missing_gpqa": data["config"]["aisbench"].pop("gpqa_dataset_dir")
    if change == "unverified_runtime": data["facts"]["control"]["runtime_verified"] = False
    assert build(data)["status"] == "needs_input"


def test_user_values_preserved_and_dependencies_recomputed():
    data = intent()
    data["config"]["aisbench"].update(accuracy_max_out_len=16384, perf={"batch_size": 32})
    result = build(data)
    assert result["config"]["aisbench"]["accuracy_max_out_len"] == 16384
    assert result["config"]["aisbench"]["perf"]["batch_size"] == 32
    assert result["status"] == "needs_input"
    assert any("20408" in msg for msg in result["missing"])
    data["recommendation"] = {"serve_args": {"max_model_len": 24576}}
    data["recommendation_basis"] = "Rechecked memory for 24k context and current concurrency"
    result = build(data)
    assert result["status"] == "ready_for_review"
    assert result["config"]["serve_args"]["max_model_len"] == 24576
    assert result["sources"]["serve_args.max_model_len"]["source"] == "recommendation"
    assert result["sources"]["aisbench.accuracy_max_out_len"]["source"] == "user"


def test_confirm_requires_exact_reviewed_version(tmp_path):
    result = build_files(intent(), tmp_path)
    assert not (tmp_path / "e2e_config.yaml").exists()
    (tmp_path / "draft.yaml").write_text("model_path: /different\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        confirm(tmp_path, result["draft_sha256"])
    result = build_files(intent(), tmp_path)
    assert confirm(tmp_path, result["draft_sha256"])["status"] == "saved"
    assert read(tmp_path / "e2e_config.yaml")["aisbench"]["perf"]["num_prompts"] == 960
    with pytest.raises(ValueError, match="immutable"):
        build_files(intent(), tmp_path)


def test_blocked_config_never_confirms_even_if_hash_matches(tmp_path):
    data = intent()
    data["config"]["aisbench"]["accuracy_max_out_len"] = 1024
    result = build_files(data, tmp_path)
    with pytest.raises(ValueError, match="blocked"):
        confirm(tmp_path, result["draft_sha256"])


def test_migration_does_not_promote_dead_workload():
    original = {"bench": {"input_len": 999}, "profiling": {}, "tuning": {"max_rounds": 1}, "aisbench": {"python": "/old", "work_dir": "/old", "gpqa_dataset_dir": "/gpqa"}, "deployment": {"lease_seconds": 1, "nodes": [{"python": "/old"}]}}
    clean, report = migrate(original)
    assert original["bench"]["input_len"] == 999
    assert "bench" not in clean and "profiling" not in clean and "kernel" not in clean
    assert clean["aisbench"] == {"gpqa_dataset_dir": "/gpqa"}
    assert len(report) == 7
    assert field_issues({"knowledge": {"audit": "/override"}})


def test_duplicate_yaml_keys_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("aisbench: {}\naisbench: {}\n")
    with pytest.raises(ValueError, match="duplicate"):
        read(path)


def test_probe_uses_effective_tokenizer_directory(tmp_path, monkeypatch):
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("setup_probe", SKILL / "scripts/probe_environment.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    monkeypatch.setattr(probe, "run", lambda *_: {"stdout": ""})
    monkeypatch.setattr(probe, "candidates", lambda _: [])
    tokenizer = tmp_path / "separate"
    tokenizer.mkdir()
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "tokenizer.json").write_text("original")
    (tokenizer / "tokenizer.json").write_text("separate")
    args = SimpleNamespace(model_path=tmp_path, tokenizer_path=tokenizer, gpqa_dir=None,
                           port=[], peer_ip=None, python_candidate=[])
    first = probe.probe(args)
    (tokenizer / "tokenizer.json").write_text("changed")
    assert first["tokenizer_readable"]
    assert first["tokenizer_fingerprint"] != probe.probe(args)["tokenizer_fingerprint"]


def test_probe_reports_chat_template_capability(tmp_path, monkeypatch):
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("setup_probe", SKILL / "scripts/probe_environment.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    monkeypatch.setattr(probe, "run", lambda *_: {"stdout": ""})
    monkeypatch.setattr(probe, "candidates", lambda _: [])
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tokenizer / "tokenizer.json").write_text("tokenizer", encoding="utf-8")
    (tokenizer / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}), encoding="utf-8")
    args = SimpleNamespace(model_path=tmp_path, tokenizer_path=tokenizer, gpqa_dir=None,
                           port=[], peer_ip=None, python_candidate=[])
    assert probe.probe(args)["chat_template_available"] is False
    (tokenizer / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ messages }}"}), encoding="utf-8")
    assert probe.probe(args)["chat_template_available"] is True


def test_probe_reports_trust_remote_code_requirement(tmp_path, monkeypatch):
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("setup_probe", SKILL / "scripts/probe_environment.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    monkeypatch.setattr(probe, "run", lambda *_: {"stdout": ""})
    monkeypatch.setattr(probe, "candidates", lambda _: [])
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tokenizer / "tokenizer.json").write_text("tokenizer", encoding="utf-8")
    args = SimpleNamespace(model_path=tmp_path, tokenizer_path=tokenizer, gpqa_dir=None,
                           port=[], peer_ip=None, python_candidate=[])
    assert probe.probe(args)["trust_remote_code_required"] is None
    (tokenizer / "tokenizer_config.json").write_text(
        json.dumps({"auto_map": {"AutoTokenizer": ["tokenization_chatglm.ChatGLM4Tokenizer", None]}}),
        encoding="utf-8")
    assert probe.probe(args)["trust_remote_code_required"] is True


def test_gpqa_measurement_matches_task_without_dumping_questions(tmp_path):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.tasks.gpqa_gen_0_shot_cot_chat_prompt import GPQA_COT_CHAT_PROMPT
    spec = importlib.util.spec_from_file_location("measure", SKILL / "scripts/measure_gpqa_prompt.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.PROMPT == GPQA_COT_CHAT_PROMPT

    class Tokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert not tokenize and add_generation_prompt
            return messages[0]["content"]

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return [1] * (42 if "A) second" in text else 23)

    path = tmp_path / "gpqa_diamond.csv"
    header = "Question,Correct Answer,Incorrect Answer 1,Incorrect Answer 2,Incorrect Answer 3\n"
    row = "question,first,second,third,fourth\n"
    path.write_text(header + row * 198, encoding="utf-8")
    assert module.measure(path, Tokenizer()) == {"rows": 198, "max_tokens": 42, "min_tokens": 23}
    path.write_text(header + row, encoding="utf-8")
    with pytest.raises(ValueError, match="198"):
        module.measure(path, Tokenizer())


def test_setup_accepts_optional_accuracy_protocol_fields(tmp_path):
    data = intent()
    data["config"]["aisbench"].update(
        accuracy_api_mode="completion", accuracy_task="gpqa_gen_0_shot_str")
    result = build(data)
    assert result["status"] == "ready_for_review", result
    assert result["config"]["aisbench"]["accuracy_api_mode"] == "completion"
    assert result["config"]["aisbench"]["accuracy_task"] == "gpqa_gen_0_shot_str"


@pytest.mark.parametrize(("available", "mode", "task"), [
    (False, "completion", "gpqa_gen_0_shot_str"),
    (True, "chat", "gpqa_gen_0_shot_cot_chat_prompt"),
])
def test_setup_generates_mode_from_tokenizer_chat_template_probe(tmp_path, available, mode, task):
    data = intent()
    data["facts"]["control"]["chat_template_available"] = available
    result = build(data)
    assert result["status"] == "ready_for_review", result
    assert result["config"]["aisbench"]["accuracy_api_mode"] == mode
    assert result["config"]["aisbench"]["accuracy_task"] == task


def test_gpqa_measurement_supports_completion_prompt(tmp_path):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.tasks.gpqa_gen_0_shot_str import GPQA_PROMPT
    spec = importlib.util.spec_from_file_location("measure", SKILL / "scripts/measure_gpqa_prompt.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.COMPLETION_PROMPT == GPQA_PROMPT

    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            raise AssertionError("completion mode must not need a chat template")

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return [1] * (42 if "second" in text else 23)

    path = tmp_path / "gpqa_diamond.csv"
    header = "Question,Correct Answer,Incorrect Answer 1,Incorrect Answer 2,Incorrect Answer 3\n"
    row = "question,first,second,third,fourth\n"
    path.write_text(header + row * 198, encoding="utf-8")
    assert module.measure(path, Tokenizer(), api_mode="completion") == {
        "rows": 198, "max_tokens": 42, "min_tokens": 42}
    assert build(intent())["config"]["aisbench"]["accuracy_api_mode"] == "auto"


def test_probe_hbm_parser_does_not_assume_64gb():
    path = Path(__file__).resolve().parents[2] / "skills/msagent-task-setup/scripts/probe_environment.py"
    spec = importlib.util.spec_from_file_location("setup_probe", path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    cards = probe.parse_cards("| 4 910B3 |\n| 0 0000:82:00.0 | 1 / 1 | 1024 / 98304 |")
    assert cards == [{"id": 4, "model": "910B3", "used_mib": 1024, "total_mib": 98304}]
    assert probe.parse_cards("unrecognized layout") == []


def pd_intent():
    data = intent()
    data.pop("recipe_id")
    data["recommendation_basis"] = "verified shared PD strategy"
    data["recommendation"] = {"serve_args": {"max_model_len": 16384, "gpu_memory_utilization": 0.88,
                                             "max_num_batched_tokens": 4096, "max_num_seqs": 8,
                                             "block_size": 128, "dtype": "bfloat16"}}
    data["model_id"] = "Qwen3.5-122B-A10B"
    data["topology"] = "pd"
    data["control_node"] = "p"
    data["placement"] = {"prefill": "p", "decode": "d", "router": "p"}
    data["targets"] = []
    data["facts"] = {}
    for index, key in enumerate(("p", "d")):
        host = "192.0.2." + str(index + 10)
        container = {"name": "user-selected-" + key}
        data["targets"].append({"id": key, "host": host, "container": container, "model_path": "/models/qwen122", "self": key == "p"})
        base_fact = intent()["facts"]["control"]
        data["facts"][key] = {**base_fact, "host": host, "container": container, "model_path": "/models/qwen122", "model_id": "Qwen3.5-122B-A10B", "weight_identity_verified": True, "model_fingerprint": "verified-model-manifest", "tokenizer_fingerprint": "verified-tokenizer-hash", "selected_cards": list(range(8)), "runtime_device_ids": list(range(8)), "workspace": "/work/tuner/" + key, "network_binding": {"ip": host, "interface": "eth0"}, "allocated_ports": {"prefill" if key == "p" else "decode": {"http": 18100 + index, "kv": 33000 + index}, "router": {"http": 18080}}, "verified_files": ["/work/proxy.py"]}
    data["config"]["model_path"] = "/models/qwen122"
    data["facts"]["p"]["tokenizer_path"] = "/models/qwen122"
    data["prompt_budget"]["tokenizer_path"] = "/models/qwen122"
    data["pd_recipe"] = {"basis": "verified test recipe for current model/stack", "connector": "MooncakeConnectorV1", "proxy_program": "/work/proxy.py", "decode": {"args": {"compilation-config": {"cudagraph_mode": "FULL_DECODE_ONLY"}}}}
    return data


def test_dual_pd_generation_uses_user_targets_and_current_adapter():
    data = pd_intent()
    result = build(data)
    assert result["status"] == "ready_for_review", result
    graph = result["config"]["deployment"]
    assert len(graph["services"]) == 3
    assert {n["host"] for n in graph["nodes"]} == {n["host"] for n in data["targets"]}
    assert all("python" not in n and "lease_seconds" not in graph for n in graph["nodes"])
    for service in graph["services"][:2]:
        assert "--profiler-config" not in service["argv"]
        assert "engine_id" in service["argv"][service["argv"].index("--kv-transfer-config") + 1]


def test_pd_missing_peer_weights_cannot_confirm(tmp_path):
    data = pd_intent()
    data["facts"]["d"]["weights_complete"] = False
    result = build_files(data, tmp_path)
    assert result["status"] == "needs_input"
    with pytest.raises(ValueError, match="blocked"):
        confirm(tmp_path, result["draft_sha256"])


def test_pd_adapter_rejects_unsupported_port_graph():
    data = pd_intent()
    graph = build(data)["config"]["deployment"]
    graph["services"][0]["ports"].append(44000)
    graph["nodes"][0]["ports"].append(44000)
    data["config"]["deployment"] = graph
    result = build(data)
    assert result["status"] == "needs_input"
    assert any("AISBench PD adapter" in error for error in result["errors"])


@pytest.mark.parametrize("section,value", [("aisbench", []), ("serve_args", None), ("envs", "wrong"), ("kernel", 2)])
def test_invalid_section_types_return_actionable_issues(section, value):
    data = intent()
    data["config"][section] = value
    result = build(data)
    assert result["status"] == "needs_input"
    assert any("expected mapping" in error for error in result["errors"])


@pytest.mark.parametrize("change", ["python", "model_path", "soc", "duplicate_flag"])
def test_user_overrides_cannot_bypass_verified_facts(change):
    data = intent()
    if change == "python":
        data["config"]["envs"] = {"aisbench_env": {"python": "/unverified/bin/python"}}
    elif change == "model_path":
        data["config"]["model_path"] = "/unverified-model"
    elif change == "soc":
        data["config"]["soc"] = "a3"
    else:
        data["config"]["extra_serve_args"] = ["--trust-remote-code", "--trust-remote-code"]
    assert build(data)["status"] == "needs_input"


@pytest.mark.parametrize("field,value", [("model_fingerprint", "other"), ("tokenizer_fingerprint", "other"), ("weight_identity_verified", False)])
def test_pd_requires_verified_matching_materials(field, value):
    data = pd_intent()
    data["facts"]["d"][field] = value
    assert build(data)["status"] == "needs_input"


def test_changed_intent_invalidates_previous_confirmation(tmp_path):
    result = build_files(intent(), tmp_path)
    data = intent()
    data["config"]["aisbench"]["perf"] = {"batch_size": 32}
    (tmp_path / "intent.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="differs|changed"):
        confirm(tmp_path, result["draft_sha256"])


def test_pd_user_serving_values_take_priority_and_extra_flags_are_consumed():
    data = pd_intent()
    data["pd_recipe"]["prefill"] = {"args": {"max-model-len": 15360, "max-num-seqs": 8}}
    data["config"]["serve_args"] = {"max_num_seqs": 48}
    data["config"]["extra_serve_args"] = ["--trust-remote-code", "--distributed-executor-backend", "mp"]
    result = build(data)
    assert result["status"] == "ready_for_review", result
    for service in result["config"]["deployment"]["services"][:2]:
        args = service["argv"]
        assert args[args.index("--max-num-seqs") + 1] == "48"
        assert int(args[args.index("--max-model-len") + 1]) >= 8192 + 3000 + 1024
        assert "--trust-remote-code" in args
        assert args[args.index("--distributed-executor-backend") + 1] == "mp"


def test_setup_rejects_unsourced_defaults_and_undersized_pd_context():
    data = intent()
    del data["recipe_id"]
    data["recommendation_basis"] = "performance only"
    data["recommendation"] = {"aisbench": {"perf": {"batch_size": 4}}}
    result = build(data)
    assert result["status"] == "needs_input"
    assert "gpu_memory_utilization" not in result["config"]["serve_args"]
    assert any("extra_serve_args" in issue for issue in result["missing"])
    data = pd_intent()
    data["pd_recipe"]["prefill"] = {"args": {"max-model-len": 9000}}
    result = build(data)
    assert result["status"] == "needs_input"
    assert any("too small for accuracy" in error for error in result["errors"])


def test_setup_control_overrides():
    data = intent()
    data["config"].update(kernel={"health_timeout_sec": 1300, "cann_auto_clone": False},
                          optix={"allow_concurrency_search": False, "search_trials": 4})
    result = build(data)
    assert result["status"] == "ready_for_review"
    for section in ("kernel", "optix"):
        assert data["config"][section].items() <= result["config"][section].items()


def test_target_paths_may_differ_when_pd_material_identity_matches():
    data = pd_intent()
    data["targets"][1]["model_path"] = "/other-mount/qwen122"
    data["facts"]["d"]["model_path"] = "/other-mount/qwen122"
    result = build(data)
    assert result["status"] == "ready_for_review", result
    assert result["config"]["deployment"]["services"][1]["argv"][2] == "/other-mount/qwen122"


@pytest.mark.parametrize("case,fragment", [
    ("control_python", "cli_runtime_python"),
    ("tokenizer", "effective AISBench"),
    ("prompt", "prompt_budget.tokenizer_path"),
    ("timeout", "post_run_accuracy_timeout_seconds"),
    ("hccl", "HCCL base port"),
    ("invalid_timestamp", "timestamp with a timezone"),
])
def test_setup_rejects_config_conflicts_and_unbound_evidence(case, fragment):
    data = intent()
    fact = data["facts"]["control"]
    config = data["config"]
    if case == "control_python":
        config["envs"] = {"cli_runtime": {"python": "/other/bin/python"}}
    elif case == "tokenizer":
        config["tokenizer"] = "/other/tokenizer"
    elif case == "prompt":
        data["prompt_budget"]["tokenizer_path"] = "/other/tokenizer"
    elif case == "timeout":
        config["aisbench"]["post_run_accuracy_timeout_seconds"] = -5
    elif case == "hccl":
        config["port"] = fact["selected_port"] = 64023
    else:
        fact["captured_at"] = "not a timestamp"
    result = build(data)
    assert result["status"] == "needs_input"
    assert any(fragment in message for message in result["errors"] + result["missing"])


def test_confirmation_checks_age_without_running_preflight(tmp_path, monkeypatch):
    import tuner.setup.config as setup

    captured = datetime.now(timezone.utc)
    data = intent()
    data["facts"]["control"]["captured_at"] = captured.isoformat()
    result = build_files(data, tmp_path)
    assert result["status"] == "ready_for_review"

    class Later(datetime):
        @classmethod
        def now(cls, tz=None):
            return captured + timedelta(hours=25)

    monkeypatch.setattr(setup, "datetime", Later)
    with pytest.raises(ValueError, match="older than 24 hours"):
        confirm(tmp_path, result["draft_sha256"])


@pytest.mark.parametrize("case,fragment", [
    ("ssh", "SSH config alias"),
    ("control", "single self target"),
    ("proxy", "effective PD proxy path"),
])
def test_pd_target_constraints_are_checked_statically(case, fragment):
    data = pd_intent()
    if case == "ssh":
        data["targets"][1]["ssh"] = {"destination": data["targets"][1]["host"], "port": 2222}
    elif case == "control":
        data["control_node"] = "d"
    else:
        graph = build(data)["config"]["deployment"]
        graph["services"][-1]["argv"][1] = "/other/proxy.py"
        data["config"]["deployment"] = graph
    result = build(data)
    assert result["status"] == "needs_input"
    assert any(fragment in message for message in result["errors"] + result["missing"])


def test_pd_concurrency_uses_final_service_limits():
    data = pd_intent()
    data["pd_recipe"]["prefill"] = {"args": {"max-num-seqs": 7}}
    result = build(data)
    assert result["status"] == "ready_for_review", result
    perf = result["config"]["aisbench"]["perf"]
    assert (perf["batch_size"], perf["num_prompts"], perf["num_warmups"]) == (14, 210, 14)
    assert any("prefill: client concurrency 14" in warning for warning in result["limitations"])
    data["config"]["aisbench"]["perf"] = {"batch_size": 3}
    assert build(data)["config"]["aisbench"]["perf"]["batch_size"] == 3


def test_single_node_pd_can_generate_disjoint_placements():
    data = pd_intent()
    data["targets"].pop()
    data["placement"]["decode"] = "p"
    fact = data["facts"]["p"]
    fact["allocated_ports"]["decode"] = data["facts"]["d"]["allocated_ports"]["decode"]
    fact["role_cards"] = {"prefill": [0, 1, 2, 3], "decode": [4, 5, 6, 7]}
    result = build(data)
    assert result["status"] == "ready_for_review", result
    graph = result["config"]["deployment"]
    assert len(graph["nodes"]) == 1
    assert [node["cards"] for node in graph["services"]] == [[0, 1, 2, 3], [4, 5, 6, 7], []]
    fact["role_cards"]["decode"] = [0, 5, 6, 7]
    assert any("disjoint cards" in error for error in build(data)["errors"])


def test_dual_pd_defers_known_missing_destination_to_native_sync():
    data = pd_intent()
    data["facts"]["d"].update(model_path_missing=True, model_readable=False, weights_complete=False)
    for key in ("model_context_limit", "model_id", "model_fingerprint", "tokenizer_fingerprint"):
        data["facts"]["d"].pop(key)
    result = build(data)
    assert result["status"] == "ready_for_review", result
    assert any("auto sync" in warning for warning in result["limitations"])
    data["config"]["aisbench"]["model_sync"] = {"mode": "off"}
    assert build(data)["status"] == "needs_input"
