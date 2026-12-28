"""Soft model-capability detection for accuracy evaluation protocols.

Non-chat base models usually have no ``chat_template``.  Selecting the
completions protocol is a normal execution mode, not a validation gate: probe
errors and unknown model assets must never stop a tuning run.  All callers use
the helpers here to choose an effective API mode/task; new fields stay optional
and old callers keep the legacy chat behaviour.
"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_CHAT_TASK = "gpqa_gen_0_shot_cot_chat_prompt"
DEFAULT_COMPLETION_TASK = "gpqa_gen_0_shot_str"
CHAT_TASK_TO_COMPLETION = {DEFAULT_CHAT_TASK: DEFAULT_COMPLETION_TASK}
ACCURACY_API_MODES = ("auto", "chat", "completion")
EFFECTIVE_ACCURACY_API_MODES = ("chat", "completion")


def normalize_accuracy_api_mode(value):
    """Return a supported requested mode; unknown values mean ``auto``."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ACCURACY_API_MODES:
            return normalized
    return "auto"


def normalize_accuracy_task(value):
    """Return a requested task name, or ``auto`` for absent/blank values."""
    if isinstance(value, str) and value.strip() and value.strip().lower() != "auto":
        return value.strip()
    return "auto"


def _tokenizer_root(path):
    if path is None:
        return None
    candidate = Path(str(path)).expanduser()
    try:
        if candidate.is_file():
            candidate = candidate.parent
    except OSError:
        return None
    return candidate


def probe_chat_template(model_path=None, tokenizer_path=None):
    """Return True/False/None for chat-template availability, never raising."""
    try:
        root = _tokenizer_root(tokenizer_path if tokenizer_path is not None else model_path)
        if root is None:
            return None
        config = root / "tokenizer_config.json"
        config_readable = False
        data = None
        try:
            if config.is_file():
                data = json.loads(config.read_text(encoding="utf-8"))
                config_readable = isinstance(data, dict)
        except (OSError, ValueError, TypeError):
            data = None
        if isinstance(data, dict):
            template = data.get("chat_template")
            if isinstance(template, str) and template.strip():
                return True
            if isinstance(template, (list, dict)) and template:
                return True
        for name in ("chat_template.jinja", "chat_template.json"):
            try:
                asset = root / name
                if asset.is_file() and asset.stat().st_size > 0:
                    return True
            except OSError:
                continue
        if config_readable:
            # The tokenizer config was readable and carried no template, and
            # no auxiliary template file is present.
            return False
        return None
    except (OSError, ValueError, TypeError):
        return None


def resolve_accuracy_api_mode(requested, chat_template_available):
    """Select an effective mode; auto uses the soft capability probe."""
    requested = normalize_accuracy_api_mode(requested)
    if requested in EFFECTIVE_ACCURACY_API_MODES:
        return requested, []
    if chat_template_available is True:
        return "chat", []
    if chat_template_available is False:
        return "completion", []
    return "chat", [
        "model capability probe unavailable; keeping legacy chat accuracy API mode"
    ]


def _known_tasks():
    try:
        from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.tasks import SUPPORTED_TASKS
        return set(SUPPORTED_TASKS)
    except Exception:
        return {DEFAULT_CHAT_TASK, DEFAULT_COMPLETION_TASK, "gsm8k_gen_0_shot_cot_str"}


def resolve_accuracy_task(requested_task, api_mode):
    """Return an effective AISBench accuracy task; incompatible pairs fall back."""
    requested = normalize_accuracy_task(requested_task)
    warnings = []
    if requested != "auto":
        if requested not in _known_tasks():
            replacement = DEFAULT_COMPLETION_TASK if api_mode == "completion" else DEFAULT_CHAT_TASK
            warnings.append(
                f"requested task {requested!r} is not a supported accuracy task; "
                f"using {replacement!r}"
            )
            return replacement, warnings
        if api_mode == "completion" and requested in CHAT_TASK_TO_COMPLETION:
            replacement = CHAT_TASK_TO_COMPLETION[requested]
            warnings.append(
                f"requested task {requested!r} is incompatible with completion mode; "
                f"using {replacement!r}"
            )
            return replacement, warnings
        return requested, warnings
    if api_mode == "completion":
        return DEFAULT_COMPLETION_TASK, warnings
    return DEFAULT_CHAT_TASK, warnings


def resolve_accuracy_profile(requested_mode="auto", requested_task="auto",
                             model_path=None, tokenizer_path=None):
    """Resolve effective mode/task without ever raising on probe failure."""
    requested_mode = normalize_accuracy_api_mode(requested_mode)
    requested_task = normalize_accuracy_task(requested_task)
    warning_list = []
    template = None
    if requested_mode == "auto":
        template = probe_chat_template(model_path, tokenizer_path)
        api_mode, probe_warnings = resolve_accuracy_api_mode(requested_mode, template)
        warning_list.extend(probe_warnings)
    else:
        api_mode = requested_mode
    accuracy_task, task_warnings = resolve_accuracy_task(requested_task, api_mode)
    warning_list.extend(task_warnings)
    return {
        "requested_api_mode": requested_mode,
        "requested_task": requested_task,
        "accuracy_api_mode": api_mode,
        "accuracy_task": accuracy_task,
        "chat_template_available": template,
        "warnings": warning_list,
    }
