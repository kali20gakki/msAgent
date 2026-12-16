"""PREFLIGHT 折叠行 summary 的 cannbot 自愈事实（用户在阶段行直接可见）。"""
import json
from pathlib import Path
from unittest.mock import patch
from tuner.state.progress import _summarize_preflight


def _mk(tmp_path, resolved=None, report=None):
    (tmp_path / "baseline").mkdir(parents=True, exist_ok=True)
    (tmp_path / "baseline" / "resolved.json").write_text(json.dumps(resolved or {}), encoding="utf-8")
    (tmp_path / "baseline" / "preflight_report.json").write_text(json.dumps(report or {}), encoding="utf-8")
    return tmp_path


def test_clone_says_self_healed(tmp_path):
    run = _mk(tmp_path, {"model_path": "/m/Qwen3-32B", "port": 8319}, {
        "cannbot_skills_ok": True, "cannbot_skill_count": 240,
        "cannbot_resolve_level": "default", "cannbot_installed_this_run": True,
        "cannbot_install_error": None})
    text, _ = _summarize_preflight(run, None)
    assert "cannbot skills 下载完成（240 个）" in text


def test_present_says_in_place(tmp_path):
    run = _mk(tmp_path, {"model_path": "/m/Qwen3-32B"}, {
        "cannbot_skills_ok": True, "cannbot_skill_count": 240,
        "cannbot_resolve_level": "default"})
    text, _ = _summarize_preflight(run, None)
    assert "cannbot 240 skill 在位" in text


def test_failure_says_reason(tmp_path):
    run = _mk(tmp_path, {}, {
        "cannbot_skills_ok": False, "cannbot_install_error": "exit=128\nverbose"})
    text, _ = _summarize_preflight(run, None)
    assert "cannbot 自愈失败：exit=128" in text


def test_no_report_falls_back_quietly(tmp_path):
    run = _mk(tmp_path, {})
    text, _ = _summarize_preflight(run, None)
    assert "cannbot" not in text
    assert "环境就绪" in text
