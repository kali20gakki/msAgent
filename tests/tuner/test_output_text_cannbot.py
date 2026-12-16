"""env.preflight_check 的一行短文案（cannbot 自愈事实）双向用例。"""
from types import SimpleNamespace as NS
from tuner.state.progress import output_text


def _res(metrics, status="succeeded", error=""):
    return NS(status=status, metrics=metrics or {}, error=error)


def test_installed_says_cloned():
    text = output_text("env.preflight_check", _res({
        "cannbot_skills_ok": True, "cannbot_skill_count": 240,
        "cannbot_resolve_level": "default", "cannbot_installed_this_run": True,
        "cannbot_install_error": None}))
    assert text == "cannbot skills 下载完成（240 个）"


def test_present_says_in_place():
    text = output_text("env.preflight_check", _res({
        "cannbot_skills_ok": True, "cannbot_skill_count": 240,
        "cannbot_resolve_level": "default", "cannbot_install_error": None}))
    assert text == "核对完成；cannbot 在位（240 个 skill）"


def test_failed_says_reason_first_line():
    text = output_text("env.preflight_check", _res({
        "cannbot_skills_ok": False, "cannbot_skill_count": 0,
        "cannbot_resolve_level": "none", "cannbot_install_error": "exit=128\nverbose tail"},
        status="succeeded"))
    assert text == "核对完成；cannbot 自愈失败：exit=128"


def test_missing_metrics_says_done_only():
    assert output_text("env.preflight_check", _res({})) == "核对完成"
