"""cannbot 自愈事实进步骤 intro 的渲染面测试。"""
from bridge.watcher import Watcher


def _item(metrics):
    return {"id": "env.preflight_check", "status": "done", "metrics": metrics}


def test_installed_level_says_self_heal_cloned():
    w = Watcher.__new__(Watcher)
    intro = w._step_intro("env.preflight_check", _item({
        "cannbot_skills_ok": True, "cannbot_skill_count": 240,
        "cannbot_resolve_level": "installed", "cannbot_install_error": None,
    }))
    assert "自愈 clone" in intro and "240" in intro


def test_present_level_says_already_there():
    w = Watcher.__new__(Watcher)
    intro = w._step_intro("env.preflight_check", _item({
        "cannbot_skills_ok": True, "cannbot_skill_count": 240,
        "cannbot_resolve_level": "default", "cannbot_install_error": None,
    }))
    assert "已在位" in intro


def test_failed_heal_says_the_error():
    w = Watcher.__new__(Watcher)
    intro = w._step_intro("env.preflight_check", _item({
        "cannbot_skills_ok": False, "cannbot_skill_count": 0,
        "cannbot_resolve_level": "none", "cannbot_install_error": "exit=128",
    }))
    assert "自愈失败" in intro and "exit=128" in intro


def test_other_steps_and_missing_metrics_stay_silent():
    w = Watcher.__new__(Watcher)
    assert w._step_intro("env.check_aisbench", _item({"ok": True})) == ""
    assert w._step_intro("env.preflight_check", _item({})) == ""
    assert w._step_intro("env.preflight_check", {"id": "env.preflight_check"}) == ""
