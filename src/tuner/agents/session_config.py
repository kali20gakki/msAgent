"""在 run 目录物化人用的 /tuner 监控 skill。"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from domain_agents.common.skills.factory import SkillFactory

__all__ = ["materialize_monitor_skill"]

_log = logging.getLogger("tuner.session_config")
_MONITOR_SKILL_CATEGORY = "monitor"
_MONITOR_SKILL_NAME = "tuner"


def _packs_root() -> Path | None:
    """出：skill 包根目录；解析不出为 None（skill 面整体缺席，不致命）。

    与 :meth:`SkillFactory.get_default_skills_dir` 同源＝包内数据根（技能随
    ``domain_agents.common.skills`` 包分发，检出树与安装体同一条解析路）
    ——本模块不复制解析规则，两份必漂移，而漂移的那份一定是没人维护的那份。
    """
    root = SkillFactory.get_default_skills_dir()
    return root if root.is_dir() else None


def materialize_monitor_skill(run_dir: Path) -> None:
    """把脊柱的监控壳 skill（``/tuner``）物化进 run 目录（起跑/resume 时）。

    入：``run_dir`` run 目录。出：无。**幂等、fail-soft、绝不清场**——
    单 skill 内容刷新（``dirs_exist_ok=True``），不清理其他已有目录。

    这是 SB1-4 的装载面：skill 随包分发在包根 ``monitor/`` 类目下，脊柱
    起跑时拷进 ``<run_dir>/.claude/skills/tuner/``——在人面会话（cwd＝
    run 目录的 Claude Code）里即以 ``/tuner`` 可调起；驱动形态 A 下它只
    是监控壳（起跑/状态查询/审批转达/收工报告），不进控制链路。skill
    包缺席时告警放行：监控壳是运维面，缺席不该拦 run 起跑。
    """
    root = _packs_root()
    if root is None:
        _log.warning("skill 包根解析不出——run 目录不装 /tuner 监控壳")
        return
    source = root / _MONITOR_SKILL_CATEGORY / _MONITOR_SKILL_NAME
    if not (source / "SKILL.md").is_file():
        _log.warning("监控壳 skill 缺席（%s）——run 目录不装 /tuner", source)
        return
    target = Path(run_dir).resolve() / ".claude" / "skills" / _MONITOR_SKILL_NAME
    try:
        target.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, target, dirs_exist_ok=True)
    except OSError as exc:
        _log.warning("监控壳 skill 物化失败（%s）——run 目录少 /tuner 继续", exc)
