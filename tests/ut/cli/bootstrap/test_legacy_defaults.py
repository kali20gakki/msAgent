#!/usr/bin/python3
# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

from pathlib import Path

import pytest

from msagent.cli.bootstrap.initializer import Initializer
from msagent.core.paths import AppPaths
from msagent.skills.factory import BASIC_SKILL_CATEGORY, DEFAULT_SKILL_CATEGORY, SkillFactory


def test_legacy_system_prompt_is_preserved() -> None:
    prompt_path = Path("resources/configs/default/prompts/agents/Profiler.md")
    prompt = prompt_path.read_text(encoding="utf-8")

    assert "Ascend NPU Profiling 性能分析助手" in prompt
    assert "msprof-mcp" in prompt
    assert "Todo 使用约束" in prompt
    assert "纯 subagent 内部短任务" in prompt
    assert "Subagent 使用约束" in prompt
    assert "执行与验证约束" in prompt
    assert "失败与调试约束" in prompt


def test_default_general_purpose_subagent_prompt_discourages_todo_management() -> None:
    prompt_path = Path("resources/configs/default/prompts/subagents/general-purpose.md")
    prompt = prompt_path.read_text(encoding="utf-8")

    assert "Do not manage the user-facing todo list by default" in prompt
    assert "Do not spawn additional subagents unless explicitly instructed" in prompt
    assert "Stay within the delegated scope" in prompt


def test_default_explorer_subagent_prompt_has_scope_constraints() -> None:
    prompt_path = Path("resources/configs/default/prompts/subagents/explorer.md")
    prompt = prompt_path.read_text(encoding="utf-8")

    assert "Stay within the delegated search scope" in prompt
    assert "Do not create or manage user-facing todos" in prompt
    assert "Do not spawn additional subagents unless explicitly instructed" in prompt


@pytest.mark.asyncio
async def test_skill_factory_loads_workspace_and_config_skills(tmp_path: Path) -> None:
    workspace_skills = tmp_path / "skills" / "analysis" / "workspace-skill"
    app_paths = AppPaths.from_home(tmp_path / "global-home" / ".msagent")
    config_skills = app_paths.skills_dir / "analysis" / "config-skill"
    workspace_skills.mkdir(parents=True)
    config_skills.mkdir(parents=True)

    skill_text = """---
name: {name}
description: test skill
---
content
"""
    (workspace_skills / "SKILL.md").write_text(skill_text.format(name="workspace-skill"), encoding="utf-8")
    (config_skills / "SKILL.md").write_text(skill_text.format(name="config-skill"), encoding="utf-8")

    skills = await SkillFactory().load_skills([tmp_path / "skills", app_paths.skills_dir])

    assert "analysis" in skills
    assert "workspace-skill" in skills["analysis"]
    assert "config-skill" in skills["analysis"]


@pytest.mark.asyncio
async def test_skill_factory_loads_legacy_flat_skills(tmp_path: Path) -> None:
    legacy_skill_dir = tmp_path / "skills" / "op-mfu-calculator"
    legacy_skill_dir.mkdir(parents=True)
    (legacy_skill_dir / "SKILL.md").write_text(
        """---
name: op-mfu-calculator
description: test legacy skill
---
content
""",
        encoding="utf-8",
    )

    skills = await SkillFactory().load_skills(tmp_path / "skills")

    assert DEFAULT_SKILL_CATEGORY in skills
    assert "op-mfu-calculator" in skills[DEFAULT_SKILL_CATEGORY]
    assert skills[DEFAULT_SKILL_CATEGORY]["op-mfu-calculator"].display_name == "op-mfu-calculator"


@pytest.mark.asyncio
async def test_skill_factory_loads_basic_category_skills(tmp_path: Path) -> None:
    basic_skill_dir = tmp_path / "skills" / "basic" / "github-raw-fetch"
    basic_skill_dir.mkdir(parents=True)
    (basic_skill_dir / "SKILL.md").write_text(
        """---
name: github-raw-fetch
description: test basic skill
---
content
""",
        encoding="utf-8",
    )

    skills = await SkillFactory().load_skills(tmp_path / "skills")

    assert BASIC_SKILL_CATEGORY in skills
    assert "github-raw-fetch" in skills[BASIC_SKILL_CATEGORY]
    assert skills[BASIC_SKILL_CATEGORY]["github-raw-fetch"].display_name == "basic/github-raw-fetch"


@pytest.mark.asyncio
async def test_skill_factory_loads_module_groups_without_changing_module_category(tmp_path: Path) -> None:
    skills_root = tmp_path / "skills"
    grouped = skills_root / "profiler" / "ascend" / "ascend-data-check"
    future_group = skills_root / "profiler" / "A" / "new-profiler-skill"
    legacy = skills_root / "profiler" / "legacy-profiler-skill"
    for skill_dir, name in (
        (grouped, "ascend-data-check"),
        (future_group, "new-profiler-skill"),
        (legacy, "legacy-profiler-skill"),
    ):
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: test\n---\ncontent\n",
            encoding="utf-8",
        )

    skills = await SkillFactory().load_skills(skills_root)
    profiler_skills = list(skills["profiler"].values())

    assert {(skill.group, skill.name) for skill in profiler_skills} == {
        ("ascend", "ascend-data-check"),
        ("A", "new-profiler-skill"),
        (None, "legacy-profiler-skill"),
    }
    assert skills["profiler"]["ascend/ascend-data-check"].display_name == ("profiler/ascend/ascend-data-check")

    grouped_only = Initializer._filter_skills_by_patterns(
        profiler_skills,
        patterns=["profiler/ascend:*"],
    )
    all_profiler = Initializer._filter_skills_by_patterns(profiler_skills, patterns=["profiler:*"])

    assert [skill.name for skill in grouped_only] == ["ascend-data-check"]
    assert {skill.name for skill in all_profiler} == {
        "ascend-data-check",
        "new-profiler-skill",
        "legacy-profiler-skill",
    }


def test_initializer_resolves_default_skill_search_order(tmp_path: Path) -> None:
    app_paths = AppPaths.from_home(tmp_path / "global-home" / ".msagent")
    init = Initializer(app_paths)
    default_skills = tmp_path / "bundled-skills"

    init.skill_factory.get_default_skills_dir = lambda: default_skills

    skill_dirs = init._resolve_skills_dirs(tmp_path)

    assert skill_dirs == [
        tmp_path / "skills",
        app_paths.skills_dir,
        default_skills,
    ]


def test_skill_factory_default_skills_dir_prefers_repo_root_skills() -> None:
    default_skills_dir = SkillFactory.get_default_skills_dir()

    assert default_skills_dir == Path(__file__).resolve().parents[4] / "skills"
    assert default_skills_dir.name == "skills"


def test_skill_factory_default_skills_dir_falls_back_to_packaged_resources(monkeypatch) -> None:
    packaged_skills = Path("/tmp/packaged-skills")
    monkeypatch.setattr(
        SkillFactory,
        "get_repo_skills_dir",
        staticmethod(lambda: Path("/tmp/missing-repo-skills")),
    )
    monkeypatch.setattr(
        SkillFactory,
        "get_packaged_skills_dir",
        staticmethod(lambda: packaged_skills),
    )

    assert SkillFactory.get_default_skills_dir() == packaged_skills
