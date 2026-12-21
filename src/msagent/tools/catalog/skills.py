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

"""Catalog tools for browsing and reading loaded skills."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.tools import ToolException, tool
from pydantic import BaseModel, Field

from msagent.core.paths import AppPaths
from msagent.skills.factory import (
    DEFAULT_SKILL_CATEGORY,
    SkillFactory,
)


def _context_value(context: Any, key: str) -> Any:
    if isinstance(context, dict):
        return context.get(key)
    return getattr(context, key, None)


def _runtime_skill_catalog(runtime: Any) -> list[Any]:
    context = getattr(runtime, "context", None)
    if context is None:
        return []
    return list(_context_value(context, "skill_catalog") or [])


def _initializer_skill_catalog() -> list[Any]:
    try:
        from msagent.cli.bootstrap.initializer import initializer
    except Exception:
        return []
    return list(getattr(initializer, "cached_agent_skills", []) or [])


async def _fallback_skill_catalog() -> list[Any]:
    cached = _initializer_skill_catalog()
    if cached:
        return cached

    skill_factory = SkillFactory()
    default_dir = skill_factory.get_default_skills_dir()
    working_dir = Path.cwd()
    candidates = [
        working_dir / "skills",
        AppPaths.resolve().skills_dir,
        default_dir,
    ]
    unique: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        resolved = str(path.resolve())
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)

    loaded = await skill_factory.load_skills(unique)
    return [skill for category in loaded.values() for skill in category.values()]


def _skill_payload(skill: Any) -> dict[str, str]:
    category = str(getattr(skill, "category", DEFAULT_SKILL_CATEGORY))
    group = str(getattr(skill, "group", "") or "").strip()
    name = str(getattr(skill, "name", ""))
    description = str(getattr(skill, "description", ""))
    if category == DEFAULT_SKILL_CATEGORY:
        display_name = name
    elif group:
        display_name = f"{category}/{group}/{name}"
    else:
        display_name = f"{category}/{name}"
    payload = {
        "display_name": display_name,
        "category": category,
        "name": name,
        "description": description,
    }
    if group:
        payload["group"] = group
    return payload


class FetchSkillsInput(BaseModel):
    pattern: str = Field(default=".*", description="Regex used to filter skills")


@tool("fetch_skills", args_schema=FetchSkillsInput)
async def fetch_skills(*, pattern: str = ".*", runtime: Any = None) -> str:
    """List loaded skills in JSON format."""
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        raise ToolException(f"Invalid regex pattern: {exc}") from exc

    catalog = _runtime_skill_catalog(runtime)
    if not catalog:
        catalog = await _fallback_skill_catalog()

    payload: list[dict[str, str]] = []
    for skill in sorted(
        catalog,
        key=lambda skill: (
            str(getattr(skill, "category", DEFAULT_SKILL_CATEGORY)).casefold(),
            str(getattr(skill, "group", "") or "").casefold(),
            str(getattr(skill, "name", "")).casefold(),
        ),
    ):
        item = _skill_payload(skill)
        if compiled.search(f"{item['display_name']}\n{item['description']}"):
            payload.append(item)

    return json.dumps(payload, ensure_ascii=False)


class GetSkillInput(BaseModel):
    name: str = Field(description="Skill name")
    category: str | None = Field(default=None, description="Optional skill category")
    group: str | None = Field(default=None, description="Optional skill group path")


@tool("get_skill", args_schema=GetSkillInput)
async def get_skill(
    *,
    name: str,
    category: str | None = None,
    group: str | None = None,
    runtime: Any = None,
) -> str:
    """Return SKILL.md content for a selected skill."""
    catalog = _runtime_skill_catalog(runtime)
    if not catalog:
        catalog = await _fallback_skill_catalog()

    skills = [skill for skill in catalog if getattr(skill, "name", None) == name]
    if not skills:
        raise ToolException(f"Skill '{name}' not found")

    if category is not None:
        skills = [skill for skill in skills if getattr(skill, "category", None) == category]
        if not skills:
            raise ToolException(f"Skill '{name}' not found in category '{category}'")
    if group is not None:
        skills = [skill for skill in skills if getattr(skill, "group", None) == group]
        if not skills:
            raise ToolException(f"Skill '{name}' not found in group '{group}'")
    if len(skills) > 1:
        categories = sorted({str(getattr(skill, "category", "")) for skill in skills})
        if category is None and group is not None:
            raise ToolException(
                f"Multiple skills named '{name}' found in group '{group}'. Specify category: {', '.join(categories)}"
            )
        if category is None and all(not getattr(skill, "group", None) for skill in skills):
            raise ToolException(f"Multiple skills named '{name}' found. Specify category: {', '.join(categories)}")
        if category is not None and group is None:
            groups = sorted({str(getattr(skill, "group", "") or "") for skill in skills})
            raise ToolException(
                f"Multiple skills named '{name}' found in category '{category}'. Specify group: {', '.join(groups)}"
            )
        locations = ", ".join(
            sorted(f"{getattr(skill, 'category', '')}/{getattr(skill, 'group', '')}".rstrip("/") for skill in skills)
        )
        raise ToolException(f"Multiple skills named '{name}' found. Specify category and group: {locations}")

    selected = skills[0]
    path = getattr(selected, "path", None)
    if path is None:
        raise ToolException(f"Skill '{name}' has no valid path")

    try:
        return path.read_text(encoding="utf-8")
    except Exception as exc:
        raise ToolException(f"Failed to read skill '{name}': {exc}") from exc
