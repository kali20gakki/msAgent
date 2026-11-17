#!/usr/bin/python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is part of the MindStudio project.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#    http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""Skills factory for loading SKILL.md metadata from configured directories."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml  # type: ignore[import-untyped]
from yaml import YAMLError  # type: ignore[import-untyped]


DEFAULT_SKILL_CATEGORY = "default"
BASIC_SKILL_CATEGORY = "basic"


@dataclass(frozen=True, slots=True)
class Skill:
    """Serializable view of a skill used by CLI and catalog tools."""

    name: str
    description: str
    category: str
    path: Path

    @property
    def root_dir(self) -> Path:
        return self.path.parent

    @property
    def display_name(self) -> str:
        if self.category == DEFAULT_SKILL_CATEGORY:
            return self.name
        return f"{self.category}/{self.name}"

    @property
    def welcome_name(self) -> str:
        return f"{self.category}:{self.name}"

    def get_script_relative_paths(self, limit: int = 8) -> list[str]:
        scripts_dir = self.root_dir / "scripts"
        if not scripts_dir.exists():
            return []
        return [
            str(path.relative_to(self.root_dir)).replace("\\", "/")
            for path in sorted(scripts_dir.rglob("*"))
            if path.is_file()
        ][:limit]


class SkillFactory:
    """Loads skills from one or more directories."""

    def __init__(self) -> None:
        self._module_map: dict[str, str] = {}

    async def load_skills(
        self,
        skills_dir: Path | list[Path],
    ) -> dict[str, dict[str, Skill]]:
        directories = [skills_dir] if isinstance(skills_dir, Path) else list(skills_dir)

        loaded: dict[str, dict[str, Skill]] = {}
        self._module_map.clear()

        for directory in directories:
            if not directory.exists():
                continue

            for skill_file in sorted(directory.rglob("SKILL.md")):
                skill = self._load_skill_file(skill_file, base_dir=directory)
                if skill is None:
                    continue

                loaded.setdefault(skill.category, {})
                # First one wins to avoid unstable duplicate ordering.
                loaded[skill.category].setdefault(skill.name, skill)
                self._module_map[f"{skill.category}:{skill.name}"] = skill.category

        return loaded

    def get_module_map(self) -> dict[str, str]:
        return dict(self._module_map)

    @staticmethod
    def get_default_skills_dir() -> Path:
        """技能包数据根＝本包目录（其子目录即类目：operator/tuner/…）。

        本包持有共享技能池（tuner/accuracy/profiler/basic/benchmark）；
        kernel 专属的 operator 类目在 ``domain_agents.kernel/skills/``、
        人面监控壳在 ``tuner/skills/monitor``——各自经包锚定解析，不经本根。
        """
        from importlib.resources import files

        return Path(str(files("domain_agents.common.skills")))

    @staticmethod
    def parse_frontmatter(content: str) -> dict[str, object]:
        frontmatter: dict[str, object] = {}
        # 剥离 UTF-8 BOM（\ufeff），否则 frontmatter 会被静默判定为缺失。
        body = content.lstrip("\ufeff").lstrip()
        if not body.startswith("---"):
            return frontmatter

        parts = body.split("---", 2)
        if len(parts) < 3:
            raise ValueError("Invalid frontmatter: missing closing delimiter")

        try:
            parsed = yaml.safe_load(parts[1]) or {}
        except YAMLError as exc:
            raise ValueError(f"Invalid frontmatter: {exc}") from exc

        if not isinstance(parsed, dict):
            raise ValueError("Invalid frontmatter: expected a YAML mapping")

        return parsed

    @staticmethod
    def _load_skill_file(skill_file: Path, *, base_dir: Path) -> Skill | None:
        try:
            content = skill_file.read_text(encoding="utf-8")
        except Exception:
            return None

        try:
            frontmatter = SkillFactory.parse_frontmatter(content)
        except ValueError:
            return None

        name = str(frontmatter.get("name") or skill_file.parent.name).strip()
        description = str(frontmatter.get("description") or "").strip()
        if not name:
            return None

        parent = skill_file.parent.parent
        category = parent.name if parent != base_dir and parent.exists() else DEFAULT_SKILL_CATEGORY

        return Skill(
            name=name,
            description=description,
            category=category,
            path=skill_file,
        )
