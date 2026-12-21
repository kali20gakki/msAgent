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

"""Skills factory for loading SKILL.md metadata from configured directories."""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

import yaml  # type: ignore[import-untyped]
from yaml import YAMLError  # type: ignore[import-untyped]

from msagent.core.constants import DEFAULT_CONFIG_DIR

DEFAULT_SKILL_CATEGORY = "default"
BASIC_SKILL_CATEGORY = "basic"


def skill_matches_pattern(pattern: str, *, category: str, group: str | None, name: str) -> bool:
    """Match ``module[/group]:skill`` while keeping legacy module patterns valid."""
    parts = pattern.split(":")
    if len(parts) != 2:
        return False

    module_group_pattern, name_pattern = parts
    if "/" in module_group_pattern:
        module_pattern, group_pattern = module_group_pattern.split("/", 1)
        group_value = group or ""
        if not fnmatch(category, module_pattern) or not fnmatch(group_value, group_pattern):
            return False
    elif not fnmatch(category, module_group_pattern):
        return False

    return fnmatch(name, name_pattern)


@dataclass(frozen=True, slots=True)
class Skill:
    """Serializable view of a skill used by CLI and catalog tools."""

    name: str
    description: str
    category: str
    path: Path
    group: str | None = None

    @property
    def root_dir(self) -> Path:
        return self.path.parent

    @property
    def display_name(self) -> str:
        if self.category == DEFAULT_SKILL_CATEGORY:
            return self.name
        if self.group:
            return f"{self.category}/{self.group}/{self.name}"
        return f"{self.category}/{self.name}"

    @property
    def welcome_name(self) -> str:
        if self.group:
            return f"{self.category}/{self.group}:{self.name}"
        return f"{self.category}:{self.name}"

    @property
    def catalog_key(self) -> str:
        """Unique key within the module, including its optional group path."""
        return f"{self.group}/{self.name}" if self.group else self.name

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
                loaded[skill.category].setdefault(skill.catalog_key, skill)
                self._module_map[skill.welcome_name] = skill.category

        return loaded

    def get_module_map(self) -> dict[str, str]:
        return dict(self._module_map)

    @staticmethod
    def get_repo_skills_dir() -> Path:
        return Path(__file__).resolve().parents[3] / "skills"

    @staticmethod
    def get_packaged_skills_dir() -> Path:
        return DEFAULT_CONFIG_DIR / "skills"

    @classmethod
    def get_default_skills_dir(cls) -> Path:
        repo_skills_dir = cls.get_repo_skills_dir()
        if repo_skills_dir.is_dir():
            return repo_skills_dir
        return cls.get_packaged_skills_dir()

    @staticmethod
    def parse_frontmatter(content: str) -> dict[str, object]:
        frontmatter: dict[str, object] = {}
        body = content.lstrip()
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

        try:
            relative_parts = skill_file.relative_to(base_dir).parts
        except ValueError:
            relative_parts = ()

        category = DEFAULT_SKILL_CATEGORY
        group: str | None = None
        if len(relative_parts) >= 3:
            # Layouts rooted at skills/: module/skill/SKILL.md or
            # module/group/.../skill/SKILL.md. Any directory between the
            # module and skill directory is treated as a group path.
            category = relative_parts[0]
            if len(relative_parts) >= 4:
                group = "/".join(relative_parts[1:-2])

        return Skill(
            name=name,
            description=description,
            category=category,
            path=skill_file,
            group=group,
        )
