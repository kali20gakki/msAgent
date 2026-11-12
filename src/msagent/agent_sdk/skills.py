"""Materialize selected skills as an invocation-local Claude plugin."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import yaml

from .models import SkillSpec


def materialize_skills(skills: tuple[SkillSpec, ...], directory: Path) -> tuple[list[dict], list[str]]:
    if not skills:
        return [], []
    # 每次调用独立生成插件，不修改 workspace/.claude/skills 或读取所有项目 Skill。
    plugin = directory / "role-skills"
    manifest = plugin / ".claude-plugin" / "plugin.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {"name": "role-skills", "version": "1.0.0", "description": "Skills explicitly selected for this invocation"}
        ),
        encoding="utf-8",
    )
    names = []
    ids = set()
    for skill in skills:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", skill.id) or skill.id in ids:
            raise ValueError(f"Invalid or duplicate skill ID: {skill.id}")
        ids.add(skill.id)
        source = Path(skill.path).resolve()
        source = source / "SKILL.md" if source.is_dir() else source
        if source.name != "SKILL.md" or not source.is_file():
            raise ValueError(f"Missing skill: {source}")
        text = source.read_text(encoding="utf-8")
        if not text.startswith("---\n") and not text.startswith("---\r\n"):
            raise ValueError(f"Skill requires YAML frontmatter: {source}")
        parts = text.split("---", 2)
        metadata = yaml.safe_load(parts[1])
        if not isinstance(metadata, dict) or not metadata.get("description"):
            raise ValueError(f"Skill requires a description: {source}")
        target = plugin / "skills" / skill.id
        # 整目录复制保留相对引用的脚本/资料；只改副本名称，使原生 ID 与配置一致。
        shutil.copytree(source.parent, target)
        metadata["name"] = skill.id
        (target / "SKILL.md").write_text(
            "---\n" + yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False) + "---" + parts[2],
            encoding="utf-8",
        )
        names.append(skill.id)
    # Skill 不授予工具权限，所需 Read/Bash 等仍由角色 ToolPolicy 决定。
    return [{"type": "local", "path": str(plugin)}], [f"role-skills:{name}" for name in names]
