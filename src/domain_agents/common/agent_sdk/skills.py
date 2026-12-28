"""Resolve Skill selections and materialize an invocation-local Claude plugin."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import replace
from pathlib import Path

import yaml

from .models import SkillSpec

SKILL_ID_PATTERN = r"[a-z0-9][a-z0-9-]*"
SKILL_GROUP_PATTERN = r"[a-zA-Z][a-zA-Z0-9_-]*"


def resolve_skill_roots(raw: dict[str, str], root: Path) -> dict[str, Path]:
    """Resolve shared directory groups for the selected YAML file.

    Two value forms:
    - ``package:<pkg>/<subpath>``: anchored to installed package data (the
      directory tree shipped inside ``<pkg>``). Wheel installs and editable
      checkouts resolve through the same importlib path, so one value serves
      both; fail loudly when the package or subdirectory is missing.
    - anything else: a path relative to the YAML file's directory.
    """
    groups = {}
    for name, value in raw.items():
        if not re.fullmatch(SKILL_GROUP_PATTERN, name):
            raise ValueError(f"Invalid skill group: {name}")
        if value.startswith("package:"):
            body = value[len("package:"):]
            pkg, sep, sub = body.partition("/")
            if not pkg or not sep:
                raise ValueError(
                    f"Skill group {name} package form must be 'package:<pkg>/<sub>': {value}"
                )
            from importlib.resources import files

            try:
                anchor = Path(str(files(pkg)))
            except ModuleNotFoundError as exc:
                raise ValueError(
                    f"Skill group {name} references missing package {pkg}: {exc}"
                ) from exc
            path = anchor / sub if sub else anchor
        else:
            path = (root / value).resolve()
        if not path.is_dir():
            raise ValueError(
                f"Skill group {name} must point to an existing directory: {path}"
            )
        groups[name] = path
    return groups


def resolve_skills(
    entries: list[str | dict], root: Path, groups: dict[str, Path]
) -> tuple[SkillSpec, ...]:
    """Expand paths/group selectors into the existing invocation Skill contract."""
    selected: dict[str, SkillSpec] = {}

    def add(path: Path, skill_id: str | None = None, alias: str | None = None):
        path = path.resolve()
        path = path / "SKILL.md" if path.is_dir() else path
        if path.name != "SKILL.md" or not path.is_file():
            raise ValueError(f"Skill must point to SKILL.md: {path}")
        # 路径简写使用目录名；不读取 frontmatter 的 name，避免源文件别名改变调用 ID。
        skill_id = path.parent.name if skill_id is None else skill_id
        if not re.fullmatch(SKILL_ID_PATTERN, skill_id):
            raise ValueError(
                f"Invalid skill ID: {skill_id}; use an explicit id/path entry to rename it"
            )
        previous = selected.get(skill_id)
        if previous is not None and previous.path != path:
            raise ValueError(
                f"Conflicting skill ID {skill_id}: {previous.path} and {path}"
            )
        # 显式选择与通配符重叠时仅保留首次出现的位置，不覆盖其他来源的同名 Skill。
        selected.setdefault(skill_id, SkillSpec(skill_id, path))
        if alias is not None and alias not in selected[skill_id].aliases:
            selected[skill_id] = replace(selected[skill_id], aliases=(*selected[skill_id].aliases, alias))

    for entry in entries:
        if isinstance(entry, dict):
            add(root / entry["path"], entry["id"])
            continue
        # Windows 盘符路径包含冒号，仍按文件路径处理。
        if ":" not in entry or re.match(r"^[a-zA-Z]:[/\\]", entry):
            add(root / entry)
            continue
        match = re.fullmatch(rf"({SKILL_GROUP_PATTERN}):({SKILL_ID_PATTERN}|\*)", entry)
        if match is None:
            raise ValueError(
                f"Invalid skill selector: {entry}; expected group:name or group:*"
            )
        group, name = match.groups()
        if group not in groups:
            raise ValueError(f"Unknown skill group: {group}; declare it in skill_roots")
        if name != "*":
            add(groups[group] / name, name, entry)
            continue
        # 仅发现直接子目录，避免递归卷入 references、嵌套示例或另一个安装入口的副本。
        paths = sorted(
            (
                child
                for child in groups[group].iterdir()
                if child.is_dir() and (child / "SKILL.md").is_file()
            ),
            key=lambda child: child.name,
        )
        if not paths:
            raise ValueError(f"No skills found for selector {entry}: {groups[group]}")
        for path in paths:
            add(path, path.name, f"{group}:{path.name}")
    return tuple(selected.values())


def materialize_skills(
    skills: tuple[SkillSpec, ...], directory: Path
) -> tuple[list[dict], list[str]]:
    if not skills:
        return [], []
    # 每次调用独立生成插件，不修改 workspace/.claude/skills 或读取所有项目 Skill。
    plugin = directory / "role-skills"
    manifest = plugin / ".claude-plugin" / "plugin.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "name": "role-skills",
                "version": "1.0.0",
                "description": "Skills explicitly selected for this invocation",
            }
        ),
        encoding="utf-8",
    )
    names = []
    ids = set()
    for skill in skills:
        if not re.fullmatch(SKILL_ID_PATTERN, skill.id) or skill.id in ids:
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
            "---\n"
            + yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False)
            + "---"
            + parts[2],
            encoding="utf-8",
        )
        names.append(skill.id)
    # Skill 不授予工具权限，所需 Read/Bash 等仍由角色 ToolPolicy 决定。
    return [{"type": "local", "path": str(plugin)}], [
        f"role-skills:{name}" for name in names
    ]
