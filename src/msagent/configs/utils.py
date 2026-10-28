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

"""Utility functions for config loading and persistence."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import yaml  # type: ignore[import-untyped]
from msagent.core.constants import CONFIG_VERSION_TOKEN

if TYPE_CHECKING:
    from msagent.configs.base import VersionedConfig

logger = logging.getLogger(__name__)
TEXT_ENCODING = "utf-8"


def _resolve_config_item_version(item: dict, latest_version: str) -> dict:
    """Resolve template version tokens to the current runtime version."""
    current_version = item.get("version")
    if current_version == CONFIG_VERSION_TOKEN:
        resolved = dict(item)
        resolved["version"] = latest_version
        return resolved
    return item


def _migrate_items(items: list[dict], config_class: type[VersionedConfig], file_path: Path) -> tuple[list[dict], bool]:
    """Migrate config items to latest version.

    Returns:
        Tuple of (migrated_items, needs_save)
    """
    from packaging import version as pkg_version

    migrated_items: list[dict] = []
    needs_save = False
    latest_version = config_class.get_latest_version()

    for item in items:
        item = _resolve_config_item_version(item, latest_version)
        # 缺 version 键的条目按最新处理、不跑迁移：迁移的 default 填充会把整段
        # 默认值写进数据（AgentConfig 2.4.0 段的 default_retry 即是），validate
        # 后这些键全进 fields_set——用户级 override 的最小补丁被当"显式写全"，
        # 合并层（registry._overlay_model）按显式键覆盖包内，继承被填充值顶掉；
        # 且迁移结果写回用户文件，最小补丁被改写成全量冻结（真机 1.95：
        # override 不写 version → 首读触发迁移 → max_retries 被填 3 盖掉包内
        # 继承的 5）。带真实旧版本串的旧文件不受影响——迁移照跑。
        if "version" not in item:
            migrated_items.append(item)
            continue
        current_version = item["version"]

        if pkg_version.parse(current_version) < pkg_version.parse(latest_version):
            migrated_item = config_class.migrate(item, current_version)
            migrated_item["version"] = latest_version
            migrated_items.append(migrated_item)
            needs_save = True
        else:
            migrated_items.append(item)

    if needs_save:
        logger.warning(f"Migrating {config_class.__name__} to version {latest_version}: {file_path}")

    return migrated_items, needs_save


async def _atomic_write(file_path: Path, content: str) -> None:
    """Write content to file atomically using temp file and replace."""
    temp_file = file_path.with_suffix(".tmp")
    try:
        await asyncio.to_thread(temp_file.write_text, content, encoding=TEXT_ENCODING)
        await asyncio.to_thread(temp_file.replace, file_path)
    except Exception:
        if temp_file.exists():
            await asyncio.to_thread(temp_file.unlink)
        raise


def _validate_no_duplicates(items: list[dict], key: str, config_type: str) -> None:
    """Validate no duplicate keys in config items."""
    seen = set()
    for idx, item in enumerate(items):
        if key not in item:
            raise ValueError(f"Config item at index {idx} missing required key '{key}': {item}")
        value = item[key]
        if value in seen:
            raise ValueError(
                f"Duplicate {config_type.lower()} '{key}': '{value}'. "
                f"Each {config_type.lower()} must have a unique {key}."
            )
        seen.add(value)


async def _load_dir_items(
    dir_path: Path,
    key: str | None = None,
    config_type: str | None = None,
    config_class: type[VersionedConfig] | None = None,
) -> list[dict]:
    """Load and migrate config items from directory."""
    if not dir_path.exists():
        return []

    items: list[dict] = []
    yml_files = await asyncio.to_thread(lambda: sorted(dir_path.glob("*.yml")))
    for yml_file in yml_files:
        content = await asyncio.to_thread(yml_file.read_text, encoding=TEXT_ENCODING)
        data = yaml.safe_load(content)

        is_list = isinstance(data, list)
        file_items = data if is_list else [data] if isinstance(data, dict) else []

        if config_class:
            migrated_items, needs_save = _migrate_items(file_items, config_class, yml_file)

            if needs_save:
                save_data = migrated_items if is_list else migrated_items[0]
                yaml_str = yaml.dump(save_data, default_flow_style=False, sort_keys=False)
                await _atomic_write(yml_file, yaml_str)

            file_items = migrated_items

        if key and config_type:
            for item in file_items:
                if (item_key := item.get(key)) and item_key != yml_file.stem:
                    raise ValueError(
                        f"{config_type} file '{yml_file.name}' has {key}='{item_key}' "
                        f"but filename is '{yml_file.stem}'. Rename file to '{item_key}.yml'."
                    )

        items.extend(file_items)

    return items


async def _load_single_file(file_path: Path, key: str, config_class: type[VersionedConfig]) -> list[dict]:
    """Load and migrate config items from single file."""
    yaml_content = await asyncio.to_thread(file_path.read_text, encoding=TEXT_ENCODING)
    data = yaml.safe_load(yaml_content)
    items = data.get(key, []) if isinstance(data, dict) else []

    migrated_items, needs_save = _migrate_items(items, config_class, file_path)

    if needs_save:
        data[key] = migrated_items
        yaml_str = yaml.dump(data, default_flow_style=False, sort_keys=False)
        await _atomic_write(file_path, yaml_str)

    return migrated_items


async def load_prompt_content(base_path: Path, prompt: str | list[str] | None) -> str | None:
    """Load and concatenate prompt content from one or more files.

    Args:
        base_path: Base directory containing prompt files
        prompt: Single file path, list of file paths, or already-loaded content

    Returns:
        Concatenated prompt content with double newline separators, or None
    """
    if not prompt:
        return None

    if isinstance(prompt, str):
        prompt_path = base_path / prompt
        if prompt_path.exists() and prompt_path.is_file():
            return await asyncio.to_thread(prompt_path.read_text, encoding=TEXT_ENCODING)
        return prompt

    if isinstance(prompt, list):
        contents = []
        for prompt_file in prompt:
            prompt_path = base_path / prompt_file
            if prompt_path.exists() and prompt_path.is_file():
                content = await asyncio.to_thread(prompt_path.read_text, encoding=TEXT_ENCODING)
                contents.append(content)
            else:
                contents.append(prompt_file)
        return "\n\n".join(contents)

    return str(prompt)
