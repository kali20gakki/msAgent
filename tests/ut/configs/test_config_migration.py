#!/usr/bin/python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is part of the MindStudio project.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of this license at:
#
#    http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from msagent.configs.agent import AgentConfig
from msagent.configs.utils import _load_dir_items, _migrate_items

# 真机 1.95 的用户级 override 形态：最小补丁、不带 version 键（骨架没教，
# 用户也不会写）。旧逻辑把它按 "0.0.0" 走全量迁移——AgentConfig 2.4.0 段的
# default_retry 整段填进去，validate 后全进 fields_set，合并层把包内继承
# 顶掉（max_retries 3 盖 5），且迁移结果写回把最小补丁改写成全量冻结。
_MINIMAL_OVERRIDE = {
    "name": "TunerOperator",
    "llm": "default",
    "retry": {"enabled": True, "model": {"enabled": True, "max_retries": 5}},
}


def test_migrate_items_skips_items_without_version_key(tmp_path: Path) -> None:
    """缺 version 键的条目不跑迁移：不填充默认值、不写回。"""
    migrated, needs_save = _migrate_items(
        [dict(_MINIMAL_OVERRIDE)], AgentConfig, tmp_path / "TunerOperator.yml"
    )

    assert needs_save is False
    assert len(migrated) == 1
    # 原样返回：没被塞 version，retry 段没被 default 填充撑开
    assert migrated[0] == _MINIMAL_OVERRIDE
    assert "version" not in migrated[0]
    assert "tool" not in migrated[0]["retry"]


def test_migrate_items_migrates_items_with_legacy_version(tmp_path: Path) -> None:
    """带真实旧版本串的旧文件照跑迁移——行为不变的回归保护。"""
    legacy = {**_MINIMAL_OVERRIDE, "version": "0.0.0"}
    migrated, needs_save = _migrate_items(
        [legacy], AgentConfig, tmp_path / "TunerOperator.yml"
    )

    assert needs_save is True
    assert migrated[0]["version"] == AgentConfig.get_latest_version()
    # 迁移的 default 填充照旧发生（2.4.0 段补 tool 段）——这是旧文件应得的
    assert "tool" in migrated[0]["retry"]


@pytest.mark.asyncio
async def test_load_dir_items_leaves_versionless_user_file_untouched(
    tmp_path: Path,
) -> None:
    """加载侧的写回副作用：缺 version 的用户文件不被迁移改写。

    旧逻辑 needs_save=True 时把迁移产物 yaml.dump 回用户文件——最小补丁
    被改写成全量冻结，用户手写的配置从此再也无法按"显式键覆盖、缺省继承"
    合并。缺 version 跳过迁移后 needs_save=False，文件一字不动。
    """
    agents_dir = tmp_path / "agents"
    agents_dir.mkdir()
    user_file = agents_dir / "TunerOperator.yml"
    original_text = yaml.safe_dump(_MINIMAL_OVERRIDE, sort_keys=False)
    user_file.write_text(original_text, encoding="utf-8")

    items = await _load_dir_items(
        agents_dir, key="name", config_type="agent", config_class=AgentConfig
    )

    assert items == [_MINIMAL_OVERRIDE]
    assert user_file.read_text(encoding="utf-8") == original_text
