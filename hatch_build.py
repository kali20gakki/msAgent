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

from __future__ import annotations

import configparser
import os
import shutil
from pathlib import Path

try:
    from hatchling.builders.hooks.plugin.interface import BuildHookInterface  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - build dependency is not installed in tests

    class BuildHookInterface:  # type: ignore[no-redef]
        def __init__(
            self,
            *args,
            root: str = ".",
            directory: str = ".",
            target_name: str = "",
            config: dict[str, object] | None = None,
            **kwargs,
        ) -> None:
            del args, kwargs
            self.root = root
            self.directory = directory
            self.target_name = target_name
            self.config = config or {}


DEFAULT_SKILLS_SOURCE_DIR_NAME = "skills"
DEFAULT_SKILLS_TARGET_DIR = "resources/configs/default/skills"
CANNBOT_SOURCE_DIR = "/workspace/code/cannbot-skills"
CANNBOT_SKILLS_DIR_ENV = "CANNBOT_SKILLS_DIR"
CANNBOT_TARGET_DIR = "resources/configs/default/cannbot-skills"
CANNBOT_EXCLUDE_DIRS = {".git", "__pycache__", "evals", "docs", ".github"}
CANNBOT_EXCLUDE_SUFFIXES = (".jsonl",)
ENV_GIT_COMMIT = "MSAGENT_GIT_COMMIT"
ENV_BUILD_DATE = "MSAGENT_BUILD_DATE"
ENV_REPO_URL = "MSAGENT_REPO_URL"
VERSION_INFO_FILE_NAME = "version.info"


class CustomBuildHook(BuildHookInterface):
    def clean(self, versions: list[str]) -> None:
        del versions
        generated_dir = Path(self.directory) / "msagent-build"
        shutil.rmtree(generated_dir, ignore_errors=True)

    def initialize(self, _version: str, build_data: dict[str, object]) -> None:
        force_include = build_data.setdefault("force_include", {})
        if not isinstance(force_include, dict):
            raise TypeError("build_data.force_include must be a dict[str, str]")

        generated_version_info = self._ensure_version_info_file()
        force_include[str(generated_version_info)] = self._version_info_distribution_path()

        bundled_skills_dir = self._ensure_bundled_skills_dir()
        if bundled_skills_dir is not None:
            force_include[str(bundled_skills_dir)] = DEFAULT_SKILLS_TARGET_DIR

        cannbot_dir = self._ensure_bundled_cannbot_dir()
        if cannbot_dir is not None:
            force_include[str(cannbot_dir)] = CANNBOT_TARGET_DIR

    def _ensure_version_info_file(self) -> Path:
        generated_dir = Path(self.directory) / "msagent-build" / "metadata"
        generated_dir.mkdir(parents=True, exist_ok=True)
        generated_version_info = generated_dir / VERSION_INFO_FILE_NAME

        parser = configparser.ConfigParser()
        parser["PACKAGE"] = {
            "Version": self._read_repo_version_info().get("version", "").strip() or "unknown",
            "Commit": os.getenv(ENV_GIT_COMMIT, "").strip() or "unknown",
            "Date": os.getenv(ENV_BUILD_DATE, "").strip() or "unknown",
            "Repo": os.getenv(ENV_REPO_URL, "").strip() or "https://gitcode.com/Ascend/msagent",
        }
        with generated_version_info.open("w", encoding="utf-8", newline="\n") as f:
            parser.write(f)
        return generated_version_info

    def _read_repo_version_info(self) -> dict[str, str]:
        version_info_path = Path(self.root) / VERSION_INFO_FILE_NAME
        parser = configparser.ConfigParser()
        parser.read(version_info_path, encoding="utf-8")
        return dict(parser["PACKAGE"]) if parser.has_section("PACKAGE") else {}

    def _version_info_distribution_path(self) -> str:
        if self.target_name == "sdist":
            return VERSION_INFO_FILE_NAME
        return f"msagent/{VERSION_INFO_FILE_NAME}"

    def _ensure_bundled_skills_dir(self) -> Path | None:
        if self.target_name != "wheel":
            return None

        source_dir = Path(self.root) / DEFAULT_SKILLS_SOURCE_DIR_NAME
        if not source_dir.is_dir():
            return None

        generated_dir = Path(self.directory) / "msagent-build" / "skills"
        shutil.rmtree(generated_dir, ignore_errors=True)

        def _ignore(_path: str, names: list[str]) -> set[str]:
            ignored = {name for name in names if name in {".git", "__pycache__"}}
            ignored.update(name for name in names if name.endswith((".pyc", ".pyo")))
            return ignored

        shutil.copytree(source_dir, generated_dir, ignore=_ignore)
        return generated_dir

    def _ensure_bundled_cannbot_dir(self) -> Path | None:
        """把 cannbot-skills 仓库（知识 md/代码模板）打进 wheel 的 resources 下，
        供 cannbot-skills MCP server 在无 CANNBOT_SKILLS_DIR 环境变量时按需读取。
        排除 .git/evals 大文件等与知识无关内容；源不存在时告警跳过，不阻塞构建。"""
        if self.target_name != "wheel":
            return None

        source = Path(os.environ.get(CANNBOT_SKILLS_DIR_ENV, CANNBOT_SOURCE_DIR))
        if not source.is_dir():
            print(f"[hatch] WARN: cannbot-skills 未找到（{source}），跳过 cannbot 知识打包", flush=True)
            return None

        generated_dir = Path(self.directory) / "msagent-build" / "cannbot-skills"
        shutil.rmtree(generated_dir, ignore_errors=True)

        total = 0
        for src in source.rglob("*"):
            rel = src.relative_to(source)
            if any(part in CANNBOT_EXCLUDE_DIRS for part in rel.parts):
                continue
            if src.is_dir():
                continue
            if src.suffix in CANNBOT_EXCLUDE_SUFFIXES:
                continue
            dst = generated_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            total += 1

        print(f"[hatch] cannbot-skills bundled: {total} files -> {generated_dir}", flush=True)
        return generated_dir
