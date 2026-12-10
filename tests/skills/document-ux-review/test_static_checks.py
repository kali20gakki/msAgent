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

"""Tests for document-ux-review offline precheck scripts."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[3] / "skills" / "minos" / "document-ux-review" / "scripts"


def _load(name: str):
    path = _SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


check_doc_links = _load("check_doc_links")
check_doc_images = _load("check_doc_images")
check_doc_commands = _load("check_doc_commands")
check_doc_paths = _load("check_doc_paths")


def test_check_doc_links_reports_missing_file_anchor_and_skips_remote(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "install.md").write_text("# Install\n\nRun the installer.\n", encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "\n".join(
            [
                "# Guide",
                "",
                "See [install](docs/install.md) and [missing](docs/missing.md#start).",
                "See [section](docs/install.md#missing).",
                "See [site](https://example.com/docs).",
                "",
                "```bash",
                "echo [not a link](docs/ignored.md)",
                "```",
            ]
        ),
        encoding="utf-8",
    )

    report = check_doc_links.check_repository(tmp_path)

    assert report["files"] == ["README.md", "docs/install.md"]
    assert report["remote_links_unchecked"] == 1
    kinds = {(issue["kind"], issue["target"]) for issue in report["issues"]}
    assert ("missing_file", "docs/missing.md") in kinds
    assert ("missing_anchor", "docs/install.md#missing") in kinds
    assert all("ignored.md" not in str(issue["target"]) for issue in report["issues"])


def test_check_doc_links_rejects_paths_outside_the_repository(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("[outside](../secret.md)\n", encoding="utf-8")

    report = check_doc_links.check_repository(tmp_path)

    assert report["issues"][0]["kind"] == "escapes_root"


def test_check_doc_commands_flags_placeholder_sudo_and_pipe(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text(
        "\n".join(
            [
                "```bash",
                "pip install <package>",
                "sudo apt install curl",
                "curl https://example.com/install.sh | bash",
                "# sudo commented out",
                "```",
                "",
                "```python",
                "sudo ignored()",
                "```",
            ]
        ),
        encoding="utf-8",
    )

    report = check_doc_commands.check_repository(tmp_path)
    found = {(item["kind"], item["command"]) for item in report["findings"]}

    assert ("placeholder", "pip install <package>") in found
    assert ("sudo", "sudo apt install curl") in found
    assert ("pipe_to_shell", "curl https://example.com/install.sh | bash") in found
    assert all("commented" not in item["command"] for item in report["findings"])
    assert all("ignored" not in item["command"] for item in report["findings"])


def test_image_check_reports_missing_local_files_and_skips_remote(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "shot.png").write_bytes(b"png")
    (docs / "guide.md").write_text(
        "\n".join(
            [
                "![present](shot.png)",
                "![gone](missing.png)",
                "![remote](https://example.com/a.png)",
                '<img src="also-missing.svg" alt="diagram">',
                "```",
                "![ignored](not-real.png)",
                "```",
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("[guide](docs/guide.md)\n", encoding="utf-8")

    report = check_doc_images.check_repository(tmp_path)
    found = {(item["kind"], item["target"]) for item in report["issues"]}

    assert ("missing_file", "missing.png") in found
    assert ("missing_file", "also-missing.svg") in found
    assert all("shot.png" not in item["target"] for item in report["issues"])
    assert all("not-real.png" not in item["target"] for item in report["issues"])
    assert report["remote_images_unchecked"] == 1


def test_path_check_follows_cd_and_ignores_output_redirection(tmp_path: Path) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "setup.py").write_text("print('ok')\n", encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "\n".join(
            [
                "```bash",
                "python scripts/setup.py",
                "cd scripts && python missing.py",
                "python scripts/setup.py > build.log",
                "curl https://example.com/install.sh | bash",
                "```",
            ]
        ),
        encoding="utf-8",
    )

    report = check_doc_paths.check_repository(tmp_path)
    found = {(item["kind"], item["path"]) for item in report["issues"]}

    assert ("missing_path", "missing.py") in found
    assert all("setup.py" not in item["path"] for item in report["issues"])
    assert all("build.log" not in item["path"] for item in report["issues"])
    assert all("install.sh" not in item["path"] for item in report["issues"])


def test_static_checks_return_zero_for_a_directory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "README.md").write_text("# Ok\n", encoding="utf-8")

    assert check_doc_links.main([str(tmp_path)]) == 0
    assert check_doc_images.main([str(tmp_path)]) == 0
    assert check_doc_commands.main([str(tmp_path)]) == 0
    assert check_doc_paths.main([str(tmp_path)]) == 0
    captured = capsys.readouterr()
    assert '"issues"' in captured.out
    assert '"findings"' in captured.out
