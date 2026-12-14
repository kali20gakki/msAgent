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

"""List on-device CSV, visualization, and trace files by result directory."""

import argparse
import os
from pathlib import Path

from catalog import csv_section_for_name, emit_json, load_catalog


def inspect_collection(path):
    if not path.is_dir():
        raise ValueError(f"结果路径必须为目录: {path}")
    sections = load_catalog("metric")["sections"]
    results = []
    unknown = []

    def raise_walk_error(error):
        raise error

    for directory, children, filenames in os.walk(path, onerror=raise_walk_error):
        children[:] = sorted(name for name in children if name != "simulator")
        folder = Path(directory)
        files = []
        for name in sorted(filenames):
            file = folder / name
            relative = file.relative_to(path).as_posix()
            section = csv_section_for_name(name, sections) if file.suffix == ".csv" else None
            if section:
                files.append({"file": name, "kind": "csv", "section": section})
            elif name in {"visualize_data.bin", "trace.json", "op_basic_info.txt"}:
                files.append({"file": name, "kind": name})
            elif file.suffix == ".csv":
                unknown.append(relative)
        if files:
            results.append({"directory": folder.relative_to(path).as_posix(), "files": files})
    return {"root": str(path), "results": results, "unrecognized_csv": unknown}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        emit_json(inspect_collection(args.directory))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
