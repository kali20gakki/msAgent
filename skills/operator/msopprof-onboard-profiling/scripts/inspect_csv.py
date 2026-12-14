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

"""Identify and inspect msOpProf on-device CSV files."""

import argparse
import csv
from pathlib import Path

from catalog import PLATFORMS, csv_section_for_name, emit_json, load_catalog, metric_definition


def identify_section(path, header, sections, section):
    if section:
        if section not in sections:
            raise ValueError(f"未知指标组 {section}，可选值为 {', '.join(sections)}")
        return section
    named = csv_section_for_name(path.name, sections)
    if named:
        return named
    candidates = [
        name for name, definition in sections.items()
        if header in definition["platform_headers"].values()
    ]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"无法按文件名和表头唯一确定指标组，请用 --section 指定（候选 {candidates}）")


def inspect_csv(path, *, section=None, platform=None, field=None, max_rows=0):
    sections = load_catalog("metric")["sections"]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = [column.strip() for column in next(reader, [])]
        trailing_delimiter = bool(header and not header[-1])
        if trailing_delimiter:
            header.pop()
        if not header or "" in header or len(set(header)) != len(header):
            raise ValueError("CSV 表头为空、存在空列名或重复列名")
        section = identify_section(path, header, sections, section)
        definition = sections[section]
        fields = {entry["name"]: entry for entry in definition["fields"]}
        if not fields.keys() & set(header):
            raise ValueError(f"CSV 表头没有 {section} 的已知列")
        header_names = set(header)
        optional = definition.get("optional_columns", {})
        candidates = [
            group for group, reference in definition["platform_headers"].items()
            if set(reference) <= header_names <= set(reference).union(optional.get(group, ()))
        ]
        if platform and candidates and PLATFORMS[platform] not in candidates:
            raise ValueError(f"表头匹配 {candidates}，与 --platform {platform} 不一致")
        resolved_platform = platform or (candidates[0] if len(candidates) == 1 else None)
        if field and field not in header:
            raise ValueError(f"{section} 的实际表头中没有字段 {field}")
        indices = [header.index(field)] if field else list(range(len(header)))
        columns = {}
        for index in indices:
            column = header[index]
            entry = fields.get(column)
            metadata = metric_definition(entry, resolved_platform) if entry else None
            columns[column] = {
                "definition": metadata,
                "status": "known" if metadata else ("not_applicable" if entry else "unknown"),
                "valid": 0,
                "na": 0,
                "empty": 0,
            }
        rows = []
        row_count = 0
        for row in reader:
            if trailing_delimiter and len(row) == len(header) + 1 and not row[-1].strip():
                row.pop()
            if len(row) != len(header):
                raise ValueError(f"CSV 第 {reader.line_num} 行有 {len(row)} 列，预期 {len(header)} 列")
            row_count += 1
            for index in indices:
                value = row[index].strip()
                status = "empty" if not value else ("na" if value == "NA" else "valid")
                columns[header[index]][status] += 1
            if len(rows) < max_rows:
                keys = dict(zip(header, row))
                values = {header[index]: row[index] for index in indices}
                for key in ("Op Name", "Device Id", "block_id", "sub_block_id"):
                    if key in keys:
                        values.setdefault(key, keys[key])
                rows.append({"line": reader.line_num, "values": values})
    return {
        "file": str(path), "section": section, "platform": resolved_platform,
        "header_platform_candidates": candidates,
        "unknown_columns": [name for name in header if name not in fields],
        "row_count": row_count, "columns": columns, "rows": rows,
        "rows_omitted": row_count - len(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--section")
    parser.add_argument("--platform", choices=PLATFORMS)
    parser.add_argument("--field")
    parser.add_argument("--max-rows", type=int, default=0, help="输出的原始行数，默认仅统计")
    args = parser.parse_args()
    if args.max_rows < 0:
        parser.error("--max-rows 必须为非负数")
    try:
        emit_json(inspect_csv(
            args.file, section=args.section, platform=args.platform,
            field=args.field, max_rows=args.max_rows,
        ))
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
