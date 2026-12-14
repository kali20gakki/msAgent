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

"""Read msOpProf visualization sections and query their original metric values."""

import argparse
import json
import struct
from collections import defaultdict
from pathlib import Path

from catalog import emit_json, load_catalog, visual_records

# Layout in msOpProf's csrc/op_profiling/common/visualize.h.
HEADER = struct.Struct("<QBBBB")
SOURCE_PATH_BYTES = 4096
SECTION_NAMES = {
    1: "Code",
    2: "Trace",
    3: "FileApi",
    4: "InstrApi",
    5: "OpBasicInfo",
    6: "ComputeLoadFigure",
    7: "ComputeLoadTable",
    8: "StorageAccessHeatMap",
    9: "StorageAccessTable",
    12: "Occupancy",
    13: "Roofline",
    14: "CachelineHeatMap",
    15: "TopStallReason",
}
TABLE_HEADERS = ("head_name", "header_name")


def read_sections(path, selected_sections):
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(0)
        if not size:
            raise ValueError("可视化文件为空")
        while stream.tell() < size:
            offset = stream.tell()
            header = stream.read(HEADER.size)
            if len(header) != HEADER.size:
                raise ValueError(f"字节 {offset} 处的区段头被截断")
            length, section, padding, version, _reserved = HEADER.unpack(header)
            path_size = SOURCE_PATH_BYTES if section == 1 else 0
            payload_offset = stream.tell() + path_size
            end = payload_offset + length
            if padding > 3 or padding > length or length % 4 or end > size:
                raise ValueError(f"字节 {offset} 处的区段 {section} 长度无效")
            selected = not selected_sections or section in selected_sections
            if selected:
                frame = {
                    "section": section, "name": SECTION_NAMES.get(section),
                    "offset": offset, "version": version, "payload_bytes": length - padding,
                }
                if section == 1:
                    source = stream.read(path_size).split(b"\0", 1)[0]
                    frame["source_path"] = source.decode("utf-8", errors="replace")
                if section in SECTION_NAMES:
                    data = stream.read(length - padding)
                    try:
                        frame["payload"] = (
                            data.decode("utf-8", errors="replace") if section == 1 else json.loads(data)
                        )
                    except (ValueError, RecursionError) as error:
                        frame["error"] = f"区段 {section} 在字节 {offset} 解码失败: {error}"
                yield frame
            stream.seek(end)


def table_metrics(record, path, schema_path):
    headers = next((record[key] for key in TABLE_HEADERS if isinstance(record.get(key), list)), None)
    rows = record.get("row")
    if headers is None or not isinstance(rows, list):
        return
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("value"), list):
            continue
        values = row["value"]
        if "name" in row and len(headers) == len(values) + 1:
            names = headers[1:]
        else:
            names = headers
        if len(names) != len(values):
            continue
        context = {"row_name": row["name"]} if "name" in row else {}
        for column, (name, value) in enumerate(zip(names, values)):
            if isinstance(name, str):
                yield name, f"{schema_path}.row[].{name}", f"{path}.row[{index}].value[{column}]", value, context


def metric_values(value, path="", schema_path=""):
    """Walk JSON fields and expose named chart values and table cells as metrics."""
    if isinstance(value, dict):
        yield from table_metrics(value, path, schema_path)
        name = value.get("name")
        if isinstance(name, str) and "value" in value:
            context = {key: value[key] for key in ("unit", "block_id", "block_type") if key in value}
            yield name, f"{schema_path}.{name}", f"{path}.value", value["value"], context
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else key
            child_schema = f"{schema_path}.{key}" if schema_path else key
            yield key, child_schema, child_path, child, {}
            yield from metric_values(child, child_path, child_schema)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from metric_values(child, f"{path}[{index}]", f"{schema_path}[]")


def inspect_visualization(path, *, sections=(), feature=None, field=None, max_matches=20, include_payloads=False):
    summary = load_catalog("summary")
    records = dict(visual_records(summary))
    section_records = defaultdict(dict)
    for name, record in records.items():
        for source in record["sources"]:
            section_records[source["section_id"]][name] = record["fields"]
    selection = set(sections)
    if feature:
        if feature not in records:
            raise ValueError(f"未知可视化特性 {feature}，可选值为 {', '.join(records)}")
        feature_sections = {source["section_id"] for source in records[feature]["sources"]}
        selection = selection & feature_sections if selection else feature_sections
        if not selection:
            raise ValueError(f"所选区段与 {feature} 没有交集")

    query = field.casefold() if field else None
    result = {"file": str(path), "sections": [], "matches": [], "match_count": 0, "warnings": []}
    for frame in read_sections(path, selection):
        section = frame["section"]
        definitions = section_records[section]
        frame["related_features"] = list(definitions)
        payload = frame.get("payload")
        if "error" in frame:
            result["warnings"].append(frame["error"])
        elif isinstance(payload, (dict, list)):
            fields = set()
            for name, schema, location, value, context in metric_values(payload):
                fields.add(schema)
                if query is None:
                    continue
                if query not in (name.casefold(), schema.casefold(), location.casefold()):
                    if not schema.casefold().endswith(f".{query}"):
                        continue
                result["match_count"] += 1
                if len(result["matches"]) < max_matches:
                    entries = definitions.items()
                    if feature:
                        entries = ((feature, definitions[feature]),)
                    metadata = {}
                    for group, fields_by_name in entries:
                        definitions_for_value = {
                            key: definition for key, definition in fields_by_name.items()
                            if schema == key or schema.endswith(f".{key}")
                        }
                        if definitions_for_value:
                            metadata[group] = definitions_for_value
                    result["matches"].append({
                        "section": section, "offset": frame["offset"], "path": location,
                        "metric": name, "value": value, "context": context, "definitions": metadata,
                    })
            frame["fields"] = sorted(fields)
        if not include_payloads:
            frame.pop("payload", None)
        result["sections"].append(frame)

    result["matches_omitted"] = result["match_count"] - len(result["matches"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--section", type=int, action="append", default=[], help="可重复指定区段 ID")
    parser.add_argument("--feature", help="例如 Roofline、Occupancy 或 PcSampling")
    parser.add_argument("--field", help="原生键、图表指标名或字段路径")
    parser.add_argument("--max-matches", type=int, default=20)
    parser.add_argument("--include-payloads", action="store_true")
    args = parser.parse_args()
    if args.max_matches < 0:
        parser.error("--max-matches 必须为非负数")
    try:
        result = inspect_visualization(
            args.file, sections=args.section, feature=args.feature, field=args.field,
            max_matches=args.max_matches, include_payloads=args.include_payloads,
        )
    except (OSError, ValueError, RecursionError) as error:
        parser.error(str(error))
    emit_json(result)
    if result["warnings"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
