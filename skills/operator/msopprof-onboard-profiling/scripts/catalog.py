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

"""Catalog definitions shared by the msOpProf readers and lookup CLI."""

import json
from fnmatch import fnmatchcase
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
PLATFORMS = {"A2": "A2-A3", "A3": "A2-A3", "A2-A3": "A2-A3", "A5": "A5"}
BASIC_PAYLOAD_KEYS = {
    "device_id": "device_id",
    "op_name": "name",
    "op_type": "op_type",
    "task_duration_us": "duration",
    "block_dim": "block_dim",
    "mix_block_dim": "mix_block_dim",
    "pid": "pid",
    "current_frequency_mhz": "cur_freq",
    "rated_frequency_mhz": "rated_freq",
}


def load_catalog(name):
    return json.loads((ASSETS / f"{name}-catalog.json").read_text(encoding="utf-8"))


def csv_section_for_name(filename, sections):
    if filename == "summary.csv":
        return "OpBasicInfo"
    return next(
        (name for name, definition in sections.items() if fnmatchcase(filename, definition["file_pattern"])),
        None,
    )


def metric_definition(field, platform):
    """Resolve grouped product formula/dependencies only when the product is known."""
    details = field.get("platform_details", [])
    if platform:
        group = PLATFORMS[platform]
        if group not in field["platforms"]:
            return None
        matches = [detail for detail in details if group in detail["platforms"]]
        base = {key: value for key, value in field.items() if key != "platform_details"}
        for detail in matches:
            base.update({key: value for key, value in detail.items() if key != "platforms"})
        return base
    return field


def visual_records(summary):
    """Index features and documented fields backed by visualization sections."""
    timeline_format = load_catalog("timeline")["format"]
    for name, record in summary["record_types"].items():
        sources = [source for source in record.get("sources", []) if "section_id" in source]
        if not sources:
            continue
        fields = dict(record.get("visualization_fields", record.get("fields", {})))
        if name == "OpBasicInfo":
            for metric, key in BASIC_PAYLOAD_KEYS.items():
                fields[key] = summary["fields"][metric]
        if any(source["section_id"] == 2 for source in sources):
            fields.update({
                key: {"meaning": meaning} for key, meaning in timeline_format["root_fields"].items()
            })
            fields.update({
                f"traceEvents[].{key}": {"meaning": meaning}
                for key, meaning in timeline_format["event_fields"].items()
            })
        for source in sources:
            field = source.get("field")
            if field:
                fields.setdefault(field, {"meaning": source.get("meaning", record["description"])})
        yield name, {**record, "sources": sources, "fields": fields}


def emit_json(result):
    print(json.dumps(result, ensure_ascii=False, indent=2))
