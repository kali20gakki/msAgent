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

"""Look up definitions without running the profiler."""

import argparse

from catalog import PLATFORMS, emit_json, load_catalog, metric_definition, visual_records


def lookup(source, section, field, platform):
    if source == "csv":
        sections = load_catalog("metric")["sections"]
        records = {
            name: {
                "file_pattern": definition["file_pattern"],
                "fields": {
                    entry["name"]: resolved
                    for entry in definition["fields"]
                    if (resolved := metric_definition(entry, platform)) is not None
                },
            }
            for name, definition in sections.items()
        }
    else:
        records = dict(visual_records(load_catalog("summary")))
        if platform:
            products = ("A2", "A3") if platform == "A2-A3" else (platform,)
            records = {
                name: definition for name, definition in records.items()
                if any(product in definition.get("platforms", ()) for product in products)
            }

    if section and section not in records:
        raise ValueError(f"未知指标组 {section}，可选值为 {', '.join(records)}")
    if section:
        records = {section: records[section]}
    if field:
        records = {
            name: {
                **definition,
                "fields": {
                    key: value for key, value in definition["fields"].items()
                    if field.casefold() in (key.casefold(), key.rsplit(".", 1)[-1].casefold())
                },
            }
            for name, definition in records.items()
        }
        records = {name: definition for name, definition in records.items() if definition["fields"]}
        if not records:
            raise ValueError(f"目录没有符合条件的字段 {field}，可检查实际产物的字段")
    return {"source": source, "platform": platform, "sections": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("csv", "visualization"), default="csv")
    parser.add_argument("--section", help="CSV 指标组或可视化特性")
    parser.add_argument("--field", help="CSV 列名或可视化字段路径")
    parser.add_argument("--platform", choices=PLATFORMS)
    args = parser.parse_args()
    try:
        emit_json(lookup(args.source, args.section, args.field, args.platform))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
