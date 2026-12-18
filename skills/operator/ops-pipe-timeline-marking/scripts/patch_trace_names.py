#!/usr/bin/env python3
"""Patch timeline region names in old msopprof outputs.

Old msopprof versions do not understand trace_config.descid_display for
PipeTimeline. This script applies the same mapping after collection:

    Region<id>  -> mapped name
    region_<id> -> mapped name

Point events (MarkStamp<id> / Mark 0x<id>) are intentionally left
untouched so downstream trace analysis can still identify them.

It can patch:
  - trace.json
  - visualize_data.bin (the TRACE section, type == 2)

Usage:
  python3 patch_trace_names.py --trace trace.json --mapping trace_config.json
  python3 patch_trace_names.py --trace trace.json --bin visualize_data.bin \
      --mapping trace_config.json --out-dir patched
  python3 patch_trace_names.py --trace trace.json --mapping trace_config.json --in-place

By default it writes <name>.patched.<suffix> next to the input; it never
overwrites the input unless --in-place is given.
"""
import argparse
import json
import re
import struct
import sys
from pathlib import Path

TRACE_SECTION_TYPE = 2
HEADER = struct.Struct("<QBBBB")
ALIGN = 8

REGION_RE = re.compile(r"^(?:Region|region_)(\d+)$")


def load_mapping(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    display = None
    if isinstance(data, dict):
        for key in ("trace_config", "mc2_trace_config"):
            section = data.get(key)
            if isinstance(section, dict) and isinstance(section.get("descid_display"), dict):
                display = section["descid_display"]
                break
        if display is None and isinstance(data.get("descid_display"), dict):
            display = data["descid_display"]
    if display is None:
        raise ValueError("mapping file must contain trace_config.descid_display")
    mapping = {}
    for key, value in display.items():
        try:
            region_id = int(str(key), 0)
        except ValueError as exc:
            raise ValueError(f"invalid region id: {key!r}") from exc
        if not 0 <= region_id <= 0x3FF:
            raise ValueError(f"region id out of range [0, 1023]: {key!r}")
        if not isinstance(value, str):
            raise ValueError(f"mapping value for {key!r} must be a string")
        mapping[region_id] = value
    return mapping


def patch_name(name, mapping, stats):
    match = REGION_RE.match(name)
    if match:
        region_id = int(match.group(1))
        if region_id in mapping:
            stats["region"] += 1
            return mapping[region_id]
        stats["unmatched"] += 1
    return name


def patch_trace_json(path, mapping, out_path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    events = data.get("traceEvents")
    if not isinstance(events, list):
        raise ValueError("trace json has no traceEvents array")
    stats = {"region": 0, "unmatched": 0}
    for event in events:
        if isinstance(event, dict) and isinstance(event.get("name"), str):
            event["name"] = patch_name(event["name"], mapping, stats)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return stats


def patch_bin(path, mapping, out_path):
    raw = Path(path).read_bytes()
    pos = 0
    sections = []
    patched_sections = 0
    stats = {"region": 0, "unmatched": 0}
    while pos < len(raw):
        if pos + HEADER.size > len(raw):
            raise ValueError(f"truncated visualize_data.bin at offset {pos}")
        content_size, typ, padding, version, reverse = HEADER.unpack(raw[pos:pos + HEADER.size])
        body_start = pos + HEADER.size
        body_end = body_start + content_size
        if body_end > len(raw):
            raise ValueError(f"invalid section size at offset {pos}")
        body = raw[body_start:body_end]
        if typ == TRACE_SECTION_TYPE:
            try:
                trace = json.loads(body.rstrip(b"\x00").decode("utf-8"))
            except Exception as exc:
                raise ValueError(f"cannot parse TRACE section at offset {pos}: {exc}") from exc
            for event in trace.get("traceEvents", []):
                if isinstance(event, dict) and isinstance(event.get("name"), str):
                    event["name"] = patch_name(event["name"], mapping, stats)
            new_body = json.dumps(trace, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            new_padding = (ALIGN - (len(new_body) % ALIGN)) % ALIGN
            new_body += b"\x00" * new_padding
            sections.append(HEADER.pack(len(new_body), typ, new_padding, version, reverse) + new_body)
            patched_sections += 1
        else:
            sections.append(raw[pos:body_end])
        pos = body_end
    if patched_sections == 0:
        raise ValueError("no TRACE section found in visualize_data.bin")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"".join(sections))
    stats["sections"] = patched_sections
    return stats


def default_out(path, in_place):
    if in_place:
        return path
    suffix = path.suffix
    return path.with_name(path.stem + ".patched" + suffix)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True, help="trace.json from old msopprof")
    parser.add_argument("--bin", help="optional visualize_data.bin")
    parser.add_argument("--mapping", required=True, help="trace_config json")
    parser.add_argument("--out-dir", help="output directory; default is next to input")
    parser.add_argument("--in-place", action="store_true", help="overwrite input files")
    args = parser.parse_args()

    mapping = load_mapping(args.mapping)
    trace_path = Path(args.trace)
    trace_out = Path(args.out_dir) / trace_path.name if args.out_dir else default_out(trace_path, args.in_place)
    stats = patch_trace_json(trace_path, mapping, trace_out)
    print(f"trace: {trace_path} -> {trace_out}")
    print(f"  region renamed: {stats['region']}, unmatched region: {stats['unmatched']}")

    if args.bin:
        bin_path = Path(args.bin)
        bin_out = Path(args.out_dir) / bin_path.name if args.out_dir else default_out(bin_path, args.in_place)
        bstats = patch_bin(bin_path, mapping, bin_out)
        print(f"bin:   {bin_path} -> {bin_out}")
        print(f"  TRACE sections: {bstats['sections']}, region renamed: {bstats['region']}, "
              f"unmatched region: {bstats['unmatched']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
