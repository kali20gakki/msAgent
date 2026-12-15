#!/usr/bin/env python3
"""Run an instrumented workload and export Ascend stage events as Chrome Trace JSON."""
import argparse
import ast
import collections
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

MAGIC = 0x3130454341525453
HEADER = struct.Struct('<16Q')
RECORD = struct.Struct('<4Q')
LANE_ALIGNMENT = 512
MIN_CAPACITY = 2
MAX_CAPACITY = (1 << 32) - 1
MASK = (1 << 64) - 1
POINT = re.compile(r'STAGE_TRACE_(?:BEGIN|END)(?:_SYNC)?\s*\(\s*("(?:[^"\\]|\\.)*")')
FILENAME = re.compile(r'rank(\d+)_pid(\d+)_dev(\d+)_launch(\d+)_(.+)\.bin$')


def label_hash(label):
    value = 14695981039346656037
    for byte in label.encode('utf-8'):
        value = ((value ^ byte) * 1099511628211) & MASK
    return value


def collect_points(source):
    points = {str(label_hash('kernel')): {'label': 'kernel', 'locations': []}}
    for p in sorted(Path(source).rglob('*')):
        if p.suffix not in ('.h', '.hpp', '.cpp', '.cc', '.c') or not p.is_file():
            continue
        text = p.read_text(encoding='utf-8')
        for match in POINT.finditer(text):
            label = ast.literal_eval(match.group(1))
            key = str(label_hash(label))
            if key in points and points[key]['label'] != label:
                raise ValueError('trace label hash collision: ' + label)
            item = points.setdefault(key, {'label': label, 'locations': []})
            item['locations'].append({'file': str(p), 'line': text.count('\n', 0, match.start()) + 1})
    return points


def read_lanes(path):
    data = Path(path).read_bytes()
    offset = 0
    found = False
    while offset + HEADER.size <= len(data):
        h = HEADER.unpack_from(data, offset)
        magic, version, stride, capacity, count, dropped, kind, block, entry, hz, original, cores, slot, recsize, hdrsize, checksum = h
        lane_bytes = HEADER.size + capacity * RECORD.size
        expected_stride = (lane_bytes + LANE_ALIGNMENT - 1) // LANE_ALIGNMENT * LANE_ALIGNMENT
        end = offset + HEADER.size + count * RECORD.size
        if (magic != MAGIC or version != 1 or not MIN_CAPACITY <= capacity <= MAX_CAPACITY or
                count > capacity or stride != expected_stride or end > len(data) or
                recsize != RECORD.size or hdrsize != HEADER.size or kind not in (1, 2) or
                not 0 < cores <= MAX_CAPACITY or block >= (cores if kind == 1 else 2 * cores) or
                slot != (block if kind == 1 else cores + block) or
                hz not in (50000000, 1000000000) or
                checksum != (magic ^ count ^ entry ^ slot)):
            # Match the C++ host scanner: skip a bad lane and keep looking.
            offset += 8
            continue
        records = [RECORD.unpack_from(data, offset + HEADER.size + i * RECORD.size) for i in range(count)]
        found = True
        yield {'kind': 'AIC' if kind == 1 else 'AIV', 'block': block, 'entry': entry,
               'hz': hz, 'dropped': dropped, 'records': records, 'user_bytes': original}
        offset = end
    if not found:
        raise ValueError('no valid Ascend stage trace lane: ' + str(path))


def lane_order(lane):
    block = lane['block']
    return 3 * block if lane['kind'] == 'AIC' else 3 * (block // 2) + 1 + block % 2


def parse_directory(raw_dir, points, output, child_status=0):
    raw_dir = Path(raw_dir)
    lanes, diagnostics = [], []
    for p in sorted(raw_dir.glob('*.bin')):
        match = FILENAME.fullmatch(p.name)
        if not match:
            diagnostics.append('unrecognized raw file: ' + p.name)
            continue
        rank, process, device, launch = map(int, match.groups()[:4])
        try:
            decoded = list(read_lanes(p))
        except ValueError as error:
            diagnostics.append(str(error))
            continue
        for lane in decoded:
            lane.update(rank=rank, process=process, device=device, launch=launch, op=match.group(5))
            lanes.append(lane)
    origins = {}
    for lane in lanes:
        key = (lane['rank'], lane['process'], lane['device'])
        origins[key] = min(origins.get(key, lane['entry']), lane['entry'])
    processes = {key: i for i, key in enumerate(sorted(origins))}
    events, threads = [], set()
    for key, pid in processes.items():
        events.append({'ph': 'M', 'name': 'process_name', 'pid': pid,
                       'args': {'name': 'rank%d pid%d device%d' % key}})
    # Also emit tracks in display order for viewers that use first-seen ordering.
    lanes.sort(key=lambda lane: (lane['rank'], lane['process'], lane['device'],
                                 lane_order(lane), lane['launch']))
    intervals = 0
    for lane in lanes:
        key = (lane['rank'], lane['process'], lane['device'])
        pid = processes[key]
        tid = lane['block'] + (0 if lane['kind'] == 'AIC' else 100000)
        if (pid, tid) not in threads:
            order = lane_order(lane)
            # Some viewers ignore thread_sort_index and sort by name instead.
            # Zero padding keeps that order correct even for multi-digit core indices.
            events.append({'ph': 'M', 'name': 'thread_name', 'pid': pid, 'tid': tid,
                           'args': {'name': '%08d %s%d' % (order, lane['kind'], lane['block'])}})
            events.append({'ph': 'M', 'name': 'thread_sort_index', 'pid': pid, 'tid': tid,
                           'args': {'sort_index': order}})
            threads.add((pid, tid))
        if lane['dropped']:
            diagnostics.append('%s%d launch%d dropped %d events' %
                               (lane['kind'], lane['block'], lane['launch'], lane['dropped']))
        stacks = collections.defaultdict(list)
        for ticks, label_id, phase, index in lane['records']:
            point = points.get(str(label_id))
            if point is None:
                diagnostics.append('unknown label hash %d; use the matching source/map' % label_id)
                continue
            name = point['label']
            record_key = (label_id, index)
            if phase == 0:
                stacks[record_key].append(ticks)
            elif phase == 1 and stacks[record_key]:
                start = stacks[record_key].pop()
                duration = (ticks - start) & MASK
                # Keep raw device-counter origins within each process/device. No SyncAll alignment.
                events.append({'ph': 'X', 'cat': 'Ascend stage', 'name': name, 'pid': pid, 'tid': tid,
                               'ts': ((start - origins[key]) & MASK) * 1e6 / lane['hz'],
                               'dur': duration * 1e6 / lane['hz'],
                               'args': {'index': index, 'launch': lane['launch'], 'op': lane['op'],
                                        'rank': lane['rank'], 'clock_hz': lane['hz'],
                                        'locations': point.get('locations', [])}})
                intervals += 1
            else:
                diagnostics.append('unmatched/invalid end: %s launch%d %s%d' %
                                   (name, lane['launch'], lane['kind'], lane['block']))
        for (label_id, index), stack in stacks.items():
            if stack:
                diagnostics.append('unmatched begin: %s index%d launch%d' %
                                   (points[str(label_id)]['label'], index, lane['launch']))
    statuses = []
    for p in sorted(raw_dir.glob('*_status.json')):
        if p.name == 'run_status.json':
            continue
        try:
            status = json.loads(p.read_text(encoding='utf-8'))
            if not isinstance(status, dict):
                raise ValueError('expected an object')
        except (OSError, ValueError) as error:
            diagnostics.append(f'invalid collector status {p.name}: {error}')
            continue
        statuses.append(status)
        if status.get('error'):
            diagnostics.append(status['error'])
    if not lanes:
        diagnostics.append('No trace lanes: check the trace-enabled host/kernel build, installation, op filter and Host collector.')
    trace = {'traceEvents': events, 'displayTimeUnit': 'us',
             'otherData': {'format': 'Ascend stage trace v1', 'raw_dir': str(raw_dir.resolve()),
                           'intervals': intervals, 'lanes': len(lanes), 'child_exit_code': child_status,
                           'clock_alignment': 'device counter; independent origins per process/device; no cross-rank synchronization',
                           'measurement': 'scalar probes; no implicit pipeline barriers',
                           'diagnostics': sorted(set(diagnostics)), 'collectors': statuses}}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding='utf-8')
    return trace


def run(args):
    source = args.source.resolve()
    if not source.is_dir():
        raise ValueError(f'source directory does not exist: {source}')
    points = collect_points(source)
    command = args.command
    if command and command[0] == '--':
        command = command[1:]
    if not command:
        raise ValueError('run requires a workload after --')

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    raw = Path(tempfile.mkdtemp(prefix=output.stem + '_records_', dir=str(output.parent)))
    (raw / 'point_map.json').write_text(json.dumps(points, indent=2), encoding='utf-8')
    env = os.environ.copy()
    env['STAGE_TRACE_DIR'] = str(raw)
    env['STAGE_TRACE_MAX_LAUNCHES'] = str(args.max_launches)
    env['STAGE_TRACE_OP'] = args.op
    try:
        status = subprocess.call(command, env=env)
    except KeyboardInterrupt:
        status = 130
    except OSError as error:
        print(f'could not start workload: {error}', file=sys.stderr)
        status = 127
    if status < 0:
        status = 128 - status
    (raw / 'run_status.json').write_text(json.dumps({'child_exit_code': status}), encoding='utf-8')
    trace = parse_directory(raw, points, output, status)
    print('Ascend stage trace: %s (%d intervals, %d lanes)' %
          (output, trace['otherData']['intervals'], trace['otherData']['lanes']))
    for warning in trace['otherData']['diagnostics']: print('Ascend stage trace: ' + warning, file=sys.stderr)
    return status if status else (0 if trace['otherData']['intervals'] else 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='action', required=True)
    record = subs.add_parser('run', help='run a workload and write Chrome Trace JSON')
    record.add_argument('-o', '--output', default='trace.json')
    record.add_argument('--source', type=Path, required=True, help='root of the instrumented device sources')
    record.add_argument('--max-launches', type=int, default=8,
                        help='capture at most the first N matching calls per process (default: 8); does not run or skip warmup')
    record.add_argument('--op', default='', help='optional ACLNN entry-name substring')
    record.add_argument('command', nargs=argparse.REMAINDER)
    parse = subs.add_parser('parse', help='re-export existing raw records')
    parse.add_argument('raw_dir')
    parse.add_argument('-o', '--output', default='trace.json')
    args = parser.parse_args()
    try:
        if args.action == 'run':
            if args.max_launches < 1:
                parser.error('--max-launches must be positive')
            return run(args)
        raw = Path(args.raw_dir)
        points = json.loads((raw / 'point_map.json').read_text(encoding='utf-8'))
        status = json.loads((raw / 'run_status.json').read_text(encoding='utf-8'))['child_exit_code']
        trace = parse_directory(raw, points, args.output, status)
    except (OSError, ValueError, KeyError, SyntaxError) as error:
        print(f'Ascend stage trace: {error}', file=sys.stderr)
        return 1
    print('%s: %d intervals' % (args.output, trace['otherData']['intervals']))
    return status if status else (0 if trace['otherData']['intervals'] else 2)


if __name__ == '__main__':
    sys.exit(main())
