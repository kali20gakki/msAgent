import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest


SKILL = Path(__file__).resolve().parents[4] / "skills/operator/ascendc-device-tracing"
COLLECT = SKILL / "scripts/stage_trace.py"
CHECK = SKILL / "scripts/check_trace.py"
TRACE = runpy.run_path(str(COLLECT))


class StageTraceTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "requires a C++ compiler")
    def test_bundled_layout_to_export_and_reparse(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            source = work / "fixture.cpp"
            source.write_text(
                """
#include "stage_trace_device.h"
#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>

int main() {
    static_assert(StageTrace::CAPACITY == 256, "default capacity changed");
    static_assert(StageTrace::LANE_BYTES == 8704, "default lane size changed");
    unsigned count = 0;
    STAGE_TRACE_BEGIN("compute_issue", ++count);
    STAGE_TRACE_END("compute_issue", ++count);
    if (count || StageTrace::UserBytes(17, 1) != 17) return 3;

    const uint64_t start = 100;
    const uint64_t eventCount = 2;
    const uint64_t slot = 0;
    const uint64_t header[StageTrace::HEADER_WORDS]{
        StageTrace::MAGIC, StageTrace::VERSION, StageTrace::LANE_BYTES, StageTrace::CAPACITY,
        eventCount, 0, 1, 0, start, 50000000, 0, 1, slot,
        StageTrace::RECORD_BYTES, StageTrace::HEADER_BYTES, StageTrace::MAGIC ^ eventCount ^ start ^ slot,
    };
    const uint64_t label = StageTrace::LabelHash("compute_issue");
    const uint64_t events[]{120, label, 0, 0, 170, label, 1, 0};
    const std::string path = std::string(std::getenv("STAGE_TRACE_DIR"))
        + "/rank0_pid" + std::to_string(getpid()) + "_dev0_launch0_target_entry.bin";
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    out.write(reinterpret_cast<const char*>(events), sizeof(events));
    out.close();
    return out ? 0 : 4;
}
""",
                encoding="utf-8",
            )
            executable = work / "fixture"
            subprocess.run(
                ["c++", "-std=c++14", "-I", str(SKILL / "assets/include"), str(source), "-o", str(executable)],
                check=True,
                capture_output=True,
                text=True,
            )
            output = work / "trace.json"
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            subprocess.run(
                [sys.executable, str(COLLECT), "run", "--source", str(work), "-o", str(output), "--", str(executable)],
                cwd=work,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            trace = json.loads(output.read_text(encoding="utf-8"))
            intervals = [event for event in trace["traceEvents"] if event["ph"] == "X"]
            self.assertEqual(len(intervals), 1)
            event = intervals[0]
            self.assertEqual(event["name"], "compute_issue")
            self.assertEqual(event["args"]["locations"][0]["file"], str(source.resolve()))
            self.assertAlmostEqual(event["ts"], 0.4)
            self.assertAlmostEqual(event["dur"], 1.0)

            exported = work / "reexport.json"
            subprocess.run(
                [sys.executable, str(COLLECT), "parse", trace["otherData"]["raw_dir"], "-o", str(exported)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(json.loads(exported.read_text(encoding="utf-8")), trace)
            subprocess.run(
                [sys.executable, str(CHECK), str(exported), "--op", "target_entry", "--stage", "compute_issue"],
                check=True,
                capture_output=True,
                text=True,
            )

    @unittest.skipUnless(shutil.which("c++"), "requires a C++ compiler")
    def test_expanded_recorder_keeps_kernel_end_on_overflow(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "kernel_operator.h").write_text(
                """
#pragma once
#include <cstdint>
#define __aicore__
#define __gm__
#define __BLOCK_LOCAL__
inline constexpr int PIPE_ALL = 0;
namespace AscendC {
inline uint8_t* GetUserWorkspace(uint8_t* workspace) { return workspace; }
constexpr int AIC = 0;
inline uint64_t GetSystemCycle() { static uint64_t ticks = 100; return ticks++; }
inline uint32_t GetBlockIdx() { return 0; }
enum class CacheLine { ENTIRE_DATA_CACHE };
template <typename T> struct GlobalTensor {
    T* data;
    void SetGlobalBuffer(T* ptr) { data = ptr; }
    T& operator()(uint64_t offset) { return data[offset]; }
};
template <typename T, CacheLine> void DataCacheCleanAndInvalid(GlobalTensor<T>&) {}
}
inline int g_coreType = AscendC::AIC;
""",
                encoding="utf-8",
            )
            source = work / "fixture.cpp"
            source.write_text(
                """
#include "stage_trace_device.h"
#include <fstream>
#include <vector>

int main() {
    using namespace StageTrace;
    static_assert(CAPACITY == 512 && LANE_BYTES == 16896, "expanded lane size is incorrect");
    uint64_t total;
    if (!TryWorkspaceBytes(512, 17, 24, total) || total != 1024 + 1188 * 1024) return 1;
    if (TryWorkspaceBytes(0, UINT64_MAX, 24, total)) return 2;
    if (TryWorkspaceBytes(UINT64_MAX - 511, 0, 1, total)) return 3;
    // The collector can validate both layouts without the producer's compile definition.
    if (!ValidLaneSize(8704, 256, 256, 8704) || !ValidLaneSize(16896, 512, 512, 16896)) return 4;
    if (ValidLaneSize(8704, 512, 512, 8704) || ValidLaneSize(16896, 512, 512, 16895)) return 5;
    std::vector<uint64_t> storage(UserBytes(17, 1) / sizeof(uint64_t));
    storage[0] = 42;
    auto* workspace = reinterpret_cast<uint8_t*>(storage.data());
    STAGE_TRACE_INIT(workspace, 17, 1);
    for (uint64_t i = 0; i < CAPACITY / 2; ++i) {
        STAGE_TRACE_BEGIN("compute_issue", i);
        STAGE_TRACE_END("compute_issue", i);
    }
    STAGE_TRACE_FINISH();
    if (storage[0] != 42 || storage[Align(17) / 8 + 5] != 2) return 6;
    std::ofstream out("rank0_pid1_dev0_launch0_target_entry.bin", std::ios::binary);
    out.write(reinterpret_cast<const char*>(workspace + Align(17)), HEADER_BYTES + CAPACITY * RECORD_BYTES);
    out.close();
    return out ? 0 : 7;
}
""",
                encoding="utf-8",
            )
            executable = work / "fixture"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-DSTAGE_TRACE_ENABLED=1",
                    "-DSTAGE_TRACE_EVENTS_PER_LANE=512",
                    "-I",
                    str(work),
                    "-I",
                    str(SKILL / "assets/include"),
                    str(source),
                    "-o",
                    str(executable),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run([str(executable)], cwd=work, check=True)
            parse_directory = TRACE["parse_directory"]
            trace = parse_directory(work, TRACE["collect_points"](work), work / "expanded.json")
            intervals = [event["name"] for event in trace["traceEvents"] if event["ph"] == "X"]
            self.assertEqual(intervals.count("compute_issue"), 255)
            self.assertEqual(intervals.count("kernel"), 1)
            self.assertEqual(trace["otherData"]["diagnostics"], ["AIC0 launch0 dropped 2 events"])

    def test_rejects_files_without_a_valid_lane(self):
        header = TRACE["HEADER"]
        record = TRACE["RECORD"]
        magic = TRACE["MAGIC"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lane.bin"
            cases = [
                (8704, 512, 1, record.pack(101, 0, 0, 0)),
                (512, 1, 1, record.pack(101, 0, 0, 0)),
                (16896, 512, 513, b""),
                (16896, 512, 1, b""),
            ]
            for stride, capacity, count, payload in cases:
                with self.subTest(stride=stride, capacity=capacity, count=count):
                    path.write_bytes(
                        header.pack(
                            magic,
                            1,
                            stride,
                            capacity,
                            count,
                            0,
                            1,
                            0,
                            100,
                            50000000,
                            0,
                            1,
                            0,
                            record.size,
                            header.size,
                            magic ^ count ^ 100,
                        )
                        + payload
                    )
                    with self.assertRaisesRegex(ValueError, "no valid"):
                        list(TRACE["read_lanes"](path))

    def test_keeps_good_lanes_when_a_lane_is_truncated(self):
        header = TRACE["HEADER"]
        record = TRACE["RECORD"]
        magic = TRACE["MAGIC"]
        label = TRACE["label_hash"]("compute_issue")
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            lane = header.pack(
                magic, 1, 8704, 256, 2, 0, 1, 0, 100, 50000000, 0, 1, 0, record.size, header.size, magic ^ 2 ^ 100
            )
            lane += record.pack(120, label, 0, 0) + record.pack(170, label, 1, 0)
            (work / "rank0_pid1_dev0_launch0_target_entry.bin").write_bytes(lane + lane[:64])
            (work / "probe.cpp").write_text('STAGE_TRACE_BEGIN("compute_issue", 0);\n', encoding="utf-8")
            trace = TRACE["parse_directory"](work, TRACE["collect_points"](work), work / "trace.json")
            intervals = [event["name"] for event in trace["traceEvents"] if event["ph"] == "X"]
            self.assertEqual(intervals, ["compute_issue"])
            self.assertEqual(trace["otherData"]["lanes"], 1)
            self.assertEqual(trace["otherData"]["diagnostics"], [])

    def test_skips_a_bad_lane_header_and_keeps_scanning(self):
        header = TRACE["HEADER"]
        record = TRACE["RECORD"]
        magic = TRACE["MAGIC"]
        label = TRACE["label_hash"]("compute_issue")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lane.bin"
            lane = header.pack(
                magic, 1, 8704, 256, 2, 0, 1, 0, 100, 50000000, 0, 1, 0, record.size, header.size, magic ^ 2 ^ 100
            )
            lane += record.pack(120, label, 0, 0) + record.pack(170, label, 1, 0)
            path.write_bytes(b"\x00" * header.size + lane)
            lanes = list(TRACE["read_lanes"](path))
            self.assertEqual(len(lanes), 1)
            self.assertEqual(lanes[0]["records"], [(120, label, 0, 0), (170, label, 1, 0)])

    def test_failed_workload_status_survives_reexport(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            output = work / "trace.json"
            run = subprocess.run(
                [
                    sys.executable,
                    str(COLLECT),
                    "run",
                    "--source",
                    str(work),
                    "-o",
                    str(output),
                    "--",
                    sys.executable,
                    "-c",
                    "raise SystemExit(7)",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(run.returncode, 7, run.stderr)
            trace = json.loads(output.read_text(encoding="utf-8"))
            exported = work / "reexport.json"
            parsed = subprocess.run(
                [sys.executable, str(COLLECT), "parse", trace["otherData"]["raw_dir"], "-o", str(exported)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(parsed.returncode, 7, parsed.stderr)
            self.assertEqual(json.loads(exported.read_text(encoding="utf-8")), trace)
