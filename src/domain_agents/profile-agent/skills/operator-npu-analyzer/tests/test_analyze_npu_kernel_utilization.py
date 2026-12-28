import csv
import json
import subprocess
import sys
from pathlib import Path

from scripts.analyze_npu_kernel_utilization import analyze


HEADERS = [
    "Name",
    "Accelerator Core",
    "Input Shapes",
    "Input Data Types",
    "Duration(us)",
    "Wait Time(us)",
    "aic_mac_ratio",
    "aic_mte2_ratio",
    "aiv_vec_ratio",
    "cube_utilization(%)",
]


def write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADERS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def row(name: str, duration: float, *, wait: float = 0, mac: float = 0,
        mte2: float = 0, vec: float = 0, cube: float = 1) -> dict[str, object]:
    return {
        "Name": name,
        "Accelerator Core": "AI_VECTOR_CORE",
        "Input Shapes": "1;4096",
        "Input Data Types": "FLOAT",
        "Duration(us)": duration,
        "Wait Time(us)": wait,
        "aic_mac_ratio": mac,
        "aic_mte2_ratio": mte2,
        "aiv_vec_ratio": vec,
        "cube_utilization(%)": cube,
    }


def test_repeated_short_kernel_is_ranked_with_wait_evidence(tmp_path: Path):
    csv_path = write_csv(tmp_path / "kernel_details.csv", [
        row("AddKernel", 2, wait=20, cube=1) for _ in range(5)
    ])

    report = analyze(csv_path, min_duration_us=50, min_calls=2,
                     short_kernel_us=50, bound_ratio=0.8)

    kernel = report["kernels"][0]
    assert kernel["status"] == "repeated_short_kernel_candidate"
    assert kernel["calls"] == 5
    assert kernel["total_duration_us"] == 10.0
    assert kernel["total_wait_time_us"] == 100.0


def test_pipeline_balance_candidate_uses_non_scalar_ratios(tmp_path: Path):
    csv_path = write_csv(tmp_path / "kernel_details.csv", [
        row("LongKernel", 30, vec=0.2, cube=99),
        row("LongKernel", 30, vec=0.2, cube=99),
    ])

    report = analyze(csv_path, min_duration_us=50, min_calls=2,
                     short_kernel_us=10, bound_ratio=0.8)

    kernel = report["kernels"][0]
    assert kernel["status"] == "pipeline_balance_candidate"
    assert kernel["top_non_scalar_pmu_ratio"] == 0.2


def test_cube_utilization_does_not_create_candidate(tmp_path: Path):
    csv_path = write_csv(tmp_path / "kernel_details.csv", [
        row("CubeKernel", 100, mac=0.95, cube=1),
    ])

    report = analyze(csv_path, min_duration_us=50, min_calls=2,
                     short_kernel_us=10, bound_ratio=0.8)

    kernel = report["kernels"][0]
    assert kernel["status"] == "not_flagged"
    assert kernel["mean_cube_utilization_pct"] == 1.0


def test_cli_writes_json_report(tmp_path: Path):
    csv_path = write_csv(tmp_path / "kernel_details.csv", [row("K", 1)])
    output = tmp_path / "report.json"
    script = Path(__file__).parents[1] / "scripts" / "analyze_npu_kernel_utilization.py"

    result = subprocess.run(
        [sys.executable, str(script), str(csv_path), "--output", str(output)],
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout == ""
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["valid_row_count"] == 1
    assert report["source"] == str(csv_path)
