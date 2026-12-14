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

"""Exercise the shipped CLI entry points with small native-format inputs."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[3] / "skills/operator/msopprof-onboard-profiling/scripts"


def run_script(name, *args, check=True):
    return subprocess.run(
        [sys.executable, str(SCRIPTS / name), *map(str, args)],
        capture_output=True,
        text=True,
        check=check,
    )


def frame(section, value):
    payload = json.dumps(value).encode("utf-8")
    padding = -len(payload) % 4
    return struct.pack("<QBBBB", len(payload) + padding, section, padding, 1, 0) + payload + bytes(padding)


class TestMetricScripts(unittest.TestCase):
    def test_product_lookup_reads_platform_formula(self):
        formulas = {}
        for platform in ("A2", "A5"):
            result = run_script(
                "lookup_metric.py",
                "--section",
                "PipeUtilization",
                "--field",
                "aic_cube_ratio",
                "--platform",
                platform,
            )
            definitions = json.loads(result.stdout)["sections"]["PipeUtilization"]["fields"]
            formulas[platform] = definitions["aic_cube_ratio"]["formula"]
        self.assertIn("参考周期数", formulas["A2"])
        self.assertIn("总周期数", formulas["A5"])

    def test_timestamped_csv_keeps_zero_na_and_block_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "PipeUtilization_20261214.csv"
            path.write_text(
                "block_id,sub_block_id,aic_cube_ratio,\n0,0,0,\n1,0,NA,\n2,0,,\n",
                encoding="utf-8",
            )
            result = run_script("inspect_csv.py", path, "--field", "aic_cube_ratio", "--max-rows", "2")
        data = json.loads(result.stdout)
        self.assertEqual(data["section"], "PipeUtilization")
        self.assertEqual(data["rows"][0]["values"], {"aic_cube_ratio": "0", "block_id": "0", "sub_block_id": "0"})
        column = data["columns"]["aic_cube_ratio"]
        self.assertEqual((column["valid"], column["na"], column["empty"]), (1, 1, 1))
        self.assertEqual(data["rows_omitted"], 1)

    def test_visualization_lookup_and_nested_query_use_same_field(self):
        definition = json.loads(
            run_script(
                "lookup_metric.py",
                "--source",
                "visualization",
                "--section",
                "Roofline",
                "--field",
                "point",
            ).stdout
        )
        key = "multiple_rooflines[].rooflines[].point"
        self.assertEqual(definition["sections"]["Roofline"]["fields"][key]["unit"], ["OP/Byte", "TOPS"])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "visualize_data.bin"
            path.write_bytes(
                frame(5, {"duration": 30}) + frame(13, {"multiple_rooflines": [{"rooflines": [{"point": [1.5, 2.5]}]}]})
            )
            result = run_script("inspect_visualization.py", path, "--feature", "Roofline", "--field", key)
        data = json.loads(result.stdout)
        self.assertEqual(data["match_count"], 1)
        self.assertEqual(data["matches"][0]["path"], "multiple_rooflines[0].rooflines[0].point")
        self.assertEqual(data["matches"][0]["value"], [1.5, 2.5])
        self.assertIn(key, data["matches"][0]["definitions"]["Roofline"])

    def test_visualization_queries_named_metrics_and_table_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "visualize_data.bin"
            path.write_bytes(
                frame(6, {"subblock_detail": [{"block_id": "0", "name": "Bandwidth", "value": 0}]})
                + frame(
                    9,
                    {
                        "table_per_block": [
                            {
                                "table_detail": [
                                    {
                                        "header_name": ["Name", "Bandwidth"],
                                        "row": [{"name": "GM", "value": [12]}],
                                    }
                                ]
                            }
                        ]
                    },
                )
            )
            result = run_script("inspect_visualization.py", path, "--field", "Bandwidth")
        data = json.loads(result.stdout)
        self.assertEqual([(item["section"], item["value"]) for item in data["matches"]], [(6, 0), (9, 12)])
        self.assertEqual(data["matches"][1]["context"], {"row_name": "GM"})

    def test_truncated_visualization_reports_offset_and_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "visualize_data.bin"
            path.write_bytes(frame(13, {"advice": "abc"})[:-1])
            result = run_script("inspect_visualization.py", path, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("字节 0", result.stderr)


if __name__ == "__main__":
    unittest.main()
