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

#!/usr/bin/env python3
"""步骤3：验证导出件包含原模型全部 `.weight` 权重键（不比较数值）。"""

import argparse
import glob
import os
import sys

import torch


def _load_weights(model_path):
    try:
        from safetensors.torch import load_file

        files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
        if files:
            merged = {}
            for file in files:
                merged.update(load_file(file))
            return merged
    except Exception:
        pass

    pt_path = os.path.join(model_path, "pytorch_model.bin")
    if os.path.exists(pt_path):
        return torch.load(pt_path, map_location="cpu", weights_only=True)
    return {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-path", required=True)
    parser.add_argument("--quantized-path", required=True)
    parser.add_argument(
        "--reference-weights",
        default=None,
        help="Explicit baseline weights directory. If set, used as the left-"
        "hand side of the comparison instead of --original-path. Useful when "
        "step1 used --skip-random-model and the real-weight baseline lives "
        "elsewhere on disk.",
    )
    parser.add_argument("--tolerance", type=float, default=1e-5,
                        help="兼容旧调用保留；当前不比较权重数值")
    args = parser.parse_args()

    left_path = args.reference_weights or args.original_path
    left = _load_weights(left_path)
    right = _load_weights(args.quantized_path)
    if not left or not right:
        print("[ERROR] step3失败: 权重加载失败")
        return 1

    required_weight_keys = {k for k in left if k.endswith(".weight") and not k.startswith("mtp.")}
    right_keys = set(right.keys())
    missing = sorted(k for k in required_weight_keys if k not in right_keys)
    if missing:
        print("[ERROR] step3失败: 导出件缺少原模型 .weight 键")
        print(f"[INFO] 缺失数量: {len(missing)}")
        for key in missing[:5]:
            print(f"[INFO] 缺失: {key}")
        return 1

    print(f"[OK] step3完成: required_weight_keys={len(required_weight_keys)} 全部存在（不比较数值）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
