#!/usr/bin/env python3
"""量化配置自检：执行者交付前自己跑，和门禁使用同一套 schema。

用法：python scripts/validate_quant_config.py <quant_config.yaml>
输出：{"ok": true} 或 {"ok": false, "errors": [...]}；失败时退出码 1。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print(json.dumps({"ok": False, "errors": ["usage: validate_quant_config.py <yaml>"]}, ensure_ascii=False))
        return 2
    path = Path(sys.argv[1])
    errors = []
    if not path.is_file():
        errors.append(f"missing: {path}")
    else:
        try:
            from msmodelslim.core.task.practice.config import PracticeConfig
            from msmodelslim.utils.security import yaml_safe_load
            data = yaml_safe_load(str(path))
            if not isinstance(data, dict):
                errors.append("root 必须是 mapping")
            else:
                try:
                    PracticeConfig.model_validate(data)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"schema: {exc}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"无法加载 msmodelslim schema：{exc}")
    print(json.dumps({"ok": not errors, "errors": errors}, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
