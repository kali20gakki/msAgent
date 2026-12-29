#!/usr/bin/env python3
"""带 `pass` 注册的 msmodelslim CLI 入口（SMOOTH / ROTATE 共用）。

为什么需要这一层：`type: pass` 只有在 `pass_processor.PassConfig` 被 import 过之后
才是合法的 YAML processor（类定义时注册进 `AutoProcessorConfig._registry`）。
msmodelslim 的插件 entry point 只覆盖 model adapter / precheck / apiversion 级
TypedConfig，不覆盖 processor；因此在 CLI 解析 YAML 之前先 import 一次即可，
不需要改 msmodelslim 源码。

用法与取值见同目录上一级的 SKILL.md。
"""

import sys
from pathlib import Path

SKILL_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SKILL_SCRIPTS))

import pass_processor  # noqa: F401,E402  注册 type: pass

from msmodelslim.cli.__main__ import main  # noqa: E402

if __name__ == "__main__":
    main()
