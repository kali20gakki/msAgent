"""tests/tuner/migration/ 的装载面：语料登记表共享模块进 sys.path。

迁移家法 ③（fixture 全测）要求每个迁移对全部语料跑一遍，语料库与登记表
解析器在 ``tests/tuner/characterization/``（单一事实源，两包不得各养一份）；此处
只做路径接线。conftest 不得互相 import（pytest 的 conftest 是按目录特殊
装载的），故把共享代码放普通模块 ``corpus_registry.py``、这里引路。
"""

from __future__ import annotations

import sys
from pathlib import Path

_CHARACTERIZATION_DIR = Path(__file__).resolve().parents[1] / "characterization"
if str(_CHARACTERIZATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CHARACTERIZATION_DIR))
