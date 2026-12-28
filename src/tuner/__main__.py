"""``python -m tuner …``——安装态环境的正式入口。

裸检出的仓库用仓根 ``run.py``（它负责把 ``src/`` 挂进 sys.path——包外
引导器，包内文件无法引导自己）；本模块给装好的环境（site-packages 或
editable）同等入口，两种形态同一套命令动词。

用法形态与 ``run.py`` 的差别仅在第一段：装好的环境里命令词 ``tuner``
已由 ``-m`` 承担，故此处补插——``python -m tuner status <run_dir>``。
"""

from __future__ import annotations

import sys

if __name__ == "__main__":
    sys.argv.insert(1, "tuner")
    from tuner.bootstrap.app import cli

    cli()
