"""Resolve configured application handlers without changing the process import path."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from uuid import uuid4

from .command import CommandSpec


@dataclass(frozen=True)
class ApplicationToolSpec:
    name: str
    description: str
    input_schema: dict
    function: str = ""
    file: Path | None = None
    module: str | None = None
    command_spec: CommandSpec | None = None

    def load_handler(self, modules: dict[str, ModuleType]):
        if self.command_spec is not None:
            return self.command_spec.invoke
        # 每次绑定仅加载被选中的文件；同一角色树中的多个工具复用同一模块实例。
        key = str(self.file) if self.file else self.module
        if key not in modules:
            if self.file is None:
                modules[key] = importlib.import_module(self.module)
            else:
                # 独立名称避免不同项目同名 tools.py 冲突，也不修改全局 sys.path/cwd。
                name = "_msagent_application_" + uuid4().hex
                spec = importlib.util.spec_from_file_location(name, self.file)
                if spec is None or spec.loader is None:
                    raise ValueError(f"Cannot load application tool file: {self.file}")
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                try:
                    spec.loader.exec_module(module)
                finally:
                    # handler 保留模块全局变量；不让独立加载的模块随调用次数不断积累。
                    sys.modules.pop(name, None)
                modules[key] = module
        handler = getattr(modules[key], self.function, None)
        if not callable(handler):
            raise TypeError(f"Application tool {self.name} has no callable function: {self.function}")
        return handler
