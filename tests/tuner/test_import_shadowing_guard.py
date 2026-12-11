"""局部 import 覆盖同名参数/局部名的静态守卫。

真机实锤（gpt-oss run，commit 572edcba）：``tuner/executors/domain.py`` 的
``_collect_result`` 里 ``from tuner.budget import record`` 裸导入，把同名参数
``record``（spawn 记账 dict）覆盖成函数，函数后段 ``record.get("spawn_attempt")``
抛 ``AttributeError: 'function' object has no attribute 'get'``，域末交卷的
合法结果因此没被读入。

这类 bug 静态可判：**同一函数作用域内**，名字既是参数/先前的非 import 绑定，
又被局部 import 重新绑定。本用例把两条危险形态钉成仓库级守卫：

* ``A-param``：参数名 == 局部 import 绑定的名字；
* ``B-bind-then-import``：名字先被赋值/for/with/except 绑定，之后又被局部
  import 覆盖（先 import 后赋值属于正常回退写法，不在此列）。

嵌套函数/类/lambda 是独立作用域，不穿透；``import *`` 无法静态展开，仓库内
当前为零（发现即拒）。
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"


def _scope_nodes(node: ast.AST):
    """本作用域内节点（跳过嵌套 def/class/lambda 的函数体）。"""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        child = stack.pop()
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield child
        stack.extend(ast.iter_child_nodes(child))


def _target_names(target: ast.AST):
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _target_names(element)
    elif isinstance(target, ast.Starred):
        yield from _target_names(target.value)


def _bound_names(node: ast.AST):
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        for alias in node.names:
            yield alias.asname or alias.name.split(".")[0]
    elif isinstance(node, ast.Assign):
        for target in node.targets:
            yield from _target_names(target)
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        yield from _target_names(node.target)
    elif isinstance(node, (ast.For, ast.AsyncFor)):
        yield from _target_names(node.target)
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        for item in node.items:
            if item.optional_vars is not None:
                yield from _target_names(item.optional_vars)
    elif isinstance(node, ast.ExceptHandler) and node.name:
        yield node.name
    elif isinstance(node, ast.NamedExpr):
        yield from _target_names(node.target)


def _scan_file(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = {arg.arg for arg in [*func.args.args, *func.args.kwonlyargs]}
        if func.args.vararg:
            params.add(func.args.vararg.arg)
        if func.args.kwarg:
            params.add(func.args.kwarg.arg)
        imports: dict[str, int] = {}
        binds: dict[str, int] = {}
        for child in _scope_nodes(func):
            for name in _bound_names(child):
                bucket = imports if isinstance(child, (ast.Import, ast.ImportFrom)) else binds
                bucket.setdefault(name, child.lineno)
        for name in sorted(set(imports) & params):
            problems.append(
                f"{path.relative_to(REPO_ROOT)}:{imports[name]} {func.name}(): "
                f"参数 {name!r} 被同函数内的 import 覆盖"
            )
        for name in sorted(set(imports) & set(binds)):
            if binds[name] < imports[name]:
                problems.append(
                    f"{path.relative_to(REPO_ROOT)}:{imports[name]} {func.name}(): "
                    f"{name!r} 先在第 {binds[name]} 行绑定，又被 import 覆盖"
                )
    return problems


def test_no_local_import_shadows_parameters_or_locals():
    problems: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        source = path.read_text(encoding="utf-8")
        assert "import *" not in source, f"{path}: 星号导入无法静态核对，禁止入仓"
        problems.extend(_scan_file(path))
    assert not problems, "发现局部 import 覆盖同名参数/局部名：\n" + "\n".join(problems)
