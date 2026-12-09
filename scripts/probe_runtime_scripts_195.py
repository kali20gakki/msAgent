"""Find the service script generator in the published runtime + env plumbing."""
from pathlib import Path

RT = Path("/data1/xm/msagent-token-p1/runs/Qwen2.5-Coder-0.5B-Instruct-12081137/a/bd-b168e793850c/runtime")

for py in sorted((RT / "deploy_eval_v2").rglob("*.py")):
    try:
        text = py.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        continue
    marks = []
    if "aisbench_environment" in text:
        marks.append("AISBENCH_ENVIRONMENT")
    if "export" in text and "PYTHONPATH" in text:
        marks.append("EXPORT_PYTHONPATH")
    if "LD_LIBRARY_PATH" in text:
        marks.append("LD_LIBRARY_PATH")
    if marks:
        print(py.name, "->", ",".join(marks))

# 服务脚本本体:找已经落盘的启动脚本(bash 脚本)
print("\n-- bash scripts in the task workspace --")
for sh in sorted((RT.parent).rglob("*.sh")):
    print("  ", sh.relative_to(RT.parent))
    try:
        content = sh.read_text(encoding="utf-8", errors="ignore")
        for line in content.splitlines():
            if line.startswith(("export", "python", "exec", "source", "cd ")):
                print("      ", line[:150])
    except OSError:
        pass
    print()

# 也找 a/ 下的服务脚本(script['path'] 在 task workspace 里)
print("-- scripts under a/ --")
for sh in sorted(Path("/data1/xm/msagent-token-p1/runs/Qwen2.5-Coder-0.5B-Instruct-12081137/a").rglob("*.sh")):
    print("  ", sh)
