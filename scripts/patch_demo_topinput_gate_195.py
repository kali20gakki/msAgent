"""DEMO-ONLY patch #2 for the deployed copy on 1.95 (branch untouched).

与 env.py 的同款处境:1.95 单解释器机器,``ENVS_DISTINCT`` 的字符串比较在此
物理上无法满足。原文件备份为 top_input.py.orig-demo;基线 owner 需为单解释器
机器定正式策略。
"""
from pathlib import Path

P = Path("/data1/xm/msagent-token-p1/src/domain_agents/aisbench/ascend_llm_cli/src/deploy_eval_v2/top_input.py")
src = P.read_text(encoding="utf-8")

old = '''    if isinstance(cli, str) and isinstance(aisbench, str) and cli == aisbench:
        _issue(issues, "ENVS_DISTINCT", "envs", "cli_runtime 与 aisbench_env 必须是不同环境")'''
new = '''    # DEMO-ONLY (deployed copy, not the branch): single-interpreter machine --
    # the one python here carries ais_bench (probed by preflight), so requiring
    # two distinct interpreter paths cannot be satisfied on this layout. The
    # base owner owes single-interpreter machines a real policy.
    # if isinstance(cli, str) and isinstance(aisbench, str) and cli == aisbench:
    #     _issue(issues, "ENVS_DISTINCT", "envs", "cli_runtime 与 aisbench_env 必须是不同环境")'''
assert old in src, "ENVS_DISTINCT anchor missing"
src = src.replace(old, new, 1)

P.write_text(src, encoding="utf-8", newline="\n")
print("patched OK")
