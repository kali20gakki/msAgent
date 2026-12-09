"""Rewrite the demo config on 1.95: add envs.aisbench_env.environment (CANN map).

The service script generator exports the dispatch's aisbench_environment keys
(deploy_scripts.py: `export K=V ...`), which is the sanctioned channel for the
service process env. The agent Bash tool chain drops the CANN paths that
env_195.sh gives the tuner (acl.so import fails in the vllm worker), so the map
carries the full working set from the env_195 probe + the VLLM usage-stats trap
fix (VLLM_DISABLE_USAGE_STATS=1, known 115/1.95 quirk).
"""
import re
from pathlib import Path

CFG = Path("/data1/xm/orch-smoke/e2e_config_token_demo.yaml")
text = CFG.read_text(encoding="utf-8")

if "environment:" in text:
    raise SystemExit("environment map already present; refusing to double-add")

env_block = """envs:
  cli_runtime:
    python: /usr/local/python3.12.13/bin/python3
  aisbench_env:
    python: /usr/local/python3.12.13/bin/python3
    # 服务进程环境经派单映射逐键 export(deploy_scripts.py)——agent Bash 工具链
    # 会丢 CANN 路径(vllm worker import acl 失败的根因),此处声明完整工作集。
    environment:
      PYTHONPATH: /usr/local/Ascend/cann-9.1.0/python/site-packages:/usr/local/Ascend/cann-9.1.0/opp/built-in/op_impl/ai_core/tbe:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe
      LD_LIBRARY_PATH: /usr/local/Ascend/cann-9.1.0/lib64:/usr/local/Ascend/cann-9.1.0/lib64/plugin/opskernel:/usr/local/Ascend/cann-9.1.0/lib64/plugin/nnengine:/usr/local/Ascend/cann-9.1.0/opp/built-in/op_impl/ai_core/tbe/op_tiling:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/lib:/usr/local/Ascend/ascend-toolkit/latest/tools/aml/lib64:/usr/local/Ascend/ascend-toolkit/latest/tools/aml/lib64/plugin:/usr/local/Ascend/ascend-toolkit/latest/lib64:/usr/local/Ascend/ascend-toolkit/latest/lib64/plugin/opskernel:/usr/local/Ascend/ascend-toolkit/latest/lib64/plugin/nnengine:/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/op_tiling
      ASCEND_HOME_PATH: /usr/local/Ascend/cann-9.1.0
      VLLM_DISABLE_USAGE_STATS: "1"
"""

old = """envs:
  cli_runtime:
    python: /usr/local/python3.12.13/bin/python3
  aisbench_env:
    python: /usr/local/python3.12.13/bin/python3
"""
assert old in text, "envs block not in expected form"
text = text.replace(old, env_block, 1)
CFG.write_text(text, encoding="utf-8")
print("config updated")
