#!/bin/bash
# token 预算 P1 演示 @ feat/token-budget-mgmt (5aef77ea)
# 与 launch_pane_demo.sh 同配方,换成 token 分支树:
#   - 插件树/检出树/引擎 = /data1/xm/msagent-token-p1(repoOf 优先会话所在检出)
#   - PYTHONPATH 前插本树 src,防血脉坑(env_195 的 PYTHONPATH 指 kernel-parallel)
# 发车后 tmux 会话内交互: /msagent-tuner --model Qwen2.5-Coder-0.5B-Instruct \
#   --config /data1/xm/orch-smoke/e2e_config.yaml --npu-devices 0,1 \
#   --dataset /data1/xm/orch-smoke/golden.jsonl --agent-max-turns 10000 \
#   --token-budget 2000000 --budget-minutes 120
source /data1/xm/tuner_launch_scripts/env_195.sh
export ANTHROPIC_BASE_URL=http://113.46.219.251:8080
export ANTHROPIC_API_KEY=sk-bJZBSniUsMQ4oPw4_n0ifA
export ANTHROPIC_MODEL=DeepSeek-V4.1-Flash-1017
export ANTHROPIC_SMALL_FAST_MODEL=DeepSeek-V4.1-Flash-1017
export CLAUDE_MODEL=DeepSeek-V4.1-Flash-1017
export CLAUDE_CODE_ENABLE_FUNCTION_HOOKS=1
export PYTHONPATH=/data1/xm/tuner_launch_scripts/py_shim:/data1/xm/msagent-token-p1/src
cd /data1/xm/msagent-token-p1
exec /data1/xm/tuner_launch_scripts/py_shim/claude_agent_sdk/_bundled/claude --plugin-dir /data1/xm/msagent-token-p1
