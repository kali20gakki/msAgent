"""AI 角色的装配：状态投影与 phase-scoped 提示词。

投影（:mod:`~msagent.tuner_orchestrator.agents.projection`）只读产物与控制态，
整理成扁平事实；装配（:mod:`~msagent.tuner_orchestrator.agents.prompts`）把它渲染
成文本。两者都不发起执行、不作判断。
"""
