"""提案门禁：动作目录与 intent 双层校验。

动作目录（:mod:`~msagent.tuner_orchestrator.policy.actions`）是动作元数据的单一
事实源；门禁（:mod:`~msagent.tuner_orchestrator.policy.gate`）据它判提案准入。
两者皆为纯数据与纯函数，不触文件系统也不写控制态。
"""
