"""量化域代理（quant slot）的包。

随 ``msagent`` 的 ``domain_agents`` 命名空间分发：``agent-sdk.yaml`` 与
``agent.md`` 是角色配置与提示词，``roles/`` 是四个子角色，``entry.py`` 是登记表
调起入口（转给 ``tuner.domains.sdk_entry``），``mapping.py`` 做 brief/产物映射，
``release.py`` 管交卷前的资源释放与回执校验。
"""

__all__: list[str] = []
