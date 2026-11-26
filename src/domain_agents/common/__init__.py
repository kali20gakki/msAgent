"""共享设施包（agent_sdk、skills、MCP 适配）。

**为什么需要这个 ``__init__.py``**：没有它时 ``domain_agents.common`` 是
namespace package，``importlib.resources.files("domain_agents.common")`` 返回
:class:`MultiplexedPath`；``agent_sdk/skills.py`` 会把它 ``str()`` 成
``"MultiplexedPath('…')"`` 再拼子路径，于是 ``skill_roots`` 解析出一个不存在
的目录、``sdk_entry`` 在加载 ``agent-sdk.yaml`` 时就抛
``Skill group … must point to an existing directory``。补上本文件后
``files()`` 返回真实路径，随包 skill 根可正常解析。
"""
