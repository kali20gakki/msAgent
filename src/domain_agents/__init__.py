"""外部 agent 本体与公共工具的顶层包。

- ``kernel``：kernel agent 全套（支持库＋进程启动桥）；
- ``common``：agent 公用的工具与 skill（角色调起 SDK、skill 解析、cannbot MCP）。

编排器（脊柱）在顶层包 ``tuner``；本包只放被调起的一方与它依赖的公用面。
"""
