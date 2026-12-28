# 算子知识库

Python 标准库独立包，不导入 msagent。精确匹配召回同对象同主要环境的历史方案，近邻召回提供跨版本和设备参考，方法卡片提供方向。历史材料可读取和适配，最终采用以本轮验证为准。

- [设计文档](../../docs/kb/operator-kb-design.md)
- [CLI 契约](API.md)
- [Agent 使用约定](knowledge-scope.md)

存储为 <knowledge.root>/<domain>/candidates/<candidate_id>/{knowledge.json,files/,measurements.json} 与 <knowledge.root>/<domain>/methods/<method_id>.md。索引可重建，不建立分组或独立事件账本。domain 统一为 kernel。msagent 启动查询与结果回传均为非阻断辅助能力。

运行功能场景：

```bash
python tools/e2e_verify.py
```

宿主接入、报告绑定、独立核验和配额参见 CLI 契约。