# Kernel 知识库使用约定

知识库提供参考，不替代源码分析、本轮精度/性能验证或控制器决定。查询、材料读取、发布或写回失败时如实披露，继续原调优流程；不要伪造记录，不因知识库缺项额外消耗模型续跑。

1. 启动时查看宿主方法预查回执。尚未定位对象时可用 adapter search，提供 domain=kernel、query 与 observed 查询方法，未知条件不能当作已满足。
2. 定位真实入口后构造 context：domain、五项 identity；按需附 implementation、case 和 measurement。用 Kernel CLI knowledge-search --request <工作区JSON>，携带当前热点 operator_id。沿用宿主返回的环境事实。
3. 阅读候选摘要、适配条件、来源 case 和历史证据后选择方案，再按 candidate_id materialize 到新工作区目录。源码基线差异是参考，不是禁止尝试；补丁先 git apply --check，失败可阅读并适配。还需检查运行时实际调用对象及方法绑定，补丁能应用不代表运行时适配。材料改变后发布新候选并关联来源，不能沿用原候选的验证结论。归档材料 hash 损坏则不能使用该材料。
4. 精确结果无可用方案时可显式 expand_analogous=true；方法卡片可独立检索，按 domain/id/revision 获取全文。卡片采用后记录 methods，不把阅读算作试验。
5. 发布实际形成的材料、requirements、summary 和来源信息，不填写候选 verdict。候选 ID 与本轮热点 ID 不同。
6. 测量来自现有测试产物。trial 的 knowledge 绑定参考 API，优先由宿主在 operator-finish 后统一回传局部未核验摘要，避免再手工回传同次试验；已手工回传时沿用同一 measurement_id，事实或证据冲突如实披露，不换 ID 重复计数。整网回退不记 passed，局部加速不宣称整网收益。trusted host 才能执行宿主核验入口。
7. selfcheck 用于诊断调用与回执，不是强制门禁。库内不保存无材料失败的空候选，失败过程保留在本轮原记录。
