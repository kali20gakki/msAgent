# 生成部署参数

先加载对应模型经验，再核对实际模型config、权重精度、vLLM/vLLM-Ascend版本、NPU型号与每卡显存。经验是带条件的起点；生成配置不加载模型，不声称内存适配已实测。

## TP和卡数

1. 从探测的权重文件大小得到权重预算W；BF16约2字节/参数仅用于缺少文件大小时的粗估。MoE需要所有常驻专家权重，不以激活参数量代替总权重。量化需核对真实量化格式、额外scale和运行时反量化开销，不能仅按文件名判定。
2. 枚举用户授权的可见卡集合及版本支持的TP值，先检查attention heads、KV heads/GQA及专家并行限制，优先使用同精度/同版本的已验证并行方式。不是任何模型都能按1、2、4、8任意切分。PD每端独立估算，当前适配要求P/D设备数一致；单机PD还须卡子集互斥。
3. 每卡至少满足权重分片、KV cache、激活/工作区、通信buffer和图capture预算。普通MHA/GQA的KV粗估为 `2 × layers × kv_heads × head_dim × bytes_per_KV × 同时驻留token数 / KV有效分片数`；MLA、混合注意力、KV量化、EP及KV复制方式不同，必须用模型/框架对应规则，不套该式。serving的gpu_memory_utilization是可用预算比例，不能全部当成权重空间。
4. 在满足上述条件的候选中，结合吞吐目标与历史配方选择合理TP；小模型不为“卡都空闲”就占满，大模型不能只按W/显存向下取整。多个合适方案无法按用户约束唯一选择时展示差异，询问资源偏好。把选择理由、每卡容量与留量记入recommendation_basis，不能用空闲阈值代替模型fit分析。

## 服务启动参数

- `dtype/quantization` 从实际权重、官方支持矩阵和运行栈核对；BF16不能套W8A8旗标，不能自动量化来弥补内存不足。
- 先确定精度输出预算，再计算max_model_len。模型配置中rope扩展、text_config和实际框架限制均需核验；不能为通过校验自行虚构上下文扩展。
- max_num_seqs按KV/激活/图预算和模型经验取值，再据bench场景选择客户端并发。max_num_batched_tokens依据chunked prefill/调度器和同版本配方；它不是max_model_len同义项，不强求等于batch_size×input_len。
- trust-remote-code：核对模型architecture/auto_map和当前框架内置支持；需要自定义模型代码时才生成并在确认页展示。该旗标不会下载权重或修改环境。
- distributed-executor-backend：仅当同版本单机配方明确使用mp等后端时设置；PD仍是两个独立模型实例，不因存在两台机器就自动改为ray或多机TP。
- 专用tokenizer/reasoning-parser、量化、EP、speculative、additional-config与图模式逐旗标核验支持。GLM的MLA关闭项、GPT-OSS的PIECEWISE、Qwen的capture列表是版本经验，不是全局默认。显存紧张时缩小图capture需有对应版本依据，不能自动照抄超长列表。
- 图capture范围应覆盖该版本模型实际decode batch，不能只根据客户端并发生成；大范围会增加图内存。保留来源及无法静态确定的限制。

## 环境补齐

soc标签按可信设备规格/已验证环境档案映射：确认的910B系列对应A2、910C系列对应A3、950系列对应A5；保留具体型号和依据，未知后缀/新设备先查设备文档，不根据字符串中的单个数字猜代际。

找到import路径后优先读editable元数据，再核验源码根中的pyproject.toml、包目录与git revision；同名目录存在不表示正在运行它。Kernel需要源码而只有site-packages时，报告缺少可编辑源码，不在配置准备阶段clone/安装。torch_npu_python通常沿用核验过的aisbench环境，不创建第三套执行环境。

单机HTTP端口由探测选空闲值；AISBench适配器还会派生HCCL基端口（当前默认64023），必须一并核对。PD按匹配配方核验HTTP/KV/HCCL及完整端口范围、peer路由和接口。当前服务图转换只支持标量端口集合，遇到配方所需范围无法表达时报告能力缺口，不删除实际需要的范围来绕过验证。

## 官网检索记录

从vLLM-Ascend官方文档按安装版本查模型教程和特性支持，必要时查对应release/tag里的示例。记录真实URL、文档版本/tag、访问日期、适用硬件/权重精度以及采纳/调整的旗标。官网无对应模型时可使用经验配方或用户已验证参数，但要明确缺口。生成器只接受有来源的recommendation/pd_recipe；不能把经验匹配失败伪装成官网推荐。
