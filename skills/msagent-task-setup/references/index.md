# 部署与测量经验索引

结构：主Skill负责交互；本索引按模型路由；bench/保留独立参数指导与原始标准JSON；experiments/保留历史实验，不作为可执行模板。机器无关的策略由 [recipes.json](recipes.json) 提取，真实主机/容器/路径永不从历史案例复制。

| 模型/拓扑 | 案例 | 适用点与限制 |
|---|---|---|
| Qwen3-Next-80B-A3B-Instruct BF16 A2 TP8 | [单机性能基线](experiments/qwen3-next-80b-lessons.md) | v0.30.0 上 FULL_DECODE_ONLY 已完成一次性能基线。精度和调优收益待核验。 |
| DeepSeek-V4-Flash-0731 W8A8 A2 TP8 | [deepseek-v4-lessons.md](experiments/deepseek-v4-lessons.md) | 不等同于bench标准中的V4.1-Flash-1017；720000上下文只适用该栈内存实测，不自动扩大其他模型。稳态请求数512/32满足15C。 |
| gpt-oss-120b BF16 A2 TP8 | [gpt-oss-120b-lessons.md](experiments/gpt-oss-120b-lessons.md) | v0.30已EOL，旧官方配方只是best-effort；FULL_DECODE_ONLY失败，PIECEWISE通过；context32768/acc16384，环境和harmony素材另验。 |
| Qwen3-8B BF16 A2 TP4 | [qwen3-8b-lessons.md](experiments/qwen3-8b-lessons.md) | BF16不能套W8A8量化旗标；先定accuracy8192再升上下文；未知additional-config键会起服失败。 |
| GLM-4.7-Flash 单机TP4 | [glm-4.7-flash-single.historical.yaml](experiments/glm-4.7-flash-single.historical.yaml) | MLA enable_mlapo=false为特定版本经验；原640/64需在新配置升至至少960；旧profiling开关移除。 |
| Qwen3.5-122B-A10B 双机PD 每端TP8 | [qwen3.5-122b-dual-pd.historical.yaml](experiments/qwen3.5-122b-dual-pd.historical.yaml) | 历史证据，不保证当前契约通过：8000上下文小于8192精度输出；KV缺engine_id，额外端口范围须与当前编译器核对；352/32需升到至少480。不能删必要端口来假装兼容。 |

原文件名称映射：

| 原名称 | 本库名称 |
|---|---|
| deepseek-v4-yaml-aisbench-postmortem.md | experiments/deepseek-v4-lessons.md |
| LESSONS-gpt-oss-120b-e2e-config.md | experiments/gpt-oss-120b-lessons.md |
| LESSONS-qwen3-8b-deploy-aisbench.md | experiments/qwen3-8b-lessons.md |
| e2e_config_glm47_1209.yaml | experiments/glm-4.7-flash-single.historical.yaml |
| e2e_qwen122_pd8_dual.yaml | experiments/qwen3.5-122b-dual-pd.historical.yaml |
| bench_guide/SKILL.md | bench/guide.md（作为按需参考，不注册第二个同义入口） |

绝对Windows文档互链已改为本目录内相对引用。文中的Linux权重、镜像、实验路径保留作为历史证据，禁止把它们当作新任务已授权目标。移植时需重新绑定用户给定的目标并记录来源。
