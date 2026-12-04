---
name: aisbench-model-benchmark
description: 使用 AISBench 执行模型 golden 精度、稳态性能测量和持续压力负载，归一化结果并建立可比基线。用于模型基线与候选复测，或给 profiling 提供负载。
---

# 模型测量与持续供载

输入：已就绪服务、冻结的 benchmark spec、数据集/tokenizer、设备/实现身份、输出目录与预算。输出：渲染配置、真实命令、逐请求 predictions、原始性能结果、归一化 JSON、比较结果、重复测量及口径。服务起停归 vllm-model-service，profile 开关和分析归 model-profiling-analysis，循环决策归 agent.md。

## 预检与命令

```bash
python <skill_dir>/scripts/check_aisbench_env.py --python '<envs.aisbench_env.python>' --ais-bench '<aisbench_env>/bin/ais_bench'
```

需检查运行时依赖，不以 `ais_bench -h` 成功代替。仅用已授权环境；故障修复见 [aisbench-env-setup.md](references/aisbench-env-setup.md)。不要为修 AISBench 改坏 NPU 栈，不自行换基准工具。

三个模式共用 scripts/gen_aisbench_cmd.py，默认只渲染，**加 --exec 才实际执行**。先读本版本 --help，按冻结 spec 显式传 host/port/model-name、seed、temperature、数据集或 IO、并发、速率、请求数、预热及输出目录，不能省略后吃默认值。每次使用独立工作目录，保存输出中的“Base path of result&log”时间戳位置。

Kernel 调用时同时传 `--brief <任务书> --run-root <run>`，输出目录须在授权工作区内。实际执行自动记录 model_baseline/model_perf、model_profile 或 accuracy 的开始、结束与失败；只渲染不更新进度。命令完成不代表测量有效或精度通过，best 仍由既有判定更新。其他调用方不传这两个参数即可保持独立使用。

## golden：整网精度

```bash
python <skill_dir>/scripts/gen_aisbench_cmd.py --mode golden --model-name <name> --port <port> --custom-dataset-path <qa.jsonl> --work-dir <workspace>/golden-r1 --exec
```

这是最小调用形状，实际补齐冻结的连接、环境与采样参数。数据集格式见 [golden_prompts.example.jsonl](assets/golden_prompts.example.jsonl)，示例不能替代真实测试集。固定 temperature/seed、数据集顺序/hash、输出长度和 golden 并发（通常 1）；不能套 perf 的大并发。

每轮保存 predictions 文件和请求对应关系；baseline 至少三轮自身互比建立底座，candidate 对同一底座复测：

```bash
python <skill_dir>/scripts/compare_aisbench_predictions.py --baseline <base-r1.json> --baseline <base-r2.json> --baseline <base-r3.json> --output <baseline-floor.json>
python <skill_dir>/scripts/compare_aisbench_predictions.py --baseline <base-r1.json> --baseline <base-r2.json> --baseline <base-r3.json> --optimized <candidate-r1.json> --optimized <candidate-r2.json> --output <golden-compare.json>
```

显式固定实际 predictions 文件；脚本按配对一致率中位数与底座下沿比较，保存 passed、mismatch_count 与差异样例。低于底座先补采样/复测，不能单次判回归；单配对缺乏底座，未知不能折成通过。抽查请求配对、有效样本和异常输出，不以空集/错配获得高一致率。

没有 golden 时，仅使用调用方明确给定且实际可运行的精度参考。vLLM 普通生成 API 不自动提供 loss；不能声称“开启 loss 日志”就已实现替代验证。没有精度证据应报告未测，不生成 pass。

未冻结测试集时建议至少 64 条有代表性的 prompt；冻结集较小则披露覆盖限制，不擅改双侧口径。对 mismatch 抽查语义、截断、空串、非有限数/乱码、请求配对与排序，区分字面微扰和真实退化；语义观察不能替代既定门禁。若明确采用 loss harness，应覆盖足够序列（通常至少 50）并按声明容差比较，记录 mask/token 对齐及参考实现有效性，不虚构普通生成服务支持 loss。

## perf：不带 profiling 的稳态测量

用 --mode perf，显式给 model-path（含 tokenizer_config.json）、input-len/output-len、batch-size、request-rate、num-prompts、seed、temperature、work-dir 和 --exec。请求数至少覆盖多批（通常不小于并发的 3–5 倍），但不能擅自改变冻结 spec；固定配置无法达稳态时报告无效，由调用角色决定可比双侧重建。

```bash
python <skill_dir>/scripts/parse_aisbench_result.py --run-dir <真实时间戳目录> --output <normalized.json>
```

保存 output_throughput 与 ttft/tpot/itl、尾延迟、有效稳态样本和计时范围，核对量纲和分母。两侧同机同窗、相同负载与计时边界，预热排 JIT，至少三轮有效样本取中位数，保存全部轮次。噪声/漂移由实际样本估计并记录方法；brief 已冻结噪声时沿用且披露实测差异。不能挑最好样本、把单算子时延折算成 E2E 吞吐，或把 profiler 开销当正常性能。

检查 stable_stage 的有效请求数/成功率及 `max E2EL < Benchmark Duration / 3` 诊断启发式；告警时核真实稳态区间，不能直接采信解析数字。重建请求数/并发须双侧一致并获冻结口径允许。output_throughput 通常是 output tokens/s；brief 的 throughput_qps 名称不能让它变成 requests/s，记录实际指标和单位，禁止混算。

## pressure：仅持续供载

--mode pressure 与 perf 共用固定负载参数，另给 --pressure-time（秒）和 --exec。时长由采集调用方给出，覆盖爬坡、采集、停止落盘余量。记录客户端 PID/PGID、真实开始/结束和配置；pressure 本身不启动 profiler，不完成采集，也不替代正式 perf。调用角色负责停止本次负载和核对退出。

命令失败先读日志。语法/任务名错误可纠正后有限重试；服务不通、空数据、稳态不足、数据集或参数漂移时数字无效。输出必须明确失败/未测，不能拿退出码或渲染成功当实测通过。
