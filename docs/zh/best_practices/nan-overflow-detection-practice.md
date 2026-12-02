# 精度问题——NaN溢出问题最佳实践

以某模型 512 卡训练首 step 出现 NaN 溢出为例，展示如何通过 msagent 的精度定位功能模块，端到端完成 NaN 溢出的源卡定位与根因算子分析。

## 1. 问题背景

某模型 512 卡训练首 step 出现 NaN 溢出，需定位问题源卡与根因算子。

## 2. 定位步骤

### 2.1 流程

1. 准备好用于分析的 dump 数据，该数据为使用 [msProbe 工具](https://gitcode.com/Ascend/msprobe/blob/master/docs/zh/user_guide/README.md)所采集。
2. 用 `msagent --agent Accuracy` 进入精度定位（[Accuracy](../agent_guide/accuracy.md)）模块，输入初始 prompt：“请基于输入的训练 dump 数据，分析其中的 NaN 溢出，找出源卡和根因算子。数据路径在 xxx（请替换为实际 dump 数据根目录）。开始分析前，请先和我讨论分析思路和计划”。
3. 讨论确定分析步骤：先定位源卡，再定位根因算子。
4. 得到 agent 分析结论：问题源卡为 rank 168 和 rank 325，根因算子为 `npu_grouped_matmul` 算子。
5. 核对分析结论：在源 rank 的 dump 目录中检索该算子，查看 dump.json 中 `NPU.npu_grouped_matmul.61.forward` 的 input/output 的 Max/Min 字段（NaN 表示溢出），确认输入无 NaN、输出为 NaN，且其前序算子无 NaN、后续算子出现 NaN。
6. 生成分析报告。

### 2.2 效果演示

#### 2.2.1 描述目标和数据

![描述目标和数据](../figures/best_practices/nan_prompt.png)

#### 2.2.2 讨论确定分析步骤

![讨论确定分析步骤](../figures/best_practices/nan_plan.png)

#### 2.2.3 得到agent分析结论

![得到agent分析结论](../figures/best_practices/nan_result.png)

#### 2.2.4 核对输入无NaN

![dump数据回显截图，展示npu_grouped_matmul算子输入侧数值，可见输入均为有效数值、无NaN](../figures/best_practices/nan_dump_1.png)

#### 2.2.5 核对输出为NaN

![dump数据回显截图，展示npu_grouped_matmul算子输出侧数值，可见输出出现NaN](../figures/best_practices/nan_dump_2.png)

#### 2.2.6 得到分析报告

![agent生成的分析报告截图，汇总问题源卡rank 168、rank 325与根因算子npu_grouped_matmul](../figures/best_practices/nan_report.png)
