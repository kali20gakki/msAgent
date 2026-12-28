# Mindstudio Agent Skills

> **位置说明**：本目录是**共享技能池**（tuner／accuracy／profiler／basic／
> benchmark 五类目）。kernel 专属的 **operator** 类目在
> `domain_agents/kernel/skills/`（算子归因调优的家伙什）；人面 **monitor**
> 监控壳在 `tuner/skills/`。技能与角色的绑定在 `agent-sdk.yaml` 的选择器，
> 不在目录位置。

## 1. Skill 规范

本仓库遵循 Agent Skills 的通用约定，目标是保证技能在不同 agent 间可复用、可迁移、可互操作。

### 1.1 目录结构

每个 skill 采用扁平、自包含的目录结构：

```text
skill-name/
├── SKILL.md       # 必需：技能定义与说明
├── references/    # 可选：参考资料
├── scripts/       # 可选：辅助脚本
└── assets/        # 可选：模板、资源
```

### 1.2 `SKILL.md` 规范

每个 skill 必须包含 `SKILL.md`，并使用 YAML frontmatter 加 Markdown 正文：

```md
---
name: skill-name
description: 技能的详细描述，说明它做什么，以及什么时候使用。
---
```

遵循以下原则：

- `name` 使用小写字母、数字和连字符
- `description` 同时写清“做什么”和“何时使用”
- `scripts/` 放可重复执行的确定性逻辑
- `references/` 放较长的背景材料和细节说明
- `assets/` 放模板、图表、数据文件等静态资源

## 2. Skill 索引目录

### 2.1 性能 Skills

| Skill | 作用 | 示例 prompt |
| --- | --- | --- |
| `ascend-profiler-collect-adaption` | 为训练、推理、强化学习场景适配 `torch_npu.profiler` 采集接口 | `帮我给这个训练框架接入 torch_npu.profiler` |
| `ascend-profiler-data-validation` | 检查 profiling 数据是否完整、可分析 | `帮我检查这个 profiler 目录能不能进入后续分析` |
| `ascend-profiler-db-explorer` | 分析 Ascend profiler 数据库 | `查一下这个 db 里 TopK 算子和通信耗时` |
| `ascend-cluster-fast-slow-rank-detector` | 做集群快慢卡分析 | `分析这个集群 profiling 目录里的快慢卡原因` |
| `ascend-msprof-analyze-cli` | 做 Ascend 性能综合分析 | `用 msprof-analyze 看下这个性能瓶颈` |
| `ascend-computation-analysis` | 分析计算侧瓶颈 | `看这个 rank 的计算热点和融合机会` |
| `ascend-communication-analysis` | 分析通信侧瓶颈 | `查这个集群里通信耗时和慢卡` |
| `ascend-schedule-analysis` | 分析调度、下发和 Host Bound 问题 | `看看下发延迟和调度卡在哪里` |
| `mindstudio-cpu-binding` | 分析 CPU 绑核、NUMA 和 Host 侧瓶颈 | `排查这个多卡任务的 CPU binding 问题` |
| `memory-analysis` | 显存数据全链路：按诉求指导 msMemScope 采集，并对 dump 做系统性解读与泄漏/OOM/调优诊断 | `帮我采集反向过程的显存数据` / `帮我解读这份显存数据，分析显存瓶颈` |
| `op-mfu-calculator` | 计算算子 MFU | `按这个 shape 和耗时算 MFU` |
| `op-mfu-profiler` | 采集profiling数据并解析算子 MFU | `这是我的程序，帮我分析算子的 MFU` |
| `ascend-cluster-compare` | 比对两个集群 profiling 数据，定位性能差异并输出劣化归因报告 | `比对这两个集群的性能数据，分析劣化原因` |
| `ascend-prof-compare` | 比对两个 Prof 数据集（GPU vs NPU / NPU vs NPU），生成 HTML 比对分析报告 | `对比优化前后这两个 prof 数据集的性能差异` |

### 2.2 精度 Skills

| Skill | 作用 | 示例 prompt |
| --- | --- | --- |
| `nan-overflow-detection` | 定位 NaN / overflow / gnorm 异常源头 | `帮我找出最早出现溢出的 rank 和算子` |
| `deterministic-calculation-analysis` | 分析确定性计算问题 | `比对这批 msProbe 数据，找首个不一致 API` |
| `spike-root-cause-analysis` | 梯度尖刺 (Gradient Spike) 根因定位 | `这个 spike 数据的根因是什么` |
| `compare-result-analyzer` | 基于比对结果，分析loss对不齐问题 | `分析比对结果` |
| `train-infer-op-diff-scanner` | RL 训推算子差异性扫描（融合算子 vs 单算子） | `扫描这个 RL 脚本的训练和推理算子差异` |
| `rl-consistency-analysis` | 做训练与推理一致性根因分析 | `分析这次训练和推理不一致的根因` |
| `precision-debugger` | 分析定位乱码、复读等推理精度问题 | `我遇到了一个推理精度问题` |

### 2.3 量化 Skills

| Skill | 作用 | 示例 prompt |
| --- | --- | --- |
| `quantization-accuracy-tuning-orchestrator` | 自动化量化与精度调优 | `帮我跑一轮自动量化和精度调优` |
| `quant-tuning-quantize` | 执行量化 | `按这个 Practice YAML 做量化` |
| `quant-tuning-evaluate` | 执行量化模型评测 | `把量化后的模型跑一遍评测` |
| `tune-practice-cfg` | 生成或修改 Practice YAML | `帮我生成这一轮调优的 YAML` |
| `msmodelslim-quick-quant` | 快速量化入门 | `给我一个最简量化方案` |
| `msmodelslim-layer-wise-quantization` | 逐层量化 | `模型内存不够，改成逐层量化` |
| `msmodelslim-model-dequant` | 反量化接入 | `给这个 FP8 模型补反量化能力` |
| `msmodelslim-model-analysis` | 量化前模型分析 | `先分析这个模型适不适合做适配` |
| `msmodelslim-model-adapt` | 模型适配 | `帮我做这个模型的适配实现` |
| `msmodelslim-adapter-verification` | 适配器验证 | `验证这个适配器是否可用` |
| `msmodelslim-anti-outlier-adapt` | 离群值抑制适配 | `用 msModelSlim 提取 DOT 图并验证默认离群值抑制算法` |
| `gen-evaluation-cfg` | 生成评测配置 | `生成一份评测 YAML` |

### 2.4 算子 Skills

| Skill | 作用 | 示例 prompt |
| --- | --- | --- |
| `msot-msopprof-operator-profiler` | 做 msprof op 算子分析 | `输出这个算子的瓶颈和优化建议` |
| `ops-performance-tuning` | 对 AscendC/CATLASS/Triton/TileLang/PyPTO/SHMEM 算子做编译、profiling 与性能调优 | `对这个算子做性能分析并给出前后对比报告` |
| `mssanitizer-basic-usage` | Ascend 算子内存、竞争、初始化、同步异常检测、分析和修复，支持各种昇腾官方算子库和自定义算子 | `检测这个算子是否存在异常` |
| `msdebug-basic-usage` | Ascend 算子调试和 coredump 解析 | `调试这个算子，分析 coredump` |
| `mstx-report-soft-sync` | 分析算子中自实现的软同步语义（核间 barrier/set-wait、卡间 barrier/signal），接入 mssanitizer Sanitizer 接口上报，避免 racecheck 对软同步误报 | `识别这个算子的软同步并接入 mstx 上报` |

### 2.5 Tuner Skills

| Skill | 作用 | 示例 prompt |
| --- | --- | --- |
| `vllm-model-service` | 解析独立配置、模型起停、健康检查、实现指纹与服务切换（脊柱 PRELUDE 量具链使用；kernel 角色租期内部署/释放同样使用本技能） | `按冻结 launch 拉起隔离模型并核验就绪` |
| `aisbench-model-benchmark` | 模型 golden 精度底座、稳态性能测量和 profiling 持续供载（脊柱 PRELUDE 量具链使用；kernel 角色不再装载，其整网性能与 GPQA-Diamond 精度由 aisbench-agent 子代理经 deploy-eval-v2 测量，性能归一化复用本技能的 parse_aisbench_result.py） | `对这两个模型实现做同口径精度与性能测量` |
| `model-profiling-analysis` | 整网 profiling 采集、逐 rank 离线解析、完整性检查与瓶颈分析（采集方法论文档，脊柱 PRELUDE 采集执行器的操作参考；kernel 角色的 E 相位已委托 profile-agent 子代理执行采集分析） | `采集当前模型画像并分析计算、通信和 Host 瓶颈` |
| `vllm-operator-e2e-test` | 算子回灌、编译/加载确认，以及集成后 wrapper/dispatch 的算子精度与性能验证 | `将算子 best 回灌隔离 vLLM 并验证实际加载与对齐` |
| `tuning-evidence-report` | 汇总算子、集成、模型精度及模型性能四级证据，报告累计与增量收益 | `整理各轮保留/回退和最终模型收益证据` |
| `tuner-workflow-controller` | 从冻结目标与实测历史确定模型轮次保留/回退、累计 best 与停止 | `根据双锚模型实测判定下一轮动作` |
| `ascend-op-rebuild` | 改动后的 AscendC 算子重编译、安装与生效验证（vllm-ascend csrc / CANN ops-* 双链路），含源码获取、单算子增量编译、隔离安装、三层验证与回退 | `算子改完了，怎么重编译让它在 vLLM 里生效` |
| `hotspot-op-attribution` | 热点算子归因与调优准入：算子调优、机制技能与 cannbot MCP 三来源能力映射、七类源码定位、实际调用 shape/dtype 交接、不可调候选识别告知 | `帮我归因这批热点算子：哪些可进入调优、源码在哪、用什么 shape 建基线` |
| `operator-performance-suite-generator` | 为大算子生成覆盖 compute/memory/latency 三区域的性能测试套，含 Roofline bound 分类 | `给这个大算子生成覆盖三区域的性能测试网格` |
| `operator-fusion-analysis` | 分析连续算子链的 launch、GM 流量、cache/layout 和量化融合机会，输出与具体算子库解耦的设计简报 | `分析这条算子链是否适合做 Triton/AscendC 融合` |
| `operator-accuracy-suite-generator` | 为大算子生成多 shape/dtype 组合的精度测试套，落盘粒度拉齐 compare-result-analyzer | `给这个大算子生成多 shape/dtype 的组合精度测试` |
| `glue-waste-elimination` | 消除搬运浪费/胶水开销类算子热点：静态输入物化提升（缓存化）+ 小算子链融合双机制，含机制路由表与统一验证门禁 | `帮我消除这个高频 Transpose/胶水算子链的冗余搬运` |
| `triton-pattern-cards` | Triton 算子优化 pattern 卡片库（41 pattern + 15 扩展 + 4 症状卡）：症状索引 → pattern 索引 → 卡片的机制选择细化路由，不替代 Bound 判定，用于算子调优的机制选择 | `帮我按症状证据细化这个 Triton 算子的优化方向` |

### 2.6 文档审查 Skills

| Skill | 作用 | 示例 prompt |
| --- | --- | --- |
| `document-ux-review` | 按 README 真跑并审查文档可用性 | `按这个仓库的文档跑一遍，看新手能否走通` |
| `gitcode-code-reviewer` | 审查 GitCode PR | `review 这个 PR 并指出问题` |
| `github-raw-fetch` | 拉取 GitHub 文件或 docs | `把这个 GitHub 文档页转成可读内容` |

### 2.7 Monitor Skills（人面监控壳）

| Skill | 作用 | 示例 prompt |
| --- | --- | --- |
| `tuner` | tuner 调优 run 的人面监控壳（驱动形态 A：脊柱自驱跑到底，本 skill 不进控制链路）：起跑（detached 起脊柱进程，ssh/容器两形态）、状态查询（status＋events＋DB 直读）、审批转达（pending_approvals 呈人面、approve 回填）、收工报告（report＋终态判读）。编排器起跑时自动物化进 run 目录的 `.claude/skills/`，与 run 同机的 Claude 会话即可以 `/tuner` 调起 | `/tuner 起跑 Qwen3-30B-A3B，目标 +5%，跑完给我终报` |

## 3. Skill 使用

当用户在对话中输入任务时，Agent 会根据 prompt 的意图自动匹配并触发相应 skill。
如果已知要用哪个 skill，也可以通过 `/skill` 命令手动加载指定技能。

| 命令                              | 说明                                                                           |
|---------------------------------|------------------------------------------------------------------------------|
| `/skills`                       | 打开交互式 Skill 列表，上下键浏览、回车加载。                                                   |
| `/skills <skill-name>`          | 直接指定 Skill 名称加载，如 `/skills ascend-computation-analysis`。                     |
| `/skills <skill-name> <prompt>` | 加载 Skill 并传入任务执行，如 `/skills ascend-computation-analysis 帮我根据性能数据分析有无计算类的瓶颈`。 |

![skills_browser](../docs/zh/figures/skills_browser.png)

## 4. 自定义添加 Skill
 	 
除了内置 Skill，用户进入`msagent`交互界面后，可通过 `/add-skill` 从本地路径安装自定义 Skill，满足个性化场景需求。支持指定 Skill 目录或 `SKILL.md` 文件，安装后立即生效。

| 命令 | 说明 |
| --- | --- |
| `/add-skill <path>` | 从本地路径安装 Skill 目录。 |
| `/add-skill <path>` | 也可直接指定 `SKILL.md` 文件路径。 |

![add_skill](../docs/zh/figures/add_skill.png)

## 5. 安装 Skill 到其他 Agent

可按目标 Agent 支持的方式安装 Skills：

### 5.1 方式一：使用 `npx skills` 管理工具

适用于已集成 `npx skills` 工作流的 Agent。若目标 Agent 不支持该工具，请使用下方“手动拷贝”方式。

```bash
git clone https://gitcode.com/Ascend/msagent.git
cd msagent/skills

# 查看当前仓库包含哪些 skill
npx skills add . --list

# 安装指定的某个或某几个 Skills
npx skills add . --skill ascend-communication-analysis --skill ascend-computation-analysis

# 将 Skills 安装到特定的 Agent（例如 trae 和 opencode）
npx skills add . -a trae -a opencode

# 安装仓库中的所有 Skills 到全部 Agents
npx skills add . --all

# 安装仓库中的所有 Skills 到指定的多个 Agent
npx skills add . --skill '*' -a trae -a opencode
```

### 5.2 方式二：手动拷贝 Skill 目录

适用于支持扫描本地 skills 目录的 Agent。安装前请先确认目标 Agent 的 skills 目录约定。

```bash
git clone https://gitcode.com/Ascend/msagent.git
cd msagent/

# opencode
cp -r skills/profiler/ascend-profiler-db-explorer ~/.config/opencode/skills/

# claude
cp -r skills/profiler/ascend-profiler-db-explorer ~/.claude/skills/

# codex
cp -r skills/profiler/ascend-profiler-db-explorer ~/.codex/skills/
```
