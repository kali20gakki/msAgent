# ENV_QUANT（主流程状态）

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：确认量化环境就绪：`msmodelslim` 源码在工作目录、工具可用、卡可见、能写盘。

| 项 | 内容 |
|---|---|
| 执行者 | subagent |
| 辅助技能 | 按需自选（按技能描述找） |
| 交付物 | [`templates/env_quant.json`](templates/env_quant.json) |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：agent。** 状态契约在本文件；容器获取、`msmodelslim` 安装、静态检查的方法按技能描述自行选。

## 输入

全部从 context 取，不读文件：

| 事实 | 来源 | 用来做什么 |
|---|---|---|
| `model_path` | `context.states.GOAL` | 确认模型目录存在；估算基础权重体积，判断磁盘够不够 |
| `device_type` | `context.states.GOAL` | 决定要不要查 NPU |
| `device_indices` | `context.states.GOAL` | `npu` 时确认这几张卡可见 |
| `save_path` | `context.states.GOAL` | 写盘探针 |
| `workdir` | `context.workdir` | 所有命令的工作目录 |

## 输出

### 交付物 `env_quant.json`（审计记录，给人回溯）

| 字段 | 含义 |
|---|---|
| `status` | 本次结果 |
| `state_failure` | 失败码；成功为 `null` |
| `device_type` | 实际使用的设备类型 |
| `requested_indices` | GOAL 要求的卡 |
| `visible_devices` | 实际可见的卡 |
| `msmodelslim` | 源码位置（在 `{workdir}/msmodelslim`）、版本、commit |
| `save_probe` | 写盘探针：路径 + 本次 run id |
| `source` | 失败来源；成功为 `null` |

### observation

| 字段 | 值 |
|---|---|
| `status` | `ok` 或 `failed` |
| `state_failure` | 失败码；成功为 `null` |
| `evidence` | 指向 `env_quant.json` 的 `path` + `sha256` |

## 执行步骤

1. 按「输入」取齐五个事实；
2. 确认 `{workdir}/msmodelslim` 有源码（没有就先取得），记下版本与 commit；
3. 在 `{workdir}` 确认 `msmodelslim` 可用（`msmodelslim --help`）；
4. `npu`：`npu-smi info` 确认 `device_indices` 可见、health 正常；`cpu` 跳过设备检查；
5. 在 `save_path` 写一个本次 run 的探针文件，确认可写；
6. 估算基础权重体积，和 `workdir` 剩余空间比较；
7. 写 `env_quant.json`，按实际结果填 `status` / `state_failure` / `source`；
8. 提交 observation，`evidence` 指向 `env_quant.json`。不要自行判定 pass。

## 失败码

| 码 | 什么时候写 |
|---|---|
| `env_retryable` | 可恢复的环境问题：依赖缺失、权限不足、临时错误 |
| `device_unavailable` | 要求的卡不可见，或 health 异常 |
| `resource_exhausted` | 资源不够（这里主要是磁盘） |
| `disk_low` | 磁盘剩余空间放不下基础权重 |
| `fatal` | 不可恢复（驱动、机器层面） |
| `unknown` | 排查不出原因 |

不写就当作成功。磁盘不足时不要自行清理文件。
