# Role 接入开发指南

## 1. 了解接入流程

msagent 的编排器负责分配任务和资源，role 负责完成具体调优工作：

```text
编排器完成环境检查和模型基线
    ↓
按顺序选择角色，生成任务书 brief
    ↓
启动角色入口 entry.py，交出卡、端口和运行时间
    ↓
角色读取任务书，自行部署、实验、测量并选出最佳方案
    ↓
角色释放资源，写入提案和 result
    ↓
编排器校验交付，决定调用下一角色、结束或等待补料
```

当前槽位顺序为 `kernel → serving → quant → hyperparam`，只运行已登记且未跳过的槽位。`kernel` 必须运行；`serving` 当前是参考桩；`quant` 已预留但尚未登记实现。

接入时需要区分两个名称：

- **槽位（slot）**：编排器中的调度位置，例如 `hyperparam`。
- **角色（role）**：SDK 配置中的角色 ID，例如 `optix`。入口负责将槽位任务交给对应角色，两者名称可以不同。

下文以在已有 `quant` 槽位接入 `quantizer` 角色为例。示例用于说明开发方式，需要实现真实业务后才能运行。如果要增加全新槽位或父角色内部的子代理，见第 4 节。

## 2. 实现并注册角色

### 第一步：创建角色目录

在 `src/domain_agents/` 下创建可导入的 Python 包：

```text
src/domain_agents/quantizer/
├── __init__.py
├── agent.md          # 角色职责和执行流程
├── agent-sdk.yaml    # 模型、Skill、工具等配置
├── entry.py          # 编排器调用的启动入口
├── prepare.py        # 按需增加：输入检查和配置转换
└── delivery.py       # 按需增加：从实测结果导出交付件
```

角色专属 Skill 可以放在本包的 `skills/` 下，共享 Skill 放在 `src/domain_agents/common/skills/`。当前项目的 editable 安装已包含 `src/domain_agents` 包根。

### 第二步：编写角色说明和 SDK 配置

`agent.md` 应明确角色的工作顺序、判断标准和交付要求，建议按以下内容编写：

1. **检查输入**：读取任务书，确认模型、负载、目标、约束和资源满足要求；缺材料时说明缺什么。
2. **执行调优**：部署模型、建立对照、生成候选并测量，保存真实证据；明确精度验证范围和停止条件。
3. **选择结果**：根据实测结果选择最佳方案，保留复现所需的完整配置和产物。
4. **结束任务**：停止本次服务和进程，释放资源，最后写入交付结果。

例如，kernel 在角色内部完成 profiling、算子优化和整网性能复验；超参寻优角色则调用准备和导出脚本，把外部工具的配置及结果转换成统一格式。新角色可以采用相同分工：提示词描述流程，脚本负责输入校验、测量和结果导出。

`agent-sdk.yaml` 的最小配置如下：

```yaml
version: 1
backend: claude
backends:
  claude: {}
roles:
  quantizer:
    description: 根据任务书完成量化实验并交付最佳方案。
    system_prompt:
      files: [agent.md]
    skills: []
    tools:
      builtin: [read_file, search, write_file, edit_file, shell]
      application: []
      mcp: []
    limits: {}
    subagents: []
```

需要使用共享 Skill 时，在顶层增加 `skill_roots`，并在角色的 `skills` 中选择。例如：

```yaml
skill_roots:
  tuner: package:domain_agents.common.skills/tuner
roles:
  quantizer:
    system_prompt:
      files: [agent.md]
    skills:
      - tuner:vllm-model-service
    tools:
      builtin: [read_file, search, write_file, edit_file, shell]
```

此片段用于合并到前面的配置。选中 Skill 后，还需授权它实际使用的工具。MCP 需同时定义 `mcp_servers`、选择角色的 `mcp` 服务，并在 `tools.mcp` 中列出具体的 `服务名/工具名`。

配置中的相对路径均以 YAML 所在目录为基准。模型可在 role 或 backend 中指定，凭据由部署环境提供。完整配置规则见 [Agent SDK 文档](../agent-sdk.md)。

### 第三步：编写启动入口

大多数新角色可以复用 `tuner.domains.sdk_entry`，只需在自己的入口中定位配置并指定 role ID：

```python
import os
import sys
from pathlib import Path

from tuner.domains import sdk_entry


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    config = os.environ.get("TUNER_DOMAIN_AGENT_CONFIG")
    if not config:
        config = str(Path(__file__).with_name("agent-sdk.yaml"))
    return sdk_entry.main(
        ["--config", config, "--role", "quantizer", *args]
    )


if __name__ == "__main__":
    raise SystemExit(main())
```

通用入口会校验 brief、调用 SDK、传入时间和轮次预算，并检查 SDK 返回对象是否与盘上 result 一致。超参寻优的 `domain_agents/optix/entry.py` 就采用这种方式。

应显式传入本角色配置：通用入口的默认配置仍指向 kernel，不会按 role 名自动查找。`TUNER_DOMAIN_AGENT_CONFIG` 是多个域共用的覆盖变量，设置后要确保配置包含实际调用的角色。

### 第四步：注册到编排器

在 `src/tuner/domains/registry.py` 的 `BUILTIN_AGENTS` 中增加条目：

```python
"quant": {
    "entry": "quantizer-agent",
    "invocation": (
        PYTHON_PLACEHOLDER,
        "-m",
        "domain_agents.quantizer.entry",
        BRIEF_PLACEHOLDER,
    ),
    "lease_window_s_default": 14400,
    "min_run_window_s": 3600,
},
```

各字段的含义：

| 字段 | 含义 |
|---|---|
| `quant` | 槽位名，须与相位表中的名称一致 |
| `entry` | 用于日志与审计的 agent 标识 |
| `invocation` | 启动参数列表，须与入口参数匹配 |
| `lease_window_s_default` | 默认租约上限，单位为秒 |
| `min_run_window_s` | 允许启动角色的最小时间窗口，单位为秒 |

`invocation` 必须包含 `{brief}`，另支持 `{python}` 和 `{run_root}`。`{python}` 会替换为编排器使用的解释器，不要写死机器路径。

注册后，新 run 默认会运行该槽位。需要跳过时，在启动命令中指定 `--skip-domains quant`；名单随 run 保存。只添加 YAML 角色不会触发顶层调度，也不需要创建旧的 `domain_plugins.json`。

## 3. 处理任务书并交付结果

### 3.1 从 brief 获取输入

入口收到的是任务书文件的绝对路径，子进程工作目录为本次角色工作区。角色应从 brief 读取以下信息：

| 字段 | 用途 |
|---|---|
| `identity` | 模型、框架版本、硬件信息 |
| `objective` | 优化目标、精度要求、延迟约束和禁止修改项 |
| `workload` | 输入/输出长度、并发和数据集 |
| `baseline_reference` | 基线配置、启动方式、读数和噪声带 |
| `measurement_protocol` | 测量方法、测量次数和冻结量具引用 |
| `resource_grant` | 获得授权的节点、卡、端口和租约 |
| `shared_evidence.prior_artifacts` | 上一角色交付的提案文件路径 |
| `process` | 工作区、证据目录、结果路径、读取范围和预算 |

使用 `process` 指定的路径，不要自行拼接结果文件名。普通域工作区为 `domains/<slot>/c<周期>-r<调用次数>/`；其中调用次数按槽位分别计数，与角色内部候选轮次不同。

实验时遵守以下要求：

- 使用任务书中的冻结负载和量具。引用 `bench_spec.json` 时核对 hash；外部工具无法完整映射量具参数时应报告原因。
- 读取范围以 `process.read_only_paths` 为准；代码修改和实验产物放在本次工作区。
- 上一角色的提案是交接证据，编排器不会自动部署它。需要继承时，由本角色读取、部署并重新验证。
- 核对指标单位。当前 `throughput_qps` 基线来自 AISBench 的输出 token/s，不能按名称直接理解为请求/s。

### 3.2 控制运行时间并释放资源

编排器通过 `TUNER_DOMAIN_E2E_TIMEOUT_S` 提供本次尝试的自停预算。入口应据此计算截止时间，后续工具共用剩余时间；准备、思考、编译、部署和测量都计入预算。

角色只使用 `resource_grant` 授权的资源，并在正常结束、异常和超时路径停止自己的服务与进程。可复用 `domain_agents.common.model_service` 管理服务。新槽位须显式接好清理逻辑，当前 kernel/hyperparam 的多机清理兜底不会自动覆盖新槽位。

**先完成资源释放，再发布 result。** 普通域一旦出现 result 就可能被编排器收账和回收进程，不应在此后继续实验或保存必要证据。

### 3.3 按状态交付

角色交付两类文件：提案文件保存最佳方案，result 保存本次任务状态及提案路径。

| `result.status` | 使用场景 | `proposals` |
|---|---|---|
| `completed` | 任务完成，有可交付结果 | 唯一快照的相对路径 |
| `partial` | 已有可交付结果，探索尚未完成 | 唯一快照的相对路径 |
| `exhausted` | 搜索耗尽，没有可交付候选 | `[]` |
| `needs_input` | 缺少必要输入，需要补料 | `[]` |
| `failed` | 本次执行失败 | `[]` |

正结果必须交付**恰一支完整的 `config_snapshot`**，不是多个候选或单个参数增量。提案的 `change` 必须包含 `serving_flags`、`env`、`files` 三个字段，覆盖最终方案需要的配置和文件。

result 的结构示例如下。这里只演示格式，实际身份、时间与提案内容应从本次任务生成：

```json
{
  "schema_version": "1.3",
  "brief_id": "brief-quant-c0-r1",
  "status": "completed",
  "status_detail": "已完成实验并导出最佳方案。",
  "identity_echo": {
    "model_name": "example-model",
    "framework_name": "vllm-ascend",
    "framework_version": "example-version",
    "nodes": [{"host": "example-host", "cards": [0, 1, 2, 3]}]
  },
  "proposals": ["proposals/quant-best.json"],
  "iteration_log": null,
  "private_state": null,
  "claimed_summary": {
    "best_proposal_id": "quant-best",
    "claimed_e2e_delta_pct": null,
    "claimed_vs": null,
    "best_round": null
  },
  "provenance": {
    "agent": {"name": "quantizer-agent", "version": "0.1.0", "runtime": "claude"},
    "timing": {
      "started": "2026-11-22T00:00:00Z",
      "ended": "2026-11-22T00:10:00Z",
      "wall_clock_s": 600,
      "turns_used": 20
    },
    "budget_exhausted": false
  }
}
```

完整提案字段和样例见 [I/O 规约](domain_agent_io_contract.md)。`proposals` 放文件路径，不内联提案对象；`brief_id` 和 `identity_echo` 应与本次 brief 对应。`wall_clock_s`、`turns_used` 使用非负整数。

交付前可复用项目校验器：

```python
from pathlib import Path

from tuner.domains.result import validate_domain_proposal
from tuner.domains.verify import verify_domain_result
from tuner.state.artifacts import atomic_write_json


def publish(brief: dict, proposal: dict, result: dict) -> None:
    workspace = Path(brief["process"]["workspace_dir"])
    proposal_ref = result["proposals"][0]
    errors = validate_domain_proposal(proposal, path=proposal_ref)
    if errors:
        raise ValueError(str(errors))
    atomic_write_json(workspace / proposal_ref, proposal)
    errors = verify_domain_result(brief, result)
    if errors:
        raise ValueError(str(errors))
    atomic_write_json(Path(brief["process"]["result_path"]), result)
```

此函数演示正结果发布，调用前应已完成资源清理。先写证据和提案，最后原子写 result。SDK 返回的业务对象须与盘上 result 相同；SDK 的 `text/data_json` 是返回外壳，不属于 result 字段。

编排器负责格式和交付纪律校验，当前不会在每个角色交付后自动重新部署并测量。实测、精度覆盖和最佳方案选择由角色负责，`claimed_summary` 中的声明不会直接控制相位或证明目标达成。

## 4. 其他接入情况

### 新增一个顶层槽位

如果新角色需要独立调度，而现有槽位不适合，还需完成以下编排改动：

| 文件 | 改动内容 |
|---|---|
| `src/tuner/phases/model.py` | 增加相位及相关词表，补齐前后槽位、结束和阻塞的合法迁移 |
| `src/tuner/domains/registry.py` | 在 `SLOT_CHAIN_ORDER` 确定顺序，在 `BUILTIN_AGENTS` 注册入口 |
| `src/tuner/phases/handlers.py` | 在 `_HANDLERS` 中将新相位接到 `_domain_phase` |
| `src/tuner/phases/predicates.py` | 在该模块的 `_HANDLERS` 中将新相位接到 `_domain_phase` |

随后验证调度顺序、跳过槽位、调用计数、资源回收和监控显示。如果通用 brief 无法提供必要输入，再同步扩展生成器、校验器和接口文档。

### 增加角色内部子代理

如果新能力由父角色按需调用，例如 kernel 调用 `profile-agent` 分析 profiling，可作为子代理接入：

1. 在父角色使用的 YAML `roles` 中定义子角色，写明 `description`、提示词和工具。
2. 在父角色的 `subagents` 中增加子角色 ID。
3. 在父角色提示词中明确调用时机、输入、预期输出和验收方式。

子代理由父角色验收结果，共用父角色的资源授权和时间预算，无需注册新顶层槽位。自行构造 SDK 时，要给子代理留出调用深度和次数；根调用也占用 `max_calls`，不能将其设为 `1`。

### 处理补料与重试

`needs_input` 会使 run 等待补料。补齐材料后，按停止详情移走或改名旧 result，再执行 `resume --unblock`。普通域重试会复用工作区，新角色须检查已有文件，不能假定每次从空目录启动。

当前检查点续跑仅对 kernel 的专用协议接通。新角色需要此能力时，还须扩展编排器的退出监督和检查点协议，不能仅增加 `--resume` 参数。`private_state` 只用于同槽位后续调用的私有记忆。

`partial` 表示有部分成果，不保证自动再次调用本角色。编排器决定后续路由，当前链尾也不保证自动进入下一宏周期。

## 5. 验证接入是否完成

接入前至少完成以下检查：

- **配置**：角色、提示词、Skill 和工具均可正确加载，默认配置与覆盖配置均符合预期。
- **调度**：登记后能按顺序调用，启动参数和工作目录正确，跳过配置生效。
- **交付**：正结果通过唯一快照校验，负结果无提案，SDK 返回对象与文件一致。
- **异常**：缺输入、损坏结果、无卷退出、超时均能正确处理，重试能识别已有文件。
- **资源**：成功和失败后均释放本次服务、卡和端口，多节点任务逐节点确认。
- **真机**：使用冻结量具验证真实效果，能够用交付快照复现，并说明未验证的内容。

可先运行通用接入测试，再增加本角色的业务测试：

```bash
python -m pytest tests/tuner/test_domain_handoff.py tests/tuner/test_domain_brief_and_verify.py tests/tuner/test_domain_spawn_collect.py tests/tuner/test_domain_reference_plugin.py tests/tuner/test_domain_wiring.py tests/tuner/test_sdk_entry.py
```

真机联调时，先安装并核对版本，再启动任务；运行中的 run 不更新安装体。

```bash
python src/run.py tuner code-id
python src/run.py tuner run --model <模型名> --config <e2e_config.yaml> --detach
python src/run.py tuner status <run_dir> --json
python src/run.py tuner follow <run_dir> --observe-only
```

排查启动和交付问题时，先查看角色工作区的 `spawn.json` 及其中指向的 stdout/stderr 日志；SDK 调用记录在 `<run_dir>/agent-sdk/invocations/` 下。

接入提交应包含角色代码、SDK 配置、提示词、部署依赖说明、交付样例和验证结果。

## 6. 常用参考

| 需要了解的内容 | 参考位置 |
|---|---|
| 槽位注册 | [registry.py](../../src/tuner/domains/registry.py) |
| 任务书生成 | [brief.py](../../src/tuner/domains/brief.py) |
| SDK 启动入口 | [sdk_entry.py](../../src/tuner/domains/sdk_entry.py)、[OptiX 入口示例](../../src/domain_agents/optix/entry.py) |
| 结果校验 | [result.py](../../src/tuner/domains/result.py)、[verify.py](../../src/tuner/domains/verify.py) |
| 进程调起与回收 | [domain.py](../../src/tuner/executors/domain.py) |
| 子代理配置示例 | [kernel 配置](../../src/domain_agents/kernel/agent-sdk.yaml) |
| 完整字段定义 | [域代理 I/O 规约](domain_agent_io_contract.md) |
| SDK 配置与能力 | [Agent SDK](../agent-sdk.md) |
