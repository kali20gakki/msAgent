# 安装指南

## 前置

```powershell
agfsm --version      # 需要 ≥ 0.8.0
```

- Python ≥ 3.10；
- agfsm（`agfsm`）≥ 0.8.0；版本不够时插件装不上，pip 会报依赖不满足。

## 名字从哪来

| 名字 | 定义在 | 现在是什么 |
|---|---|---|
| flow id | `pyproject.toml` 的 `[project.entry-points."agent_guild.flows"]` 的键 | `model_quantization` |
| Python 包名 | `pyproject.toml` 的 `packages` + `package-dir` 把包名映射到 `src/` | `model_quantization`（源码目录就是 `src/`） |

两者现在同名，但是两个东西：

- `agfsm` 只认 entry point 的键（flow id），不看目录名，也不看包名；
- 包名是 Python 导入名，由 `packages` 和目录决定；
- 改包名：同步改 `packages` 与 entry point 的**值**，flow id 不变；
- 改 flow id：改 entry point 的**键**，并删掉旧 id 的 `<runs-dir>/.agfsm/flows/<旧id>/`。

## 安装

```powershell
pip install -e outputs/2026-11-03-msmodelslim-quant-agent/skills/model-quantization-register
agfsm flows --list          # 能看到 model_quantization 且 available=true 就算装好
```

装完先别 `init`：`init` 会真的建 run，`advance` 会真的跑动作，都不适合当安装自检。

## 卸载

```powershell
pip uninstall model-quantization-plugin
```

再删 `<runs-dir>/.agfsm/flows/model_quantization/`（lock 与缓存）。

## 装上之后：把本 skill 从运行时拿掉

装好、验收通过后，运行时的技能目录里**不要有** `model-quantization-register`。

- 运行时只需要 `model-quantization-run` 与领域技能（环境、评测、策略、适配）；
- 拿掉不影响跑：`flows --list` / `init` / `advance` 用的是已装插件；
- 要改流程时挂回来，改完再拿掉。
