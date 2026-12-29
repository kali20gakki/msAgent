# 安装指南

## 前置

```powershell
agfsm --version      # 需要 ≥ 0.9.0
```

- Python ≥ 3.10；
- agfsm（`agfsm`）≥ 0.9.0；版本不够时插件装不上，pip 会报依赖不满足。

## 名字从哪来

| 名字 | 定义在 | 现在是什么 |
|---|---|---|
| flow id | `pyproject.toml` 的 `[project.entry-points."agent_guild.flows"]` 的键 | `model_adaptation` |
| Python 包名 | `pyproject.toml` 的 `packages` + `package-dir` 把包名映射到 `src/` | `model_adaptation`（源码目录就是 `src/`） |

两者现在同名，但是两个东西：

- `agfsm` 只认 entry point 的键（flow id），不看目录名，也不看包名；
- 包名是 Python 导入名，由 `packages` 与目录决定；
- 改包名：同步改 `packages` 与 entry point 的**值**，flow id 不变；
- 改 flow id：改 entry point 的**键**，并删掉旧 id 的 `<runs-dir>/.agfsm/flows/<旧id>/`。

## 安装

```powershell
pip install -e skills/model-adaptation-register --no-deps --no-build-isolation
agfsm flows --list          # 能看到 model_adaptation 且 available=true 就算装好
```

锁文件首次使用时自动生成：`<runs-dir>/.agfsm/flows/model_adaptation/ag.lock`。
`--no-deps` 是因为 `agfsm` 由引擎侧统一装，插件不重复拉；没有它 pip 会按 `dependencies` 去装一遍。

装完先别 `init`：`init` 会真的建 run，`advance` 会真的跑动作，都不适合当安装自检。

## 卸载

```powershell
pip uninstall model-adaptation-plugin
```

再删 `<runs-dir>/.agfsm/flows/model_adaptation/`（lock 与缓存）。

## 装上之后：把本 skill 从运行时拿掉

装好、验收通过后，运行时的技能目录里**不要有** `model-adaptation-register`。

- 运行时只需要 `model-adaptation` 与主流程的执行侧；
- 拿掉不影响跑：`flows --list` / `init` / `advance` 用的是已装插件；
- 要改流程时挂回来，改完再拿掉。
