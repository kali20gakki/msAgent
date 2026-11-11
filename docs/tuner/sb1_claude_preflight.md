# SB1-6 装机面实测工单：claude CLI 底座三查（115 container_xm＋1.95）

> 归属：验证窗执行（开发窗不碰机器）。开发计划 v8 SB1-6 条款（:304）＋SB1 收口门
> 「容器面三查记录留档」的落档处——三查结果由验证窗回填本档末节。
> 前置依赖：**key 重配是用户动作**（11-09 外部维护扫荡剥除两机 key 与 .bashrc
> 行、serve 面双亡，教训在档）——查②须 key 在位，晨批须呈此依赖。

## 0. 装机纪律（先行）

- 装机单 hash 真源化：只装 **SB1 收口 commit**（见晨批装机单），不用阶段内 WIP。
- 装→验→起三步分开；mid-run 勿装机（有编排器 run 在跑则排停泊窗）。
- 双机面：115 `container_xm`（skill 线容器）＋1.95。装完 `msagent tuner code-id`
  逐名 HIT 核对。

## 1. 三查

**查① 安装面**：两机各自 `claude --version`——在 PATH 即录版本；不在则装
（npm 全局或平台包，装哪份录哪份）。版本号是查③的前置（旗标面随版本漂移）。

**查② 凭证面**：`claude -p` headless 的认证路径实测（环境变量 key 或登录态，
以两机现场可配者为准）。key 现抓不落盘不打印；配置方式与凭证面结论回填本档。
依赖用户重配 key（或当面指定装机面凭证路径）。

**查③ `-p` 非交互权限行为**：headless 下被拒工具的行为（报错退出 or 挂死）、
`--permission-mode` 取值实测。我们的权限面靠 `--allowedTools`/`--disallowedTools`
构造，装机面须证实在 `-p` 模式下真被尊重（版本差异面）。

## 2. 旗标面实测（调起 contract 真机对照）

runner 调起形（`agents/runner.py`）：`claude -p --output-format json --max-turns N
<session_argv> --mcp-config <path>`；session_argv 三件套（`session_config.py`）：
`--append-system-prompt`（数 KB 中文角色说明）／`--allowedTools`（逗号并列，含
`mcp__<spine>` 前缀）／`--disallowedTools`／`--setting-sources project`。

逐项实测清单（不符即修，**修法落 session_config 单点**，不在 runner 分叉）：

| 旗标 | 验什么 |
|---|---|
| `-p` ＋ `--output-format json` | 封面回执真按 json 流回（envelope 结构与 runner 解析一致） |
| `--max-turns` | 真截断且 exit 形态与解析相符 |
| `--mcp-config` | 脊柱 server 真注入、会话里 `mcp__<spine>__*` 工具可见 |
| `--append-system-prompt` | 长中文提示词完整到达（argv 长度不撞） |
| `--allowedTools` | 逗号语义＋工具真被放行；未被列的工具在 `-p` 下的行为 |
| `--disallowedTools` | 真被摘除 |
| `--setting-sources project` | 只认项目配置面（不拾宿主全局配置） |

## 3. claude 版本进 env_versions 快照

代码面已支持：`executors/env.py` `_probe_claude_version`（fail-soft：探不到落
`unknown` 不判失败；可执行文件解析与 runner **单源** `claude_executable`，
`TUNER_CLAUDE_EXE` 是装机面非缺省路径口子）。双向对照测试已钉
（test_executors.py：在场录值／缺位落 unknown）。

**装机面零手工动作**：装毕 claude 后首个 PREFLIGHT 自然携带。判读＝
`baseline/env_versions.json` 的 `values.claude_version` 在场（d31e589 条款行使毕）。

## 4. 端到端真机首验（收口门后置面）

机器面（伪件弧）已钉：`test_end_to_end_fake_claude_drives_the_real_spine_tools`
（analyst：get_state 真投影＋emit_intent 真事件流）＋
`test_end_to_end_operator_session_triggers_run_test_over_the_spine`
（operator：经脊柱触发 run_test）——现有调起点即收口门条款。

真机首验＝真装 claude 起一个冒烟 run：analyst 会话真起、intent 真落
（events 有角色会话产物、无「找不到 claude 可执行文件」）。

## 5. 三查结果回填（验证窗填写）

_（待验证窗回填：查①/②/③ 结论、旗标面逐项对照、发现的偏差与修正落点。）_
