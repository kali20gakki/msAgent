---
name: atk-operator-testing
description: >
  用 ATK（AscendTest/ATK，闭源 whl）为 Ascend 算子生成测试用例并执行精度/性能测试。
  当 ops-performance-tuning 的 Step 2/3/7/8 走 test_engine=atk 路径、需要编写用例设计
  YAML / 自定义执行器（executor）/ 参数约束插件（generate）/ 节点配置（node.yaml），
  或解析 atk_output、排查 ATK 运行问题时使用。覆盖四类算子：torch Python 层
  （function/method）、Triton（triton_function 或自定义 wrapper）、AscendC（编译后
  pyaclnn）、CANN 内置 aclnn（可直接复用 ops-* 仓官方 atk_*.json）。
keywords: [atk, accuracy, performance, testcase, yaml, executor, pyaclnn, triton, aclnn]
---

# ATK 算子测试（Tuner/Operator 的 ATK 引擎操作手册）

本 skill 是 ATK 的**操作层知识**：怎么写用例、怎么跑、怎么解析。测试何时介入调优流程
（三道门禁、口径纪律、降级规则）由 `ops-performance-tuning` 主导，本 skill 不重复。

## 执行前检查（进入 H 阶段前对 ATK 可测形态强制执行）

```bash
python3 <ops-performance-tuning>/scripts/atk_runner.py probe
```

- probe 成功（exit 0）→ 直接使用（atk_cli 路径已在输出中）
- probe 失败（exit 2）→ **自动安装（无需询问用户）**：
  ```bash
  python3 <ops-performance-tuning>/scripts/atk_runner.py install --yes \
      [--pip-index <内网源>]     # 公网受限时指定；venv 落当前工作目录 .atk-venv-<版本>
  ```
  安装后从 `atk_env.log` 读 venv 路径，后续 gen/run/parse 统一带
  `ATK_VENV_DIR=<工作目录>/.atk-venv-<版本>` 前缀；`atk_version` 记入 scope.json
- 安装失败 → 按输出中的环境侧待办落 `atk_env_todo.md`，测试降级 legacy（调优不阻塞）

**前置口径选择（决定本算子用什么口径，详见 ops-performance-tuning「测试引擎选择」）**：
- 精度一律优先 ATK accuracy（torch 层/aclnn/Triton wrapper 均实测可用）
- 性能仅 **aclnn 单 kernel** 用 ATK `performance_device`；**Triton kernel 与复合算子**（unique 类）op_summary 匹配不到 → **性能直接走 legacy event**（torch.npu event，warmup/中位数口径），不要先跑 ATK 采集再降级
- **pyaclnn backend（AscendC 直调）当前不可用**（`run_modes` 框架缺陷，v26.7.8/v26.9.7 复现）→ AscendC 算子走 custom opp + torch API + 自定义执行器（npu backend）
- 组合口径（ATK 精度 + legacy event 性能）合法：两类结果分别落盘，性能结论只消费 event 侧数字

- 版本锚定：默认 latest 正式版；**知识按安装 tag 对齐，禁止按 main 在线拉文档**（存在"文档超前于 whl 行为"案例：v26.9.7.1 去掉了双标杆三方 shape 校验）
- 在线深查（多机连跑/报告字段/新特性）：`https://raw.gitcode.com/AscendTest/ATK/raw/<安装tag>/ATK使用指南/<file>.md`（中文路径 URL 编码；须用 raw.gitcode.com 域，`gitcode.com/.../raw/` 是 HTML 页不可用）

## 四类算子接入速查

| 算子类别 | 用例设计 | 执行 backend | 模板 |
|---|---|---|---|
| ① torch Python 层 | `api: pytorch` + `api_type: function/method` | `npu`(torch_npu) vs `cpu` | `templates/pytorch_function.yaml` |
| ② Triton | `api_type: triton_function`（先用最小样例验证）或自定义 wrapper | `npu` vs `cpu` | `templates/triton_op.yaml` + `triton_executor.py` |
| ③ AscendC（编译后 aclnn） | `aclnn_api_type` 自定义执行器，`-cp` 签名校验 | `pyaclnn` vs `cpu` | `templates/aclnn_op.yaml` + `aclnn_executor.py` |
| ④ CANN 内置 aclnn | 同 ③；**优先复用 ops-* 仓 `tests/st/aclnn<Op>/atk_*.json`**（核对分支与 CANN 配套） | 同 ③ | 同 ③ |

## 核心命令（使用 atk_runner，禁止裸调用 atk）

```bash
# 生成用例（Tuner 定向模式：dtype_numbers 固定 1，shape 来自 G 阶段 kernel_details.csv
# 的实际调用值 TopN+边界；禁止 smoke shape；size_distributions 仅限进入门禁覆盖增强）
python3 .../atk_runner.py gen --yaml aclnn_<op>.yaml --plugin ./ \
  --dtype-numbers 1 --out-dir tuning_artifacts/<op>/atk

# 执行（一条命令双任务；产物校验与引擎故障计数内置）
python3 .../atk_runner.py run --case json/all_<op>.json --node node.yaml \
  --plugin ./ --task accuracy,performance_device \
  --performance-data 400,50,36 --out-dir tuning_artifacts/<op>/atk \
  --artifacts-dir tuning_artifacts/<op>

# 解析 → result_saver 兼容 JSON（含 atk_version 等口径指纹）
python3 .../atk_runner.py parse --atk-output tuning_artifacts/<op>/atk/atk_output \
  --op <op> --variant baseline --soc a5 --task performance_device \
  --atk-version <probe检出> --performance-data 400,50,36 \
  --output tuning_artifacts/<op>/baseline
```

退出码：`0` 成功；`2` 环境缺失（待办+降级）；`3` 引擎故障（该轮降级 legacy 重跑）；
`4` 故障累计 ≥2（固定 legacy）；`5` 安装失败。

## 陷阱速查（写 YAML/executor 前必读）

| 陷阱 | 处理 |
|---|---|
| `-cp` 校验 float/double 不匹配 | executor 内 `_patch_aclnn_input_args` → `ctypes.c_double` |
| tiling 参数要求 nullptr | `_ACLNN_NULLPTR_INPUT_IDX` 按位下标置空（对照 `test_aclnn_*.cpp`） |
| `ListInt` 等复合入参在 JSON 被平铺 | **attrs 嵌套数组**，勿拆成多个 input（否则 `input_config expected list`） |
| 双后端输入不一致导致误判 | golden/init 同步 `input_data.kwargs`（固定 seed 或 `init_by_input_data` 覆盖）；**ATK 双端数据分发本身是同步的**（实测 hash 一致），误判多因下述语义陷阱 |
| **bool attr 的 `range_values` 必须单值 `true`**（实测 F6） | `[true, true]` 区间写法被解析为 **False**；对齐官方 CSV 裸值写法 |
| **顺序敏感算子的实现定义语义**（实测 F7） | 如 `torch.unique(sorted=False)`：NPU/CPU 输出顺序不同 → 对比类测试必须 `sorted=True` 或自定义精度比较 |
| **pyaclnn backend 框架缺陷**（实测 F8，v26.7.8/v26.9.7 复现） | `run opp failed: Argument 'run_modes' ... got NoneType`（节点配置任何写法不生效）；AscendC 直调暂不可用 → 走 custom opp + torch API + 自定义执行器（npu backend），缺陷上报 ATK 社区 |
| **性能口径按算子形态选择**（实测 F9/F10） | `performance_device` 的 op_summary 仅对名字可匹配的 **aclnn 单 kernel** 有效（torch.max→aclnn 实测 188.81µs ✓）；**Triton JIT kernel / 复合算子（unique 等）op_summary null → 0**；`performance_e2e` 数字不落 xlsx → Triton/复合算子性能走 **legacy event 口径**（skill 降级矩阵） |
| **gen 大 shape 随机 resolve 超时**（实测 F12） | 1677 万元素级 shape 随机生成 300s 超时 → 大 shape 用**手写定向 case JSON**（结构参照 gen 小 shape 产物，仅改 shape/range 字段；可选 `default_seed` 固定随机数据） |
| **精度 fail 归因：探针 hash 法**（实测 F13） | executor 内对输入/输出打 md5 hash 打印，一次运行定位"输入不同步 vs 输出语义差异"；精度 fail 先做此归因再决定修用例还是判算子回归 |
| ATK 未声明依赖（实测 F11：`pytz`；另有 `torch`） | venv 安装后跑一次 probe，缺啥补啥（pip 装）；裸环境 `atk --help` 因缺 torch 失败属预期（torch 由调优环境提供） |
| Triton JIT 编译计入性能 | JIT/预热放 `init_by_input_data`（语义上不计时） |
| `api_type`/`aclnn_api_type` 与 `@register` 名不一致 | 注册名与 YAML 字段严格一致，否则执行器不生效 |
| 输入取不到值 | 检查 YAML `name` 是否为空（空=位置参数入 args，非空=kwargs） |
| 标杆与待测输出数量不同 | 自定义执行器只返回需比较的输出，或自定义精度比较 |
| ATK 精度 fail ≠ 算子回归 | **先 baseline 交叉验证**（同用例跑 baseline 源码）：baseline 也 fail → 用例/引擎问题；baseline pass → 真实回归走回滚（禁止降级重测掩盖） |
| 多任务产物共存（atk_output 下多个任务目录） | parse 必须带 `--task-name` 过滤（按 mtime 取最新会串台，实测 B2） |

## 按需加载 references（不要一次全读）

| 任务 | 读 |
|---|---|
| 写用例 YAML（全字段/边界/特殊值） | [references/用例设计文件说明.md](references/用例设计文件说明.md) |
| 写 executor（BaseApi/InputDataset/PyAclnn 适配/单标杆构造） | [references/自定义执行方式.md](references/自定义执行方式.md)（MANDATORY：实现前完整阅读） |
| 跨参数依赖（dim 落在 rank 内等） | [references/自定义参数约束.md](references/自定义参数约束.md) |
| CLI 参数/任务类型/性能采集 | [references/任务执行参数说明.md](references/任务执行参数说明.md) |
| 节点配置（backend/devices/is_compare） | [references/节点配置文件说明.md](references/节点配置文件说明.md) |
| 精度标准（standard.acc/single_bm） | [references/精度标准说明.md](references/精度标准说明.md) |
| atk_output 结构/报告字段 | [references/测试结果与报告说明.md](references/测试结果与报告说明.md) |

官方最小样例：`templates/example_torch.max.yaml`、`templates/example_aclnnUnique.yaml`。
AscendC 算子接入用 `templates/aclnn_op.yaml` + `templates/aclnn_executor.py`（双标杆执行器，含 nullptr 与 `-cp` 补丁占位）。
