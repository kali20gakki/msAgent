# 改造指南

## 开始前

1. 读 `design.md`：要动的那块现在长什么样、谁在读它；
2. 确认会影响谁：

| 受影响方 | 会怎样 |
|---|---|
| 在途 run | 停在删掉/改掉的状态上没有出边；observation 不合新要求被拒收；依赖的产物或判据变了按失败边处理 |
| 在途 run（继续） | 装完没 relock，下一次 `agfsm` 因 lock 与实际定义不一致直接报错 |
| 历史结论 | 判据变严或变松，旧分数按新口径可能翻转 |
| 人工升级 | 失败码或路由优先级变了，可选的恢复目标会变 |

3. 决定在途 run 怎么处理：等它结束，或明确「改完新开 run」。

## 步骤

1. 改流程定义，同时把 `design.md` 里对应的表改成新样子；
2. 判断 `model-quantization-run` 的状态文档要不要跟着改：交付物或 observation 字段变了就要；
3. 跑下面的「改完验证」，全绿再往下；
4. 装上去并重建 lock：

   ```powershell
   pip uninstall -y model-quantization-plugin
   pip install -e <改好的目录>
   agfsm flows --relock model_quantization
   ```

## 改完验证

| 项 | 命令 | 覆盖什么 |
|---|---|---|
| 门禁用例 | `python tests/run_cases.py` | 每个门禁的 accept/reject |
| 路由契约 | `python tests/test_route.py` | 每个状态的优先级与候选集 |
| 生产分支 | `python tests/test_gates_prod.py` | 带 `run_id` 的真实载荷 |

`env_quant_ok.py`、`strategy_ok.py`、`adapt_ok.py` 依赖 msmodelslim，只能在装好它的机器上跑；`test_gates_prod.py` 已跳过这几类。
