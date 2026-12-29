# 改造指南

## 开始前

1. 读 `design.md`：要动的那块现在长什么样、谁在读它；
2. 确认会影响谁：

| 受影响方 | 会怎样 |
|---|---|
| 在途 run | 停在删掉/改掉的状态上没有出边；observation 不合新要求被拒收；依赖的产物或判据变了按失败边处理 |
| 在途 run（继续） | 装完没 relock，下一次 `agfsm` 因 lock 与实际定义不一致直接报错 |
| 父流程 `ADAPT` | 子流程交付件字段或 stages 语义变了，父侧门禁拒收，必须回 `STRATEGY` 重来 |
| 历史适配缓存 | 指纹口径变了，旧 `adapt_result.json` 的复用结论失效，`REUSE` 会重新走 `BASE` |
| 人工升级 | 失败码或选边优先级变了，可选的恢复目标会变 |

3. 决定在途 run 怎么处理：等它结束，或明确「改完新开 run」。

## 步骤

1. 改流程定义，同时把 `design.md` 里对应的表改成新样子；
2. 判断 `model-adaptation` 的状态文档要不要跟着改：交付物或 observation 字段变了就要；
3. 跑下面的「改完验证」，全绿再往下；
4. 装上去并重建 lock：

   ```powershell
   pip uninstall -y model-adaptation-plugin
   pip install -e skills/model-adaptation-register --no-deps --no-build-isolation
   agfsm --runs-dir $RUNS flows --relock model_adaptation
   ```

## 改完验证

| 项 | 命令 | 覆盖什么 |
|---|---|---|
| 门禁用例 | `python3 tests/run_cases.py` | 每个门禁的 accept/reject（59 例） |
| 端到端冒烟 | `python3 tests/smoke_fixture_flow.py` | 夹具驱动 REUSE→…→DONE 整条链 |
| 判据单测 | `python3 tests/test_calib_unpack_split.py` | CALIB/UNPACK 两阶段判据分离 |

`*_route.py` 里的 msmodelslim 探针（`probe_caps`）只能在装好 msmodelslim 的机器上跑；
夹具用例不碰真实权重，改完先跑它。
