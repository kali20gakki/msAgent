---
name: evaluation
description: 量化评测：用 AISBench 执行精度评测、收集证据并校验结果；只交评测事实，不判达标。
---

# evaluation

**量化评测（含浮点基线）的唯一入口。** 交付要求以调你的那份状态文档为准；本文件自足，文末「深度材料」是可选细节。

## 0. 交付物与判定

`round_<N>/eval_result.json`：

```json
{
  "runtime_load": {"ok": true, "evidence": {"path": "...", "sha256": "..."}},
  "datasets": {
    "<dataset>": {"score": 55.72, "config_digest": "<sha256>", "evidence": {"path": "...", "sha256": "..."}}
  }
}
```

不写 `target` / `baseline` / `is_satisfied`。`eval_valid.py` 只查评测是否有效；是否达标由后续判定按 goal 重算。

失败语义：`runtime_load_failed` 才写失败码；评测无效（解析率低等）会被打回重测，不写失败码；**精度不达标不是评测失败**，`eval_result` 仍有效，交回上游据实处理；不可恢复就上报，不自行改写结论。

## 1. 评测前

1. **环境**：AISBench / vLLM-Ascend / 端口 / 节点；容器内 AISBench 见第 4 节；
2. **服务健康**：模型与代理的健康检查路径分别确认，不统一套 `/health`；部署产出的 `service.json` 带 `health_path`，评测沿用；
3. **运行时加载**：加载 `round_<N>/quantized/`，跑 canary，记录证据；
4. **数据核验**：数据集、tokenizer、样本数与 `goal.accuracy_requirement.per_dataset` 的 key 对齐。

## 2. 执行顺序

健康重检 → AISBench/数据核验 → 显式获授权的缓存操作 → 预热 → 正式测试 → 自有客户端清理 → 原生结果与指标证据核验。每次使用阶段剩余时间，不能把多次调用的超时累加突破 deadline。

负载：保留用户显式负载；默认普通请求数为并发×4、稳态为×10。不得为演示减少请求数、改端口或丢未知参数。记录合成长度与前缀偏差，不自动判失败，不把目标前缀比例写成缓存命中率。

## 3. 结果判定：三态分开

| 状态 | 含义 | 依据 |
|---|---|---|
| `execution_status` | 跑没跑完 | AISBench 退出码、请求数量/成功状态、worker 日志 |
| `evidence_status` | 证据齐不齐 | 原生 summary/details、时间戳、预期"模型×数据集"结果组 |
| `performance_validity` | 性能数据可不可用 | 稳态窗口、预热覆盖、负载与超时 |

请求完成但没有有效稳态窗口 → `SUCCEEDED + UNVERIFIED`；未知指标不填零。有 `shared_prefix_ratio` 的 case 仍须核验数据、前缀指标与预热覆盖。

## 3.5 有效性自检（交分数之前必须做）

一个"能解析出来"的分数才有意义。每轮从 predictions 现算两个比率，写进 evidence：

| 指标 | 算法 | 红线 |
|---|---|---|
| `parse_rate` | 能从输出解析出答案（`Answer: X` / 选项字母）的样本占比 | **< 95% → 本轮无效**，不交分数、重测 |
| `truncation_rate` | `output_tokens >= max_out_len - 8` 的样本占比 | **> 5% → 本轮无效**，先把 `max_out_len` 调够再测 |

两个已踩过的实例（都在 2026-11-17 Qwen3-8B 上）：

- **GPQA + thinking 开**：448 题里 86.6% 撞 2048 上限、`parse_rate` 14.5%，分数 10.27%，**低于四选一随机线**。
  修法：prompt 末尾加 `/no_think`、`max_out_len >= 1024`；修好后 `parse_rate` 99.8%、FP 37.28。
- **gsm8k + `max_out_len 2048`**：同样会截断。本知识库 2026-11-17 之前记的 gsm8k（FP 49.13 / W8A8 53.0 / 55.72）
  就是该口径下的残值，**与 2026-11-17 重测的 FP 91.81 不可比**，不得继续当基线或写进结论。

### 噪声与重复测量

判定线（如"损失 < 1 个百分点"）与噪声同量级时，单次测量不足以判达标。实测：GPQA main 448 题、同一份权重
量两次 = 35.71 / 36.83（差 1.12 pp，1 pp ≈ 4.5 题）。出现下列任一情况，交结果必须同时给重复测量，或明写
"单次测量、噪声约 ±X pp"：题数 < 1000；声称的差值 < 2 × 观测极差；结论是"刚好达标/刚好不达标"。
采样参数（temperature/seed）进 `config_digest` 与 evidence——换参数等于换口径。

## 4. 容器内 AISBench

工具可在宿主或已有运行容器。宿主找不到时，只读检查已有容器的解释器/依赖/tokenizer/网络，不要让用户重复提供可自行发现的绑定。

容器 tester 在 `host`/`work_root`/`machine_id` 之外加 `container={"id":"完整64位ID","image":"sha256:<镜像摘要>"}`；`python`、`aisbench`、`model_path`、`environment`、`datasets` 都是容器内路径；`host_python`（默认 `/usr/bin/python3`）与 `control.json` 的 `python` 属于宿主，**容器不需要装框架依赖**。

冻结前 `docker inspect` 核对完整 ID、镜像与运行状态；只读确认权重可见、被测 endpoint 从容器可达。容器只提供测试环境，**不授予**停止/重启/删除容器或被测服务的权限。只停止本任务工具进程组。

## 5. 收尾

- 评测后停掉 vLLM，避免占卡影响下一轮；
- 调 `record_round.py` 追加 `history/history.yaml`、`history/accuracy.yaml`；
- 交付结果引用、实际负载、三项状态与清理证据，不粘贴完整日志；
- 测试失败先核验自有客户端清理；外部服务不因测试失败释放。

## 6. 深度材料（可选，不读也能做）

| 主题 | 文件 |
|---|---|
| 上游评测阶段原文（判据与交接） | [`references/eval-stage.md`](references/eval-stage.md) |
| 环境预检 | [`references/benchmark-preflight.md`](references/benchmark-preflight.md) |
| 远端测试器 | [`references/remote-tester.md`](references/remote-tester.md) |
| 结果契约 | [`references/result-validation.md`](references/result-validation.md) |
| 原生证据 | [`references/native-result-evidence.md`](references/native-result-evidence.md) |
| 缓存重置 | [`references/cache-reset.md`](references/cache-reset.md) |

## 边界

- 负责：评测环境与运行时加载、逐数据集配置/运行/解析、结果证据、写 history。
- 不负责：独立 `ENV_EVAL` 状态、适配诊断、量化产物生成、达标判定。

## 来源

阶段 procedure 与深度材料：AISBench `benchmark` PR #666（commit `6c9281d`），原 `.agents/skills/ascend-llm-eval/`，2026-11-17 取，按本流程契约删改。
