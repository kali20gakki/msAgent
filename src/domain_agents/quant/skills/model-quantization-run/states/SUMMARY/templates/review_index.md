# Review Index

run 级（每类一行）：

| category | round | path | sha256 | size | audit_ref |
|---|---|---|---|---:|---|
| goal | - | `context.states.GOAL` | - | - | GOAL |
| env | - | `<env_quant.json>` | `<sha256>` | `<bytes>` | ENV_QUANT |
| fp | - | `<fp_baseline.json>` | `<sha256>` | `<bytes>` | FP_EVAL |
| audit | - | `<audit.jsonl>` | `<sha256>` | `<bytes>` | `<run_id>` |

每个调优轮次一组（第 N 轮填 `N`，产物按该轮实际文件填）：

| category | round | path | sha256 | size | audit_ref |
|---|---|---|---|---:|---|
| rounds/strategy | `<N>` | `round_<N>/strategy.json` | `<sha256>` | `<bytes>` | STRATEGY r<N> |
| rounds/quant-config | `<N>` | `round_<N>/quant_config.yaml` | `<sha256>` | `<bytes>` | STRATEGY r<N> |
| adapt | `<N>` | `round_<N>/adapt_result.json` | `<sha256>` | `<bytes>` | ADAPT r<N> |
| quant | `<N>` | `round_<N>/quantized/` | - | - | QUANTIZE r<N> |
| quant/manifest | `<N>` | `round_<N>/quant_manifest.json` | `<sha256>` | `<bytes>` | QUANTIZE r<N> |
| quant/log | `<N>` | `logs/round_<N>-quant.log` | `<sha256>` | `<bytes>` | QUANTIZE r<N> |
| eval | `<N>` | `round_<N>/eval_result.json` | `<sha256>` | `<bytes>` | EVALUATE r<N> |

填法：

- `path` 写相对 `work/` 的路径，文件必须真实存在；
- `sha256` 写该文件的真实哈希，与文件对不上会被打回；目录行 `sha256`/`size` 写 `-`；
- `goal` 没有单独文件，填 `context.states.GOAL`，`sha256`/`size` 写 `-`；
- 确实没有的产物，`path` 写 `MISSING`、`size` 写 `0`，**行不要删**；
- `goal`、`env`、`rounds/quant-config`、`adapt`、`quant`、`eval` 六类必须存在且不为 `MISSING`；
- `audit` 行可以省略。
