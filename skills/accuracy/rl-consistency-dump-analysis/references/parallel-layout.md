# CP / seq pack 并行布局还原

## 为什么需要

训推一致性分析按**逻辑 token 顺序**比较张量。但训练侧两种常见特性会打乱这个顺序：

- **CP（Context Parallel）**：一条序列被切到多张卡。zigzag 布局下，rank `r` 拿的是
  第 `r` 段和倒数第 `r` 段；直接按 rank 拼接会得到看似完整、实际顺序错误的张量，
  从而产生假差异。
- **seq pack**：多条短序列被拼成一条长序列；position id、attention mask、loss mask
  和 segment 边界都必须还原，否则逐 token 比较对不上。

`scripts/normalize_parallel_layout.py` 负责把这两类布局还原成统一逻辑布局，再交给
`analyze_dump_boundaries.py` 或 `compare_layernorm.py` 比较。

## 数据来源与前提

本脚本只做布局还原，不负责从 msprobe 原生 dump 里抽取 tensor。它期望输入已经是
`rank_*/meta.json` + `rank_*/dump.pt` 的结构。现有 `rl-prefill-consistency-dump`
可以用 msprobe 采到 per-rank tensor，但原生产物是 `dump.json` / `construct.json` /
`dump_tensor_data`，不是这个结构；使用时需要先把目标 tensor 和并行元数据导出成上述
结构，再跑本脚本。当前 PR 不包含这个原生格式适配器。

## 输入约定

```
dump_dir/
  rank_0/
    meta.json
    dump.pt            # {name: tensor}
  rank_1/
    meta.json
    dump.pt
```

`meta.json` 支持这些字段（别名也接受）：

```json
{
  "rank": 0,
  "cp_rank": 0,
  "cp_size": 2,
  "layout": "zigzag",
  "mode": "cp",
  "seqlens": [512, 512]
}
```

- `layout`：`zigzag`（默认）或 `contiguous`；
- `seqlens`：每条序列的真实长度；也可以用 `cu_seqlens`（会转成相邻差值）；
- `mode`：`cp` 或 `pack`；不写时 `cp_size>1` 视为 `cp`，否则视为 `pack`。

`dump.pt` 可以是 `{name: tensor}`，也可以是多个 `.pt` 文件（key 取文件名）。
每个 rank 的张量第一维是**该 rank 的局部 token 数**。

## 用法

CP：

```bash
python scripts/normalize_parallel_layout.py \
  --dump-dir /path/to/dump --out /path/to/normalized
```

seq pack：

```bash
python scripts/normalize_parallel_layout.py \
  --dump-dir /path/to/dump --mode pack --seqlens 128,512 \
  --out /path/to/normalized
```

显式指定布局：

```bash
python scripts/normalize_parallel_layout.py \
  --dump-dir /path/to/dump --mode cp --layout contiguous --cp-size 2 \
  --seqlens 512,512 --out /path/to/normalized
```

还原后可以顺便和另一份已还原 dump 比较：

```bash
python scripts/normalize_parallel_layout.py \
  --dump-dir /path/to/dump --out /path/to/normalized \
  --compare-with /path/to/other/normalized/dump.pt
```

## 输出

- `normalized/dump.pt`：还原后的 `{name: tensor}`，第一维是完整逻辑 token 数；
- `normalized/manifest.json`：mode/layout/cp_size/seqlens、源 rank、重复 key、错误；
  pack 模式还包含每个 key 的 `transforms`（`split` / `position_reset` /
  `attention_mask_block_diag`）；
- seq pack 额外输出 `normalized/segments/<key>/seq_XXXX.pt`，每条序列一份。

如果 `--out` 指向 `--dump-dir` 内部（默认就是 `<dump>/normalized`），扫描输入时会排除
输出目录，因此同一条命令可以重复执行；但 `--out` 不能等于 `--dump-dir`、不能是其父目录，
也不能覆盖输入 rank 目录。

## CP 还原规则

设序列长度 `L`，`cp_size=C`，每段 `chunk = L/(2C)`：

- rank `r` 持有 `q_r` 和 `q_{2C-1-r}` 两段；
- 还原顺序：`q_0, q_1, ..., q_{C-1}, q_C, ..., q_{2C-1}`；
- 即先按 rank 顺序取第一段，再按 rank 逆序取第二段。

脚本按每条序列分别还原，再按原顺序拼接；支持不等长序列。

## seq pack 还原规则

按 `seqlens` 把 packed tensor 切回每条序列：

- key 名匹配 `position_ids` / `positions` 等：按每条序列重新起算，从 0 开始，
  manifest 标记 `position_reset`；
- key 名匹配 `attention_mask` / `attn_mask` 且形状为 `[total, total]`：按段重建
  block-diagonal mask，每条序列输出 `[len_i, len_i]` 全 1 block（跨样本注意力边为 0），
  manifest 标记 `attention_mask_block_diag`；形状不符合时该 key 报错，整体状态为
  `partial`；
- key 名含 `mask`（如 `loss_mask`）的 1D/行 mask 以及其他 token-major tensor：
  沿第 0 维切开，保留原值（例如 response 内部空洞），manifest 标记 `split`；
- 无法安全当作 token-major 切分的已知布局（如形状不符的 attention mask）会进入
  `errors`，不会静默产出错误形状；
- recurrent/GDN 状态边界属于模型运行时行为，不由本脚本恢复；其他自定义的
  `[total, total]` 成对张量需先在导出阶段处理。

## 常见坑

- **直接按 rank 拼接**：zigzag 下会得到错误顺序，表现为“每层都有差异但 cosine 不低”。
- **seqlens 和 tensor 第一维对不上**：先确认 tensor 是 packed 前还是 packed 后，
  以及是否包含 padding。
- **多 DP rank**：本脚本一次处理一组 CP rank；DP 的不同数据应分别运行，不要混在一个
  rank 目录里。
- **pack 多 rank**：pack 通常是 DP 内不同样本，本脚本要求一次只处理一个 rank。
- **`normalize` 只改布局，不改数值**：还原后仍需用完整语义边界分析判断差异是真实
  计算差异还是布局问题。