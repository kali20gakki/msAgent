# high-transfer-pressure

## Summary

The round looks dominated by data movement, staging cost, or transfer-heavy execution rather than useful cube or vector work.

## Evidence To Confirm

- Profile summaries show transfer-heavy ratios, low compute saturation, or wait tied to memory movement.
- IR summaries show many transfer-dense stages or repeated data reshaping around the hot path.
- Code structure repeatedly reloads tensors, stages many intermediates, or performs gather/scatter-like movement.

## Candidate Pattern Directions

- `tiling`
- `cache_use`
- `algebraic-optimization`
- `gather-load`
- `slice_coalesce`
- `slice_intermediate`

## Common Non-Matches

- High transfer alone does not prove the best fix is software pipelining.
- A kernel can be transfer-heavy because its structure is still scalarized or under-batched, not because the transfer order itself is wrong.
