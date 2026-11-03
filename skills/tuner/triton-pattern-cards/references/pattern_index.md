# Optimization Pattern Index

Use this file to choose optimization directions before reading any detailed pattern reference.

Read this generated index first. Then read only the one or two most relevant detailed pattern files for the current bottleneck.

Before scanning the full list, first analyze whether the operator matches any high-priority patterns below. If it does, try those directions first.

## High Priority Patterns

### `autotune`

- Summary: **Autotune** here means Triton’s `@triton.autotune` decorator: runtime benchmarks a **small, bounded** set of launch/meta configurations and caches the fastest by key.
- Source: [autotune.md](patterns/autotune.md)

### `grid-flatten-and-ub-buffering`

- Summary: Use this pattern when latency is dominated by oversized logical grids, uneven per-core work, or tiny per-program transfers after gather/scatter-style rewrites.
- Source: [grid-flatten-and-ub-buffering.md](patterns/grid-flatten-and-ub-buffering.md)

## Generated Pattern Summaries

### `algebraic-optimization`

- Summary: Look for **semantics-preserving** rewrites that reduce **memory passes**, **redundant full scans**, or **dependency depth** before micro-tuning launch geometry.
- Source: [algebraic-optimization.md](patterns/algebraic-optimization.md)
- Use When:
  - The hot path performs **two or more full traversals** of the same data for statistics, normalization, or mergeable subexpressions.
  - Profiler or IR suggests **duplicate transfer-heavy** phases differing only by scalar statistics from the same tensor.
  - A manual transcendental expansion exists where a stable intrinsic can express the same semantics.
  - Elementwise **logical** ops (`logical_or`, `logical_and`, etc.) with broadcasting evaluate truth on expanded numeric tensors.
  - You need structural simplification **before** `tiling`, `software-pipeline`, or `autotune` retuning.
- Avoid When:
  - The bottleneck is clearly launch geometry / occupancy / UB footprint with no redundant algorithmic work (use `tiling` first).
  - A rewrite only changes expression spelling, without reducing pass count, dependency depth, or effective work.
  - Approximate formulas are introduced without strict correctness and parent-vs-child performance evidence.
  - Custom Triton fusion is attempted before proving a simpler reorder or rewrite is sound.
- Signals / Code:
  - Two loops (or kernels) with nearly identical `tl.load(x)` tiling over the same axis.
  - Recomputed closed-form subexpressions in the hot epilogue.
  - Manual transcendental forms (exp/divide compositions) in tight loops.
  - `broadcast_tensors(x, y)` then truth tests on the expanded numeric tensors.
- Signals / Profile:
  - Repeated transfer-dense stages that could be merged if math structure were reorganized.
  - `NotEqual` / `BroadcastTo` work scaling with broadcast-expanded size.
  - Plateau after launch/pipeline tweaks, suggesting structural math/dataflow remains the limiter.
- Signals / IR:
  - Repeated load or reduction structure around the same logical axis where one traversal could feed multiple accumulators.
  - Epilogue dependency chains that can be algebraically shortened.

### `attention-cv-pipeline`

- Summary: Use this pattern for fused attention-style kernels that have two stages:
- Source: [attention-cv-pipeline.md](patterns/attention-cv-pipeline.md)
- Use When:
  - A regular matrix score path already exists, but post-processing dominates total latency.
  - Mask conditions are recomputed repeatedly inside hot loops even though they depend only on host-known metadata (lengths, windows, causal mode).
  - Scale and mask are applied as two separate passes over the same score tile.
  - A simpler branch (optional feature disabled) is forced through the same heavy path as the feature-enabled branch.
  - The code keeps extra state format conversions only to match a particular exponential implementation choice.
  - Profile evidence shows the matrix stage is not the main limit; post-processing instruction count is.
- Avoid When:
  - The kernel is pure elementwise work with no meaningful matrix/post-processing split.
  - The dominant bottleneck is launch or transfer overhead outside this stage.
  - Correctness tolerance is extremely tight and cannot tolerate operation reordering or branch refactoring.
- Signals / Code:
  - Repeated mask index arithmetic appears inside the normalization loop.
  - Separate scale and mask passes both read/write the same score tensor.
  - Simpler semantic branches still route through generic fallback code.
  - Forward state uses one exponential-base convention while backward expects another.
- Signals / Profile:
  - Post-processing instruction count remains high after basic launch cleanup.
  - The same post-processing kernels dominate across many shape regimes.
  - Simpler branches still spend visible time in broadcast/cast preparation outside kernels.

### `autotune`

- Summary: **Autotune** here means Triton’s `@triton.autotune` decorator: runtime benchmarks a **small, bounded** set of launch/meta configurations and caches the fastest by key.
- Source: [autotune.md](patterns/autotune.md)
- Use When:
  - Kernel logic is stable and correct, but several plausible launch/meta tuples remain.
  - Hand-picked parameters are inconsistent across shape regimes.
  - You can define reliable `key=` dimensions so unrelated workloads do not share one cached winner.
  - You can compare against the immediate best parent, not only an old baseline.
- Avoid When:
  - Core algorithm/layout is still changing quickly.
  - Search space is too large relative to compile/first-run budget.
  - Launch contract ownership is unclear (same meta passed in both decorator and launch kwargs).
  - Config trials write to shared accumulating outputs without per-trial reset/isolation.
- Signals / Code:
  - Repeated manual edits of `BLOCK_*`, `num_warps`, `num_stages` with no robust winner.
  - Duplicate launch metadata between decorator configs and call site.
  - Key dimensions omit semantic/shape modes that change valid or optimal tuples.
- Signals / Profile:
  - Multiple nearby tuples perform similarly, and winner shifts by shape/mode bucket.
  - Parent branch still shows underutilization after structural optimizations.
  - Search overhead or compile churn becomes visible due to over-wide config grids.

### `cache_use`

- Summary: Use this pattern when performance is limited by memory hierarchy movement rather than pure compute. The goal is to reduce avoidable global-memory traffic, improve reuse in UB/L1/L2, and remove wrapper-level full-tensor copies that hide kernel wins.
- Source: [cache_use.md](patterns/cache_use.md)
- Use When:
  - Profiling shows transfer-heavy behavior (for example MTE-heavy time, repeated tensor passes, weak locality).
  - The algorithm/kernel structure is already stable, but data movement still dominates.
  - Read-mostly tables/coefficients are consumed repeatedly and can be staged/reused.
  - Host wrappers still do avoidable full-tensor materialization around the hot path.
- Avoid When:
  - The primary issue is still structure, launch geometry, or scalar control (`tiling`, `program-multiple-rows`, `scalar-latency-traps` first).
  - Reuse expansion increases register pressure or reduces occupancy enough to negate movement savings.
  - Larger transfer tiles exceed practical issue/latency sweet spots for the workload.
- Signals / Code:
  - One-use intermediates are written then immediately reloaded by the next phase.
  - Adjacent kernels repeatedly fetch the same coefficient tables.
  - Wrapper code uses extra `clone`/copy/expand/cast around already-hot kernels.
  - Duplicate probe/count passes are present even when prior metadata proves coverage.
- Signals / Profile:
  - Transfer-side counters dominate while cube/vector utilization is secondary.
  - Parent rounds that reduce movement show clear gains even with small arithmetic changes.
  - Aggressive cache/repack edits can catastrophically regress if traversal does not match.

### `classic-matmul`

- Summary: Rewrite a manual matmul or K-reduction hot loop into a regular tiled `tl.dot` matmul so the kernel shape matches what Ascend Triton lowers well.
- Source: [classic-matmul.md](patterns/classic-matmul.md)
- Use When:
  - The kernel computes an `M x N` output tile with regular reduction over `K`.
  - Current code is effectively `sum_k A[..., k] * B[..., k]`.
  - Profile/IR shows heavy scalar address/control overhead in the hot loop.
  - Partial pointer/layout fixes helped but the loop is still not a regular matmul skeleton.
  - Dtype- or shape-specialized dispatch is acceptable if one regime clearly benefits.
- Avoid When:
  - Purely elementwise kernels.
  - Gather/scatter-dominated kernels.
  - Very small shapes where tile setup does not amortize.
  - Workloads where the kernel is already a solid tiled matmul and remaining issues are tile/pipeline/hint details.

### `compile_hint`

- Summary: Use compile hints to communicate layout facts the compiler cannot always infer safely:
- Source: [compile_hint.md](patterns/compile_hint.md)
- Use When:
  - The kernel is structurally sound, but lowering still appears conservative.
  - You can prove stronger alignment/contiguity facts than current code expresses.
  - Dot kernels are stable and only need targeted lowering guidance.
  - Parent comparisons are close enough that IR/lowering improvements can matter.
- Avoid When:
  - Core bottleneck is still structural (wrong tiling, launch shape, decomposition).
  - Alignment/contiguity assumptions are shape-conditional but not dispatch-guarded.
  - Hints are being used to compensate for invalid pointer/index math.
- Signals / Code:
  - Dot inputs where only `K` is a true padding edge.
  - Mostly full-tile contiguous slice accesses with conservative masks.
  - Pointer/index expressions whose alignment is guaranteed by host contracts.
- Signals / Profile:
  - Strong parent kernel with small remaining inefficiencies.
  - Hint-only rounds produce mixed outcomes (some wins, some regressions), indicating sensitivity.

### `diagonal`

- Summary: When tiled matrix-style kernels are already structurally sound but still suffer cache contention, change traversal order rather than math. Diagonal/grouped block traversal reduces simultaneous pressure on the same cache regions and can improve effective L2 reuse.
- Source: [diagonal.md](patterns/diagonal.md)
- Use When:
  - Large matrix block grids still show locality/conflict issues after basic tiling is reasonable.
  - Many concurrent programs touch similar matrix regions under row-major/horizontal ordering.
  - Both `M` and `N` span enough blocks that traversal order materially changes reuse behavior.
- Avoid When:
  - Problem size is too small for traversal order to matter.
  - Kernel still lacks fundamental tile/layout correctness.
  - Mapping overhead outweighs locality benefit.
- Signals / Code:
  - Work assignment is row-major and causes synchronized reuse conflicts.
  - Kernel math is stable; only block-order decisions remain unsettled.
  - One operand footprint is large enough that naive ordering increases eviction/reload traffic.
- Signals / Profile:
  - Throughput varies significantly with block scheduling order despite identical arithmetic.
  - Memory contention or reuse loss persists after tile-size tuning.

### `discrete_memory_access`

- Summary: When the logical operation is index-driven (for example `out = x[idx]`), avoid direct per-element scattered global loads on the hot path. Stage contiguous source spans first, then select locally (for example with `tl.gather` from staged data).
- Source: [discrete_memory_access.md](patterns/discrete_memory_access.md)
- Use When:
  - The central bottleneck is discrete indexed access rather than arithmetic.
  - Index-driven global loads dominate runtime.
  - Contiguous staging plus local selection is feasible for the active shapes.
- Avoid When:
  - Source spans are too large to stage efficiently.
  - Access is already mostly contiguous and indexing is not the bottleneck.
  - The primary issue is launch geometry or decomposition rather than access shape.
- Signals / Code:
  - Hot loops repeatedly execute direct indexed global loads (`x[idx]` style).
  - Per-lane index decode (`//`, `%`, address reconstruction) dominates surrounding math.
  - One program could own contiguous rows/spans but current mapping is fully elementwise.

### `gather-load`

- Summary: Optimize gather-like kernels by reshaping index-heavy scattered reads into load patterns closer to contiguous copy work. On Ascend NPU, gather performance often improves when hot paths reduce per-element index decoding and minimize high-width index traffic.
- Source: [gather-load.md](patterns/gather-load.md)
- Use When:
  - The operation is semantically gather/index-select and gather loads dominate latency.
  - Dominant cases have contiguous structure on at least one axis.
  - Kernel time is inflated by index decode and address reconstruction.
- Avoid When:
  - Access is already contiguous and gather logic is not the bottleneck.
  - Data movement is tiny and launch/setup overhead dominates.
  - Core issue is dot/reduction structure or broad launch geometry.
- Signals / Code:
  - Direct global loads driven by index vectors in the hot path.
  - Repeated coordinate decode for rank/axis handling.
  - `int64` index tensors where safe `int32` fast paths exist.
- Signals / Profile:
  - Gather kernel dominates one representative case.
  - Scalar ratio remains high after basic cleanup.

### `grid-flatten-and-ub-buffering`

- Summary: Use this pattern when latency is dominated by oversized logical grids, uneven per-core work, or tiny per-program transfers after gather/scatter-style rewrites.
- Source: [grid-flatten-and-ub-buffering.md](patterns/grid-flatten-and-ub-buffering.md)
- Use When:
  - Logical task count is far larger than physical core count.
  - Batch/sequence partitioning causes visible load imbalance.
  - Programs still process tiny contiguous rows/chunks one-at-a-time.
  - Grid/index decode overhead is nontrivial.
- Avoid When:
  - Workload is already near physical core count.
  - Continuity is too weak for safe UB slab batching.
  - Main bottleneck is still algorithm structure, scalar traps, or base tiling.
- Signals / Code:
  - `TOTAL_TASKS >> NUM_CORES` style mapping.
  - Many thin launches or highly fragmented per-program work.
  - Flattened pid decode chains that can be replaced by direct multidimensional mapping.
- Signals / Profile:
  - Poor core utilization with short bursts.
  - Launch-side overhead remains high after first structural rewrites.

### `layout-store-and-block-pointers`

- Summary: Use this pattern when latency is limited by memory layout expression and transfer shape, not arithmetic complexity. The goal is to present movement as contiguous vector-friendly tiles instead of flattened scalarized address chains, transpose-at-store paths, or many tiny stores.
- Source: [layout-store-and-block-pointers.md](patterns/layout-store-and-block-pointers.md)
- Use When:
  - Adjacent destinations are written by many narrow `tl.store` operations.
  - Store order is effectively transposed relative to destination contiguity.
  - Contiguous multidimensional tensors are accessed through flattened 1D decode chains.
  - Inner dimensions are looped/pid-decoded even though they can be encoded in tile shape.
  - Dot paths use avoidable transpose/cast ordering.
- Avoid When:
  - Main bottleneck is still launch geometry, scalar control, or algorithm shape.
  - Continuity assumptions are weak or shape-conditional without dispatch guards.
  - Block-pointer metadata cannot be expressed robustly for all active regimes.
- Signals / Code:
  - Repeated scalar index arithmetic around otherwise simple movement.
  - Accumulators or intermediates are transposed only at final store.
  - Many small loads/stores where contiguous vectors are possible.
- Signals / Profile:
  - Transfer overhead remains high after first-order tiling.
  - Gains plateau until layout/store representation changes.

### `loop-invariant-hoisting`

- Summary: Apply loop-invariant code motion (LICM) in Triton kernels: move work that does not depend on the loop variable out of the hot loop so each iteration only executes truly varying computation.
- Source: [loop-invariant-hoisting.md](patterns/loop-invariant-hoisting.md)
- Use When:
  - Hot inner loops repeatedly rebuild pointer bases, masks, or scalar setup.
  - Profiling shows scalar/control overhead disproportionately high vs useful math.
  - Kernel structure is mostly correct, but loop bookkeeping remains heavy.
- Avoid When:
  - Main bottleneck is still layout/store shape, launch geometry, or algorithm selection.
  - Candidate expressions actually vary with loop index.
  - Refactor risks numerically sensitive semantics without clear validation.
- Signals / Code:
  - Repeated `base(pid, offs) + delta(k)` expressions in loop body.
  - Invariant mask fragments rebuilt each iteration.
  - Per-iteration scalar setup for launch-invariant terms.

### `padded_row_col_copy`

- Summary: Optimize constant-pad and similar bounded copy kernels by replacing a flat 1D traversal over `numel(out)` with an `out_rows x out_dim_last` structure:
- Source: [padded_row_col_copy.md](patterns/padded_row_col_copy.md)
- Use When:
  - The operator is constant pad or another regular per-axis bounds copy (not gather/scatter).
  - Baseline kernel heavily uses `//` and `%` per element to recover coordinates.
  - Profiling shows scalar/mask overhead concentrated on last-dim boundary handling.
- Avoid When:
  - The hot path is index-driven gather/scatter (use `gather-load` / `discrete_memory_access`).
  - Dynamic tile-kind branching inside the column loop cannot be validated on backend lowering.
  - Tail stores omit `col_mask` without proof for `out_dim_last % BLOCK_COLS != 0`.
- Signals / Code:
  - Single linear `offsets` path with repeated high-stride coordinate decode.
  - One global validity mask combines all dimensions for each lane.
  - Multi-phase column loops with different store masks for left/interior/right regions.
- Signals / Profile:
  - Scalar/control cost out of proportion to copy bandwidth.
  - Hot path dominated by masked-load/compare chains for pad bounds.

### `parallel`

- Summary: Use `tl.parallel` to run independent vector-side work concurrently across the two vector cores in one AICore. This helps when compute branches are independent and substantial enough to amortize parallel-control overhead.
- Source: [parallel.md](patterns/parallel.md)
- Use When:
  - Two compute-side substeps are independent but currently sequential.
  - Candidate work is vector compute (casts, scales, elementwise transforms), not shared-bandwidth loads.
  - Branch work is large enough that `tl.parallel` overhead is small relative to useful work.
- Avoid When:
  - Branches have real data dependencies.
  - Dominant bottleneck is memory bandwidth.
  - Candidate work is too small/fine-grained.
- Signals / Code:
  - Independent operand transforms exist before a shared consumer (for example `tl.dot`).
  - Natural split across inputs or independent epilogue branches.

### `program-multiple-rows`

- Summary: Map multiple logical rows to one Triton program (`BLOCK_M > 1`) to amortize per-program overhead and improve vector utilization in row-structured kernels.
- Source: [program-multiple-rows.md](patterns/program-multiple-rows.md)
- Use When:
  - Kernel is naturally row-wise (row reductions, row-wise fused epilogues, row-major transforms).
  - Current launch maps one row per program and profiling shows many thin programs or scalar-heavy overhead.
  - Inner-dimension streaming over `N` can remain single-pass while widening row count.
  - Row count is large enough to amortize wider per-program bundles.
- Avoid When:
  - Row count is tiny and wider bundles cannot amortize setup.
  - Increasing `BLOCK_M` introduces second full passes or unstable numeric behavior.
  - Main bottleneck is elsewhere (layout/store shape, algorithm structure, unrelated scalar traps).
  - Ping-pong/multibuffer variants are introduced without clear MTE-vector overlap evidence.
- Signals / Code:
  - `program_id(0)` maps directly to one row.
  - Repeated per-row pointer/control setup dominates loop body.
  - Inner-dimension tiling exists (`BLOCK_N`), but row axis remains under-batched.
- Signals / Profile:
  - Scalar/control pressure stays high with one-row programs.
  - Moderate row batching gives clear gains, but over-widening regresses.
  - Useful cues include `aiv_scalar_ratio`, `aiv_mte2_ratio`, and `op_statistic` Avg/Count deltas; treat `BAR` cycles as diagnostic context, not a success metric by itself.
  - Barrier/wait growth with many short programs is a common indicator that row granularity is too fine.
  - `op_statistic` Avg should be compared on matched shapes/workload; Count changes can otherwise hide regressions.
  - If `aiv_mte2_ratio` dominates while scalar ratio is low, row batching may be secondary to transfer/layout levers.
  - If scalar ratio remains high after moderate `BLOCK_M` increases, combine with scalar-control cleanups rather than widening blindly.

### `remove-implicit-transpose`

- Summary: Eliminate implicit transpose-style operand access by materializing the required physical layout explicitly (often on host) instead of relying on stride tricks in-kernel.
- Source: [remove-implicit-transpose.md](patterns/remove-implicit-transpose.md)
- Use When:
  - Math needs `[K, N]` but operand is stored as `[N, K]`.
  - Kernel indexes operand with transpose-emulating strides.
  - Profile/IR suggests transform-heavy lowering and wait-heavy matmul execution.
- Signals / Code:
  - Operand storage follows framework default (for example `weight: [N, K]`) while kernel consumes `[K, N]`.
  - Addressing uses stride tricks to reinterpret layout rather than explicit transformed storage.

### `reorder-load`

- Summary: Reorder independent loads so false sequencing does not serialize memory traffic and create avoidable wait in memory-bound kernels.
- Source: [reorder-load.md](patterns/reorder-load.md)
- Use When:
  - Hot loops contain multiple loads with no true dependency but issue serially.
  - Loop-carried dependencies force one load to wait, and unrelated loads are placed after it.
  - Profile evidence suggests memory latency dominates more than arithmetic throughput.
- Avoid When:
  - Load reordering would violate true data dependencies or semantics.
  - Kernel is too small for scheduling changes to matter.
  - Root bottleneck is not memory sequencing.
- Signals / Code:
  - Independent `tl.load` operations appear after dependent pointer resolution.
  - Address setup and dependent loads are interleaved so independent loads start late.
- Signals / Profile:
  - Memory-bound behavior persists with low arithmetic sensitivity.
  - Small arithmetic changes do not move runtime, but sequencing changes might.

### `scalar-latency-traps`

- Summary: Remove scalarizing control and index constructs that force vector-friendly kernels into avoidable scalar work and long dependency chains.
- Source: [scalar-latency-traps.md](patterns/scalar-latency-traps.md)
- Use When:
  - Runtime shape constants are passed as normal arguments instead of `tl.constexpr`.
  - Hot loops rely on loop-carried pointer `+=` recurrences.
  - `%` is used for tail handling where masks would preserve semantics.
  - `tl.where` handles effectively uniform predicates or single-lane exceptions.
  - Hot control/index math stays in `int64` despite proven `int32`-safe range.
  - Long one-dimensional prefix flows (for example `tl.cumsum`) show scalar degradation.
- Avoid When:
  - Bottleneck is memory layout, store shape, or launch geometry rather than scalar control.
  - Wraparound `%` semantics are mathematically required.
  - `int32` safety cannot be proven.
  - Candidate rewrite changes numerical behavior without explicit correctness budget.
- Signals / Code:
  - Repeated coordinate decode (`//`, `%`, wide-index arithmetic) inside inner loops.
  - Invariant setup rebuilt every iteration.
  - Degenerate lane predicates expressed as full-vector conditionals.

### `slice_coalesce`

- Summary: Use UB slice operations (`tl.extract_slice`, `tl.insert_slice`) to reshape scatter/gather-like transfers so random global-memory traffic is paid on only one side of the path.
- Source: [slice_coalesce.md](patterns/slice_coalesce.md)
- Use When:
  - Scatter/gather movement dominates runtime and random global accesses are expensive.
  - Work resembles token rearrangement, sparse index remap, or other index-directed copy paths.
  - Access direction implies either reads or writes can be coalesced (even if not both).
  - A stable block/chunk structure exists for UB staging.
- Avoid When:
  - Accesses are already mostly contiguous/coalesced.
  - UB is too constrained for useful staging.
  - Index locality is too weak for chunked staging to help.
  - The primary bottleneck is not transfer shape.
- Signals / Code:
  - Hot loops issue repeated scattered loads and scattered stores together.
  - Per-token movement is handled one-by-one although chunk staging is possible.
  - Index arithmetic is mixed directly into every transfer step.
- Signals / Profile:
  - Transfer-heavy timeline with modest arithmetic pressure.
  - Strong sensitivity to randomness/locality despite similar compute counts.

### `slice_intermediate`

- Summary: Use staged slice processing when intermediate tensors (not algorithm shape itself) push a kernel over UB capacity.
- Source: [slice_intermediate.md](patterns/slice_intermediate.md)
- Use When:
  - Intermediate tensors are the main source of UB pressure.
  - Formula is sound, but full-size temporaries cannot coexist in UB.
  - Elementwise/fused updates create multiple same-shape live tensors.
  - One or more axes can be partitioned into independent chunks.
- Avoid When:
  - UB pressure is low and slicing only adds loop/control cost.
  - Cross-slice dependencies would alter reduction order or semantics.
  - Layout/launch/tiling rewrites can remove pressure more directly.
- Signals / Code:
  - Broadcasted scales/masks/updates remain live with full-size accumulators.
  - Larger tiles trigger UB overflow or instability.
  - Arithmetic is simple, but live-footprint count is too high.
- Signals / Profile:
  - Performance cliffs appear at larger tiles due to memory pressure.
  - Throughput does not scale with larger blocks as expected.

### `software-pipeline`

- Summary: Use software pipelining to overlap memory transfer and compute in an already well-tiled hot loop.
- Source: [software-pipeline.md](patterns/software-pipeline.md)
- Use When:
  - Loop structure is already tiled and semantically stable.
  - Execution still looks like synchronous load-then-compute.
  - Profiles show wait-heavy gaps while memory engines feed compute units.
  - UB headroom can hold the required live tile sets.
- Avoid When:
  - Inner-loop trip count is tiny (pipeline setup dominates).
  - UB cannot hold multi-stage live tiles safely.
  - Iteration dependencies prevent overlap.
  - Kernel still needs first-order structural rewrite (for example convert manual reduction to regular tiled `tl.dot` first).
- Signals / Code:
  - `tl.load` and compute are serialized every iteration.
  - Manual pointer arithmetic dominates loop body.
  - `tl.make_block_ptr` / `tl.advance` are absent despite regular tiled access.
- Signals / Profile:
  - Cube/Vector idle gaps while MTE transfers run.
  - Tiling-only changes plateau before overlap is addressed.

### `tiling`

- Summary: Use hierarchical tiling to reduce per-program working-set size so tiles, intermediates, and multi-tensor live state fit Unified Buffer (UB) safely.
- Source: [tiling.md](patterns/tiling.md)
- Use When:
  - Large block sizes or live intermediates risk UB overflow.
  - Kernel structure is mostly correct, but memory footprint per program is too large.
  - Runtime failures or instability appear when widening tiles.
  - You need `BLOCK_SIZE` for scheduling/core-dim behavior and `BLOCK_SIZE_SUB` for memory safety.
- Avoid When:
  - UB pressure is not the bottleneck.
  - Kernel still needs first-order structural rewrite (for example manual reduction should first become regular tiled `tl.dot`).
  - Footprint is already safe and the next issue is overlap (prefer `software-pipeline`).
- Signals / Code:
  - Multiple tensors and temporaries are simultaneously live in one tile iteration.
  - Large `BLOCK_SIZE` values trigger overflow or access violations.
  - Performance degrades sharply when increasing tile width.

### `vec-cmp`

- Summary: Rewrite hot-path integer compare-heavy logic into vector-friendly form so mask/selection code does not degrade into scalar bottlenecks on Ascend NPU.
- Source: [vec-cmp.md](patterns/vec-cmp.md)
- Use When:
  - Explicit `i64`/`i32` comparisons dominate hot-path masking logic.
  - Compare-heavy control flow appears outside the compiler's normal load/store mask fast path.
  - Profile evidence shows scalar/control pressure around compare sections.
- Avoid When:
  - Comparisons are already in efficient inlined `tl.load`/`tl.store` masks and perform well.
  - Operand ranges cannot safely support the planned cast strategy.
  - Compare path is cold or non-critical.
  - Cast overhead or semantics risk outweighs expected gain.
- Signals / Code:
  - Integer compare masks are built explicitly and reused in `tl.where`/conditional assignments.
  - Compare scaffolding repeats inside inner loops.
  - Index-width choices (`idx32` vs `idx64`) materially change compare behavior and cost.
- Signals / Profile:
  - Scalar pressure remains high in otherwise vector-friendly kernels.
  - Tiling/overlap tuning gives weak gains until compare path is simplified.

## Additional Patterns (from v1 library, not yet merged into the v3 working copy)

### `a5-force-simt-only-discrete-access`

- Summary: Launch discrete-memory-access Triton kernels on A5 with `force_simt_only=True`, then retune `num_warps` and grid decomposition. This profile-gated launch-mode experiment targets kernels whose hot path is primarily scalar/index-driven memory access.
- Source: [a5-force-simt-only-discrete-access.md](patterns/a5-force-simt-only-discrete-access.md)

### `software-pipeline-dependency-profiling`

- Summary: Use this pattern when `extracted_bin_data/report.txt` suggests transfer and compute are weakly overlapped, the kernel contains `tl.load`, and the load latency can plausibly be hidden behind vector/cube compute. Constructing a `for` loop or steady-state loop around regular `tl.load` work can enable compiler prefetch, improve pipeline parallelism, and then be tuned with `num_stages` or manual prefetch when needed.
- Source: [software-pipeline-dependency-profiling.md](patterns/software-pipeline-dependency-profiling.md)


## Generated Pattern Summaries

### `a5-force-simt-only-discrete-access`

- Summary: Launch discrete-memory-access Triton kernels on A5 with `force_simt_only=True`, then retune `num_warps` and grid decomposition. This profile-gated launch-mode experiment targets kernels whose hot path is primarily scalar/index-driven memory access.
- Source: [a5-force-simt-only-discrete-access.md](patterns/a5-force-simt-only-discrete-access.md)
- Use When:
  - Target hardware is confirmed as A5 by user statement, profile metadata, runtime/compile logs, runtime device query, or environment/CANN target settings.
  - `msprof` profiling has an `op_summary_*.csv` row whose `opName` matches the Triton kernel name.
  - That row shows `aiv_scalar_ratio` clearly higher than `aiv_vec_ratio` and `cube_utilization`.
  - The kernel body is primarily discrete/index-driven memory access, gather/scatter-like movement, or scalar-heavy pointer/index computation.
  - Correctness validation and representative benchmark reruns are available after changing launch parameters.
  - Obvious flat-index decode structure has either been ruled out or repaired first.

### `accumulator-layout-alignment`

- Summary: Align accumulator shapes with output memory layout to avoid store-time transposes that degrade into scalar element writes on Ascend NPU.
- Source: [accumulator-layout-alignment.md](patterns/accumulator-layout-alignment.md)
- Use When:
  - `tl.store` writes a transposed logical tensor and profiling or code inspection suggests the write degraded into scalar element stores.
  - The accumulator shape differs from the output memory layout, forcing an implicit store-time transpose.
  - The kernel performs a reduction that naturally produces the "wrong" shape order, and a simple axis swap in the reduction logic would avoid the store-side transpose entirely.

### `block-pointer-dimensionality`

- Summary: Use `tl.make_block_ptr` to model multidimensional contiguous tensor dimensions directly, enabling wider DMA transfers and reducing scalar address-generation overhead compared to flattened 1D offsets.
- Source: [block-pointer-dimensionality.md](patterns/block-pointer-dimensionality.md)
- Use When:
  - A high-dimensional contiguous tensor is accessed through flattened one-dimensional offsets that stride through an inner dimension.
  - An inner dimension is processed by an explicit loop or decoded from `program_id` even though it could be included in the block shape.
  - Profiling or IR suggests the 1D pointer path produces strided or non-coalesced loads across a dimension that is actually contiguous in memory.
  - You have a `report.txt` output from `extracted_bin_data` (or you have already extracted simulation data and are about to analyze it). Focus on its overall content section.
  - `report.txt` overall `[Pipe Distribution]` section shows **high SCALAR-to-VECTOR ratio** — `%(SCALAR_dur) / %(VECTOR_dur) > 10`, indicating heavy scalar address computation dominates execution time.
  - `report.txt` overall `[Pipe Distribution]` section shows **high MTE3** — `%(MTE3_dur) > 10%` — and high scalar–MTE3 serialization `%(SCALAR&MTE3/SCALAR) > 20%`, meaning address generation and data transfer are pipelined poorly.
  - `report.txt` overall `[Pipe Distribution]` section shows **MTE2–MTE3 near-total overlap** — `%(MTE2&MTE3/MTE2) > 50%`, forcing the two memory transfer engines to service the same request serially.
  - `report.txt` overall `[Pipeline Flows]` section shows **both XToY and YToX flows** for some pair (e.g., `SCALARToMTE3` + `MTE3ToSCALAR`), indicating pipeline stages are serialized in a cycle.
  - `report.txt` overall `[Pipe Distribution]` section shows **low SCALAR–VECTOR overlap** — `%(SCALAR&VECTOR/SCALAR) < 2%` — while SCALAR is high `> 10%`, meaning scalar address generation is blocking vector execution.
  - `report.txt` overall `[Pipe Distribution Over Each Core]` section lists **very few cores active** relative to hardware capacity, suggesting flat 1D grid decomposition is too coarse.

### `effective-extent-tiling`

- Summary: Choose tile widths from the live logical extent on each axis instead of a legacy maximum or blanket power-of-two rule, so masked lanes do not dominate loop trip counts, transfer work, or vector-path work.
- Source: [effective-extent-tiling.md](patterns/effective-extent-tiling.md)
- Use When:
  - A **`BLOCK_*`** tile is much larger than the **valid extent** protected by a mask, so the kernel does visibly more padded lane work than useful work.
  - The hot path is either **indexed / masked access** or a **copy-like contiguous axis** whose width does not participate in **`tl.dot`**, cube alignment, or reduction-tree structure.
  - Profiling or IR suggests execution cost scales with the **tile width** more than with the **live element count**.
  - The host already has shape information that could choose a smaller tile or a different launch branch.

### `exact-tile-no-boundary-fast-path`

- Summary: Split exact-tile hot paths from generic masked kernels when dispatch-time shape guards can prove there are no tail tiles, so Ascend lowering can avoid boundary-only masks, padding values, block-pointer `boundary_check`, and related control branches.
- Source: [exact-tile-no-boundary-fast-path.md](patterns/exact-tile-no-boundary-fast-path.md)
- Use When:
  - A dominant benchmark shape is exactly tile-divisible, such as `M % BLOCK_M == 0` and `N % BLOCK_N == 0`.
  - Python dispatch can guard the aligned branch before launch and keep the original masked kernel as fallback.
  - MLIR, LLVM, or profiler traces still show boundary checks, masks, padding, or branch/control overhead on the exact-tile hot path.
  - The kernel is already structurally reasonable, so a bounded control-overhead cleanup can matter.

### `flat-index-decode-tiling`

- Summary: Replace scalar-heavy 1D linear-index traversal with layout-aware multidimensional tiles when the logical operation is an affine data movement.
- Source: [flat-index-decode-tiling.md](patterns/flat-index-decode-tiling.md)
- Use When:
  - The kernel is mostly data movement, not dense arithmetic or reduction.
  - Work is launched over a flat `n_elements` or `out.numel()` stream.
  - Each lane recovers coordinates with repeated `//`, `%`, or residual chains.
  - The output-to-input mapping is affine: coordinates map through strides, axis reorder, fixed offsets, padding bounds, or simple slice windows.
  - At least one logical dimension can be made contiguous or low-stride inside the tile.
  - Shape/rank regimes are known enough to dispatch to specialized tile layouts or guarded fallbacks.

### `layout-materialization-elision`

- Summary: Avoid materializing tensors whose only purpose is to change logical layout, such as `permute`, `transpose`, `movedim`, `reshape`, `squeeze`, or `unsqueeze`, when the next step immediately copies, stores, reduces, gathers, or otherwise consumes the data. Instead, express the desired logical layout in the consuming kernel's pointer math or block-pointer metadata and write directly to the final destination layout.
- Source: [layout-materialization-elision.md](patterns/layout-materialization-elision.md)
- Use When:
  - The current implementation creates an intermediate tensor with `permute(...).contiguous()`, `transpose(...).contiguous()`, `movedim(...).contiguous()`, `clone()`, `copy_()`, or a Triton helper that exists only to produce a different physical layout.
  - A later step immediately copies that intermediate into the final output, consumes it in a reduction, feeds it to a simple elementwise/gather/scatter kernel, or stores it in another layout.
  - The layout transform is semantically just axis reordering, singleton-axis insertion/removal, reshape/view-compatible reindexing, or another affine mapping.
  - The source and destination access pattern can be represented with explicit strides, 2D/3D tile offsets, or `tl.make_block_ptr`.
  - Profiling shows `Transpose`, `Contiguous`, `DataCopy`, `Memcpy`, `copy_`, or a separate layout-conversion Triton kernel taking meaningful time.
  - The output destination is known at dispatch time, so the optimized kernel can write the final layout directly.

### `merge-adjacent-stores`

- Summary: Combine separate small `tl.store` operations into one wider store when the destination addresses form a continuous interval, so the NPU emits a single vector-friendly DMA write instead of multiple tiny transactions.
- Source: [merge-adjacent-stores.md](patterns/merge-adjacent-stores.md)
- Use When:
  - Multiple stores target adjacent addresses but are emitted as separate small `tl.store` operations.
  - The destination addresses are provably continuous and the per-element masks are compatible.
  - Profiling or code inspection shows store granularity, not load or compute, is limiting throughput.

### `pooling-clip-window-closed-divisor`

- Summary: On **SIMT execution paths**, repair sliding-window pooling kernels by aligning the inner loop nest and divisor logic with the PyTorch/CUDA reference: compute each output window's **clipped input bounds once**, use a **closed-form window volume** for the average divisor, and iterate **input coordinates inside the clipped range** instead of scanning the full `KERNEL_D×KERNEL_H×KERNEL_W` cube with per-tap validity masks and runtime counting.
- Source: [pooling-clip-window-closed-divisor.md](patterns/pooling-clip-window-closed-divisor.md)
- Use When:
  - **SIMT is already in use** per the evidence rules above (`force_simt_only=True`, an active SIMT-only optimize round, or explicit user confirmation).
  - The operator is **AvgPool / MaxPool** or another **fixed-kernel window reduction** over an affine layout (NCDHW, NCHW, or collapsed batch×channel rows).
  - The hot path uses **`for kd/kh/kw in range(KERNEL_*)`** with per-tap **`valid_*` / `safe_*` / `window_mask`** and/or **`count += tl.where(...)`** to derive the average divisor.
  - Padding, `count_include_pad`, `ceil_mode`, or edge outputs make many lanes use **partial windows**, but the mapping from output coordinates to input bounds is still **static and affine**.
  - Correctness can be checked against PyTorch `avg_pool{2,3}d` / `max_pool{2,3}d` across padding, `count_include_pad=False`, and boundary shapes.
  - Profiling on the SIMT launch still shows mask-heavy inner loops or scalar dominance after outer tiling and SIMT-only mode are settled.

### `pooling-inner-w-slab-gather`

- Summary: For **sliding-window spatial pooling** in **NCHW-style** layouts where **W** is the **innermost contiguous** dimension, load one **W slab** of length **`W_SLAB_LEN = STRIDE_W * (BLOCK_OW - 1) + KERNEL_W`** at **`w_abs_min = ow_pid * BLOCK_OW * STRIDE_W - PAD_W`**, then **`tl.gather(slab, STRIDE_W * arange(BLOCK_OW) + kw)`** per **`kw`** instead of many **`start_w + kw`** masked loads. **2D/3D+** differ only in outer **`kh`/`kd`** loops. **Adoption gate:** not applied unless the hot path shows **`W_SLAB_LEN` load + gather**; **interior/boundary splits** may **combine** but **do not replace** gather. Operator-agnostic—validate on your harness.
- Source: [pooling-inner-w-slab-gather.md](patterns/pooling-inner-w-slab-gather.md)
- Use When:
  - The kernel is **AvgPool / MaxPool** (**values only**), or any **fixed `KERNEL_W`** reduction along **W** on a **contiguous** NCHW (or 5D) tensor, with **`kw`** in a **`tl.constexpr`** loop and **`BLOCK_OW`** output columns per program.
  - Profiling or IR shows **repeated narrow or predicate-heavy global loads** on **W** inside **`kw`**, while **`stride_w`** maps output columns to **regularly strided** input columns.
  - **`out_w`** is large enough that **vectorizing along `ow`** matters, and **`triton.cmotion.cdiv(out_w, BLOCK_OW)`** (launch count along W) stays below a measured knee on the target NPU.
  - You can prove **semantic equivalence** for the branches you enable (**padding**, **ceil**, **divisor** / **count_include_pad** for average, **`-inf` / dtype** rules for max).

### `reduce-avoid-transpose-copy`

- Summary: Avoid implementing a non-last-dimension single-axis reduction by first doing `movedim(...).contiguous()` or an equivalent layout materialization. For contiguous row-major input, compute `[outer, reduce, inner]` from the original shape and reduce directly from the original layout with a strided/tiled kernel.
- Source: [reduce-avoid-transpose-copy.md](patterns/reduce-avoid-transpose-copy.md)
- Use When:
  - The operator reduces exactly one logical axis.
  - The reduce dimension is not the last dimension.
  - The input tensor is contiguous in its original row-major layout.
  - The current implementation uses `movedim(...).contiguous()`, `transpose(...).contiguous()`, `permute(...).contiguous()`, or another full layout materialization before reduction.
  - Profiling shows `Transpose`, `Memcpy`, `DataCopy`, `Contiguous`, or similar layout-conversion work before the reduction kernel.
  - The copy time is comparable to or larger than the reduction-kernel time.
  - The suffix dimension after the reduced axis is large enough to provide reasonably coalesced loads along `inner`.

### `shift-2d-mask-to-1d-index-stream`

- Summary: When a hot shift or predecessor path is expressed as a 2D mask-and-reduce construction, rewrite it to a direct 1D index stream (`base + arange - 1`) with only boundary masking. This removes unnecessary 2D intermediates and keeps the shift path closer to one-dimensional vector loads and elementwise math on Ascend NPU; do not stop at replacing the reduce with an on-chip `tl.gather` if the final lane formula can be simplified further.
- Source: [shift-2d-mask-to-1d-index-stream.md](patterns/shift-2d-mask-to-1d-index-stream.md)
- Use When:
  - A shift relation is structurally "take previous element" or "take previous position in chunk", including cross-chunk lane-0 handling.
  - Code uses 2D mask construction and reduction-like assembly for shifting, such as `arange[:, None]`, `arange[None, :]`, `tl.where`, and `tl.sum(..., axis=...)` over an extra axis.
  - IR shows `tt.broadcast`, `tt.reduce`, helper outlined functions, or temporary mask tensors dedicated to shift assembly rather than the core math.
  - Profiling indicates scalar/control overhead, UB pressure, vector-function fragmentation, or poor vector utilization around the shift path.

### `scalar-vector-simulation-signal`

- Summary: Match observed signals in overall content of `report.txt` against the categories below to identify the simulation bottleneck type, then follow the mapped pattern to the optimization.
- Source: [scalar-vector-simulation-signal.md](patterns/scalar-vector-simulation-signal.md)
- Use When:
  - You have a `report.txt` output from `extracted_bin_data` (or you have already extracted simulation data and are about to analyze it). Focus on its overall content section.
  - Simulation data shows **abnormal Pipe distribution** in `report.txt` overall `[Pipe Distribution]` section (e.g., SCALAR instructions > 75%, VECTOR instructions < 15%, MTE2 cycles disproportionately high or zero).
  - `report.txt` overall `[Pipeline Flows]` section shows **no MTE2ToVECTOR flows** despite the kernel loading from global memory (Signal Category 5), or SCALARToVECTOR **avg > 50ns** (Signal Category 2).
  - `report.txt` overall `[TRACE Events]` section has **> 10,000 events** dominated by SIGNEXT/ADD/MUL/DIV/SUB/MADD (Signal Category 1).
  - `report.txt` overall `[VECTOR Unit]` UB Read or Write Conflict exceeds 100 (Signal Category 3).
  - `report.txt` overall `[VECTOR Unit]` Utilization avg < 30% (Signal Category 4).
  - You need to map an observed simulation signal to a related pattern and a concrete optimization direction.
  - You see `tl.load` with `mask`/`other` and want to determine whether the load is taking the slow SCALAR→VECTOR→MTE2 path (Path A) or the fast SCALAR→MTE2→VECTOR path (Path B).
  - The optimization target is **pure tiling parameter tuning** (BLOCK_M/BLOCK_N/BLOCK_K, num_warps, grid config) — these are invisible in single-program simulation and must use hardware profiling.
  - The optimization target is **multi-program atomic contention** (e.g., `tl.atomic_add` under concurrent access) — simulation cannot reproduce this and signals will be misleading.
  - Simulation data shows **no signal hitting any threshold**.
  - The kernel is **inherently lightweight** (e.g., a trivial load+store touch kernel, a copy kernel, or a kernel with no compute loop) — an abnormal Pipe distribution is the natural characteristic of such operations, not an optimization target.

### `software-pipeline-dependency-profiling`

- Summary: Use this pattern when `extracted_bin_data/report.txt` suggests transfer and compute are weakly overlapped, the kernel contains `tl.load`, and the load latency can plausibly be hidden behind vector/cube compute. Constructing a `for` loop or steady-state loop around regular `tl.load` work can enable compiler prefetch, improve pipeline parallelism, and then be tuned with `num_stages` or manual prefetch when needed.
- Source: [software-pipeline-dependency-profiling.md](patterns/software-pipeline-dependency-profiling.md)
- Use When:
  - `extracted_bin_data/report.txt` is available.
  - The `[Pipe Overlap Ratio]` section shows a software-pipeline signal: very low `%((VECTOR+CUBE)&MTE2/(VECTOR+CUBE))` and very low `%((VECTOR+CUBE)&MTE2/MTE2)`.
  - In `[Pipe Distribution]`, compute `compute_cycles%` from both `VECTOR cycles%` and `CUBE cycles%` when both rows exist; if only one of the two rows exists, use the available row. Prefer this pattern when `compute_cycles%` and `MTE2 cycles%` are relatively balanced, such as each being at least about one-third of the other.
  - `SCALAR cycles%` is not the dominant share in `[Pipe Distribution]`; if scalar cycles dominate, prefer scalar-related optimization first.
  - The kernel contains `tl.load`.
  - The `tl.load` path is regular enough that constructing a `for` loop or steady-state loop can enable compiler prefetch and improve performance through pipeline parallelism.

### `stencil-resize-gm-to-ub-staging`

- Summary: For 2D sampling kernels (resize, gather-stencil, pooling-like windows) whose hot path reads **multiple overlapping input samples per output point**, the core memory strategy is: **stage one contiguous input slab from global memory (GM) into on-chip buffer (UB) per program**, flatten it, then serve stencil reads via **UB-resident gather** and vector math. Secondary wins — often larger than tuning gather itself — are **eliminating UB internal densify copies**, **aligning slab row stride with gather indexing at allocation time**, **tightening slab bounds to the true input window**, and **enlarging the output tile to cut program count**. Prefer **2D output tiling** `(BLOCK_H, BLOCK_W)` over flattening the output plane onto a single 1D program axis.
- Source: [stencil-resize-gm-to-ub-staging.md](patterns/stencil-resize-gm-to-ub-staging.md)
- Use When:
  - Kernel is memory-bound; input read count scales with `(output pixels × stencil footprint)`.
  - IR shows `{DiscreteMemAccess}` / `{ExtractedLoadOrStore}` on per-lane GM loads in the stencil hot path.
  - IR shows **`hivm.hir.copy` UB strided → UB dense** between slab load and gather.
  - Source maps a **2D output tile** through a **1D linear program layout**, or uses **dynamic-index global loads** per stencil sample instead of a staged slab.
  - msprof shows high **ST/LD** or inner **call_count** while **VGATHER share stays ~1%** — layout/launch issue, not gather-compute bound.
