# Result identity, integrity and performance evidence

Evaluation results pass result.schema.json before publication. The coordinator
binds task/operation/service/case identity, rejecting conflicting adapter identities.
Execution, evidence and validity enums are independent; VERIFIED performance or
accuracy requires COMPLETE evidence. Native request success alone cannot assert
performance validity.

`evaluation_type` selects the sibling contract: `perf` results carry
`performance_validity`/`performance`, `acc` results carry
`accuracy_validity`/`accuracy`/`accuracy_evidence`. The event mirrors the same
validity key. A result missing the branch required by its mode fails the schema.

For `external_eval` (the service under test is not owned by this task), a stage
result may also carry `external_service_action`. It currently reports `NONE`,
meaning no external service was created, started, stopped or released. This is an
optional explanatory field and does not change the required schema branch.
Successful evaluations report `cleanup_status=NOT_REQUESTED`: the evaluation
adapter holds no service-release authority, so deploy, release or failure paths
carry the actual cleanup evidence.
Performance metrics come from `performance-evidence.json` and the stage result's
`performance` object; do not emit an extra `metrics.json`, which is not part of
the contract.

Accuracy evidence reads `<case>/outputs/<timestamp>`: predictions must contain
exactly the case's effective sample count of success rows with gold and prediction,
and results must contain a finite 0-100 `accuracy`. The effective count is the
dataset's runtime-counted samples when `num_prompts` is absent, otherwise the
case's `num_prompts`. The value is forwarded from the native evaluator, never
recomputed. Missing infer/eval logs or summary
leave `accuracy_validity=UNVERIFIED` with `ACC_INFER_LOG_MISSING`,
`ACC_EVAL_LOG_MISSING` or `ACC_SUMMARY_MISSING` recorded in accuracy-evidence.json;
the metric itself is still reported. Symlinks, escaping paths, malformed rows,
count mismatches and ambiguous run directories are hard failures.

When `num_prompts` is below the counted samples the run is a subset:
`accuracy.num_samples=N`, `accuracy.dataset_samples=<counted>` and
`accuracy.subset=true`; `scope` and `limitations` must state
`first N/<counted>`. A complete subset without truncation can still be
`VERIFIED`, but it is a smoke/regression check only and must not be compared with
full-set accuracy.

Accuracy 还须核对输出截断：逐条比较原生预测的 `finish_reason=length`（若提供）或输出长度是否达到 case 的 `max_out_len`。截断样本占比 ≥ 5% 时，在 accuracy-evidence.json 记录 `ACC_OUTPUT_TRUNCATED`、`truncated_samples` 与 limitation；accuracy 仍转发，`accuracy_validity` 仍由证据完整性决定，不因截断自动改为 `UNVERIFIED`。0 < 占比 < 5% 时同样在 limitations 写明截断样本数。是否把截断作为失败门禁由上层验收决定（例如 E2E 的 C03 要求 < 5%）。证据文件完整性仍由 `evidence_status` 独立判定。

Use the event's result_sha256 when reading a stage result:

    deploy-eval-v2 --config control.json read-result --task-ref TASK --artifact-ref results/OP/stage-result.json --expected-sha256 DIGEST

Verification is optional for ordinary logs and explicit for result artifacts up to
4 MiB. It checks the entire file before returning a byte slice; continuation keeps
the same digest. Corruption returns RECOVERY_REQUIRED. verified_sha256 counts toward
the same final response byte budget. Large logs retain the bounded locator workflow.

Native details are streamed, hashed, and validated against request groups/counts.
Input/output token counts are recorded when present; unknown counts remain absent.
AISBench reports the service-returned prompt_tokens for input when available and
only falls back to its own tokenizer. Performance evidence pairs the configured
target with the observed min/max/mean of those native counts. Synthetic length is
a generation target, not a promise: a mismatch is diagnostic evidence and never a
pass/fail gate.
Native summaries are bounded to 1 MiB and checked for stage, units, finite values,
request consistency, planned maximum concurrency and throughput arithmetic.

When raw start_time/end_time seconds are available, timing analysis independently
checks summary duration. Steady analysis uses the second start reaching configured
concurrency through the final event at that concurrency, and checks selected count
and window duration. A maximum full-run request latency at or above one third of
the stable window is recorded as the `STEADY_WINDOW_TOO_SHORT` limitation: it
weakens the steady-state claim without invalidating the measured values. Timing
analysis is capped at 100,000 requests; exceeding that bound does not reject the
load or truncate native evidence, but leaves steady performance UNVERIFIED.
Missing timestamps (including versions storing them only in another format),
unsupported summary formats and inconsistent values remain UNVERIFIED with
explicit reasons. No fabricated fallback metrics are emitted.
This steady rule is AISBench #464 (tag `v3.1-20260820-master`) and later; older
`3.1.0` builds still use the `WAVE_OFFSET` window and fail as
`SUMMARY_TIMING_MISMATCH`, so the tag floor is a hard prerequisite, not a nicety.

The observed format/semantics reference is AISBench/benchmark commit
aff1554354fbf19dccbdf2199cc3c22119f815a2:

- https://github.com/AISBench/benchmark/blob/aff1554354fbf19dccbdf2199cc3c22119f815a2/ais_bench/benchmark/calculators/base_perf_metric_calculator.py
- https://github.com/AISBench/benchmark/blob/aff1554354fbf19dccbdf2199cc3c22119f815a2/ais_bench/benchmark/calculators/stable_perf_metric_calculator.py
- https://github.com/AISBench/benchmark/blob/aff1554354fbf19dccbdf2199cc3c22119f815a2/docs/source_en/advanced_tutorials/stable_stage.md

The implementation is independent; no upstream source is imported at execution.
Summary evidence checks can verify ordinary or steady native request performance.
Configured server prefix metrics must also be verified: captured before/after
counters and measured prefix query traffic decide validity. Attribution gaps that
aggregate counters cannot cover are advisory limitations, not failures:
data-parallel series identity (`DP_SERIES_IDENTITY_UNAVAILABLE`), warmup routing
coverage (`COMBINED_NATIVE_WINDOW_DOES_NOT_ISOLATE_WARMUP`) and synthetic prefix
target shortfalls (`PREFIX_DATASET_UNVERIFIED`). They are reported in
`limitations`; exact synthetic length never gates the result. When
comparing an anchor and a candidate, compare their observed input token means: a
large gap means the loads are not comparable even if both cases passed. This is an
evidence conclusion, not an assertion of zero cache hits or a reason to change load.

Synthetic postflight runs under the bound tester Python with local-only tokenizer
loading. It streams original native text, hashes details and records count,
min/max/mean token length and common prefix without regenerating data. This local
tokenizer view is diagnostic and never decides pass/fail; missing text/tokenizer
is UNVERIFIED. The compatibility reader delegates to this bounded code. External
dataset rows are limited to 1 MiB, generation manifests to 16 MiB, within the
preflight stage deadline.
