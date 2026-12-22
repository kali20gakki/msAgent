# Metrics-guided diagnosis and method routing

Use this reference with the external knowledge root in TUNER_OPTIX_KNOWLEDGE.
It supplements modeling-diagnosis/symptom-patterns.md and modeling-knowledge/method-index.md.
Read the applicable diagnosis, goal routes, method cards and relationships.md from that root.
The routes below are starting points for evidence-driven diagnosis. If a metric or route is
unavailable, use the actual discovered capabilities and other relevant knowledge.

## Observe and discriminate

Compare the latest completed trial and best comparable trial in method-history.json.
Identify metric families by the catalog TYPE, HELP and UNIT; names below are examples
and may vary across versions. Keep service IDs, labels and comparable load separate.
Use series.json for statistics and trends before reading raw samples. Check coverage,
missing samples, counter resets and metadata conflicts. An unavailable signal remains unknown.

Before ranking performance hypotheses, apply the external D8 and D9 rules below, and
check PD liveness (D10) for PD deployments. Use the active brief's noise band and
acceptance constraints; historical example thresholds from knowledge cards are evidence,
not new judging rules.

| Symptom / diagnosis | Supporting Metrics and observations | Counterevidence / next observation | Relevant method-card routes under modeling-knowledge/methods/ |
| --- | --- | --- | --- |
| Scheduler / admission queue (D1, D7) | num_requests_waiting, num_requests_running, request_queue_time_seconds: persistent waiting, running near capacity and rising TTFT | Initial burst alone or steady waiting near zero; inspect actual seq/token budgets, ingress and load | scheduling/request-scheduling.md; scheduling/api-server-scaling.md if API-side evidence |
| Prefill or mixed-phase interference (D6, D11) | request_prefill_time_seconds, prompt_tokens, iteration_tokens, inter_token_latency_seconds: prefill time or ITL spikes associated with long inputs or prefill work | Stable prefill/queue times or spikes explained by preemption; compare equivalent prompt lengths and roles | scheduling/chunked-prefill.md, scheduling/request-scheduling.md; execution/pd-role-layout.md for PD |
| Decode efficiency (D2, D3) | request_decode_time_seconds, request_time_per_output_token_seconds, inter_token_latency_seconds, generation_tokens, iteration_tokens: slower output pace or per-token time increase at comparable load. Compare step cost at different actual work per iteration where measurable. | Queue/prefill or cache pressure explains change; weak step-cost response to reduced work motivates investigation of fixed overhead, weight reads/layout, communication and host dispatch; seek discriminating evidence | execution/graph.md, execution/multistream.md, parallelism/tp-dp-ep.md, execution/weight-prefetch.md for supported weight-bound cases; communication/hccl-tuning.md or parallelism/fc1.md if prerequisites and communication hypothesis fit |
| KV capacity / preemption (D4) | kv_cache_usage_perc, num_preemptions, running/waiting, latency and throughput: sustained cache pressure with preemption or abrupt latency/throughput changes | Low typical occupancy, no preemption and no related symptom weaken hypothesis; check peaks, logs and startup capacity separately | generic/memory-budget.md, caching/recompute-offload.md, caching/kv-pooling.md, parallelism/tp-dp-ep.md |
| Prefix reuse | prefix_cache_queries, prefix_cache_hits, prompt throughput and prefill time: shared-prefix reuse and hit behavior | No repeated prefix opportunity or corresponding prefill improvement; inspect workload and metadata | caching/prefix-cache.md |
| Speculative efficiency (D5) | spec_decode_num_drafts, spec_decode_num_accepted_tokens, per-position accepted tokens, iteration_tokens, generation_tokens and decode time: acceptance or step-work changes versus output pace | Acceptance alone is insufficient; compare accepted tokens per draft, throughput and step time at comparable load | Applicable speculative card (dspark, mtp, eagle3, dflash, suffix); execution/graph.md where relevant |
| Parallel communication / host execution | Decode/prefill time, token throughput, iteration work, process or device signals if exposed; low queue/cache pressure with step-time pattern motivates investigation | Runtime metrics alone may not distinguish bandwidth, communication, host scheduling or compute; obtain logs, system/device evidence or controlled experiment | communication/hccl-tuning.md, communication/mc2.md, parallelism/tp-dp-ep.md, parallelism/shared-expert-dp.md, execution/multistream.md, generic/cpu-binding.md as applicable |
| Severe degradation or failure (D8) | Order-of-magnitude degradation, abnormal termination, runtime errors or missing progress | Inspect current-trial service logs, error codes, effective configuration and resource evidence. Do not attribute failure from metric trends alone; follow D8 and procedures.md P3. | Diagnose and recover first; use applicable cards after cause is supported. |
| Measurement noise (D9) | Small changes within repeat variability or the active brief noise band | Use comparable repeats and paired verification; treat differences within evidence uncertainty as unconfirmed. | Preserve D9 noise discipline; no new method based solely on noise. |
| PD link liveness (D10) | HTTP ready but requests do not complete, no valid TTFT, missing KV send/receive evidence | Apply procedures.md P4: verify matching P send counts, D receive completion and finite first-request TTFT as applicable to the connector. If link is broken, performance readings are invalid; recover before ranking. | execution/pd-role-layout.md; applicable transfer recovery guidance. |
| PD imbalance (after liveness) | Separate P/D running/waiting, prefill/decode and token throughput: persistent imbalance or downstream idle capacity | Compare role-specific evidence and completed requests; exclude a broken link and workload differences. | execution/pd-role-layout.md; parallelism/tp-dp-ep.md and relevant cache/communication cards |

Use counter increments within the same benchmark window. Matching histogram sum/count
increments estimate means only when count is positive and both series valid. Avoid summing
cumulative histogram buckets. Use AISBench for request latency and acceptance. Derive
per-step time only from a compatible measured engine execution duration and actual iteration count;
per-request summed decode duration divided by global iterations is not engine step time.
For a fixed-work hypothesis compare matched configurations at different measured work per step
(e.g. valid token/iteration and step-duration pairs). A local fit T = fixed + work_cost * work
can estimate fixed contribution only when other conditions are comparable and the fit is supported.
A weak response to changed work suggests fixed cost but does not identify its source;
weight traffic/layout, communication and host/device execution need further evidence.
Workload changes, startup failures and measured regressions carry different evidence.

## Choose the next experiment

1. Rank hypotheses by evidence, expected objective impact, uncertainty and remaining
   latency headroom. Read objective.constraints.latency_slo and no_regression_axes plus
   baseline_reference.metrics and noise_band_pct from the brief. Estimate headroom against
   the frozen baseline's relative limits and absolute SLO; use comparable same-run baselines
   to assess mechanism and noise, not to replace the frozen acceptance reference. Consider
   measurement uncertainty. Changed concurrency is a whole-configuration test; use a
   same-concurrency control if attribution would change the decision. Search diagnosis and
   goal routes, then method-index.md and relationships.md. Unlisted methods remain available.
2. Read actual cards before choosing parameters or values. Check backend capability,
   workload, role, compatibility and lease constraints. Group changes with related mechanisms
   or a supported trade-off; use a control when attribution matters.
3. Compare the expected metric response with the observed response and AISBench result:
   - Mechanism and objective improved with sufficient latency headroom: deepen or combine
     if evidence warrants.
   - Objective improved but active SLO or no-regression failed (or headroom is uncertain):
     treat as ineligible for adoption until verified compliant. Investigate the latency cost
     and test a supported complementary change or latency-focused control if useful.
   - Mechanism improved but objective flat/regressed: investigate offsetting cost or
     constraint; choose a complementary change only if it addresses that evidence.
   - Mechanism unchanged: check effective configuration and applicability, then test another
     explanation or direction.
   - Start failed or observation missing: record unknown performance; diagnose the failure,
     and repeat the experiment if it can yield evidence and budget permits.
4. Before dispatch, cite prior trial ID, actual metric family and value/change with its
   workspace-relative observation reference, supporting and opposing evidence, method cards
   and expected measurable effect in the existing candidate reason. When metrics are
   disabled, unavailable or unusable, state why and use other measured evidence.

Design guidance: prometheus-metrics-analyzer (semantic dimensions, hypothesis and counterevidence),
service-observability/metrics-target-extract (time/series validity and on-demand evidence),
msmodeling PR 1369 (evidence before candidate generation).
