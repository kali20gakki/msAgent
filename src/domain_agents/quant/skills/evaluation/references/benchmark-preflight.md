> 来源：AISBench `benchmark` PR #666（commit `6c9281d`），原文件 `.agents/skills/ascend-llm-eval/references/benchmark-preflight.md`，2026-11-17 取；未改动正文。

# Bound benchmark preflight

The evaluator writes preflight-request.json and runs benchmark_preflight under the
tester.python path from frozen bindings. Its stdout/stderr go directly to
preflight.log through the owned process supervisor; the entire preflight shares
the case deadline and cancellation flag with formal execution. It does not install
packages, generate a replacement dataset, or contact the model endpoint.

Preflight verifies interpreter identity, executable availability and environment
location, exactly one installed distribution owning the configured console entry
point, tokenizer asset directory, native config imports, and file data or native
SyntheticDataset capability. Config is generated before this check without loading
remote data in the coordinator environment. The native dataset implementation owns
sample generation; support checks do not silently reduce load.

Only a successful child exit plus VERIFIED preflight.json permits AISBench to
start. Failures preserve preflight.log and use the normal stage failure/cleanup
path. Local tests cover injected distribution/capability evidence and a real Python
child rejecting a missing AISBench executable. They do not prove installed AISBench
compatibility on a target server; that remains part of authorized acceptance.
