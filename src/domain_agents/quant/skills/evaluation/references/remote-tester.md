> 来源：AISBench `benchmark` PR #666（commit `6c9281d`），原文件 `.agents/skills/ascend-llm-eval/references/remote-tester.md`，2026-11-17 取；未改动正文。

# Remote tester
Remote testers use detached Python workers with durable per-operation acceptance and process receipts. Frozen machine, root, runtime/input digests and token must match. Repeated requests return a completed response or UNKNOWN_OUTCOME, never duplicate load. Cancellation writes an operation tombstone; the worker observes it, cancels its owned subprocesses, and records terminal cleanup evidence. Missing terminal evidence keeps cleanup UNVERIFIED and claims retained. Runtime and tester need Linux Python with jsonschema; tester additionally needs the bound AISBench environment. No system service manager is used.
