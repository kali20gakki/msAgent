"""Execute and record Tuner-native trials under an existing Hyperparam lease."""

import argparse
import copy
import hashlib
import json
import re
import time
from pathlib import Path
from statistics import median
from urllib.parse import urlsplit

from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.executor_factory import local_machine_id
from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.plan_model import (
    normalize_external_plan,
    validate_eval_bindings,
)
from domain_agents.common.model_service.manager import DeploymentManager, cleanup_workspace, save
from domain_agents.common.model_service.plan import fingerprint, from_resolved, validate_plan
from .history import refresh_history
from .observability import OBSERVATION_REF
from .settings import latency_slo_source, optix_settings
from tuner.domains.handoff import PROTECTED_ENV, validate_domain_brief

PROTECTED_FLAGS = {
    "model", "host", "port", "served-model-name", "pipeline-parallel-size",
    "data-parallel-address", "data-parallel-rpc-port", "data-parallel-start-rank", "data-parallel-rank",
    "device", "device-ids", "kv-transfer-config", "distributed-executor-backend",
    "worker-cls", "worker-extension-cls", "trust-remote-code", "config",
    "tokenizer", "tokenizer-config", "quantization", "load-format",
    "api-key", "ssl-keyfile", "ssl-certfile", "ssl-ca-certs", "middleware",
    "allowed-local-media-path", "allowed-media-domains", "help", "version", "headless",
}
DEFAULT_SEARCH_TRIALS = 20
BENCHMARK_RESULT = "benchmark/result.json"
PHASES = {"baseline", "search", "verify_baseline", "verify_winner"}
LOAD_FIELDS = ("input_tokens", "output_tokens", "formal_requests", "request_rate", "shared_prefix_ratio")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def search_trial_limit(brief):
    configured = optix_settings(brief)["search_trials"]
    if configured is None:
        return DEFAULT_SEARCH_TRIALS
    if type(configured) is not int or configured < 1:
        raise ValueError("search_trials must be a positive integer when set")
    return configured


def authorized(brief, value):
    path = Path(value).resolve(strict=True)
    if path not in {Path(ref).resolve() for ref in brief["process"]["read_only_paths"]}:
        raise ValueError(f"input is outside the brief's read-only inputs: {path.name}")
    return path


def patch_flags(argv, edits, policy, forbidden):
    if argv[:2] != ["vllm", "serve"] or "--" in argv:
        raise ValueError("native tuning requires an explicit vllm serve command")
    for flag, edit in edits.items():
        if (not re.fullmatch(r"[a-z][a-z0-9-]*", flag) or flag in PROTECTED_FLAGS or flag in forbidden
                or flag.startswith("no-") or flag.endswith(("-port", "-ports")) or (
                    flag.startswith("data-parallel") and flag not in {"data-parallel-size", "data-parallel-size-local"}
                )):
            raise ValueError(f"fixed or invalid service parameter: {flag}")
        kind = policy.get(flag)
        op = edit.get("op")
        if kind not in {"value", "switch", "boolean"} or op not in {"set", "remove"}:
            raise ValueError(f"unsupported parameter operation: {flag}")
        if set(edit) != ({"op", "value"} if op == "set" else {"op"}):
            raise ValueError("invalid parameter operation fields")
        positive, negative = "--" + flag, "--no-" + flag
        spellings = {positive, negative} if kind == "boolean" else {positive}
        slots = [i for i, arg in enumerate(argv) if arg.split("=", 1)[0] in spellings]
        if len(slots) > 1:
            raise ValueError(f"ambiguous baseline parameter: {flag}")
        if slots:
            index = slots[0]
            width = 1
            if kind == "value" and "=" not in argv[index]:
                if index + 1 == len(argv) or argv[index + 1].startswith("--"):
                    raise ValueError(f"missing baseline value: {flag}")
                width = 2
            del argv[index:index + width]
        if op == "remove":
            continue
        value = edit["value"]
        if kind == "value":
            if value is None or isinstance(value, bool):
                raise ValueError(f"expected a scalar or JSON value: {flag}")
            encoded = value if isinstance(value, str) else json.dumps(value, allow_nan=False)
            argv.append(f"{positive}={encoded}")
        elif type(value) is not bool or (kind == "switch" and not value):
            raise ValueError(f"invalid switch value: {flag}")
        else:
            argv.append(positive if value else negative)


def _sync_pd_parallelism(baseline, deployment):
    """Refresh connector layout metadata while keeping the main-flow ports."""
    from tuner.final_compose import _flags_from_command

    original = {service["id"]: service for service in baseline["services"]}
    dimensions = {"prefill": set(), "decode": set()}
    changed = False
    for service in deployment["services"]:
        role = service["role"]
        if role not in dimensions:
            continue
        flags = _flags_from_command(service["argv"])
        previous = _flags_from_command(original[service["id"]]["argv"])
        pair = tuple(int(flags.get(key, 1)) for key in ("tensor-parallel-size", "data-parallel-size"))
        dimensions[role].add(pair)
        changed |= pair != tuple(int(previous.get(key, 1)) for key in ("tensor-parallel-size", "data-parallel-size"))
    if not changed:
        return
    for service in deployment["services"]:
        if service["role"] not in dimensions:
            continue
        flags = _flags_from_command(service["argv"])
        kv = json.loads(flags["kv-transfer-config"])
        extra = kv.get("kv_connector_extra_config") or {}
        for role, pairs in dimensions.items():
            if role not in extra:
                continue
            if len(pairs) != 1 or not isinstance(extra[role], dict):
                raise ValueError(f"cannot derive unique KV layout for {role}")
            (tp, dp), = pairs
            extra[role].update(tp_size=tp, dp_size=dp)
        if extra:
            for index, token in enumerate(service["argv"]):
                if token == "--kv-transfer-config":
                    service["argv"][index + 1] = json.dumps(kv, separators=(",", ":"))
                    break
                if token.startswith("--kv-transfer-config="):
                    service["argv"][index] = "--kv-transfer-config=" + json.dumps(kv, separators=(",", ":"))
                    break


def apply_changes(baseline, changes, parameters, brief):
    """Render one candidate against the frozen plan for execution or replay."""
    deployment = copy.deepcopy(baseline)
    services = {service["id"]: service for service in deployment["services"]}
    forbidden = set(optix_settings(brief)["forbidden_changes"])
    forbidden.update(brief["objective"]["constraints"].get("forbidden_changes", []))
    forbidden |= {key.removeprefix("--").replace("_", "-") for key in forbidden}
    nodes = {node["id"]: node for node in deployment["nodes"]}
    for service_id, edits in changes.items():
        service = services.get(service_id)
        if not service or service["role"] not in {"model", "prefill", "decode"}:
            raise ValueError(f"candidate service is not tunable: {service_id}")
        # Accept the prior flat flag format for already prepared candidate files.
        structured = bool(set(edits) & {"flags", "env", "cards"})
        if structured and set(edits) - {"flags", "env", "cards"}:
            raise ValueError("service changes must contain flags, env or cards")
        flags = edits.get("flags", {}) if structured else edits
        # New inputs freeze capabilities by service. Existing replay records use a flat table.
        policy = parameters.get(service_id, parameters)
        patch_flags(service["argv"], flags, policy, forbidden)
        node = nodes[service["node"]]
        if "cards" in edits and structured:
            if "tp-degree" in forbidden or "cards" in forbidden:
                raise ValueError("brief forbids changing service placement")
            if deployment["mechanism"] == "single" and edits["cards"] != service["cards"]:
                raise ValueError("mixed deployment uses the main flow device allocation")
            service["cards"] = edits["cards"]
        env = service.setdefault("env", {})
        for name, value in (edits.get("env", {}) if structured else {}).items():
            if (not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) or name in forbidden
                    or name in PROTECTED_ENV
                    or name in {"PATH", "PYTHONPATH", "LD_PRELOAD", "LD_LIBRARY_PATH", "ASCEND_VISIBLE_DEVICES"}
                    or name.endswith(("_PORT", "_PORTS"))):
                raise ValueError(f"protected service environment variable: {name}")
            if value is None:
                if name in node.get("env", {}):
                    if any(other["node"] == service["node"] and other["id"] != service_id
                           for other in services.values()):
                        raise ValueError(f"cannot remove shared node environment from one service: {name}")
                    node["env"].pop(name)
                env.pop(name, None)
            elif isinstance(value, str) and "\0" not in value:
                env[name] = value
            else:
                raise ValueError(f"invalid environment value: {name}")
        dimensions = {"tensor-parallel-size", "data-parallel-size", "data-parallel-size-local",
                      "decode-context-parallel-size", "prefill-context-parallel-size", "cp-kv-cache-interleave-size",
                      "block-size"}
        if dimensions & set(flags) or (structured and "cards" in edits):
            from tuner.final_compose import _flags_from_command

            values = _flags_from_command(service["argv"])
            tp = int(values.get("tensor-parallel-size", 1))
            dp = int(values.get("data-parallel-size", 1))
            local_dp = int(values.get("data-parallel-size-local", dp))
            dcp = int(values.get("decode-context-parallel-size", 1))
            pcp = int(values.get("prefill-context-parallel-size", 1))
            pp = int(values.get("pipeline-parallel-size", 1))
            if dcp < 1 or tp % dcp:
                raise ValueError("decode context parallel size must divide TP")
            if min(tp, dp, local_dp, pcp, pp) < 1 or local_dp > dp or tp * pp * pcp * local_dp > len(service["cards"]):
                raise ValueError("TP and local DP exceed the service's leased cards")
            if deployment["mechanism"] == "single":
                # AISBench places the active ranks; the node still owns the whole lease.
                service["cards"] = service["cards"][:tp * pp * pcp * local_dp]
            if deployment["mechanism"] == "pd_disaggregated":
                if local_dp != dp or tp * dp * pcp != len(service["cards"]):
                    raise ValueError("explicit PD service requires TP × DP × PCP to match its assigned cards")
                if dcp > 1:
                    interleave = values.get("cp-kv-cache-interleave-size")
                    block = values.get("block-size")
                    if not interleave or str(interleave) != str(block):
                        raise ValueError("PD DCP requires explicit matching KV interleave and block size")
                if dp > 1 and int(values.get("data-parallel-rpc-port", 0)) not in service["ports"]:
                    raise ValueError("reserve the DP RPC port in Tuner's deployment plan before searching DP")
            if "tp-degree" in forbidden and "tensor-parallel-size" in flags:
                raise ValueError("brief forbids changing TP")
    if deployment["mechanism"] == "pd_disaggregated":
        original = {service["id"]: service for service in baseline["services"]}
        compute = [service for service in services.values() if service["role"] in {"prefill", "decode"}]
        for index, left in enumerate(compute):
            for right in compute[index + 1:]:
                if left["node"] != right["node"]:
                    continue
                prior = set(original[left["id"]]["cards"]) & set(original[right["id"]]["cards"])
                overlap = set(left["cards"]) & set(right["cards"])
                if overlap - prior:
                    raise ValueError("candidate overlaps another service's assigned cards")
        _sync_pd_parallelism(baseline, deployment)
    return validate_plan(deployment, brief["resource_grant"])


def pd_execution_plan(deployment, pd_nodes, grant):
    """Apply the main PD flow's service-network bindings to the trial launch."""
    from tuner.executors.aisbench_pd import _model_instance

    actual = copy.deepcopy(deployment)
    targets = {node["id"]: node for node in actual["nodes"]}
    for service in actual["services"]:
        if service["role"] in {"prefill", "decode"}:
            node_id = service["node"]
            args, _, ports, launch, _, _ = _model_instance(
                service, pd_nodes[node_id], targets[node_id], actual["endpoint"]["model"],
            )
            service["env"] = launch["env"]
            if "rpc" in ports:
                address = pd_nodes[node_id]["network"]["ip"]
                if args.get("data-parallel-address", address) != address:
                    raise ValueError("DP address conflicts with Tuner's node binding")
                if "data-parallel-address" not in args:
                    service["argv"].extend(["--data-parallel-address", address])
    return validate_plan(actual, grant)


class Tuning:
    def __init__(self, brief_path, inputs_path):
        self.brief = brief = read(brief_path)
        if validate_domain_brief(brief, path=str(brief_path)) or brief.get("domain") != "hyperparam":
            raise ValueError("invalid Hyperparam brief")
        self.workspace = Path(brief["process"]["workspace_dir"]).resolve(strict=True)
        self.output = self.workspace / "trials"
        from tuner.domains.sdk_entry import _run_root
        self.run_root = _run_root(Path(brief_path).resolve(), brief)
        self.trial_lock = DeploymentManager(self.output)
        self.grant = brief["resource_grant"]
        self.settings = optix_settings(brief)
        self.limit = search_trial_limit(brief)
        recipe = read(authorized(brief, brief["baseline_reference"]["launch"]["recipe_ref"]))
        self.baseline = validate_plan(from_resolved(
            recipe, host=self.grant["nodes"][0]["host"],
            workspace=(self.output / "nodes").as_posix(),
        ), self.grant)
        if self.baseline["mechanism"] not in {"single", "pd_disaggregated"}:
            raise ValueError("expected a mixed or explicit PD deployment")
        self.inputs = read(inputs_path)
        if self.inputs.get("search_trials", self.limit) != self.limit:
            raise ValueError("prepared search budget differs from the frozen brief")
        self.plan, derived = normalize_external_plan(self.inputs["plan"])
        self.bindings = self.inputs["bindings"]
        validate_eval_bindings(self.plan, self.bindings)
        (self.case,) = self.plan["cases"]
        if (derived or self.plan["unresolved"] or self.case.get("mode", "perf") != "perf"
                or self.case["reset_cache"]):
            raise ValueError("expected a reviewed single AISBench performance case")
        self.tester = self.bindings["testers"][self.plan["test_binding"]]
        if self.tester.get("machine_id") != local_machine_id():
            raise ValueError("AISBench tester must be local to this execution")
        dataset = self.tester["datasets"][self.case["dataset_id"]]
        if dataset.get("type") != "aisbench_synthetic":
            raise ValueError("expected the frozen Tuner synthetic performance workload")
        target = self.baseline["endpoint"]
        url = urlsplit(self.plan["service"]["endpoint"])
        if (url.hostname, url.port, self.plan["service"]["model"]) != (
            target["host"].lower(), target["port"], target["model"]
        ) or url.path not in {"", "/"}:
            raise ValueError("AISBench endpoint does not match the deployment")
        ref = brief["measurement_protocol"]["bench_protocol"]["spec_file"]
        raw = authorized(brief, ref["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != ref["sha256"].lower():
            raise ValueError("benchmark specification digest mismatch")
        perf = json.loads(raw)["perf"]
        if (any(self.case.get(key, 0) != perf[key] for key in (*LOAD_FIELDS, "concurrency"))
                or self.case.get("num_warmups") != (1 if perf.get("num_warmups") is None else perf["num_warmups"])
                or self.case["steady_state"] != ((recipe.get("aisbench_args") or {}).get(
                    "performance_metric_stage", "stable") == "stable")):
            raise ValueError("AISBench case differs from frozen benchmark")
        self.latency_limits = copy.deepcopy(brief["objective"]["constraints"].get("latency_slo") or {})
        if self.baseline["mechanism"] == "pd_disaggregated":
            self.latency_limits["tpot"] = latency_slo_source(brief)["tpot"]
        self.binding = fingerprint({"brief": brief, "inputs": self.inputs, "baseline": self.baseline})

    def _cleanup(self):
        from .aisbench import recover_trials
        recover_trials(self.workspace, self.run_root)
        cleanup_workspace(self.workspace, self.run_root)

    def rows(self):
        return [read(path) for path in sorted(self.output.glob("*/trial.json"))]

    def dispatch(self, candidate):
        trial_id, phase = candidate["id"], candidate["phase"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", trial_id) or phase not in PHASES:
            raise ValueError("invalid trial identity or phase")
        changes = candidate["changes"]
        if phase in {"baseline", "verify_baseline"} and changes:
            raise ValueError("baseline must use the frozen deployment")
        if phase == "search" and not all(candidate.get(key) for key in ("reason", "method_cards")):
            raise ValueError("search requires a rationale and method card references")
        folder = self.output / trial_id
        with self.trial_lock.exclusive():
            rows = self.rows()
            if any(row["status"] == "dispatched" for row in rows):
                raise ValueError("collect or abort the outstanding trial before dispatching another")
            self._cleanup()
            if any(row["binding"] != self.binding for row in rows):
                raise ValueError("frozen tuning inputs changed")
            folder.mkdir(parents=True, exist_ok=False)
            save(folder / "candidate.json", candidate)
            record = {"id": trial_id, "binding": self.binding, "phase": phase, "status": "rejected",
                      "started": False, "cleanup": "not_started", "changes": changes}
            try:
                self._dispatch(candidate, rows, folder, record)
            except Exception as error:
                record["error"] = str(error)
                raise
            finally:
                if (folder / OBSERVATION_REF).is_file():
                    record["observation_ref"] = f"trials/{trial_id}/{OBSERVATION_REF}"
                save(folder / "trial.json", record)
                refresh_history(self.output, knowledge_root=self.inputs.get("knowledge_root"))
        return record

    def _search_progress(self, rows):
        attempts = sum(row["phase"] == "search" and row["started"] for row in rows)
        deadline = (self.brief["process"].get("budget_control") or {}).get("deadline_epoch")
        closed = deadline is not None and time.time() >= deadline
        return attempts, closed

    def _require_search_finished(self, attempts, deadline_reached):
        if attempts < self.limit and not deadline_reached:
            raise ValueError(f"Search has started {attempts}/{self.limit} trials; continue before verification or delivery")

    def _dispatch(self, candidate, rows, folder, record):
        phase = candidate["phase"]
        attempts, deadline_reached = self._search_progress(rows)
        if phase in {"search", "baseline"} and deadline_reached:
            raise ValueError("search deadline reached")
        if phase in {"verify_baseline", "verify_winner"}:
            self._require_search_finished(attempts, deadline_reached)
        if phase == "search":
            if attempts >= self.limit:
                raise ValueError("search trial budget exhausted")
            if not any(row["phase"] == "baseline" and row["status"] == "measured" for row in rows):
                raise ValueError("complete the baseline before searching")
        if phase == "verify_winner":
            source = next((row for row in rows if row["id"] == candidate.get("source_id")), None)
            if not source or source["cleanup"] != "stopped" or source["phase"] != "search" or source["status"] != "measured" or (
                source["changes"] != candidate["changes"]
            ):
                raise ValueError("winner verification must reference an unchanged measured search candidate")
            record["source_id"] = source["id"]
        deployment = apply_changes(
            self.baseline, candidate["changes"], self.inputs["parameters"], self.brief,
        )
        plan = copy.deepcopy(self.plan)
        case = plan["cases"][0]
        if phase == "verify_winner":
            concurrency = source["concurrency"]
            if candidate.get("concurrency", concurrency) != concurrency:
                raise ValueError("verification must use the search candidate concurrency")
        else:
            concurrency = candidate.get("concurrency", case["concurrency"])
        if type(concurrency) is not int or concurrency < 1:
            raise ValueError("concurrency must be a positive integer")
        if concurrency != case["concurrency"] and (
            phase not in {"search", "verify_winner"} or not self.settings["allow_concurrency_search"]
        ):
            raise ValueError("concurrency is frozen for this trial")
        if concurrency != case["concurrency"] and concurrency > case["formal_requests"]:
            raise ValueError("concurrency exceeds formal requests")
        case["concurrency"] = concurrency
        normalize_external_plan(plan)
        digest = fingerprint({"deployment": deployment, "case": case})
        if phase == "search" and any(row["started"] and row["phase"] in {"search", "baseline"}
                                     and row["digest"] == digest for row in rows):
            raise ValueError("duplicate measured configuration or attempt")
        execution = deployment
        if deployment["mechanism"] == "pd_disaggregated":
            execution = pd_execution_plan(deployment, self.inputs["pd_nodes"], self.grant)
        save(folder / "deployment.json", deployment)
        save(folder / "execution-plan.json", execution)
        record.update(status="interrupted", started=True, digest=digest, concurrency=concurrency)
        save(folder / "trial.json", record)
        from .aisbench import dispatch_trial
        receipt = dispatch_trial(self, execution, folder, case)
        record.update(receipt, status="dispatched", cleanup="unconfirmed")

    def collect(self, trial_id, *, abort=False):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", trial_id):
            raise ValueError("invalid trial identity")
        folder = self.output / trial_id
        with self.trial_lock.exclusive():
            record = read(folder / "trial.json")
            if record["binding"] != self.binding or record["status"] != "dispatched":
                raise ValueError("trial is not awaiting collection")
            try:
                if abort:
                    record.update(status="failed", error="AISBench Agent invocation failed or was interrupted")
                else:
                    from .aisbench import collect_trial
                    session, metrics, refs = collect_trial(self, folder, record)
                    record.update(session_id=session, status="measured", metrics=metrics,
                                  evidence=[str(ref) for ref in refs],
                                  meets_slo=all(0 < metrics["latency"].get(f"{axis}_median_ms", float("inf")) <= limit
                                                for axis, limit in self.latency_limits.items()))
            except Exception as error:
                record.update(status="failed", error=str(error))
                raise
            finally:
                record["cleanup"] = "unconfirmed"
                try:
                    self._cleanup()
                    record["cleanup"] = "stopped"
                finally:
                    from .observability import finish_observer
                    finish_observer(folder)
                    if (folder / OBSERVATION_REF).is_file():
                        record["observation_ref"] = f"trials/{trial_id}/{OBSERVATION_REF}"
                    else:
                        record["observation_status"] = {"status": "skipped", "reason": "metrics evidence unavailable"}
                    save(folder / "trial.json", record)
                    refresh_history(self.output, knowledge_root=self.inputs.get("knowledge_root"))
            return record

    def summarize(self, stop_reason, *, for_delivery=False):
        with self.trial_lock.exclusive():
            rows = self.rows()
            if any(row["status"] == "dispatched" for row in rows):
                raise ValueError("collect or abort the outstanding trial before delivery")
            self._cleanup()
            if any(row["binding"] != self.binding for row in rows):
                raise ValueError("frozen tuning inputs changed")
            attempts, deadline_reached = self._search_progress(rows)
            if for_delivery:
                self._require_search_finished(attempts, deadline_reached)
            measured = [row for row in rows if row["status"] == "measured" and row["cleanup"] == "stopped"]
            required = 2 if self.baseline["mechanism"] == "pd_disaggregated" else 1
            baselines = [row for row in measured if row["phase"] == "verify_baseline"]
            sources = {row["id"]: row for row in measured if row["phase"] == "search"}
            groups = {}
            for row in measured:
                if row["phase"] == "verify_winner" and row["meets_slo"]:
                    source = sources.get(row.get("source_id"))
                    if source and (source["concurrency"], source["changes"]) == (row["concurrency"], row["changes"]):
                        groups.setdefault(row["source_id"], []).append(row)
            summary = {"search_target": self.limit, "attempts": attempts,
                       "search_budget_reached": attempts >= self.limit,
                       "search_deadline_reached": deadline_reached, "status": "verification_pending", "stop_reason": stop_reason}
            if len(baselines) >= required:
                summary["baseline"] = _summarize_side(baselines)
                if any(row["phase"] == "verify_winner" for row in rows):
                    summary["status"] = "no_verified_winner"
                candidates = [_summarize_side(group) for group in groups.values() if len(group) >= required]
                if candidates:
                    winner = max(candidates, key=lambda row: row["metrics"]["throughput_median"])
                    before = summary["baseline"]["metrics"]["throughput_median"]
                    after = winner["metrics"]["throughput_median"]
                    summary.update(status="no_improvement" if after <= before else "improved",
                                   candidate=winner, output_token_gain_pct=(after / before - 1) * 100)
            save(self.output / "summary.json", summary)
            return summary


def _summarize_side(rows):
    summary = copy.deepcopy(rows[0])
    summary["repeat_ids"] = [row["id"] for row in rows]
    summary["metrics"]["throughput_median"] = median(row["metrics"]["throughput_median"] for row in rows)
    summary["metrics"]["rounds"] = len(rows)
    for key in list(summary["metrics"]["latency"]):
        values = [row["metrics"]["latency"].get(key) for row in rows]
        if all(value is not None for value in values):
            summary["metrics"]["latency"][key] = median(values)
        else:
            del summary["metrics"]["latency"][key]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brief", required=True, type=Path)
    parser.add_argument("--inputs", type=Path)
    command = parser.add_subparsers(dest="action", required=True)
    command.add_parser("prepare")
    command.add_parser("dispatch").add_argument("candidate", type=Path)
    command.add_parser("collect").add_argument("trial_id")
    command.add_parser("abort").add_argument("trial_id")
    command.add_parser("summarize").add_argument("--stop-reason", required=True)
    command.add_parser("deliver").add_argument("--stop-reason", required=True)
    command.add_parser("cleanup")
    args = parser.parse_args()
    if args.action == "prepare":
        from .prepare import prepare

        result = {"inputs": str(prepare(args.brief))}
    elif args.action == "cleanup":
        brief = read(args.brief)
        if validate_domain_brief(brief, path=str(args.brief)) or brief.get("domain") != "hyperparam":
            raise ValueError("invalid Hyperparam brief")
        workspace = Path(brief["process"]["workspace_dir"]).resolve(strict=True)
        with DeploymentManager(workspace / "trials").exclusive():
            from tuner.domains.sdk_entry import _run_root
            from .aisbench import recover_trials
            root = _run_root(args.brief.resolve(), brief)
            recover_trials(workspace, root)
            result = cleanup_workspace(workspace, root)
    else:
        if args.inputs is None:
            parser.error("--inputs is required for dispatch, collect, abort and delivery")
        tuner = Tuning(args.brief, args.inputs)
        if args.action == "dispatch":
            result = tuner.dispatch(read(args.candidate))
        elif args.action in {"collect", "abort"}:
            result = tuner.collect(args.trial_id, abort=args.action == "abort")
        elif args.action == "deliver":
            from .delivery import export

            result = export(tuner, args.stop_reason)
        else:
            result = tuner.summarize(args.stop_reason)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
