"""Dispatch a frozen OptiX trial through the existing AISBench agent contract."""
import os
import json
import logging
import shutil
import time
from importlib.resources import files
from pathlib import Path

from domain_agents.common.model_service.aisbench_cleanup import DISPATCH, DELIVERY, kernel_task_id
from domain_agents.common.model_service.manager import save
from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.event_journal import Journal
from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments
from tuner.executors import aisbench_baseline as ais, aisbench_deploy, aisbench_pd, aisbench_baseline_result


def _persist_dispatch(folder, request, plan, bindings):
    task_id = request["task"]["id"]
    control_id = request["task"]["control_node"]
    control = request["nodes"][control_id]
    delivery = Path(request["deliverables"]["local_dir"]) / task_id
    config = delivery / "control.json"
    runtime = Path(control["allowed_root"]) / task_id
    if runtime.exists() or runtime.is_symlink() or config.exists() or config.is_symlink():
        raise ValueError("AISBench task already exists; use the original dispatch")

    def target(name, node):
        return {"host": node["host"], "root": str(Path(node["allowed_root"]) / task_id),
                "allowed_root": node["allowed_root"],
                "python": environments.node_python(request["envs"], name, control_id)}

    entry = {**target(control_id, control), "task_root": str(delivery), "self": True}
    if len(request["nodes"]) > 1:
        entry["nodes"] = {name: {**target(name, node), "container": node["container"]}
                          for name, node in request["nodes"].items() if name != control_id}
    save(folder / "deploy-plan.json", plan)
    save(folder / "deploy-bindings.json", bindings)
    save(config, {"tasks": {task_id: entry}})
    save(folder / "top_input.json", request)
    return config


def prepare_order(tuning, execution, folder, case):
    from .delivery import update_resolved
    from .trial import authorized, read

    workspace = tuning.workspace
    root = tuning.run_root
    sequence = folder.name
    task = kernel_task_id(workspace, sequence, shared=True)
    dispatch = workspace / DISPATCH / sequence
    delivery_root = workspace / DELIVERY
    runtime = root / "a" / task
    if len(os.fsencode(runtime / ".runtime/control.sock")) > 107:
        raise ValueError("AISBench task socket path is too long")
    if runtime.exists() or dispatch.exists():
        raise ValueError("AISBench trial task already exists")
    recipe = read(authorized(tuning.brief, tuning.brief["baseline_reference"]["launch"]["recipe_ref"]))
    pd = execution["mechanism"] == "pd_disaggregated"
    if not pd:
        recipe.pop("deployment", None)
    update_resolved(recipe, tuning.baseline, execution)
    if not pd:
        (service,) = execution["services"]
        args = aisbench_deploy._parse_extra_args(service["argv"][3:], reject_duplicates=True)
        for key in ("host", "port", "served-model-name"):
            args.pop(key, None)
        # The existing extra-args parser preserves JSON objects and arrays.
        # serve_args coercion treats them as strings, so keep structured values on that path.
        recipe["serve_args"] = {}
        recipe["extra_serve_args"] = []
        for key, value in args.items():
            if key in aisbench_deploy.GENERATED_ARGS:
                continue
            if isinstance(value, (dict, list)):
                recipe["extra_serve_args"].extend([f"--{key}", json.dumps(value, ensure_ascii=False)])
            else:
                recipe["serve_args"][key] = value
        recipe["npu_devices"] = ",".join(map(str, service["cards"]))
        recipe["tensor_parallel_size"] = args.get("tensor-parallel-size", 1)
    site = ais._site(root, recipe, deliverables_dir=str(delivery_root))
    if not pd:
        site["serving_env_delta"] = {**site.get("serving_env_delta", {}),
                                     **execution["nodes"][0].get("env", {}), **service.get("env", {})}
        site["serving_cwd"] = service.get("cwd")
    if pd:
        pd_order = aisbench_pd.prepare(recipe, site, task)
    else:
        pd_order = None
    request = ais._request(root, "perf", recipe, {"id": task}, task_id=task,
                           delivery=delivery_root, spec=case, deploy_site=site, pd_order=pd_order)
    if not pd:
        env = {**execution["nodes"][0].get("env", {}), **service.get("env", {})}
        if "HCCL_IF_BASE_PORT" in env:
            request["deployment"]["hccl_base_port"] = int(env["HCCL_IF_BASE_PORT"])
    plan, bindings = ais._deployment_inputs(request, site, pd_order,
                                             health_timeout_sec=recipe.get("kernel", {}).get("health_timeout_sec"))
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.deployment_compiler import compile_bound_deployment
    compiled = compile_bound_deployment(plan, bindings)
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.owned_eval import owned_eval_inputs
    owned_eval_inputs(plan, bindings, {"service_id": "reviewed-service", "endpoint": compiled["endpoint"],
                                       "model": plan["deployment"]["model"]["served_name"],
                                       "metrics": compiled["metric_instances"]})
    validation = aisbench_deploy.validate(request)
    if not validation["valid"]:
        raise ValueError(f"Invalid AISBench trial order: {validation['issues']}")
    control_id = request["task"]["control_node"]
    control = request["nodes"][control_id]
    delivery = delivery_root / task
    config = _persist_dispatch(dispatch, request, plan, bindings)
    return dispatch, request, plan, runtime, delivery, config, control


def collect_released(config, deadline, delivery, runtime, node, mode, task_id, service, params):
    """Collect one owned trial after its original AISBench service has been released."""
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.task_snapshot import runtime_stopped
    from tuner.resources.aisbench_release import _read

    binding = _read(config)["tasks"][task_id]
    if (binding.get("self") is not True or binding.get("root") != str(runtime)
            or binding.get("task_root") != str(delivery) or binding.get("host") != node["host"]
            or binding.get("allowed_root") != node["allowed_root"]
            or (node.get("python") is not None and binding.get("python") != node["python"])):
        raise ValueError("AISBench control entry does not match the frozen task")
    doc = aisbench_baseline_result._cli(config, deadline, "task-summary", "--task-ref", task_id)
    summary = doc["summary"]
    if doc.get("schema_version") != "task-summary/1" or summary["task"].get("id") != task_id:
        raise ValueError("AISBench task-summary does not match the frozen task")
    state = summary["state"]
    events = Journal(runtime, task_id).events
    release = events[-1] if events else {}
    if (state.get("task_state") != "RELEASED" or state.get("operation_id")
            or state.get("offline") is not True or release.get("type") != "release.completed"
            or release.get("data", {}).get("service_id") != service["service_id"]
            or not runtime_stopped(runtime)):
        raise ValueError("AISBench owned deployment was not released and stopped")
    completed = [event for event in events if event["type"] == "evaluation.completed"]
    if len(completed) != 1:
        raise ValueError("AISBench trial requires one evaluation case")
    boundary = completed[0]
    native = aisbench_baseline_result._path(runtime, boundary["data"]["result_ref"])
    metrics, artifacts = aisbench_baseline_result._case_result(
        boundary, native, delivery, runtime, mode, task_id, service, params)
    return doc, metrics, [runtime / "task.jsonl", *artifacts]


def dispatch_trial(tuning, execution, folder, case):
    dispatch, request, plan, runtime, delivery, config, control = prepare_order(tuning, execution, folder, case)
    package = Path(str(files("domain_agents.aisbench") / "AGENTS.md")).parent
    prompt = (f"AISBench package root: {package}. Follow AGENTS.md and router. "
              f"Use frozen top_input {dispatch / 'top_input.json'}, control {config}, "
              f"plan {dispatch / 'deploy-plan.json'} and bindings {dispatch / 'deploy-bindings.json'} as written. "
              "Deploy and evaluate the single frozen perf case. Use the installed CLI and --wait-terminal. "
              "Release the owned service, verify RELEASED, stop-runtime using the original nonce, "
              "and preserve native artifacts for host collection. Collect task-summary and record native status, identity, artifact_ref, node_root and sha256. Do not change task ID, inputs, authorization or workload.")
    if tuning.settings["metrics_enabled"]:
        from .observability import start_observer, targets_for
        try:
            targets = targets_for(execution, tuning.inputs.get("pd_nodes"))
            timeout = (case["timeout_seconds"] + plan["execution"]["startup_timeout_seconds"]
                       + ais.COLLECT_ALLOWANCE_SEC)
            if targets:
                start_observer(folder, runtime, targets, tuning.settings["metrics_interval_seconds"], timeout)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            logging.getLogger(__name__).warning("Unable to start metrics observer: %s", exc)
    from .trial import read
    from domain_agents.common.model_service.plan import fingerprint
    return {"task_id": request["task"]["id"], "prompt": prompt,
            "dispatch_sha256": fingerprint([request, plan, read(dispatch / "deploy-bindings.json"), read(config)])}


def collect_trial(tuning, folder, record):
    from .trial import read
    from domain_agents.common.model_service.plan import fingerprint

    dispatch = tuning.workspace / DISPATCH / folder.name
    request = read(dispatch / "top_input.json")
    plan = read(dispatch / "deploy-plan.json")
    frozen_bindings = read(dispatch / "deploy-bindings.json")
    task = request["task"]["id"]
    if task != kernel_task_id(tuning.workspace, folder.name, shared=True):
        raise ValueError("AISBench trial has an invalid task identity")
    runtime = tuning.run_root / "a" / task
    delivery = tuning.workspace / DELIVERY / task
    config = delivery / "control.json"
    control = request["nodes"][request["task"]["control_node"]]
    if fingerprint([request, plan, frozen_bindings, read(config)]) != record["dispatch_sha256"]:
        raise ValueError("AISBench dispatch changed after preparation")
    service = read(runtime / "service.json")
    if service.get("task_id") != task or service.get("ownership") != "owned":
        raise ValueError("AISBench service identity differs from the trial")
    summary, metrics, refs = collect_released(
        config, time.monotonic() + ais.COLLECT_ALLOWANCE_SEC, delivery, runtime, control,
        "perf", task, service, request["evaluation"]["params"])
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.compiler import verify_frozen
    frozen = summary["summary"]["task"]["frozen"]["directory"]
    if Path(frozen).name != frozen:
        raise ValueError("invalid AISBench frozen input directory")
    values = verify_frozen(delivery / frozen, service["bundle_sha256"], service["runtime_sha256"])
    if (values["plan.json"] != plan or values["bindings.json"] != frozen_bindings
            or read(dispatch / "deploy-plan.json") != plan
            or read(dispatch / "deploy-bindings.json") != frozen_bindings):
        raise ValueError("AISBench deployment differs from the frozen trial")
    completed = [e for e in Journal(runtime, task).events if e["type"] == "evaluation.completed"]
    (event,) = completed
    native = (runtime / event["data"]["result_ref"]).resolve()
    if not native.is_relative_to(runtime.resolve()):
        raise ValueError("AISBench evidence escapes the native task")
    archive = folder / "benchmark"
    archive.mkdir()
    shutil.copyfile(native, archive / "result.json")
    archived = []
    for ref in refs:
        ref = Path(ref).resolve()
        if ref.is_relative_to(native.parent) and ref.is_file():
            destination = archive / ref.relative_to(native.parent)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ref, destination)
            archived.append(destination)
    save(folder / "task-summary.json", summary)
    return service["service_id"], metrics, [*refs, *archived, folder / "task-summary.json", dispatch / "deploy-plan.json",
                                            dispatch / "deploy-bindings.json", dispatch / "top_input.json"]


def recover_trials(workspace, run_root):
    """Recover only AISBench tasks bound to this OptiX workspace."""
    from tuner.resources.aisbench_release import recover_owned_task
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.task_snapshot import runtime_stopped
    from .trial import read

    for path in (workspace / DISPATCH).glob("*/top_input.json"):
        request = read(path)
        task = request["task"]["id"]
        if task != kernel_task_id(workspace, path.parent.name, shared=True):
            raise ValueError("AISBench trial identity differs from workspace")
        runtime = run_root / "a" / task
        if (runtime / ".runtime/launch-identity.json").is_file() and not runtime_stopped(runtime):
            config = workspace / DELIVERY / task / "control.json"
            recover_owned_task(runtime, config)
        from .observability import finish_observer
        finish_observer(workspace / "trials" / path.parent.name)
