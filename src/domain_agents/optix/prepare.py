import os
from pathlib import Path

from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments, stage_inputs
from domain_agents.common.model_service.manager import DeploymentManager, save
from domain_agents.common.model_service.plan import from_resolved, validate_plan
from tuner.domains.sdk_entry import _load_brief, _run_root
from tuner.executors.aisbench_baseline import _request

from .capabilities import discover
from .history import refresh_history
from .trial import authorized, read, search_trial_limit


def prepare(brief_path):
    """Build the native trial inputs using the same Tuner performance request as final verification."""
    brief_path = Path(brief_path).resolve(strict=True)
    brief = _load_brief(brief_path)
    if brief.get("domain") != "hyperparam":
        raise ValueError("native tuning requires a Hyperparam brief")
    run_root = _run_root(brief_path, brief)
    workspace = Path(brief["process"]["workspace_dir"]).resolve(strict=True)
    if not workspace.is_relative_to(run_root) or brief_path.parent != workspace:
        raise ValueError("brief is outside the tuning workspace")
    recipe = read(authorized(brief, brief["baseline_reference"]["launch"]["recipe_ref"]))
    grant = brief["resource_grant"]
    output = workspace / "trials"
    deployment = validate_plan(from_resolved(
        recipe, host=grant["nodes"][0]["host"], workspace=(output / "nodes").as_posix(),
    ), grant)
    endpoint = deployment["endpoint"]
    pd_nodes = None
    if deployment["mechanism"] == "pd_disaggregated":
        from tuner.executors.aisbench_baseline import _site
        from tuner.executors.aisbench_pd import prepare as prepare_pd

        recipe["deployment"] = deployment
        site = _site(run_root, recipe, deliverables_dir=str(output / "pd-evidence"))
        pd_request, _, _ = prepare_pd(recipe, site, "native-pd")
        pd_nodes = pd_request["nodes"]
    else:
        recipe.pop("deployment", None)
    recipe["aisbench_args"].update(host=endpoint["host"], port=endpoint["port"], model_name=endpoint["model"])
    spec_ref = brief["measurement_protocol"]["bench_protocol"]["spec_file"]
    spec_path = authorized(brief, spec_ref["path"])
    from tuner.domains.bench_spec import sha256_of

    if sha256_of(spec_path) != spec_ref["sha256"].lower():
        raise ValueError("benchmark specification digest mismatch")
    spec = read(spec_path)
    request = _request(run_root, "perf", recipe, {"id": brief["brief_id"]}, task_id="native-perf",
                       delivery=output / "aisbench", spec=spec["perf"], service_prefix="candidate")
    evaluation = request["evaluation"]
    case = {**evaluation["params"], "case_id": "perf", "dataset_id": "synthetic", "reset_cache": False}
    preparation = {
        "stage": "eval", "destination": str(output / "prepared"), "task_id": request["task"]["id"],
        "service": evaluation["service"], "cases": [case],
        "tester": environments.tester_binding(request.get("envs"), evaluation["tester"]),
    }
    request_path = output / "prepare-inputs.json"
    if request_path.is_file() and read(request_path) != preparation:
        raise ValueError("frozen native AISBench preparation changed")
    save(request_path, preparation)
    destination = Path(preparation["destination"])
    if not destination.exists():
        stage_inputs.prepare(preparation)
    path = output / "inputs.json"
    previous = read(path) if path.is_file() else None
    parameters = previous["parameters"] if previous is not None else discover(deployment, grant, output)
    inputs = {
        "plan": read(destination / "plan.json"), "bindings": read(destination / "bindings.json"),
        "pd_nodes": pd_nodes,
        "search_trials": search_trial_limit(brief),
        "parameters": parameters,
    }
    if previous is None:
        root = Path(os.environ["TUNER_OPTIX_KNOWLEDGE"]).absolute()
        inputs["knowledge_root"] = {"configured": root.as_posix(), "resolved": root.resolve().as_posix()}
    elif "knowledge_root" in previous:
        inputs["knowledge_root"] = previous["knowledge_root"]
    if path.is_file() and read(path) != inputs:
        raise ValueError("frozen native trial inputs changed")
    save(path, inputs)
    with DeploymentManager(output).exclusive():
        refresh_history(output, knowledge_root=inputs.get("knowledge_root"))
    return path

def missing_environment():
    import os

    expected = {
        "TUNER_OPTIX_KNOWLEDGE": Path.is_dir,
    }
    return [key for key, valid in expected.items()
            if not os.environ.get(key) or not valid(Path(os.environ[key]))]
