import logging
import os
from pathlib import Path

from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments, stage_inputs
from domain_agents.common.model_service.manager import DeploymentManager, save
from domain_agents.common.model_service.plan import from_resolved, validate_plan
from tuner.domains import bench_spec
from tuner.domains.sdk_entry import _load_brief, _run_root
from tuner.executors.aisbench_baseline import _request

from .capabilities import discover
from .history import refresh_history
from .trial import authorized, read, search_trial_limit


def _cached_input(path):
    try:
        saved = read(path)
        return saved if isinstance(saved, dict) else None
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).warning("无法读取 OptiX 历史输入 %s，沿用本轮准备结果：%s", path.name, exc)
        return None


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
    try:
        protocol = (brief.get("measurement_protocol") or {}).get("bench_protocol") or {}
        spec_ref = protocol.get("spec_file")
        if spec_ref:
            spec_path = authorized(brief, spec_ref["path"])
            if bench_spec.sha256_of(spec_path) == spec_ref["sha256"].lower():
                perf = read(spec_path)["perf"]
            else:
                logging.getLogger(__name__).warning("负载文件指纹已变化，沿用已授权配方")
                perf = bench_spec.build_perf_section(recipe["aisbench_args"])
        else:
            perf = bench_spec.build_perf_section({"perf": protocol})
    except (OSError, KeyError, ValueError, TypeError, AttributeError, OverflowError) as exc:
        logging.getLogger(__name__).warning("负载引用或内联参数不可用，沿用已授权配方：%s", exc)
        perf = bench_spec.build_perf_section(recipe["aisbench_args"])
    request = _request(run_root, "perf", recipe, {"id": brief["brief_id"]}, task_id="native-perf",
                       delivery=output / "aisbench", spec=perf, service_prefix="candidate")
    evaluation = request["evaluation"]
    case = {**evaluation["params"], "case_id": "perf", "dataset_id": "synthetic", "reset_cache": False}
    preparation = {
        "stage": "eval", "destination": str(output / "prepared"), "task_id": request["task"]["id"],
        "service": evaluation["service"], "cases": [case],
        "tester": environments.tester_binding(request.get("envs"), evaluation["tester"]),
    }
    request_path = output / "prepare-inputs.json"
    destination = Path(preparation["destination"])
    saved_request = _cached_input(request_path)
    if destination.exists() and saved_request is not None:
        if saved_request != preparation:
            logging.getLogger(__name__).warning("OptiX 准备参数与历史记录不同，复用本轮已准备的输入")
    else:
        save(request_path, preparation)
    if not destination.exists():
        stage_inputs.prepare(preparation)
    path = output / "inputs.json"
    previous = _cached_input(path)
    parameters = (previous or {}).get("parameters")
    if parameters is None:
        parameters = discover(deployment, grant, output)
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
    if previous is None:
        save(path, inputs)
    elif previous != inputs:
        logging.getLogger(__name__).warning("OptiX 重试参数有差异，沿用已冻结的输入并补齐缺项")
        restored = {**inputs, **previous, "parameters": parameters}
        if restored != previous:
            save(path, restored)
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
