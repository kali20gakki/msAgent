"""Persist native AISBench deployment inputs shared by domain dispatchers."""
from pathlib import Path

from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments
from domain_agents.common.model_service.manager import save


def persist_dispatch(folder, request, plan, bindings, *, write=save):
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
    write(folder / "deploy-plan.json", plan)
    write(folder / "deploy-bindings.json", bindings)
    write(config, {"tasks": {task_id: entry}})
    write(folder / "top_input.json", request)
    return config
