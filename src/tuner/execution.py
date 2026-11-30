"""Select and freeze explicit stage inputs before dispatching service or tests."""

from pathlib import Path

from domain_agents.common.model_service.inputs import bind_model
from domain_agents.common.model_service.plan import fingerprint
from tuner.state.artifacts import atomic_write_json


def freeze_recipe(run_dir, resolved, model=None):
    """Keep original baseline immutable; downstream roles read a stage snapshot."""
    effective = bind_model(resolved, model)
    if model is None:
        return effective, Path(run_dir) / "baseline" / "resolved.json"
    path = Path(run_dir) / "state" / "execution" / (fingerprint(effective) + ".json")
    if path.exists():
        import json
        if json.loads(path.read_text(encoding="utf-8")) != effective:
            raise ValueError("frozen execution recipe differs from its fingerprint")
    else:
        atomic_write_json(path, effective)
    return effective, path
