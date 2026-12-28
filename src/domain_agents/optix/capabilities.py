"""Read the serving CLI capabilities in the same leased runtime as trial launch."""

import re

from domain_agents.common.model_service.manager import DeploymentManager, host_command, run
from domain_agents.common.model_service.plan import PlanError

_OPTION = re.compile(r"--([a-z][a-z0-9-]*)(?=[\s,=]|$)")


def parse_help(output):
    """Read option declarations; ignore descriptions, usage and unsupported multi-value arity."""
    declarations = {}
    for line in output.splitlines():
        # argparse's detailed option declarations start with indentation and an option.
        if not re.match(r"^\s+(?:--[a-z]|-[A-Za-z](?:,|\s))", line):
            continue
        heading = re.split(r"\s{2,}", line.strip(), maxsplit=1)[0]
        matches = list(_OPTION.finditer(heading))
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(heading)
            suffix = heading[match.end():end].split(", -", 1)[0].strip(" ,=")
            if "..." in suffix or " [" in suffix or suffix.startswith("["):
                continue
            declarations[match.group(1)] = "value" if suffix else "switch"
    result = {}
    for name, kind in declarations.items():
        if name.startswith("no-"):
            continue
        if kind == "switch" and declarations.get("no-" + name) == "switch":
            kind = "boolean"
        result[name] = kind
    return result


def discover(deployment, grant, workspace):
    """Probe every model service (including remote PD nodes) without starting a model."""
    bound = DeploymentManager(workspace).bind(deployment, grant)
    nodes = {node["id"]: node for node in bound["nodes"]}
    parameters = {}
    for service in bound["services"]:
        if service["role"] not in {"model", "prefill", "decode"}:
            continue
        node = nodes[service["node"]]
        env = {**node.get("env", {}), **service.get("env", {})}
        command = ["env", *[f"{name}={value}" for name, value in env.items()],
                   *service["argv"][:2], "--help=all"]
        if service.get("cwd"):
            command = ["sh", "-c", 'cd "$1" && shift && exec "$@"', "optix-help", service["cwd"], *command]
        if node.get("container"):
            command = ["docker", "exec", "-i", node["container"]["id"], *command]
        try:
            options = parse_help(run(host_command(node, command), timeout=300))
        except PlanError:
            # Older serving CLIs may expose the complete option list via ordinary help.
            command[-1] = "--help"
            options = parse_help(run(host_command(node, command), timeout=300))
        if not options:
            raise ValueError(f"No supported vLLM serve option declarations found for {service['id']}")
        parameters[service["id"]] = options
    return parameters
