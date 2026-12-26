"""Pure bound deployment compilation. No SSH, Docker or filesystem probes."""
import copy
import json
from pathlib import Path, PurePosixPath
import re
import shlex
from jsonschema import Draft202012Validator, FormatChecker
from .deployment_model import validate_deploy_plan
from .json_io import load_json
from .mount_profiles import resolve_mounts
from .container_baseline import DEFAULT_CONTAINER, DEVICES
from .topology import compile_deployment, placement_entries
from .protocol import ProtocolError

TOKEN = re.compile(r'\{\{([A-Za-z_][A-Za-z0-9_.]*)\}\}')


def expand(value, context, shell=False):
    if isinstance(value, dict):
        return {k: expand(v, context, shell) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v, context, shell) for v in value]
    if not isinstance(value, str):
        return value
    def lookup(key):
        result = context
        try:
            for part in key.split('.'):
                result = result[part]
        except (KeyError, TypeError) as exc:
            raise ProtocolError('INVALID_INPUT: missing binding '+key) from exc
        return result
    full = TOKEN.fullmatch(value)
    if full and not shell:
        return copy.deepcopy(lookup(full[1]))
    def replace(match):
        result = lookup(match[1])
        if isinstance(result, (list, dict)):
            raise ProtocolError('INVALID_INPUT: embedded structured binding')
        return shlex.quote(str(result)) if shell else str(result)
    return TOKEN.sub(replace, value)


def compile_bound_deployment(plan, bindings):
    validate_deploy_plan(plan)
    from .model_sync import derive_spec
    derive_spec(plan, bindings)
    schema = load_json(Path(__file__).parent/'schemas/deploy-bindings.schema.json')
    error = next(Draft202012Validator(schema, format_checker=FormatChecker()).iter_errors(bindings), None)
    if error is not None:
        # Point at the exact field: a bare "schema" error forced callers to
        # reverse-engineer the nested port shape from the schema file.
        hint = ('; ports are keyed by deployment id, then instance id: '
                'nodes.<node>.deployments.<deployment-id>.ports.<instance-id>.<port-name>'
                if 'ports' in error.json_path.split('.') else '')
        raise ProtocolError('INVALID_INPUT: deployment bindings schema at '+
                            error.json_path+': '+error.message+hint)
    if bindings['task_id'] != plan['task_id']:
        raise ProtocolError('INVALID_INPUT: deployment task identity')
    deployment = copy.deepcopy(plan['deployment'])
    # served_name is the external name; when the plan omits it the model id is
    # the single name. Resolving it here keeps argv, smoke checks and review
    # digests on one value instead of letting callers invent a third name.
    if not deployment['model'].get('served_name'):
        deployment['model']['served_name'] = deployment['model']['id']
    existing = deployment['runtime'].get('mode', 'owned_container') == 'existing_container'
    selected = {}
    device_maps = {}
    contexts = {}
    def linux_path(value):
        if not value.startswith('/') or '..' in PurePosixPath(value).parts or '\\' in value or any(ord(c)<32 for c in value):
            raise ProtocolError('INVALID_INPUT: bound Linux path')
    try:
        for instance in deployment['instances']:
            launch = instance['launch']
            entries = placement_entries(instance)
            multi = len(entries) > 1
            if instance['role'] != 'proxy':
                launch['preserve_reference'] = True
                if instance['role'] in ('prefill', 'decode'):
                    # engine_id has exactly one derived value; fill it so PD
                    # compiles without demanding a field the CLI can derive.
                    launch.setdefault('engine_id', deployment['id']+'-'+instance['id'])
            for entry in entries:
                slot = entry['node']
                binding = bindings['nodes'][slot]
                node = binding['deployments'][deployment['id']]
                # Serving unit is a required, explicit fact: a missing value must not
                # fall back to PATH `python3`, which silently probes the wrong
                # environment and then reports VERIFIED. Old plans must backfill it.
                serving_python = str(binding.get('serving_python') or '').strip()
                if not serving_python or not PurePosixPath(serving_python).is_absolute():
                    raise ProtocolError(
                        'INVALID_INPUT: SERVING_PYTHON_REQUIRED: nodes.'+slot+'.serving_python '
                        '缺失或不是容器内绝对路径；含部署的绑定必须显式声明 vllm/proxy 解释器，'
                        '旧 plan 需回填该字段后重放')
                selected[slot] = node
                ports = node['ports'][instance['id']]
                if set(ports) != set(instance['ports']):
                    raise ProtocolError('INVALID_INPUT: port binding names differ')
                for value in [binding['work_dir'], serving_python,
                              *binding['model_paths'].values(), *binding.get('paths', {}).values()]:
                    linux_path(value)
                root = str(PurePosixPath(binding['work_dir'])/plan['task_id'])
                if existing:
                    if not isinstance(binding.get('container'), dict) or not binding.get('container_work_root'):
                        raise ProtocolError('INVALID_INPUT: existing container binding')
                    linux_path(binding['container_work_root'])
                    # Docker's copy grammar uses ':' as a separator.
                    if ':' in binding['container_work_root']:
                        raise ProtocolError('INVALID_INPUT: container work root')
                    container_root = str(PurePosixPath(binding['container_work_root'])/plan['task_id'])
                    if 'device_id_map' in binding['container']:
                        device_maps[slot] = binding['container']['device_id_map']
                else:
                    if 'container' in binding or 'container_work_root' in binding:
                        raise ProtocolError('INVALID_INPUT: borrowed container binding in owned mode')
                    container_root = root
                context = dict(model={'path': binding['model_paths'][deployment['model']['id']],
                                      'served_name': deployment['model']['served_name']},
                               paths=binding.get('paths', {}), network=node['network'], ports=ports,
                               task_dir=container_root, run_dir=container_root+'/logs/'+instance['id'],
                               serving={'python': serving_python})
                contexts[(instance['id'], slot)] = context
                # Multi-node launches resolve bindings per node later, inside the
                # compiled command expansion; a single shared context would leak
                # leader values onto peer nodes.
                if not multi:
                    for field in ('args', 'env', 'kv_transfer_config'):
                        if field in launch:
                            launch[field] = expand(launch[field], context)
                if (instance['role'] != 'proxy' and 'hccl' in ports
                        and 'HCCL_IF_BASE_PORT' in launch.get('env', {})
                        and '{{' not in str(launch['env']['HCCL_IF_BASE_PORT'])
                        and str(launch['env']['HCCL_IF_BASE_PORT']) != str(ports['hccl'])):
                    raise ProtocolError('INVALID_INPUT: HCCL port conflicts with binding')
        self_slots=[slot for slot,value in bindings['nodes'].items()
                    if isinstance(value.get('container'),dict) and value['container'].get('self') is True]
        if self_slots and (not existing or len(self_slots)!=1 or self_slots[0] not in selected):
            raise ProtocolError('INVALID_INPUT: self container node')
        # Different logical nodes sharing a host could hide device/port collisions.
        hosts = [bindings['nodes'][slot]['host'].split('@')[-1].lower() for slot in selected]
        if len(hosts) != len(set(hosts)):
            raise ProtocolError('INVALID_INPUT: duplicate physical host aliases; use one node identity')
        compiled = compile_deployment(deployment, selected, device_maps)
        for group in compiled['groups'].values():
            binding = bindings['nodes'][group['node']]
            group['host'] = binding['host']
            group['root'] = str(PurePosixPath(binding['work_dir'])/plan['task_id'])
            # Worker interpreter is derived from envs; serving stays explicit.
            node_python = binding.get('python')
            if node_python:
                group['python'] = node_python
            # Serving interpreters are container-image facts: keep them visible
            # per group so dependency scripts never fall back to PATH lookup.
            group['serving_python'] = binding.get('serving_python')
            if existing:
                # The borrowed container is not created or mounted. Scripts and
                # logs use its own writable root; publishable host state stays
                # under the unchanged host task root.
                group['container_root'] = str(PurePosixPath(binding['container_work_root'])/plan['task_id'])
                # Every existing node executes inside its container, reached by
                # the control side through SSH + docker exec; only the self node
                # runs locally.
                group['container'] = {key: copy.deepcopy(binding['container'][key])
                                      for key in ('id', 'image') if key in binding['container']}
                if 'device_id_map' in binding['container']:
                    group['device_id_map'] = copy.deepcopy(binding['container']['device_id_map'])
                group['mounts'] = []
                if binding['container'].get('self') is True:
                    group['self'] = True
            else:
                group['mounts'] = resolve_mounts(binding)
                model_path = binding['model_paths'][deployment['model']['id']]
                for source in (group['root'], model_path):
                    matching = [m for m in group['mounts'] if m['target'] == source]
                    if matching and (matching[0]['source'] != source or
                                     (source == group['root'] and matching[0].get('read_only'))):
                        raise ProtocolError('INVALID_INPUT: task/model mount conflicts with binding')
                    if not matching:
                        group['mounts'].append(dict(source=source, target=source, read_only=source == model_path))
                group['container'] = {**DEFAULT_CONTAINER, 'devices': list(DEVICES),
                                      **deployment['runtime']['container']}
                group['image'] = deployment['runtime']['image']
            # Derived values stay visible in the frozen package: an omitted map is
            # a decision (identity assumed), not an absence.
            declared_map = (copy.deepcopy(binding['container'].get('device_id_map'))
                            if existing else None)
            group['device_map'] = dict(
                declared=declared_map,
                basis=('declared' if declared_map else
                       'identity_assumed' if existing else 'physical'))
            for mount in group['mounts']:
                linux_path(mount['source']); linux_path(mount['target'])
            for command in group['commands']:
                context = contexts[(command['name'], group['node'])]
                command['argv'] = [json.dumps(expand(a['json'], context), ensure_ascii=False) if isinstance(a, dict)
                                   else str(expand(a, context)) for a in command['argv']]
                command['env'] = expand(command['env'], context)
                if command['role'] != 'proxy' and plan['execution']['enable_cache_reset_api']:
                    command['env']['VLLM_SERVER_DEV_MODE'] = '1'
                if any(not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key) for key in command['env']):
                    raise ProtocolError('INVALID_INPUT: environment name')
                command['bootstrap'] = expand(command['bootstrap'], context, shell=True)
        return compiled
    except (KeyError, ValueError) as exc:
        if isinstance(exc, ProtocolError):
            raise
        raise ProtocolError('INVALID_INPUT: bound deployment '+str(exc)) from exc
