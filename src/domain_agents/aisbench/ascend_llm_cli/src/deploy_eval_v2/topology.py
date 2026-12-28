"""Compile deployment instances and connections using discovered node bindings.

No SSH or Docker side effects. Node-local execution retains the existing lifecycle.
"""
import copy
import re
from .device_map import validate_device_map


def placement_entries(item):
    """Normalize one instance placement to ``[{node, devices}, ...]`` in rank order.

    Single-node plans keep the legacy ``{node, devices}`` shape; multi-node
    instances declare ``{nodes: [{node, devices}, ...]}`` where array order is
    the zero-based node rank (rank 0 is the serving leader).
    """
    placement = item.get('placement') or {}
    if 'nodes' in placement:
        return [{'node': entry['node'], 'devices': list(entry['devices'])}
                for entry in placement['nodes']]
    return [{'node': placement['node'], 'devices': list(placement['devices'])}]


def leader_node(item):
    """Node slot that runs the serving endpoint for an instance."""
    return placement_entries(item)[0]['node']


def context_limit(args):
    """Read known context aliases without rewriting the authored CLI arguments."""
    keys = [key for key in ('max-model-len', 'max_model_len') if key in args]
    if len(keys) > 1:
        raise ValueError('Duplicate max-model-len/max_model_len arguments')
    value = args[keys[0]] if keys else None
    if type(value) is not int or value < 1:
        raise ValueError('Missing positive max-model-len')
    return value


def producer_identity_warnings(dep):
    """Declared IDs alone do not establish image-specific runtime identity."""
    instances = {i['id']: i for i in dep['instances']}
    seen = {}; warnings = []
    for link in dep.get('connections', {}).get('kv_transfer', []):
        producer = instances.get(link['producer'], {})
        if producer.get('role') != 'prefill':
            continue
        launch = producer['launch']
        engine_id = launch.get('kv_transfer_config', {}).get(
            'engine_id', launch.get('engine_id', dep['id']+'-'+producer['id']))
        key = (link['consumer'], str(engine_id))
        previous = seen.setdefault(key, producer['id'])
        if previous != producer['id']:
            warnings.append('UNVERIFIED '+link['connector']+' declared producer engine_id duplicate for consumer '+
                            link['consumer']+': '+previous+' and '+producer['id']+' use '+repr(engine_id)+
                            '; preserve reference IDs and verify effective identities in the selected image and runtime')
    return warnings



def node_physical_devices(dep):
    """Physical NPU IDs placed on each node; proxies claim no model devices."""
    by_node = {}
    for item in dep['instances']:
        if item['role'] != 'proxy':
            for entry in placement_entries(item):
                by_node.setdefault(entry['node'], set()).update(entry['devices'])
    return by_node


def normalize_device_maps(dep, device_maps):
    """Validate operator-confirmed maps per node; placement and claims stay physical."""
    by_node = node_physical_devices(dep)
    maps, errors = {}, []
    for node, mapping in (device_maps or {}).items():
        if node not in by_node:
            errors.append('device_id_map declared for a node without model placement: '+node)
            continue
        try:
            maps[node] = validate_device_map(mapping, by_node[node])
        except ValueError as exc:
            errors.append(str(exc)+': '+node)
    return maps, errors


def logical_devices(devices, mapping):
    return [mapping[device] for device in devices] if mapping is not None else list(devices)


def validate_deployment(dep, device_maps=None):
    errors = []
    maps, map_errors = normalize_device_maps(dep, device_maps)
    if map_errors:
        return map_errors
    instances = {i['id']: i for i in dep['instances']}
    if len(instances) != len(dep['instances']):
        errors.append('Duplicate instance ID')
    occupied = {}
    for item in instances.values():
        entries = placement_entries(item)
        for entry in entries:
            for device in entry['devices']:
                key = (entry['node'], device)
                if key in occupied:
                    errors.append('Device assigned to multiple model instances: '+str(key))
                occupied[key] = item['id']
        if item['role'] == 'proxy':
            if len(entries) != 1:
                errors.append('Proxy must stay on a single node: '+item['id'])
            for entry in entries:
                if entry['devices']:
                    errors.append('Proxy must not claim model devices')
            continue
        if any(not entry['devices'] for entry in entries):
            errors.append('Model instance requires devices on every node: '+item['id'])
        if 'proxy_program_key' in item['launch']:
            errors.append('proxy_program_key is only valid for proxy instances: '+item['id'])
        if 'args' not in item['launch'] or any(k not in item['checks'] for k in ['prefix_cache_reset','metrics']):
            errors.append('Model launch/checks incomplete: '+item['id'])
            continue
        args = item['launch']['args']
        if item['launch'].get('preserve_reference') and item['role'] in ('prefill','decode') and not item['launch'].get('engine_id'):
            errors.append('Reference-preserving PD launch requires engine_id: '+item['id'])
        dp, tp = args.get('data-parallel-size', 1), args.get('tensor-parallel-size', 1)
        pcp = args.get('prefill-context-parallel-size', 1)
        total_devices = sum(len(entry['devices']) for entry in entries)
        if any(type(v) is not int or v < 1 for v in (dp, tp, pcp)) or dp*tp*pcp != total_devices:
            errors.append('DP/TP/PCP does not match devices: '+item['id'])
        multi = len(entries) > 1
        if multi:
            if item['role'] != 'mixed':
                errors.append('Multi-node placement is only supported for mixed instances: '+item['id'])
            widths = {len(entry['devices']) for entry in entries}
            if dp != 1 or len(widths) != 1 or total_devices % len(entries):
                errors.append('Multi-node placement requires data-parallel-size 1 and equal per-node devices: '+item['id'])
        try:
            context_limit(args)
        except ValueError as exc:
            errors.append(str(exc)+': '+item['id'])
        if multi:
            # Per-node bindings differ (network/visibility), so a shared plan
            # value cannot express a confirmed selection for every node.
            node_scoped = {key for key in ('device-ids', 'ASCEND_RT_VISIBLE_DEVICES', 'ASCEND_VISIBLE_DEVICES')
                           if key in args or key in item['launch'].get('env', {})}
            if node_scoped:
                errors.append('Multi-node placement derives device selection per node; remove: '+item['id']+
                              ' ['+', '.join(sorted(node_scoped))+']')
        else:
            entry = entries[0]
            physical_visible = ','.join(map(str, entry['devices']))
            visible = ','.join(map(str, logical_devices(entry['devices'], maps.get(entry['node']))))
            selection = {'device-ids': args['device-ids']} if 'device-ids' in args else {}
            selection.update({k:v for k,v in item['launch'].get('env',{}).items()
                              if k in ('ASCEND_RT_VISIBLE_DEVICES','ASCEND_VISIBLE_DEVICES')})
            for key,value in selection.items():
                # ASCEND_VISIBLE_DEVICES is a physical container-runtime selector;
                # ASCEND_RT_VISIBLE_DEVICES and model device-ids select logical IDs.
                expected = physical_visible if key == 'ASCEND_VISIBLE_DEVICES' else visible
                if str(value) != expected:
                    errors.append('Confirmed device selection conflicts with placement: '+item['id']+'.'+key)
        generated = {'host', 'port', 'served-model-name', 'kv-transfer-config'}
        if generated.intersection(args):
            errors.append('Runtime-generated arguments cannot be duplicated: '+item['id']+
                          ' ['+', '.join(sorted(generated.intersection(args)))+']; use network.ip, ports.http, model.served_name, launch.kv_transfer_config respectively')
    endpoint = dep['endpoint']
    if endpoint['instance'] not in instances or endpoint['port'] not in instances[endpoint['instance']]['ports']:
        errors.append('Invalid deployment endpoint')
    kv = dep.get('connections', {}).get('kv_transfer', [])
    routing = dep.get('connections', {}).get('routing', [])
    if dep['topology'] == 'colocated':
        if len(instances) != 1 or next(iter(instances.values()))['role'] != 'mixed' or kv or routing:
            errors.append('Colocated deployment requires one mixed instance and no PD connections')
    else:
        prefills = {i['id'] for i in instances.values() if i['role']=='prefill'}
        decodes = {i['id'] for i in instances.values() if i['role']=='decode'}
        proxies = {i['id'] for i in instances.values() if i['role']=='proxy'}
        if not prefills or not decodes or len(proxies)!=1 or len(routing)!=1 or any(i['role']=='mixed' for i in instances.values()):
            errors.append('PD requires prefill/decode instances and one proxy routing table')
        pairs = [(x['producer'], x['consumer']) for x in kv]
        if len(set(pairs))!=len(pairs) or set(pairs)!={(p,d) for p in prefills for d in decodes}:
            errors.append('KV connections must cover every routed P/D pair exactly once')
        for link in kv:
            for key, role in [('producer', 'prefill'), ('consumer', 'decode')]:
                if instances.get(link[key], {}).get('role') != role:
                    errors.append('Invalid KV '+key)
        for link in routing:
            if instances.get(link['proxy'], {}).get('role') != 'proxy':
                errors.append('Invalid routing proxy')
            for key, role in [('prefillers', 'prefill'), ('decoders', 'decode')]:
                expected = prefills if role=='prefill' else decodes
                if len(set(link[key])) != len(link[key]) or set(link[key]) != expected:
                    errors.append('Invalid routing '+key)
        for item in instances.values():
            links = [x for x in kv if item['id'] in (x['producer'], x['consumer'])]
            signatures = set()
            for link in links:
                if link['producer'] not in prefills or link['consumer'] not in decodes:
                    continue
                signatures.add((link['connector'], *tuple(
                    instances[link[side]]['launch']['args'].get(name,1)
                    for side in ('producer','consumer')
                    for name in ('data-parallel-size','tensor-parallel-size','prefill-context-parallel-size'))))
            if len(signatures)>1:
                errors.append('Inconsistent KV parallelism or connector for '+item['id'])
        if instances.get(endpoint['instance'], {}).get('role') != 'proxy':
            errors.append('PD endpoint must reference proxy')
    return errors


def cli_args(values):
    result = []
    for name, value in values.items():
        if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', name):
            raise ValueError('Invalid CLI option: '+name)
        if isinstance(value, bool):
            result.append('--'+('' if value else 'no-')+name)
        elif isinstance(value, (dict, list)):
            result.extend(['--'+name, {'json': value}])
        else:
            result.extend(['--'+name, str(value)])
    return result


def compile_deployment(dep, nodes, device_maps=None):
    """nodes keyed by logical slot contain network, per-instance ports and paths.

    ``device_maps`` maps a node slot to its operator-confirmed physical-to-logical
    NPU map. It is only used for the container selection; placement stays physical.
    """
    errors = validate_deployment(dep, device_maps)
    if errors:
        raise ValueError('; '.join(errors))
    maps, _ = normalize_device_maps(dep, device_maps)
    instances = {i['id']: i for i in dep['instances']}
    addresses = {}
    allocated = set()
    node_ports = {}
    for item in instances.values():
        entries = placement_entries(item)
        for entry in entries:
            slot = entry['node']
            node = nodes[slot]
            ports = node['ports'][item['id']]
            for name,width in item['ports'].items():
                base=ports[name]
                if type(base) is not int or base<1 or base+width-1>65535:
                    raise ValueError('Invalid bound port: '+item['id']+'.'+name)
                for port in range(base,base+width):
                    identity=(node['network']['ip'],port)
                    if identity in allocated:
                        raise ValueError('Overlapping bound ports: '+str(identity))
                    allocated.add(identity)
            node_ports[(item['id'], slot)] = ports
        leader = entries[0]
        addresses[item['id']] = {'host': nodes[leader['node']]['network']['ip'],
                                 'ports': node_ports[(item['id'], leader['node'])]}
    def url(instance, port='http'):
        address = addresses[instance]
        return 'http://'+address['host']+':'+str(address['ports'][port])
    groups = {}
    for item in instances.values():
        entries = placement_entries(item)
        multi = len(entries) > 1
        for rank, entry in enumerate(entries):
            slot = entry['node']
            node = nodes[slot]
            ports = node_ports[(item['id'], slot)]
            key = slot+'/model'
            group = groups.setdefault(key, {'node': slot, 'container_group': 'model',
                'commands': [], 'npu_ids': [], 'ports': [], 'health_urls': [], 'model_health_urls':[], 'instances': []})
            group['instances'].append(item['id'])
            group['npu_ids'].extend(entry['devices'])
            for name, width in item['ports'].items():
                group['ports'].extend(range(ports[name], ports[name]+width))
            # Only rank 0 serves HTTP; peer ranks run headless workers.
            if rank == 0:
                group['health_urls'].append(url(item['id'])+item['checks']['health'])
                if item['role']!='proxy':
                    group['model_health_urls'].append(url(item['id'])+item['checks']['health'])
            launch = item['launch']
            env = copy.deepcopy(launch.get('env', {}))
            if item['role'] == 'proxy':
                routing = next(x for x in dep['connections']['routing'] if x['proxy'] == item['id'])
                # Listen on all interfaces while advertising node.network.ip: the
                # bound IP keeps remote peers/HCCL working, 0.0.0.0 additionally
                # serves same-container loopback probes.
                # The interpreter is a frozen serving-unit fact, not PATH lookup:
                # prefer the plan's explicit launch.python, else expand the node
                # binding's serving_python (missing values fail at compile time).
                argv = [launch.get('python') or '{{serving.python}}',
                        '{{paths.'+launch.get('proxy_program_key','proxy_program')+'}}',
                        '--host', '0.0.0.0', '--port', str(ports['http'])]
                for prefix, peers in [('prefiller', routing['prefillers']), ('decoder', routing['decoders'])]:
                    argv += ['--'+prefix+'-hosts']+[addresses[p]['host'] for p in peers]
                    argv += ['--'+prefix+'-ports']+[str(addresses[p]['ports']['http']) for p in peers]
                extras=copy.deepcopy(launch.get('args',{}))
                managed={'host','port','prefiller-hosts','prefiller-ports','decoder-hosts','decoder-ports'}
                if managed.intersection(extras):
                    raise ValueError('Proxy endpoint options belong in confirmed topology/bindings')
                argv += cli_args(extras)
            else:
                expected={'HCCL_IF_IP':node['network']['ip'], 'VLLM_HOST_IP':node['network']['ip'],
                          'GLOO_SOCKET_IFNAME':node['network']['interface'], 'TP_SOCKET_IFNAME':node['network']['interface'],
                          'HCCL_SOCKET_IFNAME':node['network']['interface']}
                if launch.get('preserve_reference'):
                    for key,value in expected.items():
                        if key in env and '{{' not in str(env[key]) and env[key]!=value:
                            raise ValueError('Confirmed environment conflicts with binding: '+item['id']+'.'+key)
                env.update(HCCL_IF_IP=node['network']['ip'], VLLM_HOST_IP=node['network']['ip'],
                           GLOO_SOCKET_IFNAME=node['network']['interface'], TP_SOCKET_IFNAME=node['network']['interface'],
                           HCCL_SOCKET_IFNAME=node['network']['interface'])
                args = copy.deepcopy(launch['args'])
                # Listen on all addresses so colocated testers can use loopback while
                # remote peers keep using node.network.ip; HCCL/VLLM_HOST_IP stay on the bound IP.
                args.update(host='0.0.0.0', port=ports['http'])
                args['served-model-name'] = dep['model'].get('served_name') or dep['model']['id']
                # A single-node reference launch keeps its confirmed env verbatim;
                # multi-node instances must receive the per-node binding env.
                if launch.get('preserve_reference') and not multi:
                    env = copy.deepcopy(launch.get('env',{}))
                node_map = maps.get(slot)
                # Preserve explicit selection mechanism and spelling. Only an absent
                # selection uses the legacy default for its launch mode.
                # ASCEND_VISIBLE_DEVICES is a physical container selector and must not
                # suppress the logical selection the declared map requires.
                has_selection = 'device-ids' in args or 'ASCEND_RT_VISIBLE_DEVICES' in env or (
                    node_map is None and 'ASCEND_VISIBLE_DEVICES' in env)
                if not has_selection:
                    visible=','.join(map(str, logical_devices(entry['devices'], node_map)))
                    if launch.get('preserve_reference'):
                        env['ASCEND_RT_VISIBLE_DEVICES']=visible
                    else:
                        args['device-ids']=visible
                if 'rpc' in ports:
                    for key,value in {'data-parallel-rpc-port':ports['rpc'],'data-parallel-address':node['network']['ip']}.items():
                        if key in args and str(args[key])!=str(value) and '{{' not in str(args[key]):
                            raise ValueError('Confirmed argument conflicts with binding: '+item['id']+'.'+key)
                    args['data-parallel-rpc-port'] = ports['rpc']
                    args['data-parallel-address'] = node['network']['ip']
                if 'hccl' in ports and (multi or not launch.get('preserve_reference')):
                    env['HCCL_IF_BASE_PORT'] = str(ports['hccl'])
                if multi:
                    # Native vLLM multi-node (mp backend): every node runs the same
                    # serve command; rank 0 is the leader, higher ranks are headless.
                    managed_args = ('nnodes', 'node-rank', 'master-addr', 'master-port', 'headless')
                    duplicated = [key for key in managed_args if key in args]
                    backend = args.get('distributed-executor-backend')
                    if duplicated or backend not in (None, 'mp'):
                        raise ValueError('Multi-node launch options belong to topology: '+item['id']+
                                         (' '+','.join(duplicated) if duplicated else ''))
                    if 'master' not in addresses[item['id']]['ports']:
                        raise ValueError('Multi-node instance requires a master port: '+item['id'])
                    args['nnodes'] = len(entries)
                    args['node-rank'] = rank
                    args['master-addr'] = addresses[item['id']]['host']
                    args['master-port'] = addresses[item['id']]['ports']['master']
                    args['distributed-executor-backend'] = 'mp'
                    if rank > 0:
                        args['headless'] = True
                if item['role'] in ['prefill', 'decode']:
                    link = next(x for x in dep['connections']['kv_transfer'] if item['id'] in [x['producer'], x['consumer']])
                    p = instances[link['producer']]['launch']['args']
                    d = instances[link['consumer']]['launch']['args']
                    args['kv-transfer-config'] = {'kv_connector': link['connector'],
                        'kv_role': 'kv_producer' if item['role'] == 'prefill' else 'kv_consumer',
                        'kv_port': str(ports['kv']), 'engine_id': launch.get('engine_id',dep['id']+'-'+item['id']),
                        # Connector-specific extra keys come from the confirmed reference
                        # launch; synthesized config stays connector-neutral.
                        'kv_connector_extra_config': {
                            'prefill': {'dp_size': p.get('data-parallel-size', 1), 'tp_size': p.get('tensor-parallel-size', 1)},
                            'decode': {'dp_size': d.get('data-parallel-size', 1), 'tp_size': d.get('tensor-parallel-size', 1)}}}
                    if 'kv_transfer_config' in launch:
                        exact=copy.deepcopy(launch['kv_transfer_config'])
                        for key in ('kv_connector','kv_role','kv_port','engine_id'):
                            expected=args['kv-transfer-config'][key]
                            if str(exact[key])!=str(expected) and '{{' not in str(exact[key]):
                                raise ValueError('Confirmed KV configuration conflicts with topology: '+item['id']+'.'+key)
                        args['kv-transfer-config']=exact
                argv = ['vllm', 'serve', '{{model.path}}']+cli_args(args)
            command = {'name': item['id'], 'role':item['role'], 'argv': argv, 'env': env,
                       'bootstrap': launch.get('bootstrap', ''),
                       'startup_health_urls': [url(peer)+instances[peer]['checks']['health'] for peer in dict.fromkeys(routing['prefillers']+routing['decoders'])] if item['role']=='proxy' else []}
            if item['role'] == 'proxy' and launch.get('imports'):
                # Declared proxy dependencies are checked with serving_python.
                command['imports'] = list(launch['imports'])
            group['commands'].append(command)
    prefill = next(i for i in instances.values() if i['role'] in ['prefill', 'mixed'])
    endpoint = dep['endpoint']
    return {'groups': groups, 'endpoint': url(endpoint['instance'], endpoint['port']),
        'endpoint_group': leader_node(instances[endpoint['instance']])+'/model',
        'reset_urls': [url(i['id'])+i['checks']['prefix_cache_reset'] for i in instances.values() if i['role'] != 'proxy'],
        'metrics_urls': [url(i['id'])+i['checks']['metrics'] for i in instances.values() if i['role'] != 'proxy'],
        'metric_instances': [{'id':i['id'],'role':i['role'],'node':leader_node(i),
            'url':url(i['id'])+i['checks']['metrics'],
            'dp':i['launch']['args'].get('data-parallel-size',1)}
            for i in instances.values() if i['role']!='proxy'],
        'prefill_url': url(prefill['id']), 'prefill_dp': prefill['launch']['args'].get('data-parallel-size', 1)}
