"""Deterministic service scripts; no process creation during compilation.

Bootstrap is reviewed user shell text. Confirmed launch environment is applied
after bootstrap, matching the baseline's device-selection guarantee. Dependency
checks deliberately do not execute bootstrap or start a model.
"""
import hashlib
import re
import shlex
from .protocol import ProtocolError


def render_service_script(command, log_path, python='python3'):
    if (not isinstance(log_path, str) or not log_path.startswith('/') or
            any(ord(c) < 32 for c in log_path)):
        raise ProtocolError('INVALID_INPUT: service log path')
    argv = list(command['argv'])
    if not argv or any(not isinstance(a, str) or '\x00' in a for a in argv):
        raise ProtocolError('INVALID_INPUT: service argv')
    if command.get('role') == 'proxy' and argv[0] == 'python3':
        argv[0] = python or 'python3'
    env = command['env']
    if any(not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*', key) for key in env):
        raise ProtocolError('INVALID_INPUT: environment name')
    # Redirection happens before any bootstrap output, including sourced scripts.
    lines = ['#!/bin/bash', 'exec >>'+shlex.quote(log_path)+' 2>&1 || exit $?',
             command['bootstrap']]
    lines.extend('export '+key+'='+shlex.quote(str(value)) for key, value in sorted(env.items()))
    lines.append('exec '+shlex.join(argv))
    return '\n'.join(lines)+'\n'


def _model_dependency_check(command):
    """Return the model dependency probe.

    The service script launches ``vllm`` through PATH.  Checking ``import vllm``
    with ``serving_python`` alone is not enough: PATH may resolve to a different
    interpreter whose ``vllm`` shebang points at the system Python.  Resolve the
    same executable the shell will run and require its shebang to be
    ``serving_python`` (the process running this probe).
    """
    executable = str((command.get('argv') or [''])[0])
    if executable.rsplit('/', 1)[-1] != 'vllm':
        return 'import torch_npu; import vllm; print(torch_npu.__file__); print(vllm.__file__)'
    return (
        'import os, shutil, sys\n'
        'from pathlib import Path\n'
        f'executable = {executable!r}\n'
        'path = executable if os.path.isabs(executable) else shutil.which(executable)\n'
        'if not path:\n'
        '    raise SystemExit("vllm executable not found: " + executable)\n'
        'with open(path, "rb") as stream:\n'
        '    first = stream.readline(256).decode("utf-8", "replace").strip()\n'
        'if not first.startswith("#!"):\n'
        '    raise SystemExit("vllm executable has no shebang: " + path)\n'
        'parts = first[2:].split()\n'
        'interpreter = parts[0] if parts else ""\n'
        'if interpreter and os.path.basename(interpreter) == "env":\n'
        '    interpreter = next((item for item in parts[1:] if not item.startswith("-")), "")\n'
        'resolved = shutil.which(interpreter) if interpreter and not os.path.isabs(interpreter) else interpreter\n'
        'if not resolved or Path(resolved).resolve() != Path(sys.executable).resolve():\n'
        '    raise SystemExit("vllm interpreter %r != serving python %r (%s)" % (resolved, sys.executable, path))\n'
        'import torch_npu\n'
        'import vllm\n'
        'print(torch_npu.__file__)\n'
        'print(vllm.__file__)\n'
    )


def render_dependency_script(command, log_path, python):
    """Render the import probe with the frozen serving interpreter.

    ``python`` is the node's ``serving_python`` (an absolute container path), so
    the probe runs inside the same environment that launches vllm / the proxy.
    A missing value is rejected at compile time; there is no PATH fallback.
    """
    env = command['env']
    python_exe = python or 'python3'
    if command['role'] == 'proxy':
        argv = command['argv']
        if len(argv) < 2:
            raise ProtocolError('INVALID_INPUT: proxy dependency argv')
        check = 'from pathlib import Path; p=Path('+repr(argv[1])+'); assert p.is_file(); p.open("rb").read(1)'
        imports = command.get('imports') or []
        if any(not re.fullmatch('[A-Za-z_][A-Za-z0-9_.]*', name) for name in imports):
            raise ProtocolError('INVALID_INPUT: proxy dependency imports')
        check += ''.join('; import '+name for name in imports)
    else:
        check = _model_dependency_check(command)
    return render_service_script(dict(argv=[python_exe, '-c', check], env=env,
                                      bootstrap='', role=command['role']), log_path)


def compile_service_scripts(compiled):
    """Return per-host scripts with hashes and explicit host/path artifact locations."""
    result = {}
    for group_id, group in compiled['groups'].items():
        # Borrowed containers execute from their own root; owned groups are
        # byte-identical to the previous contract (no extra keys).
        container_root = group.get('container_root')
        serving_python = group.get('serving_python')
        if not serving_python:
            raise ProtocolError('INVALID_INPUT: SERVING_PYTHON_REQUIRED: group '+group_id)
        scripts = []
        for command in group['commands']:
            name = command['name']
            if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', name):
                raise ProtocolError('INVALID_INPUT: instance script name')
            for purpose, renderer in [
                ('service', lambda cmd, log: render_service_script(cmd, log, python=serving_python)),
                ('dependency', lambda cmd, log: render_dependency_script(cmd, log, python=serving_python)),
            ]:
                path = group['root']+'/scripts/'+name+'.'+purpose+'.sh'
                log = (container_root or group['root'])+'/logs/'+name+'.service.log'
                content = renderer(command, log)
                script = dict(instance=name, purpose=purpose, host=group['host'], path=path,
                              log=dict(host=group['host'], path=log), content=content,
                              sha256=hashlib.sha256(content.encode('utf-8')).hexdigest())
                if container_root is not None:
                    script['container_path'] = container_root+'/scripts/'+name+'.'+purpose+'.sh'
                    script['transport_log'] = group['root']+'/logs/'+name+'.'+purpose+'.transport.log'
                scripts.append(script)
        result[group_id] = scripts
    return result
