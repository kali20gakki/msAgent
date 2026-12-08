"""Control-side CLI. Remote lifecycle is never executed by this process."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import sys
import time
from . import environments
from .contracts import validate_command, validate_query, exit_code
from .protocol import ProtocolError, encode, envelope
from .ssh_transport import exchange, host_argv
from .json_io import load_json


TERMINAL_EVENTS = frozenset({
    'deployment.ready', 'evaluation.completed', 'operation.failed', 'operation.cancelled',
    'release.completed', 'release.unverified', 'runtime.recovery_required', 'task.expired'})


def _terminal_error(task, cursor, code, message):
    response = envelope(task, cursor, 'ERROR')
    response['error'] = dict(code=code, message=message, retryable=False)
    return response


def _wait_terminal(binding, task, response, timeout_seconds):
    """Poll wait-event until the side-effect operation reaches a terminal boundary."""
    root = PurePosixPath(binding['root'])
    bootstrap = ('import sys; sys.path.insert(0, ' + repr(str(root) + '/runtime') +
                 '); from deploy_eval_v2.remote_client import main; raise SystemExit(main())')
    remote = [environments.binding_python(binding, 'control'), '-B', '-c', bootstrap, '--root', str(root)]
    link = 'local' if binding.get('self') is True else 'ssh'
    if response.get('status') == 'ERROR':
        return response
    deadline = time.monotonic() + timeout_seconds
    seen = list(response.get('events') or [])
    while True:
        if any(event.get('type') in TERMINAL_EVENTS for event in seen):
            return response
        cursor = response.get('next_cursor')
        if type(cursor) is not int:
            return _terminal_error(task, 0, 'TERMINAL_CURSOR_MISSING',
                                   'operation response has no next_cursor')
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return _terminal_error(task, cursor, 'TERMINAL_TIMEOUT',
                                   'operation did not reach a terminal boundary')
        wait_ms = int(min(30000, max(1000, remaining * 1000)))
        request = {'kind': 'wait-event', 'task_id': task, 'protocol_version': '1.0',
                   'after_seq': cursor, 'wait_ms': wait_ms, 'limit': 10}
        response = exchange(host_argv(binding['host'], remote, link), request,
                            timeout=wait_ms / 1000 + 15, response_limit=8192)
        if response.get('status') == 'ERROR':
            return response
        seen.extend(response.get('events') or [])


def load(path, limit=65536):
    return load_json(path, limit)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ProtocolError('INVALID_INPUT: command arguments')


def main(argv=None):
    task = None
    request = {}
    try:
        parser = Parser()
        parser.add_argument('--version', action='version', version='deploy-eval-v2 0.1.0a17+local.devicemap1; protocol 1.0; production_executor=guarded; acceptance=local-only')
        parser.add_argument('--config', default=os.environ.get('DEPLOY_EVAL_V2_CONFIG'))
        commands = parser.add_subparsers(dest='kind', required=True)
        for name in ('deploy', 'eval', 'release', 'cancel', 'freeze-inputs', 'verify-inputs','draft-review','package-runtime','publish-task','start-task','check-ready','install-skills','socket-start','stop-runtime','prepare-inputs','export-contracts','validate-top-input','model-sync'):
            child = commands.add_parser(name)
            child.add_argument('--request', required=True)
            if name in ('deploy', 'eval'):
                child.add_argument('--wait-terminal', action='store_true')
                child.add_argument('--terminal-timeout', type=int, default=3600)
        commands.add_parser('identity')
        for name in ('get-status', 'wait-event', 'read-result', 'task-summary'):
            child = commands.add_parser(name)
            child.add_argument('--task-ref', required=True)
            if name == 'wait-event':
                child.add_argument('--after-seq', type=int, required=True)
                child.add_argument('--wait-ms', type=int, default=30000)
                child.add_argument('--limit', type=int, default=10)
            if name == 'read-result':
                child.add_argument('--artifact-ref', required=True)
                child.add_argument('--offset', type=int, default=0)
                child.add_argument('--max-bytes', type=int, default=8192)
                child.add_argument('--expected-sha256')
                locators=child.add_mutually_exclusive_group()
                locators.add_argument('--tail-bytes',type=int)
                locators.add_argument('--line-start',type=int)
                locators.add_argument('--keyword')
                child.add_argument('--line-end',type=int)
                child.add_argument('--scan-offset',type=int,default=0)
                child.add_argument('--scan-line',type=int,default=1)
        args = parser.parse_args(argv)
        if args.kind == 'identity':
            from .identity import resolve_identity
            sys.stdout.buffer.write(encode(resolve_identity())+b'\n')
            return 0
        if args.kind in ('freeze-inputs', 'verify-inputs','draft-review','package-runtime','publish-task','start-task','check-ready','install-skills','socket-start','stop-runtime','prepare-inputs','export-contracts','validate-top-input','model-sync'):
            request=load(args.request)
            if args.kind=='validate-top-input':
                from .top_input import validate
                report=validate(request)
                response=dict(report, status='OK' if report['valid'] else 'ERROR')
                if not report['valid']:
                    response['error']=dict(code='TOP_INPUT_INVALID',
                                           message='%d issue(s)'%len(report['issues']),
                                           retryable=False)
            elif args.kind=='prepare-inputs':
                from .stage_inputs import prepare
                response=prepare(request)
            elif args.kind=='model-sync':
                if not args.config:
                    raise ProtocolError('INVALID_INPUT: config required')
                from .model_sync import run as model_sync_run
                response=model_sync_run(request,load(args.config))
            elif args.kind=='export-contracts':
                from .stage_inputs import export_contracts
                response=export_contracts(request)
            elif args.kind in ('socket-start','stop-runtime'):
                from .socket_validation import start_socket,stop_runtime
                if not args.config:
                    raise ProtocolError('INVALID_INPUT: config required')
                response=(start_socket if args.kind=='socket-start' else stop_runtime)(request,load(args.config))
            elif args.kind=='install-skills':
                from .skill_bundle import install
                response=install(request)
            elif args.kind=='package-runtime':
                from .publication_cli import package_runtime
                response=package_runtime(request)
            elif args.kind in ('publish-task','start-task','check-ready'):
                from .publication_cli import publish,start_task
                from .readiness import check_ready
                if not args.config:
                    raise ProtocolError('INVALID_INPUT: config required')
                task=request.get('task_ref') if isinstance(request,dict) else None
                response={'publish-task':publish,'start-task':start_task,'check-ready':check_ready}[args.kind](request,load(args.config))
            else:
                from .compiler import local_command
                response = local_command(args.kind, request)
            if len(encode(response)) > 8192:
                raise ProtocolError('INVALID_INPUT: output reference too large')
            sys.stdout.buffer.write(encode(response)+b'\n')
            return exit_code(response)
        if not args.config:
            raise ProtocolError('INVALID_INPUT: config required')
        if getattr(args, 'wait_terminal', False) and args.terminal_timeout <= 0:
            raise ProtocolError('INVALID_INPUT: terminal timeout')
        config = load(args.config)
        if hasattr(args, 'request'):
            request = load(args.request)
            if not isinstance(request, dict) or 'task_id' in request or 'kind' in request:
                raise ProtocolError('INVALID_INPUT: request contains internal routing fields')
            task = request.pop('task_ref')
            request.update(kind=args.kind, task_id=task)
            request.setdefault('protocol_version', '1.0')
            validate_command(request)
        else:
            task = args.task_ref
            if args.kind == 'task-summary':
                from .publication_cli import task_binding
                from .task_summary import summarize
                binding = task_binding(config, task, delivery=True)
                status, status_error = None, None
                try:
                    root = PurePosixPath(binding['root'])
                    bootstrap = ('import sys; sys.path.insert(0, ' + repr(str(root) + '/runtime') +
                                 '); from deploy_eval_v2.remote_client import main; raise SystemExit(main())')
                    remote = [environments.binding_python(binding, 'control'), '-B', '-c', bootstrap, '--root', str(root)]
                    link = 'local' if binding.get('self') is True else 'ssh'
                    status = exchange(host_argv(binding['host'], remote, link),
                                      {'kind': 'get-status', 'task_id': task, 'protocol_version': '1.0'},
                                      timeout=15, response_limit=8192)
                    if not isinstance(status, dict):
                        status_error = {'code': 'UNKNOWN_OUTCOME', 'message': 'get-status unavailable'}
                        status = None
                    elif status.get('status') == 'ERROR':
                        status_error = status.get('error') or {'code': 'UNKNOWN_OUTCOME'}
                        status = None
                except (ProtocolError, ValueError, KeyError, OSError, TypeError) as exc:
                    status_error = {'code': (str(exc).split(':', 1)[0]
                                             if isinstance(exc, ProtocolError) else 'UNKNOWN_OUTCOME'),
                                    'message': (str(exc)[:300] if isinstance(exc, ProtocolError)
                                                else 'get-status unavailable')}
                response = summarize(binding, task, status=status, status_error=status_error)
                if len(encode(response)) > 8192:
                    raise ProtocolError('INVALID_INPUT: output reference too large')
                sys.stdout.buffer.write(encode(response) + b'\n')
                return exit_code(response)
            request = {k: v for k, v in vars(args).items() if k not in ('config', 'task_ref') and v is not None}
            request.update(task_id=task, protocol_version='1.0')
            validate_query(request)
        from .publication_cli import task_binding
        binding = task_binding(config,task,delivery=True)
        root = PurePosixPath(binding['root'])
        bootstrap='import sys; sys.path.insert(0, '+repr(str(root)+'/runtime')+'); from deploy_eval_v2.remote_client import main; raise SystemExit(main())'
        remote = [environments.binding_python(binding, 'control'), '-B', '-c', bootstrap, '--root', str(root)]
        link = 'local' if binding.get('self') is True else 'ssh'
        response = exchange(host_argv(binding['host'], remote, link), request,
                            timeout=request.get('wait_ms', 30000)/1000+15,
                            response_limit=request.get('max_bytes', 8192))
        if getattr(args, 'wait_terminal', False) and args.kind in ('deploy', 'eval'):
            response = _wait_terminal(binding, task, response, args.terminal_timeout)
        code = exit_code(response)
    except (ProtocolError, ValueError, KeyError, OSError, TypeError) as exc:
        error = str(exc).split(':', 1)[0] if isinstance(exc, ProtocolError) else 'INVALID_INPUT'
        # Preserve the last known observation position, never claim a new cursor.
        response = envelope(task if isinstance(task, str) and len(task) <= 64 else None,
                            request.get('after_seq', 0) if isinstance(request, dict) and type(request.get('after_seq', 0)) is int else 0, 'ERROR')
        if isinstance(request, dict):
            for field in ('request_id', 'operation_id'):
                value = request.get(field)
                if isinstance(value, str) and len(value) <= 64:
                    response[field] = value
        # Public validation reasons let callers correct business input without
        # reading implementation code. Unexpected exception text stays private.
        message = str(exc)[:1000] if isinstance(exc, ProtocolError) else error
        response['error'] = dict(code=error, message=message, retryable=False)
        code = exit_code(response)
    sys.stdout.buffer.write(encode(response)+b'\n')
    return code
