import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from deploy_eval_v2.cli import main
from deploy_eval_v2.protocol import ProtocolError, envelope


class Output:
    def __init__(self):
        self.buffer = io.BytesIO()


class CLITests(unittest.TestCase):
    def invoke(self, args, effect=None, response=None, request=None):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder)/'control.json'
            config.write_text(json.dumps({'tasks': {'t': {'host': 'example.invalid', 'root': '/work/t', 'allowed_root': '/work', 'task_root': '/tmp/delivery/t', 'python': '/usr/bin/python3'}}}), encoding='utf-8')
            command = ['--config', str(config)] + args
            if request is not None:
                request_path = Path(folder)/'request.json'
                request_path.write_text(json.dumps(request), encoding='utf-8')
                command += ['--request', str(request_path)]
            output = Output()
            with patch('deploy_eval_v2.cli.sys.stdout', output), patch('deploy_eval_v2.cli.exchange', side_effect=effect, return_value=response) as transport:
                code = main(command)
            raw = output.buffer.getvalue()
            self.assertLessEqual(len(raw), 8193)
            return code, json.loads(raw), transport

    def test_query_validation_precedes_ssh(self):
        for args in (['wait-event', '--task-ref', 't', '--after-seq', '-1'],
                     ['wait-event', '--task-ref', 't', '--after-seq', '0', '--wait-ms', '30001'],
                     ['read-result', '--task-ref', 't', '--artifact-ref', '../secret']):
            code, result, transport = self.invoke(args)
            self.assertEqual(code, 2)
            self.assertEqual(result['error']['code'], 'INVALID_INPUT')
            transport.assert_not_called()

    def test_disconnect_preserves_cursor(self):
        code, result, _ = self.invoke(['wait-event', '--task-ref', 't', '--after-seq', '42'], effect=ProtocolError('UNKNOWN_OUTCOME'))
        self.assertEqual(code, 3)
        self.assertEqual(result['task_id'], 't')
        self.assertEqual(result['next_cursor'], 42)

    def test_remote_error_exit_code(self):
        result = envelope('t', 0, 'ERROR')
        result['error'] = {'code': 'UNKNOWN_OUTCOME', 'message': 'unknown', 'retryable': False}
        code, _, _ = self.invoke(['get-status', '--task-ref', 't'], response=result)
        self.assertEqual(code, 3)

    def test_validation_reason_is_preserved_and_bounded(self):
        reason = 'INVALID_INPUT: bound deployment Model launch/checks incomplete: p'
        code, result, _ = self.invoke(['get-status', '--task-ref', 't'], effect=ProtocolError(reason))
        self.assertEqual(code, 2)
        self.assertEqual(result['error']['message'], reason)
        _, result, _ = self.invoke(['get-status', '--task-ref', 't'], effect=ProtocolError('INVALID_INPUT: '+'x'*20000))
        self.assertLessEqual(len(result['error']['message']), 1000)

    def test_wait_timeout_is_successful_observation(self):
        code, result, _ = self.invoke(['wait-event', '--task-ref', 't', '--after-seq', '3'], response=envelope('t', 3, 'WAIT_TIMEOUT'))
        self.assertEqual(code, 0)
        self.assertEqual(result['next_cursor'], 3)

    def test_task_handoff_and_unified_log_are_readable_through_cli(self):
        for artifact in ('task.jsonl','service.json'):
            code,result,transport=self.invoke(['read-result','--task-ref','t','--artifact-ref',artifact],response=envelope('t',0))
            self.assertEqual(code,0)
            self.assertEqual(transport.call_args.args[1]['artifact_ref'],artifact)

    def deploy_request(self):
        return {'task_ref': 't', 'plan_ref': 'p', 'request_id': 'deploy-001',
                'expected_version': 0, 'wait_ms': 30000}

    def test_deploy_wait_terminal_polls_until_ready(self):
        running = envelope('t', 1, 'RUNNING')
        timeout = envelope('t', 2, 'WAIT_TIMEOUT')
        ready = envelope('t', 3)
        ready['events'] = [{'type': 'deployment.ready', 'seq': 3,
                            'time': '2026-12-07T10:42:11Z'}]
        code, result, transport = self.invoke(
            ['deploy', '--wait-terminal', '--terminal-timeout', '30'],
            effect=[running, timeout, ready], request=self.deploy_request())
        self.assertEqual(code, 0)
        self.assertEqual(result['events'][0]['type'], 'deployment.ready')
        self.assertEqual(transport.call_count, 3)
        self.assertEqual(transport.call_args.args[1]['kind'], 'wait-event')
        self.assertEqual(transport.call_args.args[1]['after_seq'], 2)

    def test_deploy_without_wait_terminal_keeps_single_observation(self):
        running = envelope('t', 1, 'RUNNING')
        code, result, transport = self.invoke(
            ['deploy'], effect=[running], request=self.deploy_request())
        self.assertEqual(code, 0)
        self.assertEqual(result['status'], 'RUNNING')
        self.assertEqual(transport.call_count, 1)

    def test_deploy_wait_terminal_returns_failure_boundary(self):
        running = envelope('t', 1, 'RUNNING')
        failed = envelope('t', 2)
        failed['events'] = [{'type': 'operation.failed', 'seq': 2,
                             'data': {'error_code': 'DEPLOYMENT_FAILED'}}]
        code, result, transport = self.invoke(
            ['deploy', '--wait-terminal'], effect=[running, failed], request=self.deploy_request())
        self.assertEqual(code, 4)
        self.assertEqual(result['events'][0]['type'], 'operation.failed')
        self.assertEqual(transport.call_count, 2)

    def test_deploy_wait_terminal_timeout_is_explicit(self):
        with patch('deploy_eval_v2.cli.time.monotonic', side_effect=[0, 0, 2]):
            code, result, transport = self.invoke(
                ['deploy', '--wait-terminal', '--terminal-timeout', '1'],
                effect=lambda *args, **kwargs: envelope('t', 1, 'RUNNING'), request=self.deploy_request())
        self.assertEqual(code, 2)
        self.assertEqual(result['error']['code'], 'TERMINAL_TIMEOUT')
        self.assertEqual(transport.call_count, 2)
