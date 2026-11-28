"""Run the verifier's candidate deployment through the AISBench CLI."""

import hashlib
import math
import time
from secrets import token_hex

from tuner.executors import aisbench_baseline as ais, post_run_deploy_plan
from tuner.resources import aisbench_release
from tuner.state.artifacts import atomic_write_json


class CandidateDeployment:
    def __init__(self, root, workspace, book):
        identity = f"{root}:{book['invocation_id']}"
        self.task = 'vd' + hashlib.sha256(identity.encode()).hexdigest()[:16]
        self.runtime = root / 'a' / self.task
        self.directory = workspace / 'aisbench-deployment'
        self.delivery = self.directory / self.task
        self.config = self.delivery / 'control.json'
        self.order = self.directory / 'deploy.json'
        self.root = root

    def _command(self, deadline, action, *args):
        return aisbench_release._cli(self.config, deadline, action, *args)

    def _request(self, deadline, action, data):
        path = self.directory / f'{action}.json'
        atomic_write_json(path, data)
        return self._command(deadline, action, '--request', str(path))

    def _status(self, deadline):
        return self._command(deadline, 'get-status', '--task-ref', self.task)

    def _prepare(self, resolved, payloads, connector, deadline):
        plan, bindings, config, assets = post_run_deploy_plan.prepare(
            self.root, resolved, payloads, connector, self.task)
        plan['execution']['startup_timeout_seconds'] = min(
            plan['execution']['startup_timeout_seconds'], max(1, math.floor(deadline - time.monotonic())))
        self.directory.mkdir(parents=True, exist_ok=True)
        config['tasks'][self.task]['task_root'] = str(self.delivery)
        atomic_write_json(self.config, config)
        # Local preparations may be retried before publishing; never reuse a partial bundle.
        preparation = self.directory / f'prepare-{token_hex(6)}'
        inputs = self._request(deadline, 'prepare-inputs', {
            'stage': 'deploy', 'destination': str(preparation / 'prepared'), 'deployment': plan, 'bindings': bindings,
        })
        archive = preparation / 'runtime.zip'
        digest = self._request(deadline, 'package-runtime', {'destination': str(archive)})['runtime_package']['runtime_sha256']
        sources = {'plan': inputs['plan'], 'bindings': inputs['bindings'], 'runtime_sha256': digest}
        review_dir = preparation / 'review'
        self._request(deadline, 'draft-review', {**sources, 'destination': str(review_dir)})
        review_path = review_dir / 'review.json'
        # Approval is scoped to the already accepted and validated delivery (load()).
        review = ais.read(review_path)
        approved = preparation / 'review-approved.json'
        atomic_write_json(approved, {**review, 'status': 'APPROVED', 'evidence_refs': [sources['plan']]})
        frozen = self._request(deadline, 'freeze-inputs', {
            **sources, 'review': str(approved), 'destination': str(preparation / 'frozen'),
        })['input_bundle']
        identity = {'task_ref': self.task, 'runtime_sha256': digest, 'bundle_sha256': frozen['sha256']}
        upload = {**identity, 'input_directory': frozen['path'], 'runtime_archive': str(archive)}
        ready = self._request(deadline, 'check-ready', upload)
        if ready.get('readiness', {}).get('status') != 'READY_FOR_HOST_PREFLIGHT':
            raise ValueError(f'AISBench candidate readiness failed: {ready.get("readiness")}')
        post_run_deploy_plan.stage_assets(assets, timeout=max(0.01, deadline - time.monotonic()))
        self._request(deadline, 'publish-task', upload)
        atomic_write_json(self.directory / 'start-task.json', {**identity, 'nonce': token_hex(32)})

    def _start_runtime(self, deadline):
        startup = self.directory / 'start-task.json'
        if not (self.runtime / '.runtime' / 'launch-identity.json').exists():
            self._command(deadline, 'start-task', '--request', str(startup))
        status = self._status(deadline)
        if status['task_state'] != 'NEW' or status.get('operation_id'):
            raise ValueError('Expected an empty AISBench candidate deployment runtime')
        atomic_write_json(self.order, {'task_ref': self.task, 'plan_ref': ais.read(startup)['bundle_sha256'],
                                       'expected_version': status['task_version'], 'request_id': 'candidate-deploy',
                                       'wait_ms': 0})

    def ready(self, resolved, payloads, connector, *, deadline_epoch, existing):
        from tuner.executors.post_run_aisbench import CLEANUP_RESERVE, SETUP_ALLOWANCE

        deadline = time.monotonic() + min(SETUP_ALLOWANCE, deadline_epoch - time.time() - CLEANUP_RESERVE)
        if not self.order.exists():
            if existing:
                raise ValueError('Original AISBench candidate deployment has no deploy request')
            if not (self.directory / 'start-task.json').exists():
                self._prepare(resolved, payloads, connector, deadline)
            self._start_runtime(deadline)
        state = self._status(deadline)
        if state['task_state'] == 'NEW' and not state.get('operation_id'):
            if existing:
                raise ValueError('Interrupted evaluation no longer has its original candidate service')
            self._command(deadline, 'deploy', '--request', str(self.order))
            state = self._status(deadline)
        while state.get('operation_id'):
            wait = max(0, min(1000, int((deadline - time.monotonic() - 0.5) * 1000)))
            self._command(deadline, 'wait-event', '--task-ref', self.task, '--after-seq', str(state['next_cursor']),
                          '--wait-ms', str(wait))
            state = self._status(deadline)
        if state['task_state'] != 'READY':
            raise ValueError(f'AISBench candidate deployment ended in {state["task_state"]}')
        service = ais.read(self.runtime / 'service.json') or {}
        if (service.get('ownership') != 'owned' or service.get('task_id') != self.task
                or service.get('service_id') != state['service_id']):
            raise ValueError('AISBench did not register the original candidate service')
        return {'session_id': service['service_id'], 'service': service, 'deadline_epoch': deadline_epoch}

    def stop(self):
        from tuner.executors.post_run_aisbench import CLEANUP_RESERVE

        stopped = self.directory / 'unused-runtime-stopped.json'
        if stopped.is_file():
            return
        if not (self.runtime / '.runtime' / 'launch-identity.json').is_file():
            if self.order.exists():
                raise ValueError('AISBench candidate runtime identity disappeared')
            return
        service = ais.read(self.runtime / 'service.json')
        if service is not None:
            aisbench_release.stop(self.runtime, service, CLEANUP_RESERVE, config=self.config)
            return
        deadline = time.monotonic() + CLEANUP_RESERVE
        status = self._status(deadline)
        if status.get('operation_id'):
            raise ValueError('AISBench candidate deployment is still active')
        if status['task_state'] != 'NEW':
            # AISBench itself reports whether failed deployment rolled back.
            from tuner.executors.post_run_aisbench import _events

            events = _events(self.runtime, self.task)
            if (status['task_state'] not in {'FAILED', 'CANCELLED'} or not events
                    or events[-1]['data'].get('cleanup_status') != 'VERIFIED'):
                raise ValueError(f'AISBench candidate cleanup is unknown: {status["task_state"]}')
        identity = ais.read(self.runtime / '.runtime' / 'launch-identity.json')
        result = self._request(deadline, 'stop-runtime', {'task_ref': self.task, 'nonce': identity['nonce']})
        if result.get('runtime_stopped') is not True:
            raise ValueError('AISBench did not stop the unused candidate runtime')
        atomic_write_json(stopped, {'task_id': self.task})
