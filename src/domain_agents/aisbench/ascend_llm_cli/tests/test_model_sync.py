import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from domain_agents.common.artifact_transfer.contract import TransferError
from domain_agents.common.artifact_transfer.manifest import build_manifest, manifest_summary
from deploy_eval_v2.model_sync import derive_spec, run, verify_ready
from deploy_eval_v2.protocol import ProtocolError
from deploy_eval_v2.top_input import validate


def _stat_digest(root):
    items = []
    for directory, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        for name in filenames:
            path = Path(directory) / name
            rel = path.relative_to(root).as_posix()
            info = path.stat()
            items.append([rel, info.st_size, info.st_mtime_ns])
    return hashlib.sha256(json.dumps(sorted(items), separators=(',', ':')).encode()).hexdigest()


class FakeRemote:
    def __init__(self):
        self.markers = {}

    def probe(self, path):
        root = Path(path)
        if not root.exists():
            return {'state': 'ABSENT'}
        if root.is_symlink() or not root.is_dir():
            return {'state': 'CONFLICT', 'reason': 'not-dir'}
        if not any(root.iterdir()):
            return {'state': 'EMPTY'}
        try:
            manifest = build_manifest(root)
        except TransferError:
            return {'state': 'CONFLICT', 'reason': 'symlink'}
        info = manifest_summary(manifest)
        return {'state': 'EXISTS', **info, 'stat_sha256': _stat_digest(root)}

    def stat(self, path):
        root = Path(path)
        if not root.exists():
            return {'state': 'ABSENT'}
        if root.is_symlink() or not root.is_dir():
            return {'state': 'CONFLICT'}
        if not any(root.iterdir()):
            return {'state': 'EMPTY'}
        return {'state': 'EXISTS', 'stat_sha256': _stat_digest(root)}

    def mkdir(self, path):
        Path(path).mkdir(parents=True)

    def rename(self, staging, target):
        if Path(target).exists():
            raise TransferError('REMOTE_EXISTS')
        os.rename(staging, target)

    def remove(self, path):
        if Path(path).exists():
            shutil.rmtree(path)

    def read_marker(self, path):
        if Path(path).exists():
            return {'marker': json.loads(Path(path).read_text(encoding='utf-8'))}
        return {'marker': None}

    def write_marker(self, path, value):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(value, sort_keys=True), encoding='utf-8')

    def disk_free(self, path):
        return 1 << 40

    def has_tar(self):
        return True

    def stream_tar(self, source, staging, timeout=3600, cancelled=None):
        shutil.copytree(source, staging, dirs_exist_ok=True)
        return sum(path.stat().st_size for path in Path(source).rglob('*') if path.is_file())


def _plan():
    return {
        'task_id': 't', 'intent': 'deploy',
        'deployment': {
            'id': 't', 'topology': 'pd',
            'model': {'id': 'm'},
            'runtime': {'mode': 'existing_container'},
            'model_sync': {'mode': 'auto'},
            'instances': [
                {'id': 'prefill', 'role': 'prefill', 'placement': {'node': 'n1', 'devices': [0]}},
                {'id': 'decode', 'role': 'decode', 'placement': {'node': 'n2', 'devices': [0]}},
            ],
        },
    }


def _bindings(source, target, guard):
    return {'nodes': {
        'n1': {'host': 'n1', 'container': {'id': 'a' * 64, 'self': True},
               'model_paths': {'m': str(source)}, 'guard_root': str(guard), 'python': '/python'},
        'n2': {'host': 'n2', 'container': {'id': 'b' * 64},
               'model_paths': {'m': str(target)}, 'guard_root': str(guard), 'python': '/python'},
    }}


def _spec(source, target, guard):
    return {
        'task_id': 't', 'model_id': 'm',
        'source': {'node': 'n1', 'path': str(source), 'binding': {}},
        'target': {'node': 'n2', 'path': str(target), 'binding': {'guard_root': str(guard)}},
    }


class SpecTests(unittest.TestCase):
    def test_derive_spec_off(self):
        plan = _plan()
        plan['deployment']['model_sync'] = {'mode': 'off'}
        self.assertIsNone(derive_spec(plan, _bindings('/a', '/b', '/g')))

    def test_derive_spec_requires_self_and_target(self):
        plan = _plan()
        bindings = _bindings('/a', '/b', '/g')
        spec = derive_spec(plan, bindings)
        self.assertEqual(spec['source']['node'], 'n1')
        self.assertEqual(spec['target']['node'], 'n2')
        bindings['nodes']['n1']['container'].pop('self')
        with self.assertRaises(ProtocolError):
            derive_spec(plan, bindings)

    def test_derive_spec_ignores_non_pd_topologies(self):
        plan = _plan()
        plan['deployment']['topology'] = 'colocated'
        self.assertIsNone(derive_spec(plan, _bindings('/a', '/b', '/g')))

    def test_derive_spec_supports_dual_host_colocated(self):
        plan = _plan()
        plan['deployment']['topology'] = 'colocated'
        plan['deployment']['instances'] = [{
            'id': 'mixed', 'role': 'mixed',
            'placement': {'nodes': [{'node': 'n1', 'devices': [0]},
                                    {'node': 'n2', 'devices': [0]}]},
        }]
        spec = derive_spec(plan, _bindings('/a', '/b', '/g'))
        self.assertEqual((spec['source']['node'], spec['target']['node']), ('n1', 'n2'))
        self.assertEqual((spec['source']['path'], spec['target']['path']), ('/a', '/b'))

    def test_derive_spec_ignores_owned_runtime(self):
        plan = _plan()
        plan['deployment']['runtime'] = {'mode': 'owned_container'}
        self.assertIsNone(derive_spec(plan, _bindings('/a', '/b', '/g')))

    def test_derive_spec_ignores_single_host_pd(self):
        plan = _plan()
        plan['deployment']['instances'] = plan['deployment']['instances'][:1]
        self.assertIsNone(derive_spec(plan, _bindings('/a', '/b', '/g')))


class SyncRunTests(unittest.TestCase):
    def _run(self, source, target, guard, mode, remote):
        plan, bindings = _plan(), _bindings(source, target, guard)
        request = {'task_ref': 't', 'input_directory': '/frozen',
                   'bundle_sha256': 'a' * 64, 'runtime_sha256': 'b' * 64, 'mode': mode}
        with patch('deploy_eval_v2.model_sync.derive_spec', return_value=_spec(source, target, guard)), \
             patch('deploy_eval_v2.publication_cli.task_binding',
                   return_value={'task_root': str(Path(guard).parent / 'task')}), \
             patch('deploy_eval_v2.compiler.verify_frozen',
                   return_value={'plan.json': plan, 'bindings.json': bindings}):
            return run(request, {}, remote_factory=lambda binding: remote)

    def test_check_absent_does_not_write(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target, guard = Path(folder) / 'src', Path(folder) / 'dst', Path(folder) / 'guard'
            source.mkdir(); (source / 'config.json').write_text('{}', encoding='utf-8')
            response = self._run(source, target, guard, 'check', FakeRemote())
            self.assertEqual(response['model_sync']['status'], 'CHECKED')
            self.assertFalse(target.exists())

    def test_sync_absent_copies_and_marks(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target, guard = Path(folder) / 'src', Path(folder) / 'dst', Path(folder) / 'guard'
            source.mkdir(); (source / 'config.json').write_text('{}', encoding='utf-8')
            remote = FakeRemote()
            response = self._run(source, target, guard, 'sync', remote)
            self.assertEqual(response['model_sync']['status'], 'COPIED')
            self.assertTrue((target / 'config.json').is_file())
            response = self._run(source, target, guard, 'sync', remote)
            self.assertEqual(response['model_sync']['status'], 'SKIPPED')

    def test_sync_conflict_never_overwrites(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target, guard = Path(folder) / 'src', Path(folder) / 'dst', Path(folder) / 'guard'
            source.mkdir(); (source / 'config.json').write_text('{}', encoding='utf-8')
            target.mkdir(); (target / 'config.json').write_text('{"old":true}', encoding='utf-8')
            before = (target / 'config.json').read_text(encoding='utf-8')
            with self.assertRaises(ProtocolError) as caught:
                self._run(source, target, guard, 'sync', FakeRemote())
            self.assertIn('MODEL_SYNC_DEST_CONFLICT', str(caught.exception))
            self.assertEqual((target / 'config.json').read_text(encoding='utf-8'), before)
            evidence = list((Path(guard).parent / 'task' / 'evidence' / 'model-sync').glob('*.json'))
            self.assertEqual(len(evidence), 1)
            value = json.loads(evidence[0].read_text(encoding='utf-8'))
            self.assertEqual(value['status'], 'FAILED')
            self.assertEqual(value['error_code'], 'MODEL_SYNC_DEST_CONFLICT')
            self.assertEqual(value['targets'][0]['state'], 'CONFLICT')

    def test_verify_ready_requires_marker_and_stat(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target, guard = Path(folder) / 'src', Path(folder) / 'dst', Path(folder) / 'guard'
            source.mkdir(); (source / 'config.json').write_text('{}', encoding='utf-8')
            remote = FakeRemote()
            self._run(source, target, guard, 'sync', remote)
            plan, bindings = _plan(), _bindings(source, target, guard)
            with patch('deploy_eval_v2.model_sync.derive_spec', return_value=_spec(source, target, guard)):
                self.assertEqual(verify_ready(plan, bindings, remote_factory=lambda binding: remote)['status'],
                                 'READY')
                (target / 'config.json').write_text('{"changed":true}', encoding='utf-8')
                with self.assertRaises(ProtocolError):
                    verify_ready(plan, bindings, remote_factory=lambda binding: remote)


class TopInputValidationTests(unittest.TestCase):
    def _example(self):
        path = (Path(__file__).parents[2] / 'skills/ascend-llm-router/references/examples/'
                'pd-dual-host-existing-deploy-only.json')
        return json.loads(path.read_text(encoding='utf-8'))

    def _codes(self, value):
        return {item['code'] for item in validate(value)['issues']
                if item['code'].startswith('MODEL_SYNC')}

    def test_auto_model_sync_is_accepted(self):
        value = self._example()
        value['deployment']['model_sync'] = {'mode': 'auto'}
        self.assertEqual(self._codes(value), set())

    def test_off_model_sync_is_accepted(self):
        value = self._example()
        value['deployment']['model_sync'] = {'mode': 'off'}
        self.assertEqual(self._codes(value), set())

    def test_legacy_fields_are_rejected(self):
        value = self._example()
        value['deployment']['model_sync'] = {'enabled': True, 'verify': 'sha256'}
        self.assertIn('MODEL_SYNC_SHAPE', self._codes(value))

    def test_unknown_mode_is_rejected(self):
        value = self._example()
        value['deployment']['model_sync'] = {'mode': 'banana'}
        self.assertIn('MODEL_SYNC_MODE', self._codes(value))

    def test_non_dual_host_shapes_ignore_the_field(self):
        value = self._example()
        value['deployment']['topology'] = 'colocated'
        value['deployment']['model_sync'] = {'mode': 'auto'}
        self.assertEqual(self._codes(value), set())


if __name__ == '__main__':
    unittest.main()
