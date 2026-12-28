import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from domain_agents.common.artifact_transfer import TransferError, execute, load_plan
from domain_agents.common.artifact_transfer.contract import digest
from domain_agents.common.artifact_transfer.manifest import build_manifest, manifest_summary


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


class ManifestTests(unittest.TestCase):
    def test_manifest_is_deterministic(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'config.json').write_text('{"a":1}', encoding='utf-8')
            (root / 'sub').mkdir()
            (root / 'sub' / 'w.bin').write_bytes(b'weights')
            first = build_manifest(root)
            second = build_manifest(root)
            self.assertEqual(first, second)
            self.assertEqual(set(first['files']), {'config.json', 'sub/w.bin'})
            info = manifest_summary(first)
            self.assertEqual(info['file_count'], 2)
            self.assertEqual(info['total_bytes'], 7 + 7)

    def test_empty_and_missing_sources_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(TransferError):
                build_manifest(Path(folder))
            with self.assertRaises(TransferError):
                build_manifest(Path(folder) / 'missing')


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


def _plan(source, target, guard, mode, *, namespace='artifact-transfer'):
    return {
        'schema_version': 'artifact-transfer/1',
        'transfer_id': 't:m',
        'artifact_id': 'm',
        'mode': mode,
        'source': {'node': 'n1', 'path': str(source), 'transport': 'local'},
        'target': {'node': 'n2', 'path': str(target), 'guard_root': str(guard),
                   'transport': 'ssh', 'host': 'peer', 'container': {'id': 'b' * 64},
                   'python': '/python'},
        'marker_namespace': namespace,
        'marker_meta': {'task_id': 't', 'model_id': 'm', 'source_node': 'n1',
                        'target_node': 'n2', 'target_path': str(target)},
        'limits': {'timeout_s': 60},
    }


class TransferEngineTests(unittest.TestCase):
    def _run(self, mode, source, target, guard, remote):
        return execute(_plan(source, target, guard, mode), remote_factory=lambda binding: remote)

    def test_check_absent_does_not_write(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target, guard = Path(folder) / 'src', Path(folder) / 'dst', Path(folder) / 'guard'
            source.mkdir()
            (source / 'config.json').write_text('{}', encoding='utf-8')
            receipt = self._run('check', source, target, guard, FakeRemote())
            self.assertEqual(receipt['status'], 'CHECKED')
            self.assertEqual(receipt['target']['state'], 'ABSENT')
            self.assertFalse(target.exists())

    def test_sync_copies_then_skips(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target, guard = Path(folder) / 'src', Path(folder) / 'dst', Path(folder) / 'guard'
            source.mkdir()
            (source / 'config.json').write_text('{}', encoding='utf-8')
            remote = FakeRemote()
            receipt = self._run('sync', source, target, guard, remote)
            self.assertEqual(receipt['status'], 'COPIED')
            self.assertEqual(receipt['target']['state'], 'COPIED')
            self.assertTrue((target / 'config.json').is_file())
            receipt = self._run('sync', source, target, guard, remote)
            self.assertEqual(receipt['status'], 'SKIPPED')

    def test_conflict_never_overwrites(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target, guard = Path(folder) / 'src', Path(folder) / 'dst', Path(folder) / 'guard'
            source.mkdir()
            (source / 'config.json').write_text('{}', encoding='utf-8')
            target.mkdir()
            (target / 'config.json').write_text('{"old":true}', encoding='utf-8')
            before = (target / 'config.json').read_text(encoding='utf-8')
            with self.assertRaises(TransferError) as caught:
                self._run('sync', source, target, guard, FakeRemote())
            self.assertEqual(caught.exception.code, 'TARGET_CONFLICT')
            self.assertEqual((target / 'config.json').read_text(encoding='utf-8'), before)

    def test_verify_requires_marker_and_stat(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target, guard = Path(folder) / 'src', Path(folder) / 'dst', Path(folder) / 'guard'
            source.mkdir()
            (source / 'config.json').write_text('{}', encoding='utf-8')
            remote = FakeRemote()
            self._run('sync', source, target, guard, remote)
            receipt = self._run('verify', source, target, guard, remote)
            self.assertEqual(receipt['status'], 'READY')
            (target / 'config.json').write_text('{"changed":true}', encoding='utf-8')
            with self.assertRaises(TransferError) as caught:
                self._run('verify', source, target, guard, remote)
            self.assertEqual(caught.exception.code, 'STALE')

    def test_marker_namespace_and_meta_are_stable(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target, guard = Path(folder) / 'src', Path(folder) / 'dst', Path(folder) / 'guard'
            source.mkdir()
            (source / 'config.json').write_text('{}', encoding='utf-8')
            remote = FakeRemote()
            self._run('sync', source, target, guard, remote)
            marker_path = next((guard / 'artifact-transfer').glob('*.json'))
            marker = json.loads(marker_path.read_text(encoding='utf-8'))
            self.assertEqual(marker['task_id'], 't')
            self.assertEqual(marker['target_path'], str(target))


class ContractTests(unittest.TestCase):
    def test_plan_digest_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target, guard = Path(folder) / 'src', Path(folder) / 'dst', Path(folder) / 'guard'
            source.mkdir()
            (source / 'config.json').write_text('{}', encoding='utf-8')
            plan = _plan(source, target, guard, 'check')
            path = Path(folder) / 'plan.json'
            path.write_text(json.dumps(plan), encoding='utf-8')
            self.assertEqual(load_plan(path, digest(plan))['transfer_id'], 't:m')
            with self.assertRaises(TransferError) as caught:
                load_plan(path, '0' * 64)
            self.assertEqual(caught.exception.code, 'PLAN_DIGEST_MISMATCH')

    def test_remote_source_is_unsupported(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target, guard = Path(folder) / 'src', Path(folder) / 'dst', Path(folder) / 'guard'
            source.mkdir()
            (source / 'config.json').write_text('{}', encoding='utf-8')
            plan = _plan(source, target, guard, 'check')
            plan['source']['transport'] = 'ssh'
            with self.assertRaises(TransferError) as caught:
                execute(plan)
            self.assertEqual(caught.exception.code, 'UNSUPPORTED_SOURCE_TRANSPORT')


if __name__ == '__main__':
    unittest.main()
