import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from deploy_eval_v2 import publication_receiver
from deploy_eval_v2.compiler import freeze_inputs, review_inputs
from deploy_eval_v2.input_publication import build_input_archive
from deploy_eval_v2.publication import build_archive, install_archive, verify_runtime
from deploy_eval_v2.publication_cli import package_runtime
from deploy_eval_v2.protocol import ProtocolError
from test_deployment_compiler import borrowed_pd


class PublicationTests(unittest.TestCase):
    def test_installed_cli_includes_the_shared_engine_when_available(self):
        # Installed CLI and msagent may not share a source directory.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            package = root/'standalone'/'deploy_eval_v2'
            shutil.copytree(Path(publication_receiver.__file__).parent, package,
                            ignore=shutil.ignore_patterns('__pycache__'))
            build_archive(package, root/'runtime.zip')
            with zipfile.ZipFile(root/'runtime.zip') as archive:
                self.assertIn('deploy_eval_v2/_artifact_transfer/engine.py', archive.namelist())
            with patch('deploy_eval_v2.publication.find_spec', side_effect=ModuleNotFoundError):
                info = build_archive(package, root/'standalone.zip')
            install_archive(root/'standalone.zip', root/'runtime', info['runtime_sha256'])
            code = ("import sys; sys.modules['domain_agents'] = None; sys.path.insert(0, sys.argv[1]); "
                    "from deploy_eval_v2.model_sync import verify_ready; "
                    "assert verify_ready({'deployment': {'model_sync': {'mode': 'off'}}}, {}) "
                    "== {'status': 'DISABLED'}")
            subprocess.run([sys.executable, '-I', '-B', '-c', code, str(root/'runtime')], cwd=root, check=True)

    def test_pd_receiver_and_sync_gate_without_controller_source(self):
        plan, bindings = borrowed_pd()
        bindings['nodes']['node_b']['guard_root'] = '/guard'
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            runtime = package_runtime({'destination': str(root/'runtime.zip')})['runtime_package']
            sha = runtime['runtime_sha256']
            review = dict(schema_version='1.0', status='APPROVED', unresolved=[],
                          evidence_refs=['review.json'], inputs=review_inputs(plan, bindings, sha))
            bundle = freeze_inputs(root/'frozen', plan, bindings, review, sha)['sha256']
            inputs = build_input_archive(root/'frozen', root/'inputs.zip', bundle, sha)
            (root/'.incoming').mkdir()
            for payload in (runtime, inputs):
                Path(payload['archive']).rename(root/'.incoming'/(payload['archive_sha256']+'.zip'))
            request = dict(protocol_version='1.0', task_id=plan['task_id'],
                           runtime_archive_sha256=runtime['archive_sha256'],
                           inputs_archive_sha256=inputs['archive_sha256'],
                           runtime_sha256=sha, bundle_sha256=bundle)
            # -I ignores PYTHONPATH. Also hide editable msagent installations.
            isolated = "import sys\nsys.modules['domain_agents'] = None\n"
            receiver = Path(publication_receiver.__file__).read_text(encoding='utf-8')
            for reused in (False, True):
                result = subprocess.run([sys.executable, '-I', '-B', '-c', isolated+receiver, str(root)],
                                        cwd=root, input=json.dumps(request)+'\n', capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                response = json.loads(result.stdout)
                self.assertEqual(response['runtime']['reused'], reused)
                self.assertEqual(response['inputs']['reused'], reused)

            # A lazy import alone would defer the same failure until deploy.
            gate = """
import json, os
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path('runtime').resolve()))
from deploy_eval_v2 import model_sync
from deploy_eval_v2.protocol import ProtocolError
plan = json.loads(Path('inputs/plan.json').read_bytes())
bindings = json.loads(Path('inputs/bindings.json').read_bytes())
spec = model_sync.derive_spec(plan, bindings)
assert spec['target']['node'] == 'node_b'
assert 'deploy_eval_v2._artifact_transfer' not in sys.modules
# The deployment fixture uses Linux paths. Adapt only the simulated I/O to the test host.
for side in ('source', 'target'):
    spec[side]['path'] = os.path.abspath(side)
spec['target']['binding']['guard_root'] = os.path.abspath('guard')
class Remote:
    def read_marker(self, path):
        return {'marker': dict(task_id=plan['task_id'], model_id=spec['model_id'],
                               source_node='node_a', target_node='node_b', target_path=spec['target']['path'],
                               source_manifest_sha256='abc', stat_sha256='stat')}
    def stat(self, path):
        return {'state': 'EXISTS', 'stat_sha256': 'stat'}
with patch.object(model_sync, 'derive_spec', return_value=spec):
    result = model_sync.verify_ready(plan, bindings, remote_factory=lambda _: Remote())
    assert result['status'] == 'READY'
    with patch.object(Remote, 'read_marker', return_value={}):
        try:
            model_sync.verify_ready(plan, bindings, remote_factory=lambda _: Remote())
        except ProtocolError as error:
            assert 'MODEL_SYNC_NOT_READY' in str(error)
        else:
            raise AssertionError('missing marker was ignored')
"""
            result = subprocess.run([sys.executable, '-I', '-B', '-c', isolated+gate],
                                    cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            verify_runtime(root/'runtime', sha)

    def build(self, root):
        package = root/'source'
        package.mkdir()
        (package/'__init__.py').write_text('')
        (package/'server.py').write_text('print("fixture")')
        archive = root/'runtime.zip'
        return archive, build_archive(package, archive)

    def test_publish_reuse_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive, evidence = self.build(root)
            target = root/'published'
            self.assertFalse(install_archive(archive, target, evidence['runtime_sha256'])['reused'])
            self.assertTrue(install_archive(archive, target, evidence['runtime_sha256'])['reused'])
            (target/'deploy_eval_v2/server.py').write_text('changed')
            with self.assertRaises(ProtocolError):
                install_archive(archive, target, evidence['runtime_sha256'])
            self.assertEqual((target/'deploy_eval_v2/server.py').read_text(), 'changed')

    def test_traversal_and_unmanifested_files_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive, evidence = self.build(root)
            with zipfile.ZipFile(archive, 'a') as stream:
                stream.writestr('../escape.py', 'bad')
            with self.assertRaises(ProtocolError):
                install_archive(archive, root/'published', evidence['runtime_sha256'])
            self.assertFalse((root/'published').exists())
            self.assertFalse((root/'escape.py').exists())

    def test_changed_digest_rejects_before_publication(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive, _ = self.build(root)
            with self.assertRaises(ProtocolError):
                install_archive(archive, root/'published', '0'*64)
            self.assertFalse((root/'published').exists())
