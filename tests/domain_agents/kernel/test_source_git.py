"""Real Git CLI coverage, independent of the optional kernel harness and of an NPU."""

import hashlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from domain_agents.kernel.cli import main
from domain_agents.kernel.context import KernelContext
from domain_agents.kernel.contracts import ContractError
from domain_agents.kernel.source_git import BEST, SourceGit, tag
from test_support import create_fixture


class OperatorGitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.brief, _ = create_fixture(self.root)
        self.context = KernelContext.load(self.brief, self.root)
        self.source = self.context.workspace / "source"
        self.file = self.source / "kernel.py"

    def cli(self, *args, expected=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(["--brief", str(self.brief), "--run-root", str(self.root), *args])
        self.assertEqual(code, expected, err.getvalue())
        return json.loads((out if code == 0 else err).getvalue())

    def test_one_branch_preserves_rejected_attempt_and_unrelated_dirty_tree(self):
        # Exercise the same commands available in the production role's shell.
        subprocess.run(["git", "init", "--quiet"], cwd=self.source, check=True)
        dirty_index = self.source / ".git" / "index"
        subprocess.run(["git", "add", "--", "fixture_test.py"], cwd=self.source, check=True)
        original_index = dirty_index.read_bytes()
        unrelated = self.source / "note"
        unrelated.write_bytes(b"not owned by this round")
        (self.source / ".gitattributes").write_text("* text eol=lf\n")
        added = self.source / "new op.bin"
        self.file.write_bytes(b"base\r\n")
        with patch.dict(os.environ, {"GIT_INDEX_FILE": str(dirty_index)}):
            self.cli("source-init", "--source-dir", "source", "--file", "kernel.py", "--file", added.name)
            self.file.write_bytes(b"fast\r\n")
            best = self.cli("source-attempt", "--label", "candidate-001")["commit"]
            self.cli("source-accept", "--label", "candidate-001")
            self.file.unlink()
            added.write_bytes(b"\xff\x00")
            rejected = self.cli("source-attempt", "--label", "candidate-002")["commit"]
            self.cli("source-attempt", "--label", "candidate-003", expected=2)
            self.cli("source-reject", "--label", "candidate-001", expected=2)
            rollback = self.cli("source-reject", "--label", "candidate-002")
        self.assertEqual(rollback["best_commit"], best)
        self.assertEqual(self.file.read_bytes(), b"fast\r\n")
        self.assertFalse(added.exists())
        self.assertEqual(unrelated.read_bytes(), b"not owned by this round")
        self.assertEqual(dirty_index.read_bytes(), original_index)
        history = SourceGit.open(self.context)
        self.assertEqual(history.git("branch", "--format=%(refname:short)").splitlines(), [b"kernel"])
        self.assertEqual(history.git("remote"), b"")
        self.assertEqual(history.oid("HEAD^"), rejected)
        self.assertEqual(history.oid("HEAD^^"), best)
        self.assertEqual(history.blob("candidate-002", added.name), b"\xff\x00")
        self.assertEqual(history.git("ls-tree", "-r", "--name-only", "HEAD").splitlines(), [b"kernel.py"])

    def test_no_change_and_stale_measurement(self):
        history = SourceGit(self.context, "source", ["kernel.py"])
        baseline = history.init()
        candidate = history.attempt("candidate-001")
        self.assertNotEqual(baseline, candidate)
        self.assertEqual(history.oid(tag("baseline") + "^{tree}"), history.oid(candidate + "^{tree}"))
        self.file.write_bytes(b"changed after capture")
        with self.assertRaisesRegex(ContractError, "changed"):
            history.accept("candidate-001")
        history.restore(BEST, rejected="candidate-001")
        self.assertEqual(self.file.read_bytes(), history.blob("baseline", "kernel.py"))
        with self.assertRaisesRegex(ContractError, "unused"):
            history.attempt("candidate-001")

    def test_model_rollback_reselects_earlier_accepted_source(self):
        baseline = self.cli("source-init", "--source-dir", "source", "--file", "kernel.py")["commit"]
        self.file.write_text("best from model round one", encoding="utf-8")
        first = self.cli("source-attempt", "--label", "candidate-001")["commit"]
        self.cli("source-accept", "--label", "candidate-001")

        self.file.write_text("held after operator test but failed the model test", encoding="utf-8")
        second = self.cli("source-attempt", "--label", "candidate-002")["commit"]
        self.cli("source-accept", "--label", "candidate-002")
        result = self.cli("source-restore", "--label", "candidate-001")
        history = SourceGit.open(self.context)
        self.assertEqual(result["best_commit"], first)
        self.assertEqual(history.oid("HEAD^"), second)
        self.assertEqual(self.file.read_text(encoding="utf-8"), "best from model round one")
        retained = hashlib.sha256(self.file.read_bytes()).hexdigest()
        history.verify_delivery([(True, {"kernel.py": retained})])

        self.file.write_text("failed candidate", encoding="utf-8")
        self.cli("source-attempt", "--label", "candidate-003")
        self.cli("source-restore", "--label", "baseline", expected=2)
        self.cli("source-reject", "--label", "candidate-003")
        self.cli("source-restore", "--label", "candidate-003", expected=2)
        self.assertEqual(history.oid(BEST), first)
        self.assertEqual(self.cli("source-restore", "--label", "baseline")["best_commit"], baseline)
        self.file.write_text("next candidate after model rollback", encoding="utf-8")
        self.cli("source-attempt", "--label", "candidate-004")
        self.cli("source-accept", "--label", "candidate-004")

    def test_hard_link_requires_independent_source_copy(self):
        shared = self.root / "shared-kernel.py"
        self.file.rename(shared)
        os.link(shared, self.file)
        error = self.cli("source-init", "--source-dir", "source", "--file", "kernel.py", expected=2)
        self.assertIn("hard-linked", error["error"])
        self.assertFalse((self.context.evidence / "operator.git").exists())
        self.file.unlink()
        self.file.write_bytes(shared.read_bytes())
        history = SourceGit(self.context, "source", ["kernel.py"])
        baseline = history.init()
        self.file.unlink()
        os.link(shared, self.file)
        with self.assertRaisesRegex(ContractError, "hard-linked"):
            history.attempt("candidate-001")
        self.assertEqual(history.oid("HEAD"), baseline)

    def test_stale_index_lock_and_retry_after_interrupted_rollback(self):
        history = SourceGit(self.context, "source", ["kernel.py"])
        baseline = history.init()
        original = self.file.read_bytes()
        lock = history.repo / "index.lock"
        lock.write_bytes(b"orphaned index")
        self.file.write_bytes(b"candidate")
        candidate = history.attempt("candidate-001")
        with patch.object(history, "refs", side_effect=OSError("interrupted before ref update")):
            with self.assertRaises(OSError):
                history.restore(BEST, rejected="candidate-001")
        self.assertEqual(history.oid("HEAD"), candidate)
        history.restore(BEST, rejected="candidate-001")
        self.assertEqual(history.oid("HEAD^"), candidate)
        self.assertEqual(history.oid(BEST), baseline)
        self.assertEqual(self.file.read_bytes(), original)
        self.assertEqual(lock.read_bytes(), b"orphaned index")

    def test_allowlist_rejects_git_metadata_escape_and_source_alias(self):
        for name in ("../outside", ".git/config", "d/.git/HEAD", "/tmp/external", "C:/external", "nested/../kernel.py"):
            with self.subTest(name=name), self.assertRaises(ContractError):
                SourceGit(self.context, "source", [name])
        with self.assertRaises(ContractError):
            SourceGit(self.context, str(self.root), ["kernel.py"])
        linked = self.source / "alias"
        try:
            linked.symlink_to(self.file)
        except OSError:
            return  # Symlink creation is restricted on some Windows hosts.
        with self.assertRaisesRegex(ContractError, "symlink"):
            SourceGit(self.context, "source", ["alias"])
