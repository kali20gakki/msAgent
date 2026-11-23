"""Single-branch Git history of the explicitly owned operator source files."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath

from .context import KernelContext
from .contracts import ContractError, atomic_json, read_json, require

BRANCH = "refs/heads/kernel"
BEST = "refs/kernel/best"
PENDING = "refs/kernel/pending"


def tag(label: str) -> str:
    if not re.fullmatch(r"baseline|candidate-[0-9]{3,}", label):
        raise ContractError("expected baseline or candidate-NNN")
    return f"refs/tags/{label}"


class SourceGit:
    """Keep the Git database outside the source tree, including its index and refs."""

    def __init__(self, context: KernelContext, source_dir: str, files: list[str]):
        self.context = context
        self._index: Path | None = None
        self.repo = context.writable(context.evidence / "operator.git")
        if self.repo != context.evidence / "operator.git":
            raise ContractError("operator Git database must be inside this invocation's evidence")
        self.source = context.writable(source_dir)
        source_parts = self.source.relative_to(context.workspace).parts
        if not self.source.is_dir() or not source_parts or ".git" in {p.lower() for p in source_parts} or any(
            p.is_relative_to(self.source) for p in (context.scratch, context.evidence, context.result_path)
        ) or self.source.is_relative_to(self.repo):
            raise ContractError("operator source must be an isolated workspace directory")
        self.files = files
        if not files or any(not isinstance(name, str) for name in files) or len(set(files)) != len(files):
            raise ContractError("operator source requires a nonempty list of distinct file paths")
        paths = [self.path(name) for name in files]
        owned = set(paths)
        if len(owned) != len(files) or any(owned.intersection(p.parents) for p in paths):
            raise ContractError("operator file paths overlap")

    def path(self, name: str) -> Path:
        relative = PurePosixPath(name)
        if (not name or name == "." or str(relative) != name or "\\" in name
                or relative.is_absolute() or PureWindowsPath(name).drive
                or any(p.lower() in {"..", ".git"} for p in relative.parts)):
            raise ContractError(f"expected a relative operator file path: {name!r}")
        path = self.source / name
        if self.context.writable(path) != path or any(
            p.is_symlink() for p in (path, *path.parents) if p.is_relative_to(self.source)
        ):
            raise ContractError(f"symlink in operator source path: {name}")
        if path.exists() and not path.is_file():
            raise ContractError(f"operator source path is not a regular file: {name}")
        if path.is_file() and path.stat().st_nlink > 1:
            raise ContractError(f"hard-linked operator source: {name}; create an independent file copy before editing")
        if any(p.exists() and not p.is_dir() for p in path.parents if p.is_relative_to(self.source)):
            raise ContractError(f"operator source file has a non-directory parent: {name}")
        return path

    @classmethod
    def open(cls, context):
        config = read_json(context.writable(context.evidence / "operator.git" / "source.json"))
        return cls(context, require(config, "source_dir", str), require(config, "files", list))

    def git(self, *args: str, data: bytes | None = None, optional: bool = False) -> bytes:
        # Never inherit an outer worktree/index or execute user-defined filters/hooks.
        env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_ATTR_NOSYSTEM="1")
        if self._index is not None:
            env["GIT_INDEX_FILE"] = str(self._index)
        location = [] if args[0] == "init" else [f"--git-dir={self.repo}", f"--work-tree={self.source}"]
        command = ["git", "--literal-pathspecs", *location,
                   "-c", "user.name=MSAgent Kernel", "-c", "user.email=kernel@localhost",
                   "-c", "core.autocrlf=false", "-c", f"core.hooksPath={os.devnull}", *args]
        result = subprocess.run(command, input=data, capture_output=True, cwd=self.source, env=env)
        if optional and result.returncode == 1:
            return b""
        if result.returncode:
            raise ContractError(f"git {args[0]} failed: {result.stderr.decode(errors='replace').strip()}")
        return result.stdout

    def oid(self, ref: str, *, optional: bool = False) -> str:
        return self.git("rev-parse", "--verify", "--quiet", ref, optional=optional).decode().strip()

    @contextmanager
    def locked(self):
        # Serialize index+worktree changes. OS releases the lock if the process dies.
        with (self.repo / "operator.lock").open("a+b") as stream:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Source commits are built from scratch. A killed git-add must not
            # leave an index.lock that a subsequent attempt needs to delete.
            with tempfile.TemporaryDirectory(prefix="kernel-git-index-") as directory:
                self._index = Path(directory) / "index"
                try:
                    yield
                finally:
                    self._index = None

    def stage(self) -> list[str]:
        names = [name for name in self.files if self.path(name).is_file()]
        self.git("read-tree", "--empty")
        if names:
            self.git("add", "--force", "--", *names)
        return names

    def commit(self, tree: str, message: str, parent: str) -> str:
        args = ["-p", parent] if parent else []
        return self.git("commit-tree", tree, *args, "-m", message).decode().strip()

    def refs(self, *commands: str) -> None:
        self.git("update-ref", "--stdin", data=("\n".join(commands) + "\n").encode())

    def init(self) -> str:
        self.repo.mkdir(parents=True, exist_ok=True)
        with self.locked():
            config = {"source_dir": self.source.relative_to(self.context.workspace).as_posix(),
                      "files": self.files}
            metadata = self.repo / "source.json"
            if metadata.exists() and read_json(metadata) != config:
                raise ContractError("operator Git history already owns a different source or file set")
            if not metadata.exists():
                if any(p.name != "operator.lock" for p in self.repo.iterdir()):
                    raise ContractError("operator.git already contains unrelated files")
                atomic_json(metadata, config)
            if not (self.repo / "HEAD").exists():
                self.git("init", "--bare", "--template=", str(self.repo))
            if not self.oid("HEAD", optional=True):
                self.git("symbolic-ref", "HEAD", BRANCH)
            # Store exact bytes, even if the source tree contains .gitattributes.
            info = self.repo / "info"
            info.mkdir(exist_ok=True)
            (info / "attributes").write_text("* -text -crlf -filter -ident -working-tree-encoding\n",
                                             encoding="ascii")
            existing = self.oid(tag("baseline"), optional=True)
            if existing:
                self.stage()
                if self.oid(BRANCH) != existing or self.git("write-tree").decode().strip() != self.oid(existing + "^{tree}"):
                    raise ContractError("operator baseline already exists and differs from the current source")
                return existing
            self.stage()
            tree = self.git("write-tree").decode().strip()
            commit = self.commit(tree, "Operator baseline", "")
            self.refs(f"create {BRANCH} {commit}", f"create {tag('baseline')} {commit}", f"create {BEST} {commit}")
            return commit

    def attempt(self, label: str) -> str:
        ref = tag(label)
        if label == "baseline":
            raise ContractError("candidate label required")
        with self.locked():
            head = self.oid(BRANCH)
            existing = self.oid(ref, optional=True)
            pending = self.oid(PENDING, optional=True)
            if pending or existing:
                raise ContractError("settle the current attempt and choose an unused candidate label")
            if self.oid(head + "^{tree}") != self.oid(BEST + "^{tree}"):
                raise ContractError("restore the retained best before starting another attempt")
            self.stage()
            tree = self.git("write-tree").decode().strip()
            commit = self.commit(tree, f"Test {label}", head)
            self.refs(f"update {BRANCH} {commit} {head}", f"create {ref} {commit}", f"create {PENDING} {commit}")
            return commit

    def accept(self, label: str) -> str:
        with self.locked():
            candidate = self.oid(tag(label))
            if self.oid(PENDING, optional=True) != candidate:
                raise ContractError("decision does not match the pending candidate")
            self.stage()
            if self.git("write-tree").decode().strip() != self.oid(candidate + "^{tree}"):
                raise ContractError("candidate changed after it was recorded; reject and remeasure")
            self.refs(f"update {BEST} {candidate}", f"delete {PENDING} {candidate}",
                      f"create refs/kernel/accepted/{label} {candidate}")
            return candidate

    def restore(self, target: str, *, rejected: str | None = None, select_label: str | None = None) -> str:
        """Restore target bytes/modes via Git, appending a rollback commit to the same branch."""
        with self.locked():
            head = self.oid(BRANCH)
            pending = self.oid(PENDING, optional=True)
            if rejected is not None and (not pending or self.oid(tag(rejected)) != pending):
                raise ContractError("rejection does not match the pending candidate")
            if pending and not rejected:
                raise ContractError("settle the pending candidate before a manual restore")
            commit = self.oid(target)
            if rejected and commit != self.oid(BEST):
                raise ContractError("rejection must restore the retained best candidate")
            if select_label is not None and select_label != "baseline" and (
                self.oid(f"refs/kernel/accepted/{select_label}", optional=True) != commit
            ):
                raise ContractError("restore requires baseline or an accepted candidate")
            names = set(self.stage())
            saved = self.git("ls-tree", "-rz", "--name-only", commit).decode().split("\0")[:-1]
            if not set(saved).issubset(self.files):
                raise ContractError("Git revision contains files outside the operator allowlist")
            names.update(saved)
            if names:
                self.git("restore", "--source", commit, "--staged", "--worktree", "--", *sorted(names))
            tree = self.oid(commit + "^{tree}")
            self.stage()
            if self.git("write-tree").decode().strip() != tree:
                raise ContractError("restored source differs from the target Git tree")
            message = f"Reject {rejected}; restore {commit[:12]}" if rejected else f"Restore {commit[:12]}"
            rollback = self.commit(tree, message, head)
            commands = [f"update {BRANCH} {rollback} {head}"]
            if pending:
                commands.append(f"delete {PENDING} {pending}")
            if select_label is not None:
                commands.append(f"update {BEST} {commit}")
            self.refs(*commands)
            return rollback

    def restore_selected(self, label: str) -> str:
        """Select an earlier retained state after an outer model-loop verdict."""
        return self.restore(tag(label), select_label=label)

    def blob(self, label: str, name: str) -> bytes:
        self.path(name)
        if name not in self.files:
            raise ContractError("requested Git blob is outside the operator allowlist")
        return self.git("cat-file", "blob", f"{tag(label)}:{name}")

    def verify_delivery(self, proposals: list[tuple[bool, dict[str, str]]]) -> None:
        with self.locked():
            if self.oid(PENDING, optional=True):
                raise ContractError("operator Git history has a candidate awaiting a decision")
            self.stage()
            if self.git("write-tree").decode().strip() != self.oid(BEST + "^{tree}"):
                raise ContractError("operator worktree differs from the retained Git revision")
            best = self.oid(BEST)
            accepted = self.git("for-each-ref", "--format=%(objectname)", "refs/kernel/accepted").decode().splitlines()
            for primary, edits in proposals:
                if not edits:
                    continue
                revisions = accepted
                if primary:
                    revisions = [best] if best in accepted else []
                if not any(self.matches(revision, edits) for revision in revisions):
                    raise ContractError("delivered files do not match a retained operator Git revision")

    def matches(self, revision: str, edits: dict[str, str]) -> bool:
        for name, digest in edits.items():
            if name not in self.files:
                return False
            blob = self.oid(f"{revision}:{name}", optional=True)
            if not blob or hashlib.sha256(self.git("cat-file", "blob", blob)).hexdigest() != digest:
                return False
        return True
