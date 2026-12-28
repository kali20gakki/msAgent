"""Remote file operations over local, SSH or SSH + docker exec links.

The remote script is stdlib-only and self-contained, so the peer needs no
project installation. It never deletes or overwrites a non-staging path.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import threading
import time

from .contract import TransferError

CHUNK = 65536


REMOTE_SCRIPT = r'''
import hashlib,json,os,shutil,stat,sys

def canon(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode("utf-8")

def sha_file(path):
    result=hashlib.sha256()
    with open(path,"rb") as stream:
        for block in iter(lambda: stream.read(1048576),b""):
            result.update(block)
    return result.hexdigest()

def scan(path):
    if not os.path.lexists(path):
        return {"state":"ABSENT"}
    if os.path.islink(path):
        return {"state":"CONFLICT","reason":"symlink"}
    if not os.path.isdir(path):
        return {"state":"CONFLICT","reason":"not-dir"}
    files={}
    stats=[]
    total=0
    for directory,dirnames,filenames in os.walk(path,followlinks=False):
        dirnames.sort()
        filenames.sort()
        for name in dirnames:
            if os.path.islink(os.path.join(directory,name)):
                return {"state":"CONFLICT","reason":"symlink"}
        for name in filenames:
            item=os.path.join(directory,name)
            if os.path.islink(item):
                return {"state":"CONFLICT","reason":"symlink"}
            if not os.path.isfile(item):
                return {"state":"CONFLICT","reason":"not-file"}
            rel=os.path.relpath(item,path).replace(os.sep,"/")
            info=os.stat(item)
            total+=info.st_size
            files[rel]={"size":info.st_size,"sha256":sha_file(item)}
            stats.append([rel,info.st_size,info.st_mtime_ns])
    if not files:
        return {"state":"EMPTY"}
    manifest={"schema_version":"1.0","files":files}
    return {"state":"EXISTS","manifest_sha256":hashlib.sha256(canon(manifest)).hexdigest(),
            "file_count":len(files),"total_bytes":total,
            "stat_sha256":hashlib.sha256(canon(sorted(stats))).hexdigest()}

def stat_only(path):
    if not os.path.lexists(path):
        return {"state":"ABSENT"}
    if os.path.islink(path) or not os.path.isdir(path):
        return {"state":"CONFLICT","reason":"not-dir"}
    stats=[]
    total=0
    count=0
    for directory,dirnames,filenames in os.walk(path,followlinks=False):
        dirnames.sort()
        filenames.sort()
        for name in dirnames:
            if os.path.islink(os.path.join(directory,name)):
                return {"state":"CONFLICT","reason":"symlink"}
        for name in filenames:
            item=os.path.join(directory,name)
            if os.path.islink(item):
                return {"state":"CONFLICT","reason":"symlink"}
            info=os.stat(item)
            rel=os.path.relpath(item,path).replace(os.sep,"/")
            stats.append([rel,info.st_size,info.st_mtime_ns])
            total+=info.st_size
            count+=1
    if not count:
        return {"state":"EMPTY"}
    return {"state":"EXISTS","file_count":count,"total_bytes":total,
            "stat_sha256":hashlib.sha256(canon(sorted(stats))).hexdigest()}

def fail(code,message=""):
    print(json.dumps({"error":code,"message":message}))
    raise SystemExit(0)

action=sys.argv[1] if len(sys.argv)>1 else ""
try:
    if action=="probe":
        print(json.dumps(scan(sys.argv[2])))
    elif action=="stat":
        print(json.dumps(stat_only(sys.argv[2])))
    elif action=="mkdir":
        path=sys.argv[2]
        if os.path.lexists(path):
            fail("EXISTS",path)
        os.makedirs(path)
        print(json.dumps({"ok":True}))
    elif action=="rename":
        staging,target=sys.argv[2],sys.argv[3]
        if os.path.lexists(target):
            fail("EXISTS",target)
        os.rename(staging,target)
        print(json.dumps({"ok":True}))
    elif action=="remove":
        path=sys.argv[2]
        if ".artifact-transfer-" not in os.path.basename(path):
            fail("REFUSED",path)
        if os.path.lexists(path):
            shutil.rmtree(path)
        print(json.dumps({"ok":True}))
    elif action=="marker-read":
        path=sys.argv[2]
        if not os.path.exists(path):
            print(json.dumps({"marker":None}))
        else:
            with open(path,"r",encoding="utf-8") as stream:
                print(json.dumps({"marker":json.load(stream)}))
    elif action=="marker-write":
        path=sys.argv[2]
        value=json.loads(sys.argv[3])
        os.makedirs(os.path.dirname(path),exist_ok=True)
        temporary=path+".tmp-"+str(os.getpid())
        with open(temporary,"w",encoding="utf-8") as stream:
            json.dump(value,stream,sort_keys=True,separators=(",",":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary,path)
        print(json.dumps({"ok":True}))
    elif action=="df":
        info=os.statvfs(sys.argv[2])
        print(json.dumps({"free_bytes":info.f_bavail*info.f_frsize}))
    elif action=="tar-check":
        print(json.dumps({"tar":shutil.which("tar")}))
    else:
        fail("UNKNOWN_ACTION",action)
except SystemExit:
    raise
except Exception as error:
    print(json.dumps({"error":type(error).__name__,"message":str(error)[:300]}))
'''


def ssh_argv(host, remote_argv):
    if not isinstance(host, str) or not re.fullmatch(
            r"(?:[A-Za-z0-9_.-]+@)?[A-Za-z0-9][A-Za-z0-9_.-]*", host):
        raise TransferError("INVALID_PLAN", "ssh host is invalid")
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
            host, shlex.join(remote_argv)]


def remote_argv(binding, argv):
    """Build one argv for a local, SSH or container target."""
    transport = binding.get("transport", "local")
    container = binding.get("container") or {}
    cid = container.get("id")
    if cid is not None and (not isinstance(cid, str) or not re.fullmatch("[a-f0-9]{64}", cid)):
        raise TransferError("INVALID_PLAN", "container identity is invalid")
    if transport == "local":
        if cid:
            return ["docker", "exec", "-i", cid, *argv]
        return list(argv)
    if transport != "ssh":
        raise TransferError("INVALID_PLAN", "target transport is invalid")
    host = binding.get("host")
    if cid:
        return ssh_argv(host, ["docker", "exec", "-i", cid, *argv])
    return ssh_argv(host, list(argv))


def run_remote(argv, timeout=30, limit=65536):
    """Run one bounded remote command without a protocol envelope."""
    if not isinstance(argv, list) or not argv or not 0 < timeout <= 86400:
        raise TransferError("INVALID_PLAN", "remote command is invalid")
    try:
        process = subprocess.run(argv, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise TransferError("TIMEOUT", "remote command timed out") from exc
    except OSError as exc:
        raise TransferError("REMOTE_TRANSPORT", str(exc)[:300]) from exc
    if len(process.stdout) > limit or len(process.stderr) > limit:
        raise TransferError("REMOTE_OUTPUT", "remote response is oversized")
    return process.returncode, process.stdout, process.stderr


class Remote:
    """Remote operations executed inside one target container or host."""

    def __init__(self, binding: dict):
        self.binding = binding
        transport = binding.get("transport", "local")
        if transport not in ("local", "ssh"):
            raise TransferError("INVALID_PLAN", "target transport is invalid")
        container = binding.get("container") or {}
        cid = container.get("id")
        if cid is not None and (not isinstance(cid, str) or not re.fullmatch("[a-f0-9]{64}", cid)):
            raise TransferError("INVALID_PLAN", "container identity is invalid")
        self.container = cid
        python = binding.get("python")
        if cid is not None and (not isinstance(python, str) or not python.startswith("/")):
            raise TransferError("INVALID_PLAN", "container python must be an absolute path")
        if transport == "local" and cid is None:
            import sys
            python = python or sys.executable
        if not isinstance(python, str) or not python:
            raise TransferError("INVALID_PLAN", "target python is invalid")
        self.python = python
        if transport == "ssh":
            ssh_argv(binding.get("host"), ["true"])
        self.host = binding.get("host")

    def _argv(self, *args):
        return remote_argv(self.binding,
                           [self.python, "-B", "-c", REMOTE_SCRIPT, *args])

    def _call(self, *args, timeout=60):
        try:
            code, output, error = run_remote(self._argv(*args), timeout=timeout, limit=65536)
        except TransferError:
            raise
        if code:
            message = error.decode("utf-8", "replace")[:300]
            raise TransferError("REMOTE_FAILED", message)
        try:
            value = json.loads(output.decode("utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise TransferError("REMOTE_OUTPUT", "invalid remote response") from exc
        if isinstance(value, dict) and value.get("error"):
            raise TransferError("REMOTE_" + str(value["error"]).upper(),
                                str(value.get("message") or "")[:300])
        return value

    def probe(self, path):
        return self._call("probe", path, timeout=3600)

    def stat(self, path):
        return self._call("stat", path, timeout=600)

    def mkdir(self, path):
        return self._call("mkdir", path)

    def rename(self, staging, target):
        return self._call("rename", staging, target)

    def remove(self, path):
        return self._call("remove", path)

    def read_marker(self, path):
        return self._call("marker-read", path) or {}

    def write_marker(self, path, value):
        return self._call("marker-write", path,
                          json.dumps(value, sort_keys=True, separators=(",", ":")))

    def disk_free(self, path):
        value = self._call("df", path)
        return int(value.get("free_bytes") or 0)

    def has_tar(self):
        value = self._call("tar-check")
        return bool(value.get("tar"))

    def stream_tar(self, source, staging, timeout=3600, cancelled=None):
        """Stream a local directory into the remote staging directory."""
        consumer_argv = remote_argv(self.binding,
                                    ["sh", "-c", 'exec tar -C "$1" -xf -', "sh", staging])
        try:
            producer = subprocess.Popen(["tar", "-C", str(source), "-cf", "-", "."],
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as exc:
            raise TransferError("TAR_UNAVAILABLE", "local tar is unavailable") from exc
        try:
            consumer = subprocess.Popen(consumer_argv, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as exc:
            producer.kill()
            producer.wait()
            raise TransferError("REMOTE_TRANSPORT", str(exc)[:300]) from exc
        sent = [0]
        errors = []

        def pump():
            try:
                while True:
                    if cancelled is not None and cancelled.is_set():
                        break
                    block = producer.stdout.read(CHUNK)
                    if not block:
                        break
                    consumer.stdin.write(block)
                    sent[0] += len(block)
            except (BrokenPipeError, OSError) as exc:
                errors.append(exc)
            finally:
                try:
                    consumer.stdin.close()
                except OSError:
                    pass

        def drain(pipe, target):
            try:
                while True:
                    block = pipe.read1(4096)
                    if not block:
                        break
                    target.append(block)
            except OSError:
                pass

        producer_error = []
        consumer_error = []
        threads = [
            threading.Thread(target=pump, daemon=True),
            threading.Thread(target=drain, args=(producer.stderr, producer_error), daemon=True),
            threading.Thread(target=drain, args=(consumer.stdout, []), daemon=True),
            threading.Thread(target=drain, args=(consumer.stderr, consumer_error), daemon=True),
        ]
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + timeout
        try:
            while producer.poll() is None or consumer.poll() is None:
                if cancelled is not None and cancelled.is_set():
                    raise TransferError("CANCELLED", "transfer cancelled")
                if time.monotonic() >= deadline:
                    raise TransferError("TIMEOUT", "transfer timed out")
                time.sleep(0.05)
        finally:
            for process in (producer, consumer):
                if process.poll() is None:
                    process.kill()
            for thread in threads:
                thread.join(timeout=5)
        if cancelled is not None and cancelled.is_set():
            raise TransferError("CANCELLED", "transfer cancelled")
        if errors:
            raise TransferError("TRANSFER_FAILED", str(errors[0])[:300])
        if producer.returncode not in (0, None):
            raise TransferError("TAR_UNAVAILABLE",
                                b"".join(producer_error).decode("utf-8", "replace")[:300])
        if consumer.returncode not in (0, None):
            raise TransferError("REMOTE_TAR_FAILED",
                                b"".join(consumer_error).decode("utf-8", "replace")[:300])
        return sent[0]
