"""Linux startup check sent over SSH, including to workers predating automatic updates."""

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path


def legacy_job_running():
    """Older clients start Python directly and don't hold the directory lock."""
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
            if len(args) >= 2 and args[-1] == b"worker" and args[-2].endswith(b"b70.py"):
                script, installed = args[-2], Path.cwd() / "b70.py"
            elif args[-1].endswith(b"title_worker.py"):
                script, installed = args[-1], Path.cwd() / "titles" / "title_worker.py"
            else:
                continue
            if (proc / "cwd").resolve(strict=True) / os.fsdecode(script) == installed:
                return True
        except (FileNotFoundError, ProcessLookupError):
            continue  # Process exited during the scan.
    return False


def matches(paths, expected):
    try:
        return hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest() == expected
    except FileNotFoundError:
        return False


def update(paths, expected, source):
    # Never write directly to an installed file, even if SSH drops mid-upload.
    payload = json.loads(source.readline(4 * 1024 * 1024))
    with tempfile.TemporaryDirectory(dir=paths[0].parent) as tmp:
        staged = [Path(tmp) / path.name for path in paths]
        for path in staged:
            data = payload[path.name].encode("utf-8")
            compile(data, path.name, "exec")
            path.write_bytes(data)
        if not matches(staged, expected):
            raise ValueError("Worker upload failed verification.")
        if legacy_job_running():
            raise BlockingIOError
        with ExitStack() as rollback:
            for new, path in zip(staged, paths):
                if path.exists():
                    if path.read_bytes() == new.read_bytes():
                        continue
                    backup = new.with_suffix(".old")
                    backup.hardlink_to(path)
                    rollback.callback(backup.replace, path)
                else:
                    rollback.callback(path.unlink, missing_ok=True)
                Path(importlib.util.cache_from_source(str(path))).unlink(missing_ok=True)
                new.replace(path)
            if not matches(paths, expected):
                raise ValueError("Installed worker failed verification.")
            rollback.pop_all()


def start(expected, paths):
    import fcntl

    # Hold a shared lock through exec and the entire job. Only an idle worker can
    # upgrade to exclusive access. Linux releases the lock even on disconnect.
    lock = os.open(".", os.O_RDONLY)
    shared = fcntl.LOCK_SH | fcntl.LOCK_NB
    fcntl.flock(lock, shared)
    if not matches(paths, expected):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if legacy_job_running():
            raise BlockingIOError
        print('{"type":"sync"}', flush=True)
        update(paths, expected, sys.stdin.buffer)
        fcntl.flock(lock, shared)
    os.set_inheritable(lock, True)
    print('{"type":"ready"}', flush=True)
    os.execv(sys.executable, [sys.executable, "-u", "b70.py", "worker"])


if __name__ == "__main__":
    try:
        start(sys.argv[1], [Path(name) for name in sys.argv[2:]])
    except BlockingIOError:
        print('{"type":"busy"}')
    except (OSError, ValueError, SyntaxError, KeyError) as exc:
        print(json.dumps({"type": "error", "message": str(exc)[:500]}))
