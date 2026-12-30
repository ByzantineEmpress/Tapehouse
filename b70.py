"""Tapehouse SSH worker for OpenVINO and CPU restoration."""

import contextlib
import hashlib
import json
import re
import struct
import subprocess as sp  # nosemgrep: gitlab.bandit.B404
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

import engine

ROOT = engine.APP_DIR
CONFIG_FILE = engine.DATA_DIR / "tapehouse.local.json"
REMOTE = ".local/share/tapehouse"


def tools_dir():
    return engine.TOOLS if engine.is_frozen() else ROOT / "tools"


def local_config():
    """Read optional machine-specific settings without requiring them on the VM."""
    if not CONFIG_FILE.exists():
        return {}
    settings = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise TypeError(f"{CONFIG_FILE.name} must contain a JSON object.")
    return settings


try:
    CONFIG = local_config()
except (OSError, ValueError, TypeError) as exc:
    CONFIG = {}
    CONFIG_ERROR = f"Cannot read {CONFIG_FILE.name}. {exc}"
else:
    CONFIG_ERROR = ""
HOST = CONFIG.get("ssh_host", CONFIG.get("b70_host", ""))
VISION_PORT = CONFIG.get("vision_port", 8080)


def require_host():
    if CONFIG_ERROR:
        raise ValueError(CONFIG_ERROR)
    if not HOST:
        raise RuntimeError(
            "SSH worker is not configured. Copy tapehouse.local.example.json to "
            "tapehouse.local.json and set ssh_host."
        )
    if not isinstance(HOST, str) or not re.fullmatch(
        r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*@)?[A-Za-z0-9_][A-Za-z0-9_.-]*", HOST
    ):
        raise ValueError(
            "ssh_host (formerly b70_host) must be an SSH host or user@host without spaces or options."
        )
    return HOST


def vision_port():
    if (
        isinstance(VISION_PORT, bool)
        or not isinstance(VISION_PORT, int)
        or not 1 <= VISION_PORT <= 65535
    ):
        raise ValueError("vision_port must be a number from 1 to 65535.")
    return VISION_PORT


SSH = [
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "ConnectTimeout=8",
    "-o",
    "ServerAliveInterval=10",
    "-o",
    "ServerAliveCountMax=3",
]
FILES = ("b70.py", "engine.py", "restoration.py")


def version():
    code = hashlib.sha256()
    for name in FILES:
        code.update((ROOT / name).read_bytes())
    return code.hexdigest()


def install():
    """Install in the VM user's home directory without changing system packages."""
    host = require_host()
    sp.run(
        [
            "ssh",
            *SSH,
            host,
            (
                f"umask 077 && mkdir -p {REMOTE}/tools && cd {REMOTE} && "
                + "uv venv --allow-existing --python 3.12 venv && "
                + "uv pip install --python venv/bin/python --no-cache "
                + "openvino==2026.5.1 numpy==2.5.5 scipy==1.18.1 opencv-python-headless==5.1.0.95"
            ),
        ],
        check=True,
    )
    for subdir, files in [("tools/", list(tools_dir().glob("*-fp16.onnx"))), ("", FILES)]:
        if files:
            sp.run(["scp", *SSH, *files, f"{host}:{REMOTE}/{subdir}"], cwd=ROOT, check=True)


def send(stream, obj):
    stream.write(json.dumps(obj, allow_nan=False).encode("ascii") + b"\n")
    stream.flush()


def receive(stream):
    line = stream.readline(4 * 1024 * 1024)
    if not line.endswith(b"\n"):
        raise EOFError("SSH connection closed before the job finished.")
    return json.loads(line)


def accept_segment(stream, msg, work_dir, state, save_state, params):
    from restoration import probe_video_packets

    start = state["completed_frames"]
    count, size = msg["frames"], msg["bytes"]
    shifts = msg["shifts"]
    if not (
        msg["start"] == start
        and 0 < count <= min(params["chunk_frames"], params["total"] - start)
        and 0 < size <= 128 * 1024 * 1024
        and len(shifts) == 2
        and all(isinstance(x, int) for x in shifts)
    ):
        raise RuntimeError("Unexpected remote checkpoint. Previous progress is safe.")
    name = f"seg-{len(state['segments']):04}.mp4"
    tmp = work_dir / (name + ".tmp")
    try:
        with tmp.open("wb") as dest:
            while size:
                chunk = stream.read(min(size, 256 * 1024))
                if not chunk:
                    raise EOFError("SSH worker disconnected during a segment.")
                dest.write(chunk)
                size -= len(chunk)
        if probe_video_packets(tmp) != count:
            raise RuntimeError("Remote segment failed verification. Resume to retry.")
        tmp.replace(work_dir / name)
    finally:
        tmp.unlink(missing_ok=True)
    state["segments"].append({"file": name, "start_frame": start, "frames": count})
    state.update(completed_frames=start + count, chroma_shifts=shifts)
    save_state()


def send_frame(stream, raw, size, paused, compress):
    if len(raw) != size:
        stream.write(b"E")
    else:
        code = b"P" if paused else b"F"
        # Keep frames independent so a resume needs no previous decoder state.
        packed = zlib.compress(raw, 1) if compress else None
        if packed and len(packed) + 4 < size:
            stream.write(code.lower() + struct.pack("<I", len(packed)))
            stream.write(packed)
        else:
            stream.write(code)
            stream.write(raw)
    stream.flush()


def read_frame(source, size, pause):
    code = source.read(1)
    if code == b"E":
        return b""
    if code in (b"P", b"p"):
        pause.set()
    if code in (b"f", b"p"):
        header = source.read(4)
        if len(header) != 4:
            raise EOFError("Truncated frame header.")
        length = struct.unpack("<I", header)[0]
        if not 0 < length < size:
            raise ValueError("Invalid compressed frame size.")
        packed = source.read(length)
        if len(packed) != length:
            raise EOFError("Truncated compressed frame.")
        decoder = zlib.decompressobj()
        raw = decoder.decompress(packed, size + 1)
        if not decoder.eof or decoder.unused_data:
            raise ValueError("Incomplete or oversized compressed frame.")
    elif code in (b"F", b"P"):
        raw = source.read(size)
    else:
        raise EOFError("Missing frame header.")
    if len(raw) != size:
        raise EOFError("Incomplete input frame.")
    return raw


def prepare_worker(proc, bootstrap, stop, emit):
    from restoration import check

    # Send the startup check separately so even older installations can update.
    proc.stdin.write(bootstrap)
    proc.stdin.flush()
    reply = receive(proc.stdout)
    check(stop)
    if reply["type"] == "sync":
        emit({"title": "Updating SSH worker…", "detail": "Syncing restoration code", "busy": True})
        send(proc.stdin, {name: (ROOT / name).read_bytes().decode("utf-8") for name in FILES})
        reply = receive(proc.stdout)
        check(stop)
    if reply["type"] == "busy":
        raise RuntimeError("SSH worker is busy. Retry when all worker jobs finish to sync safely.")
    if reply["type"] == "error":
        raise RuntimeError("SSH worker setup failed. " + reply["message"])
    if reply["type"] != "ready":
        raise RuntimeError("Unexpected SSH worker startup response.")


def remote_video(open_frames, work_dir, state, save_state, stop, pause, emit, params):
    from restoration import check

    check(stop)
    emit({"title": "Connecting to SSH worker…", "detail": "Starting restoration", "busy": True})
    bootstrap = (ROOT / "worker_sync.py").read_bytes()
    expected = version()
    command = (
        f"cd {REMOTE} && exec venv/bin/python -u -c "
        f"'import sys; exec(sys.stdin.buffer.read({len(bootstrap)}))' {expected} {' '.join(FILES)}"
    )
    cmd = ["ssh", "-T", *SSH, require_host(), command]
    size = params["rw"] * params["rh"] * 3 // 2
    with (
        tempfile.TemporaryFile() as log,
        sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=log, creationflags=engine.HIDDEN) as proc,
    ):
        finished = threading.Event()
        last = time.monotonic()

        def guard():
            while not finished.wait(0.5):
                if stop.is_set() or time.monotonic() - last > 180:
                    proc.kill()
                    return

        watcher = threading.Thread(target=guard, daemon=True)
        watcher.start()
        try:
            prepare_worker(proc, bootstrap, stop, emit)
            last = time.monotonic()
            send(
                proc.stdin,
                {
                    "version": expected,
                    "device": CONFIG.get("openvino_device", "auto"),
                    "encoder": CONFIG.get("worker_encoder", "cpu"),
                    "params": params,
                    "state": {
                        k: state[k]
                        for k in ("segments", "completed_frames", "chroma_shifts")
                        if k in state
                    },
                },
            )
            with open_frames() as src:
                while True:
                    msg = receive(proc.stdout)
                    last = time.monotonic()
                    check(stop)
                    kind = msg["type"]
                    if kind == "frame":
                        raw = src.read(size)
                        paused = pause is not None and pause.is_set()
                        send_frame(proc.stdin, raw, size, paused, msg.get("compression") == "zlib")
                    elif kind == "progress":
                        event = msg["event"]
                        emit({**event, "title": "SSH worker  ·  " + event["title"]})
                    elif kind == "segment":
                        accept_segment(proc.stdout, msg, work_dir, state, save_state, params)
                    elif kind == "paused":
                        raise engine.PausedError("Restoration paused. Progress saved safely.")
                    elif kind == "done":
                        if proc.wait(timeout=15):
                            raise EOFError("SSH worker did not exit cleanly.")
                        return
                    elif kind == "error":
                        raise RuntimeError("SSH worker · " + msg["message"])
                    else:
                        raise RuntimeError("Unexpected SSH worker response.")
        except (EOFError, BrokenPipeError, ConnectionError) as exc:
            check(stop)
            log.seek(0)
            reason = log.read().decode(errors="replace")[-600:].strip()
            raise RuntimeError(
                f"SSH worker unavailable. {reason or exc}\nCheck the worker and resume or select This PC."
            ) from exc
        finally:
            finished.set()
            watcher.join()
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def choose_device(available, requested):
    if requested == "auto":
        requested = next((d for d in available if d.split(".")[0] == "GPU"), "CPU")
    if requested not in available:
        raise RuntimeError(f"OpenVINO device unavailable. Choose one of {', '.join(available)}.")
    return requested


def model_cache_dir():
    """Keep compiled GPU blobs private and stop adding entries on a full cache."""
    import shutil

    cache = tools_dir() / "openvino-cache"
    try:
        cache.mkdir(mode=0o700, exist_ok=True)
        if shutil.disk_usage(cache).free < 1024**3:
            return None
        if sum(p.stat().st_size for p in cache.iterdir() if p.is_file()) >= 512 * 1024**2:
            return None
    except OSError:
        return None
    return str(cache)


class IntelNetwork:
    def __init__(self, core, path, shape, device):
        model = core.read_model(str(path))
        model.reshape(list(shape))
        gpu = device.split(".")[0] == "GPU"
        self.overlap_denoise = gpu
        # Keep one request per network even for full-resolution jobs. Automatic
        # throughput tuning can allocate many copies of the activation buffers.
        options = {"PERFORMANCE_HINT": "LATENCY"} if gpu else {}
        cache = model_cache_dir() if gpu else None
        if cache:
            try:
                self.net = core.compile_model(model, device, {**options, "CACHE_DIR": cache})
                return
            except RuntimeError:
                # A read-only or incompatible compiled cache must not block restoration.
                pass
        self.net = core.compile_model(model, device, options)

    def run(self, _outputs, inputs):
        return [self.net(inputs["input"])[0]]


def worker():
    from restoration import render_video

    source, out = sys.stdin.buffer, sys.stdout.buffer
    request = receive(source)
    if request["version"] != version():
        raise RuntimeError("Worker code changed during startup. Retry when the worker is idle.")

    core = None

    def compile_net(path, shape):
        nonlocal core
        if core is None:
            import openvino as ov

            core = ov.Core()
        device = choose_device(core.available_devices, request.get("device", "auto"))
        return IntelNetwork(core, path, shape, device)

    pause = threading.Event()
    state = request["state"]
    state.setdefault("chroma_shifts", [0, 0])
    # The frame reader can request input while the processing thread sends progress.
    output_lock = threading.Lock()

    class Frames:
        def read(self, size):
            with output_lock:
                send(out, {"type": "frame", "compression": "zlib"})
            return read_frame(source, size, pause)

    def emit(event):
        with output_lock:
            send(out, {"type": "progress", "event": event})

    with tempfile.TemporaryDirectory(prefix="tapehouse-", dir="/dev/shm") as tmp:
        work = Path(tmp)

        def commit():
            seg = state["segments"][-1]
            path = work / seg["file"]
            send(
                out,
                {
                    "type": "segment",
                    "bytes": path.stat().st_size,
                    "start": seg["start_frame"],
                    "frames": seg["frames"],
                    "shifts": state["chroma_shifts"],
                },
            )
            out.write(path.read_bytes())
            out.flush()
            path.unlink()

        render_video(
            lambda: contextlib.nullcontext(Frames()),
            work,
            state,
            commit,
            threading.Event(),
            pause,
            emit,
            {},
            compile_net=compile_net,
            encoder=request.get("encoder", "cpu"),
            **request["params"],
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["install"]:
        install()
    elif sys.argv[1:] == ["worker"]:
        try:
            worker()
        except engine.PausedError:
            send(sys.stdout.buffer, {"type": "paused"})
        except Exception as error:  # noqa: BLE001 - send worker failures back to the UI
            send(sys.stdout.buffer, {"type": "error", "message": str(error)[:1200]})
        else:
            send(sys.stdout.buffer, {"type": "done"})
    else:
        raise SystemExit("Use b70.py install to deploy the SSH worker.")
