"""Local scene analysis over Tapehouse's existing, host-verified SSH connection."""

import json
import math
import struct
import subprocess as sp  # nosemgrep: gitlab.bandit.B404
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from PySide6.QtCore import Qt

import b70
import engine
from disc_menu import jpeg_data
from title_worker import CHUNK, SAMPLE_RATE

REMOTE = b70.REMOTE + "/titles"
LEGACY_BAD_REPLY = "The local AI did not return a usable suggestion. Try this scene again."


def local_worker_command(local_port):
    if engine.is_frozen():
        return [sys.executable, "--title-worker", "pictures", str(local_port)]
    return [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("title_worker.py")),
        "pictures",
        str(local_port),
    ]


def worker_command():
    # Share the restoration directory lock with worker_sync while analyzing a title.
    return (
        f"cd {REMOTE} && exec flock -s -F .. env HF_HUB_OFFLINE=1 "
        f"TAPEHOUSE_VISION_PORT={b70.vision_port()} nice -n 10 env/bin/python -u title_worker.py"
    )


def install():
    host = b70.require_host()
    # The speech model is downloaded once, before any media is processed.
    model = "https://huggingface.co/Systran/faster-whisper-small/resolve/536b0662742c02347bc0e980a01041f333bce120"
    cmd = (
        f"sh -c 'set -e; umask 077; mkdir -p {REMOTE}/speech; cd {REMOTE}; "
        "test -x env/bin/python || uv venv --python 3.12 env; "
        "uv pip install --python env/bin/python faster-whisper==1.2.1; "
        "for item in config.json tokenizer.json vocabulary.txt model.bin; do "
        "test -s speech/$item && continue; "
        f'curl -fsSL --retry 2 "{model}/$item" -o speech/$item.part; '
        "mv speech/$item.part speech/$item; done'"
    )
    sp.run(["ssh", "-T", *b70.SSH, host, cmd], check=True, creationflags=engine.HIDDEN)
    sp.run(
        ["scp", *b70.SSH, "title_worker.py", f"{host}:{REMOTE}/title_worker.py"],
        cwd=Path(__file__).resolve().parent,
        creationflags=engine.HIDDEN,
        check=True,
    )


@contextmanager
def child(command, stop, *, remote=False):
    # Only ever terminate this job's own subprocess, including when SSH is waiting on the model.
    with sp.Popen(
        command,
        stdin=sp.PIPE if remote else sp.DEVNULL,
        stdout=sp.PIPE,
        stderr=sp.DEVNULL,
        creationflags=engine.HIDDEN,
    ) as process:
        done = threading.Event()
        deadline = time.monotonic() + 7200

        def monitor():
            while not done.wait(0.2):
                if stop.is_set() or time.monotonic() >= deadline:
                    process.kill()
                    break

        guard = threading.Thread(target=monitor, daemon=True)
        guard.start()
        try:
            yield process
        finally:
            done.set()
            guard.join()
            if process.poll() is None:
                process.kill()


def packet(process, data):
    process.stdin.write(struct.pack("<I", len(data)))
    process.stdin.write(data)
    process.stdin.flush()
    raw = process.stdout.readline(16384)
    if not raw:
        raise ValueError("Cannot reach the title worker. Check your analysis settings.")
    message = json.loads(raw)
    if "error" in message:
        # Older SSH helpers report malformed model output as a fatal error.
        if message["error"] == LEGACY_BAD_REPLY:
            return {"result": {"title": "", "reason": LEGACY_BAD_REPLY, "retryable": True}}
        raise ValueError(message["error"])
    return message


def samples(track, stop):
    seconds = float(track.count / track.rate)
    count = min(track.count, max(5, min(16, math.ceil(seconds / 100))))

    def sample(i):
        if stop.is_set():
            raise InterruptedError
        frame = min(track.count - 1, int((i + 0.5) * track.count / count))
        image = track.read(frame).scaled(448, 252, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        return [round(float(frame / track.rate), 2), jpeg_data(image, 82)]

    # Bound simultaneous decoders and preserve chronological order for the model.
    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(sample, range(count)))


def analyze(track, context, stop, progress, *, local_port=None, model=""):
    if stop.is_set():
        raise InterruptedError
    progress("Starting local analysis…" if local_port else "Connecting to the SSH worker…")
    try:
        if local_port:
            command = local_worker_command(local_port)
            with child(command, stop, remote=True) as helper:
                if not json.loads(helper.stdout.readline(16384)).get("ready"):
                    raise ValueError("Unable to start the local title helper.")
                progress("Sampling pictures across the scene…")
                header = {
                    "context": context[:800],
                    "pictures": samples(track, stop),
                    "model": model,
                }
                progress("Reviewing pictures on this PC…")
                return packet(helper, json.dumps(header).encode())["result"]
        with child(
            ["ssh", "-T", *b70.SSH, b70.require_host(), worker_command()],
            stop,
            remote=True,
        ) as remote:
            status = remote.stdout.readline(16384)
            if not status:
                raise ValueError(
                    "SSH worker unavailable. Check the connection and title worker installation."
                )
            hello = json.loads(status)
            if not hello.get("ready"):
                raise ValueError(hello.get("error", "Could not start title analysis."))
            progress("Sampling pictures across the scene…")
            header = {"context": context[:800], "pictures": samples(track, stop)}
            packet(remote, json.dumps(header).encode())
            command = engine.FF + [
                "-v",
                "error",
                "-nostdin",
                "-threads",
                "1",
                *engine.scene_input(track.path, track.span),
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-f",
                "s16le",
                "pipe:1",
            ]
            with child(command, stop) as decoder:
                elapsed = 0
                while audio := decoder.stdout.read(CHUNK):
                    if stop.is_set():
                        raise InterruptedError
                    elapsed += len(audio) / (2 * SAMPLE_RATE)
                    progress(f"Transcribing through {engine.timestamp(elapsed)}…")
                    packet(remote, audio)
                status = decoder.wait()
            if stop.is_set():
                raise InterruptedError
            # The worker already has the pictures. End the audio stream even if
            # the interval is empty, so one silent scene cannot stop Analyze all.
            progress("Comparing pictures and speech…" if elapsed else "No audio available. Reviewing pictures…")
            result = packet(remote, b"")["result"]
            if not elapsed:
                result["pictures_only"] = True
                result["audio_warning"] = "Audio unavailable"
            elif status:
                result["audio_warning"] = "Audio incomplete"
            return result
    except (OSError, ValueError, KeyError, sp.SubprocessError) as exc:
        if stop.is_set():
            raise InterruptedError from exc
        if isinstance(exc, ValueError) and not isinstance(exc, json.JSONDecodeError):
            raise
        raise ValueError(
            "Scene analysis was interrupted. Check the server connection and retry."
        ) from exc


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["install"]:
        install()
