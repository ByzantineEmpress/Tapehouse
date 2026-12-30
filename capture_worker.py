"""Isolate live input and its FFmpeg process from restoration CPU work."""

import json
import os
import statistics
import subprocess as sp  # nosemgrep: gitlab.bandit.B404
import sys
import tempfile
import threading
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import engine


class FrameTiming:
    """Read FFmpeg presentation timestamps in input order, before encoder reordering."""

    def __init__(self, fps):
        self.fps = Fraction(fps) if fps else None
        self.intervals = []
        self.first = self.previous = self.step = None
        self.offset = 0
        self.gaps = 0

    def observe(self, pts, timebase):
        if self.first is None:
            self.first = pts
            self.second = float(1 / Fraction(timebase))
            if self.fps:
                self.step = self.second / float(self.fps)
        elif self.step is None:
            # For driver-negotiated inputs estimate cadence from the first dozen intervals.
            if pts > self.previous:
                self.intervals.append(pts - self.previous)
                if len(self.intervals) >= 12:
                    self.step = statistics.median(self.intervals)
        elif pts - self.first >= self.second and pts - self.previous > self.step * 1.5:
            self.gaps += 1
        self.previous = pts

    def poll(self, path):
        try:
            with path.open("rb") as stream:
                stream.seek(self.offset)
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    self.offset += len(line)
                    try:
                        pts, base = line.split()
                        self.observe(int(pts), base.decode("ascii"))
                    except (ValueError, ZeroDivisionError):
                        continue
        except OSError:
            # Timing telemetry must never abort an otherwise healthy recording.
            return


def monitored_capture(cfg, root, record, stop, emit):
    if not record:
        return engine.capture(cfg, root, record, stop, emit)
    try:
        options = sp.check_output(
            engine.FF + ["-h", "full"], stderr=sp.STDOUT, creationflags=engine.HIDDEN, timeout=4
        )
        temp = (
            tempfile.TemporaryDirectory(prefix="tapehouse-timing-", ignore_cleanup_errors=True)
            if b"-stats_enc_pre_fmt" in options
            else None
        )
    except (OSError, sp.SubprocessError):
        temp = None
    if temp is None:
        return engine.capture(cfg, root, record, stop, emit)

    fps = "30" if cfg.video == engine.DEMO else engine.FORMATS[cfg.mode][1]
    timing = FrameTiming(fps)
    path = Path(temp.name) / "frame-times.txt"
    original_command = engine.capture_cmd

    def command(settings, original):
        args = original_command(settings, original)
        # Scope this to the recorded video only. The preview is resampled to 5 fps.
        index = args.index(str(original))
        args[index:index] = ["-stats_enc_pre:v:0", str(path), "-stats_enc_pre_fmt:v:0", "{pts} {tb}"]
        return args

    def report(kind, value):
        if kind == "frame":
            timing.poll(path)
            if timing.gaps:
                frame, seconds, peak, status, _, estimate = value
                value = (frame, seconds, peak, status, True, estimate)
        elif kind == "saved":
            timing.poll(path)
            if timing.gaps:
                try:
                    data = engine.load(value)
                    data["warnings"].append(f"Capture had {timing.gaps} long frame interval(s).")
                    engine.save(value, data)
                except (OSError, ValueError, KeyError):
                    pass
        emit(kind, value)

    # This helper runs inside the dedicated capture process, never in a restoration worker.
    with temp:
        engine.capture_cmd = command
        try:
            return engine.capture(cfg, root, record, stop, report)
        finally:
            engine.capture_cmd = original_command


def priority_job():
    """Children inherit the job limit, including FFmpeg, which otherwise starts at normal priority."""
    import win32api
    import win32job
    import win32process

    job = win32job.CreateJobObject(None, "")
    kind = win32job.JobObjectExtendedLimitInformation
    info = win32job.QueryInformationJobObject(job, kind)
    info["BasicLimitInformation"].update(
        LimitFlags=win32job.JOB_OBJECT_LIMIT_PRIORITY_CLASS
        | win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        PriorityClass=win32process.ABOVE_NORMAL_PRIORITY_CLASS,
    )
    win32job.SetInformationJobObject(job, kind, info)
    win32job.AssignProcessToJobObject(job, win32api.GetCurrentProcess())
    return job


def worker():
    request = json.loads(sys.stdin.buffer.readline())
    stop = threading.Event()
    out = sys.stdout.buffer

    def emit(kind, value):
        raw = b""
        if kind == "frame":
            raw, *value = value
        out.write(json.dumps([kind, value], default=str).encode() + b"\n")
        if raw:
            out.write(raw)
        out.flush()

    def watch():
        # Closing the control pipe requests normal finalization, including if the UI exits.
        os.read(sys.stdin.fileno(), 1)
        stop.set()

    try:
        if os.name == "nt":
            import pywintypes

            try:
                job = priority_job()  # Keep the job handle alive until capture finishes.
            except (OSError, pywintypes.error):
                emit("priority", False)
            else:
                emit("priority", bool(job))
        threading.Thread(target=watch, daemon=True).start()
        monitored_capture(
            engine.Settings(**request["settings"]), Path(request["root"]), request["record"], stop, emit
        )
        emit("finished", None)
    except Exception as exc:  # noqa: BLE001 - relay device and encoder failures to the GUI
        emit("error", str(exc))


def worker_command():
    if engine.is_frozen():
        return [sys.executable, "--capture-worker"]
    return [sys.executable, "-u", str(Path(__file__).resolve())]


def capture(cfg, root, record, stop, emit):
    """Use a private protocol so a recording and a restoration never share stop signals."""
    command = worker_command()
    with sp.Popen(command, stdin=sp.PIPE, stdout=sp.PIPE, creationflags=engine.HIDDEN) as child:
        child.stdin.write(
            json.dumps({"settings": asdict(cfg), "root": str(root), "record": record}).encode() + b"\n"
        )
        child.stdin.flush()
        finished = threading.Event()

        def watch():
            while not finished.wait(0.1):
                if stop.is_set():
                    child.stdin.close()
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            for line in child.stdout:
                kind, value = json.loads(line)
                if kind == "error":
                    raise RuntimeError(value)
                if kind == "finished":
                    return
                if kind == "frame":
                    size = engine.WIDTH * engine.HEIGHT * 3
                    raw = child.stdout.read(size)
                    if len(raw) != size:
                        break
                    value = (raw, *value)
                if kind == "saved":
                    value = Path(value)
                emit(kind, value)
            raise RuntimeError(
                "The capture process closed unexpectedly. Check the original in the library."
            )
        finally:
            finished.set()
            watcher.join()


if __name__ == "__main__":
    worker()
