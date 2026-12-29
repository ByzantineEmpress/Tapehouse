"""Desktop restoration scheduling. The Windows decoder determines the VM's input dimensions."""

import json
import time
from pathlib import Path

import engine


class Queue:
    """A single writer on the UI thread. Keep the active entry until its outputs are committed."""

    def __init__(self, prefs):
        self.prefs = prefs
        self.jobs = []
        self.held = False
        try:
            data = json.loads(prefs.value("restoration_queue", "{}"))
            self.held = bool(data.get("held"))
            for entry in data.get("jobs", []):
                path = Path(entry["path"])
                if path.is_absolute() and path not in self:
                    self.jobs.append((path, bool(entry["vm"])))
        except (ValueError, KeyError, AttributeError, TypeError):
            self.held = True

    def __contains__(self, path):
        return any(p == path for p, _ in self.jobs)

    def save(self):
        state = {"jobs": [{"path": str(p), "vm": vm} for p, vm in self.jobs], "held": self.held}
        self.prefs.setValue("restoration_queue", json.dumps(state))
        self.prefs.sync()

    def add(self, path, vm, first=False):
        if first:
            self.jobs = [(p, v) for p, v in self.jobs if p != path]
            self.jobs.insert(0, (path, vm))
        elif path not in self:
            self.jobs.append((path, vm))
        self.save()

    def remove(self, path):
        if path not in self:
            return
        self.jobs = [(p, vm) for p, vm in self.jobs if p != path]
        if not self.jobs:
            self.held = False
        self.save()

    def hold(self, held=True):
        self.held = held
        self.save()


class CaptureHealth:
    """Detect accumulating lag before the card's input buffer overflows."""

    def __init__(self):
        self.low = None
        self.slow = 0

    def pressure(self, seconds, warning, now=None):
        elapsed = (time.monotonic() if now is None else now) - seconds
        self.low = elapsed if self.low is None else min(self.low, elapsed)
        self.slow = self.slow + 1 if elapsed - self.low >= 0.45 else 0
        return warning or self.slow >= 2


def restore(path, stop, emit, **options):
    """One desktop job at a time, with the same working size for every segment of a job."""
    import restoration

    resumed = engine.find_resumable_job(path) if options.get("resume") else None
    # Jobs created by earlier releases have no marker. Never mix resolutions in a resumed clip.
    native = not resumed or (resumed[0].parent / "native-size").is_file()
    mark_job = native and not resumed and options.get("sample") is None
    profiles = restoration.PROFILES
    if native:
        # working_size clamps rh to source height. Preserve the optional 4:3 correction.
        restoration.PROFILES = {key: {**profile, "rh": 1080} for key, profile in profiles.items()}

    def report(kind, value):
        nonlocal mark_job
        if mark_job and kind == "progress":
            job = engine.find_resumable_job(path)
            if job:
                (job[0].parent / "native-size").touch()
                mark_job = False
        emit(kind, value)

    try:
        return engine.clean(path, stop, report, **options)
    finally:
        restoration.PROFILES = profiles
