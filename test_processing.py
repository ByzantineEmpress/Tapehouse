import subprocess as sp  # nosemgrep: gitlab.bandit.B404
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import QApplication

import app
import b70
import capture_worker
import engine
import processing
import restoration


class RestorationTests(unittest.TestCase):
    def test_timestamp_gap_without_preview_lag(self):
        # The live card delivers 59.94 fps. A skipped input frame won't delay a 5 fps preview.
        times = capture_worker.FrameTiming("60000/1001")
        for index in range(180):
            if index not in (2, 90):
                times.observe(index * 1001, "1/60000")
        self.assertEqual(times.gaps, 1)

    def test_recorder_reports_a_missing_frame_while_still_recording(self):
        command = engine.capture_cmd

        def missing_frame(cfg, original):
            cmd = command(cfg, original)
            # Drop a single frame after startup, before the preview split.
            cmd[cmd.index("-filter_complex") + 1] = cmd[cmd.index("-filter_complex") + 1].replace(
                "split=2", r"select=not(eq(n\,39)),split=2"
            )
            return cmd

        stop = threading.Event()
        warnings = []

        def observe(kind, value):
            if kind == "frame":
                if value[4]:
                    warnings.append(value[1])
                if value[1] >= 2.4:
                    stop.set()

        with tempfile.TemporaryDirectory() as tmp, patch.object(engine, "capture_cmd", missing_frame):
            tape = capture_worker.monitored_capture(
                engine.Settings(video=engine.DEMO, use_vm=True, auto=False),
                Path(tmp),
                True,
                stop,
                observe,
            )
            self.assertTrue(warnings)
            self.assertGreaterEqual(warnings[0], 1)
            self.assertTrue(any("long frame" in msg for msg in engine.load(tape)["warnings"]))

    def test_launcher_checks_queue_lock_before_opening_second_window(self):
        # Exercise main(), which the Window-based UI tests bypass.
        with (
            tempfile.TemporaryDirectory() as home,
            patch.object(app.Path, "home", return_value=Path(home)),
            patch.object(app, "QApplication"),
            patch.object(app, "Window") as window,
            patch.object(app.QMessageBox, "information") as notice,
        ):
            owner = app.QLockFile(str(Path(home) / ".tapehouse-queue.lock"))
            self.assertTrue(owner.tryLock(0))
            try:
                app.main()
                notice.assert_called_once()
                window.assert_not_called()
            finally:
                owner.unlock()

    def test_native_size_to_worker_and_existing_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            sp.run(
                engine.FF
                + [
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=red:s=1920x1080:r=50:d=0.6",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=48000:cl=stereo:d=0.6",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-threads",
                    "1",
                    "-c:a",
                    "flac",
                    str(path / "Original.mkv"),
                ],
                check=True,
                creationflags=engine.HIDDEN,
            )
            engine.save(
                path,
                {
                    "title": "Test",
                    "duration": 0.6,
                    "clips": [[0, 0.6]],
                    "strength": "Balanced",
                    "auto_levels": False,
                    "hiss": "Off",
                },
            )
            sizes = []

            def inspect(open_frames, work, state, save, stop, pause, report, params):
                w, h = params["rw"], params["rh"]
                with open_frames() as stream:
                    frame_size = w * h * 3 // 2
                    count = 0
                    while frame := stream.read(frame_size):
                        self.assertEqual(len(frame), frame_size)
                        count += 1
                    self.assertEqual(count, 30)
                sizes.append((w, h))
                report({"title": "Testing", "fraction": 0})
                raise engine.PausedError()

            with patch.object(b70, "remote_video", inspect):
                for resume in (False, True, True):
                    if len(sizes) == 2:
                        job = engine.find_resumable_job(path)[0]
                        (job.parent / "native-size").unlink()
                    with self.assertRaises(engine.PausedError):
                        processing.restore(
                            path, threading.Event(), lambda *a: None, use_vm=True, resume=resume
                        )
            self.assertEqual(sizes, [(1920, 1080), (1920, 1080), (1280, 720)])
            self.assertEqual(restoration.PROFILES["Balanced"]["rh"], 720)

    def test_warning_or_sustained_backlog(self):
        h = processing.CaptureHealth()
        self.assertFalse(h.pressure(0, False, 3))
        self.assertFalse(h.pressure(0.2, False, 3.75))
        self.assertFalse(h.pressure(0.4, False, 3.8))
        self.assertFalse(h.pressure(0.6, False, 4.1))
        self.assertTrue(h.pressure(0.8, False, 4.4))
        self.assertTrue(h.pressure(1, True, 4))

    def test_add_existing_checkpoints_without_starting(self):
        qt = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as d:
            prefs = QSettings(str(Path(d) / "queue.ini"), QSettings.IniFormat)
            prefs.setValue("folder", d)
            prefs.setValue("processor", "b70")
            root = Path(d)
            fresh = root / "d"
            fresh.mkdir()
            (fresh / "Original.mkv").touch()
            engine.save(
                fresh,
                {
                    "status": "Original saved",
                    "title": "New",
                    "clips": [[0, 4]],
                    "mode": "1080p  ·  59.94 fps",
                },
            )
            for name, state in [("a", "paused"), ("b", "paused"), ("c", "running")]:
                path = root / name
                job = path / "RestoreJob-deadbeef"
                job.mkdir(parents=True)
                engine.save(path, {"status": "Original saved", "title": name})
                (path / "Original.mkv").touch()
                engine.save_json(
                    job / "job.json",
                    {
                        "version": 1,
                        "state": state,
                        "clips_state": [{"index": 1, "total_frames": 100, "completed_frames": 25}],
                    },
                )
            with (
                patch.object(app, "QSettings", return_value=prefs),
                patch.object(b70, "HOST", "test-worker"),
                patch.object(engine, "devices", return_value=([], [])),
                patch.object(app.Window, "refresh_writer"),
                patch.object(processing, "restore") as restore,
            ):
                w = app.Window()
                w.setAttribute(Qt.WA_DontShowOnScreen)
                seen = []

                def choose():
                    try:
                        seen.append(w.saved_choice.count())
                        seen.append(w.saved_choice.itemText(2))
                        w.saved_choice.setCurrentIndex(1)
                        w.add_saved.click()
                        w.add_saved.click()
                        w.add_saved.click()
                        seen.append(w.saved_choice.count())
                    finally:
                        w.queue_dialog.reject()

                QTimer.singleShot(0, choose)
                w.show_queue()
                self.assertEqual(seen, [3, "Start fresh  ·  1080p   ·   New", 0])
                self.assertEqual(
                    processing.Queue(prefs).jobs,
                    [(root / "b", True), (root / "a", True), (fresh, True)],
                )
                self.assertTrue(processing.Queue(prefs).held)
                restore.assert_not_called()
                w.close()
                qt.processEvents()

    def test_capture_priority_and_queue(self):
        qt = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prefs = QSettings(str(root / "prefs.ini"), QSettings.IniFormat)
            prefs.setValue("folder", d)
            prefs.setValue("processor", "b70")
            a, b, c = [root / i for i in "abc"]
            for path in (a, b, c):
                path.mkdir()
                (path / "Original.mkv").touch()
                engine.save(
                    path,
                    {
                        "status": "Original saved",
                        "title": path.name,
                        "created": "2026-12-01",
                        "mode": "1080p",
                        "video": "test",
                        "notes": "",
                    },
                )
            log = []

            def restore(path, stop, emit, pause, use_vm, resume, encoder):
                log.append((path, resume))
                if len(log) == 1:
                    if not pause.wait(5) or stop.is_set():
                        raise RuntimeError("Wrong signal")
                    job = path / "RestoreJob-deadbeef"
                    job.mkdir()
                    engine.save_json(job / "job.json", {"version": 1, "clips_state": []})
                    raise engine.PausedError()
                if path == a:
                    (path / "RestoreJob-deadbeef/job.json").unlink()

            def capture(cfg, folder, record, stop, emit):
                emit("frame", (bytes(640 * 360 * 3), 1, -15, "Recording", True, ""))
                if not stop.wait(5):
                    raise RuntimeError("Capture was not stopped")
                emit("saved", c)

            errors = []

            def wait(predicate):
                end = time.monotonic() + 6
                while not predicate():
                    qt.processEvents()
                    self.assertFalse(errors, errors)
                    self.assertLess(time.monotonic(), end)
                    # Yield to the Qt event loop while the worker finishes.
                    # nosemgrep: python.lang.best-practice.sleep.arbitrary-sleep
                    time.sleep(0.01)

            with (
                patch.object(app, "QSettings", return_value=prefs),
                patch.object(engine, "devices", return_value=([], [])),
                patch.object(app.Window, "refresh_writer"),
                patch.object(
                    app.QMessageBox, "warning", side_effect=lambda *args: errors.append(args[-1])
                ),
                patch.object(app.capture_worker, "capture", capture),
                patch.object(processing, "restore", restore),
            ):
                w = app.Window()
                w.setAttribute(Qt.WA_DontShowOnScreen)
                w.show()
                w.queue.add(a, True)
                w.queue.add(b, True)
                w.queue.add(a, True)
                w.start_next()
                self.assertTrue(w.record.isEnabled())
                w.record.click()
                wait(lambda: not w.mode)
                self.assertEqual(w.input_mode, "capture")
                self.assertFalse(w.input_stop.is_set())
                self.assertEqual(processing.Queue(prefs).jobs, [(a, True), (b, True)])
                self.assertFalse(w.close())
                w.record.click()
                wait(lambda: not w.input_mode and not w.mode and not w.queue.jobs)
                self.assertEqual(log, [(a, False), (a, True), (b, False), (c, False)])
                self.assertFalse(processing.Queue(prefs).jobs)
                w.close()
