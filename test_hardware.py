import json
import subprocess as sp  # nosemgrep: gitlab.bandit.B404
import tempfile
import threading
import unittest
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtCore import QSettings
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

import app
import b70
import capture_worker
import engine
import title_ai


class HardwareTests(unittest.TestCase):
    def test_card_switch_and_driver_defaults(self):
        qt = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            prefs = QSettings(str(Path(tmp) / "test.ini"), QSettings.IniFormat)
            prefs.setValue("folder", tmp)
            prefs.setValue("processor", "b70")
            devices = (["AV Bridge", "USB 2828"], ["Microphone", "USB 2828 Audio", "AV Bridge Line In"])
            with (
                patch.object(app, "QSettings", return_value=prefs),
                patch.object(engine, "devices", return_value=devices),
                patch.object(b70, "HOST", ""),
                patch.object(app, "ai_available", return_value=False),
            ):
                w = app.Window()
                self.assertFalse(w.use_vm)
                self.assertEqual(w.audio.currentText(), "AV Bridge Line In")
                self.assertEqual(w.fmt.currentText(), engine.DEFAULT_FORMAT)
                w.fmt.setCurrentText("576p  ·  25 fps")
                w.audio.setCurrentText(engine.SILENT)
                w.video.setCurrentIndex(1)
                cfg = w.config()
                self.assertEqual(cfg.audio, "USB 2828 Audio")
                self.assertEqual(cfg.restoration, "Fast restoration")
                args = engine.capture_cmd(cfg)
                self.assertEqual(args[args.index("-video_size") + 1], "1920x1080")
                self.assertEqual(args[args.index("-framerate") + 1], "60000/1001")
                w.fmt.setCurrentText(engine.AUTO)
                args = engine.capture_cmd(w.config())
                for option in (
                    "-pixel_format",
                    "-framerate",
                    "-video_size",
                    "-sample_rate",
                    "-channels",
                ):
                    self.assertNotIn(option, args)
                w.video.setCurrentIndex(0)
                self.assertEqual(w.fmt.currentText(), "576p  ·  25 fps")
                self.assertEqual(w.audio.currentText(), engine.SILENT)
                w.auto.setChecked(False)
                w.video.setCurrentIndex(1)
                w.audio.setCurrentText("AV Bridge Line In")
                w.refresh_devices()
                self.assertEqual(w.audio.currentText(), "AV Bridge Line In")
                w.close()
                qt.processEvents()
                prefs.sync()
                reopened = app.Window()
                self.assertEqual(reopened.video.currentText(), "USB 2828")
                self.assertEqual(reopened.fmt.currentText(), engine.AUTO)
                self.assertEqual(reopened.audio.currentText(), "AV Bridge Line In")
                self.assertFalse(reopened.auto.isChecked())
                reopened.close()

    def test_legacy_device_preferences_survive_missing_hardware(self):
        qt = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            prefs = QSettings(str(Path(tmp) / "prefs.ini"), QSettings.IniFormat)
            prefs.setValue("folder", tmp)
            prefs.setValue("video", "Previous")
            prefs.setValue("format", engine.AUTO)
            prefs.setValue("audio", "Line In")
            with (
                patch.object(app, "open_settings", return_value=prefs),
                patch.object(engine, "devices", return_value=(["New"], [])) as devices,
            ):
                window = app.Window()
                self.assertEqual(window.fmt.currentText(), engine.DEFAULT_FORMAT)
                devices.return_value = (["New", "Previous"], ["Line In"])
                window.refresh_devices()
                self.assertEqual(window.video.currentText(), "Previous")
                self.assertEqual(window.fmt.currentText(), engine.AUTO)
                self.assertEqual(window.audio.currentText(), "Line In")
                window.close()
                qt.processEvents()

    def test_optional_upscaler_install_is_separate(self):
        qt = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            prefs = QSettings(str(Path(tmp) / "prefs.ini"), QSettings.IniFormat)
            prefs.setValue("folder", tmp)
            installed = []

            def install(package):
                installed.append(package)
                if package == "vhs2hd":
                    (Path(tmp) / "vhs2hd-fp16.onnx").touch()

            def click_install(dialog):
                buttons = dialog.findChildren(app.QPushButton)
                button = next(widget for widget in buttons if widget.text() == "Install AI")
                button.click()
                self.assertEqual(button.text(), "Install VHS2HD")
                button.click()
                self.assertTrue(button.isHidden())
                return 0

            with (
                patch.object(app, "QSettings", return_value=prefs),
                patch.object(engine, "devices", return_value=([], [])),
                patch.object(engine, "TOOLS", Path(tmp)),
                patch.object(app, "ai_available", side_effect=lambda: "ai" in installed),
                patch.object(app.QDialog, "exec", click_install),
            ):
                window = app.Window()
                window.install_ai = install
                window.hardware()
                self.assertEqual(installed, ["ai", "vhs2hd"])
                window.close()
                qt.processEvents()

    def test_mjpeg_silent_and_negotiated_timing(self):
        self.assertEqual(engine.matching_audio("Capture", ["Built-in microphone"]), "")
        cfg = engine.Settings(video="Camera", input_type="MJPEG", audio=engine.SILENT)
        cmd = engine.capture_cmd(cfg)
        self.assertIn("mjpeg", cmd)
        self.assertIn("video=Camera", cmd)
        self.assertIn("1:a", cmd)
        timing = capture_worker.FrameTiming(None)
        for index in range(70):
            if index != 51:
                timing.observe(index * 40, "1/1000")
        self.assertEqual(timing.gaps, 1)

    def test_encoder_fallback_and_worker_selection(self):
        for codec in ("h264_qsv", "h264_amf", "h264_nvenc", "libx264"):
            with patch.object(
                engine, "encoder_works", side_effect=lambda c, size, target=codec: c == target
            ):
                self.assertEqual(engine.select_encoder("Auto", "720x480", True), codec)
        with patch.object(engine, "encoder_works", side_effect=AssertionError):
            self.assertEqual(engine.select_encoder("cpu", "720x576"), "libx264")
        self.assertEqual(b70.choose_device(["CPU", "GPU.1"], "auto"), "GPU.1")
        self.assertEqual(b70.choose_device(["CPU"], "auto"), "CPU")
        with self.assertRaises(RuntimeError):
            b70.choose_device(["CPU"], "GPU")

    def test_import_and_cpu_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sound in (False, True):
                source = root / f"source {sound}.mp4"
                audio = ["-f", "lavfi", "-i", "sine=r=44100:d=1"] if sound else []
                sp.run(
                    engine.FF
                    + [
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "testsrc2=s=320x240:r=25:d=1",
                        *audio,
                        "-c:v",
                        "libx264",
                        str(source),
                    ],
                    check=True,
                    creationflags=engine.HIDDEN,
                )
                before = source.read_bytes()
                stop = threading.Event()
                emit = Mock()
                engine.import_recording(source, root, {"restoration": "Fast restoration"}, stop, emit)
                folder = emit.call_args.args[1]
                self.assertEqual(source.read_bytes(), before)
                self.assertEqual(engine.load(folder)["mode"], "320×240  ·  25 fps")
                self.assertEqual(bool(engine.load(folder)["warnings"]), not sound)
                with (
                    patch("restoration.DetailBooster", side_effect=AssertionError),
                    patch("restoration.NeuralDenoiser", side_effect=AssertionError),
                ):
                    output = engine.clean(folder, stop, emit, encoder="cpu")
                self.assertAlmostEqual(engine.probe(output / "Clip-001.mp4"), 1, delta=0.1)

    def test_local_titles_with_loopback_server(self):
        received = []

        class Vision(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(
                    (self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                )
                content = json.dumps({"title": "Lake Day", "reason": "Water."})
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

        track = Mock(count=20, rate=Fraction(25))
        track.read.return_value = QImage(64, 36, QImage.Format_RGB888)
        track.read.return_value.fill("blue")
        with HTTPServer(("127.0.0.1", 0), Vision) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                result = title_ai.analyze(
                    track, "", threading.Event(), Mock(), local_port=server.server_port, model="vision"
                )
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(result["title"], "Lake Day")
        self.assertEqual(received[0][0], "/v1/chat/completions")
        self.assertEqual(received[0][1]["model"], "vision")
