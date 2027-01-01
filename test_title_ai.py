import io
import json
import subprocess as sp  # nosemgrep: gitlab.bandit.B404
import tempfile
import threading
import time
import unittest
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QDialog

import engine
import title_ai
import title_worker
from title_dialog import TitleDialog


class TitleTests(unittest.TestCase):
    def test_sampling_long_scene(self):
        track = Mock(count=108000, rate=Fraction(50))
        track.read.return_value = QImage(64, 36, QImage.Format_RGB888)
        track.read.return_value.fill("red")
        samples = title_ai.samples(track, threading.Event())
        self.assertEqual(len(samples), 16)
        self.assertLess(samples[0][0], 100)
        self.assertGreater(samples[-1][0], 2050)
        self.assertEqual(len({s[0] for s in samples}), len(samples))
        stop = threading.Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            title_ai.analyze(track, "", stop, self.fail)

    def test_scene_audio_at_start_and_missing_audio(self):
        # Exercise the actual decoder with a delayed first picture. No SSH traffic.
        remote = Mock()
        real_child = title_ai.child
        commands = []

        def child(command, stop, **kwargs):
            if kwargs.get("remote"):
                remote.stdout = io.BytesIO(b'{"ready":true}\n')
                return nullcontext(remote)
            commands.append(command)
            return real_child(command, stop)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(title_ai.b70, "require_host", return_value="mock"),
            patch.object(title_ai, "child", side_effect=child),
            patch.object(title_ai, "samples", return_value=[]),
            patch.object(title_ai, "packet", side_effect=lambda *_: {"result": {}}) as packet,
        ):
            path = Path(tmp) / "Original.mkv"
            silent = Path(tmp) / "silent.mp4"
            sp.run(
                engine.FF + [
                    "-v", "error", "-itsoffset", "0.6", "-f", "lavfi", "-i", "color=s=160x90:r=25:d=3",
                    "-f", "lavfi", "-i", "sine=r=48000:d=3",
                    "-c:v", "libx264", "-c:a", "flac", str(path), "-an", "-c:v", "libx264", str(silent),
                ],
                check=True, creationflags=engine.HIDDEN,
            )
            for span in [(0.0, 1.0), (1.5, 2.5)]:
                packet.reset_mock()
                result = title_ai.analyze(Mock(path=path, span=span), "", threading.Event(), lambda _: None)
                self.assertEqual("-ss" in commands[-1], span[0] > 0)
                self.assertFalse(result.get("pictures_only"))
                self.assertEqual(packet.call_args.args[1], b"")
                audio = b"".join(call.args[1] for call in packet.call_args_list[1:-1])
                self.assertAlmostEqual(len(audio), 2 * title_worker.SAMPLE_RATE, delta=50)
                self.assertTrue(any(audio))

            packet.reset_mock()
            result = title_ai.analyze(Mock(path=silent, span=None), "", threading.Event(), lambda _: None)
            self.assertTrue(result["pictures_only"])
            self.assertEqual(result["audio_warning"], "Audio unavailable")
            self.assertEqual(packet.call_count, 2)
            self.assertEqual(packet.call_args.args[1], b"")

    def test_speech_budget_and_context(self):
        lines = [(n, "a long sentence " * 8) for n in range(400)]
        speech = title_worker.speech_text(lines)
        self.assertLessEqual(len(speech), 12000)
        self.assertIn("[0s]", speech)
        self.assertIn("[399s]", speech)
        header = {"pictures": [[1, "abc"]], "context": "Trip to the lake"}
        body = title_worker.prompt("local", header, lines)
        parts = body["messages"][1]["content"]
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertIn(speech, parts[-1]["text"])
        self.assertIn("Trip to the lake", parts[-1]["text"])

    def test_local_vision_contract(self):
        header = {"pictures": [[1, "abc"]]}
        reply = {
            "choices": [
                {"message": {"content": '{"title":"Opening Gifts","reason":"Wrapping paper."}'}}
            ]
        }
        with patch.object(title_worker, "local_request", return_value=reply):
            result = title_worker.suggest("local", header, [])
            self.assertFalse(result["speech"])
            self.assertEqual(result["title"], "Opening Gifts")
        with (
            patch.object(title_worker, "local_request", side_effect=ConnectionRefusedError),
            self.assertRaisesRegex(ValueError, "offline"),
        ):
            title_worker.vision_model()

    def test_retry_incomplete_reply_without_repeating_transcription(self):
        header = {"pictures": [[1, "abc"]]}
        requests = []

        def respond(path, body):
            requests.append(json.loads(json.dumps(body)))
            if len(requests) == 1:
                return {"choices": [{"finish_reason": "length", "message": {"content": None}}]}
            content = '```json\n{"title":"Lake Day","reason":"Boats on the lake."}\n```'
            return {"choices": [{"message": {"content": content}}]}

        with patch.object(title_worker, "local_request", side_effect=respond):
            result = title_worker.suggest("local", header, [(5, "A boat!")])
        self.assertEqual(result["title"], "Lake Day")
        self.assertTrue(result["speech"])
        first, retry = requests
        self.assertGreater(retry["max_tokens"], first["max_tokens"])
        self.assertEqual(first["messages"][1]["content"], retry["messages"][1]["content"][:-1])

    def test_unusable_reply_is_distinct_from_no_evidence_and_server_failure(self):
        header = {"pictures": [[1, "abc"]]}
        with patch.object(title_worker, "local_request", return_value={"choices": []}) as request:
            result = title_worker.suggest("local", header, [])
            self.assertEqual(request.call_count, 2)
            self.assertTrue(result["retryable"])
            self.assertEqual(result["title"], "")
            self.assertEqual(result["frames"], 1)
        empty = '{"title":"","reason":"Blank frames."}'
        reply = {"choices": [{"message": {"content": empty}}]}
        with patch.object(title_worker, "local_request", return_value=reply) as request:
            result = title_worker.suggest("local", header, [])
            self.assertFalse(result.get("retryable"))
            self.assertEqual(result["title"], "")
            request.assert_called_once()
        with patch.object(title_worker, "local_request", side_effect=ConnectionRefusedError) as request:
            with self.assertRaises(ConnectionRefusedError):
                title_worker.suggest("local", header, [])
            request.assert_called_once()

    def test_legacy_worker_reply(self):
        remote = Mock()
        remote.stdout.readline.side_effect = [
            json.dumps({"error": title_ai.LEGACY_BAD_REPLY}),
            json.dumps({"error": "Server offline"}),
        ]
        self.assertTrue(title_ai.packet(remote, b"")["result"]["retryable"])
        with self.assertRaisesRegex(ValueError, "Server offline"):
            title_ai.packet(remote, b"")

    @patch("title_dialog.QSettings")
    def test_review_suggestions(self, settings):
        settings.return_value.value.side_effect = lambda key, default: default
        app = QApplication.instance() or QApplication([])
        parent = QDialog()
        parent.tracks = [0, 1]
        parent.data = {"title": "Tape notes"}
        parent.suggestions = {}
        parent.fields = lambda row: {"title": "Custom title"} if row else {}
        parent.indices = [0, 3]
        parent.scene = Mock()
        parent.scene.currentIndex.return_value = 0
        dialog = TitleDialog(parent)
        dialog.setAttribute(Qt.WA_DontShowOnScreen)
        dialog.show()

        def finish():
            deadline = time.monotonic() + 5
            while dialog.stop is not None:
                app.processEvents()
                self.assertLess(time.monotonic(), deadline)
                # Yield to the Qt event loop while analysis runs.
                # nosemgrep: python.lang.best-practice.sleep.arbitrary-sleep
                time.sleep(0.01)

        suggestion = {
            "title": "Opening Gifts",
            "reason": "Wrapping paper.",
            "speech": True,
            "frames": 5,
        }
        failed = {"title": "", "reason": "Incomplete reply.", "retryable": True}
        with patch.object(title_ai, "analyze", side_effect=[failed, suggestion]):
            dialog.all.click()
            finish()
            self.assertIn("01", dialog.status.text())
            self.assertIn("Incomplete reply", dialog.reason.text())
            self.assertFalse(dialog.checks[0].isEnabled())
            self.assertEqual(dialog.edits[1].text(), "Opening Gifts")
        with patch.object(title_ai, "analyze", return_value=suggestion) as analyze:
            dialog.all.click()
            finish()
            self.assertEqual(analyze.call_count, 2)
            self.assertEqual(analyze.call_args.args[1], "")
            self.assertEqual(dialog.selections(), {0: "Opening Gifts"})
            dialog.checks[1].setChecked(True)
            dialog.edits[1].setText("Presents")
            self.assertEqual(dialog.selections()[1], "Presents")
            dialog.notes.setChecked(True)
            dialog.one.click()
            finish()
            self.assertEqual(analyze.call_args.args[1], "Tape notes")
            self.assertNotIn("Incomplete reply", dialog.reason.text())
        with patch.object(title_ai, "analyze", return_value=failed):
            dialog.all.click()
            finish()
            self.assertEqual(dialog.selections(), {0: "Opening Gifts", 1: "Presents"})
        with patch.object(title_ai, "analyze", side_effect=ValueError("Server offline")) as analyze:
            dialog.all.click()
            finish()
            self.assertIn("Server offline", dialog.status.text())
            analyze.assert_called_once()
        with patch.object(title_ai, "analyze", side_effect=InterruptedError):
            dialog.all.click()
            finish()
            self.assertIn("Stopped", dialog.status.text())
            self.assertIn(0, dialog.selections())
        dialog.reject()
        parent.close()
