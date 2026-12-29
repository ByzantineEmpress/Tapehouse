import io
import os
import subprocess as sp
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import b70
import engine
import restoration
import title_ai


class VMTests(unittest.TestCase):
    def test_frame_transport_round_trip(self):
        raw = bytes(range(256)) * 32
        pause = threading.Event()
        for frame, paused, compress, code in [
            (raw, False, True, b"f"),
            (raw, True, True, b"p"),
            (raw, False, False, b"F"),
            (raw[:16], True, True, b"P"),  # Compression would increase the payload.
        ]:
            pause.clear()
            stream = io.BytesIO()
            b70.send_frame(stream, frame, len(frame), paused, compress)
            b70.send_frame(stream, b"", len(frame), False, compress)
            self.assertEqual(stream.getvalue()[:1], code)
            stream.seek(0)
            self.assertEqual(b70.read_frame(stream, len(frame), pause), frame)
            self.assertEqual(pause.is_set(), paused)
            self.assertEqual(b70.read_frame(stream, len(frame), pause), b"")

    def test_bad_frame_fails_before_encoding(self):
        stream = io.BytesIO()
        b70.send_frame(stream, bytes(4096), 4096, False, True)
        packed = stream.getvalue()
        for data in [b"Fabc", b"f", b"f" + bytes(4), packed[:-1], packed]:
            with self.assertRaises((EOFError, ValueError)):
                b70.read_frame(io.BytesIO(data), 1024, threading.Event())

    def test_vm_is_optional_and_connection_uses_local_settings(self):
        with patch.object(b70, "HOST", ""), self.assertRaisesRegex(RuntimeError, "not configured"):
            b70.require_host()
        with patch.object(b70, "HOST", "-bad-option"), self.assertRaisesRegex(ValueError, "b70_host"):
            b70.require_host()
        with patch.object(b70, "HOST", "user@vm.example"), patch.object(b70, "VISION_PORT", 9090):
            self.assertEqual(b70.require_host(), "user@vm.example")
            self.assertIn("TAPEHOUSE_VISION_PORT=9090", title_ai.worker_command())

    def test_pipeline_matches_serial_across_segments(self):
        rng = np.random.default_rng(431)
        base = rng.integers(16, 225, (288, 320), dtype=np.uint8)
        frames = [(base + i).tobytes() for i in range(8)]

        def compile_net(path, shape):
            def run(_outputs, data):
                x = data["input"]
                if shape[1] == 2:
                    return [x[:, :1].copy()]
                return [x.repeat(4, axis=2).repeat(4, axis=3)]

            return Mock(run=run)

        def render(pool):
            model = restoration.VideoRepair(
                320, 192, True, out_size=(480, 288), detail_mix=0.38, compile_net=compile_net
            )
            dest = io.BytesIO()
            source = iter(frames)

            def read():
                raw = next(source, None)
                return model.frame(raw) if raw is not None else None

            prev, cur = None, read()
            for length in (3, 1, 4):
                pipeline = restoration.FramePipeline(model, read, dest, None, pool)
                for i in range(length):
                    prev, cur = cur, pipeline.step(prev, cur, length - i)
                pipeline.drain()
            self.assertIsNone(cur)
            self.assertEqual(dest.tell(), 8 * 480 * 288 * 3 // 2)
            return dest.getvalue()

        with ThreadPoolExecutor(3) as pool, patch.object(Path, "exists", return_value=True):
            self.assertEqual(render(None), render(pool))

    def test_vm_capture_skips_nvidia(self):
        cfg = engine.Settings(video="Card", audio="HDMI", use_vm=True)
        with patch.object(engine, "encoder_works", side_effect=AssertionError):
            cmd = engine.capture_cmd(cfg, Path("Original.mkv"))
        self.assertIn("libx264", cmd)
        self.assertIn("flac", cmd)
        self.assertIn("pipe:1", cmd)
        self.assertIn("split=2", cmd[cmd.index("-filter_complex") + 1])

    def test_segment_commit(self):
        save = Mock()
        state = {"completed_frames": 5, "segments": [{"file": "seg-0000.mp4"}]}
        params = {"total": 10, "chunk_frames": 100}
        msg = {"start": 5, "frames": 5, "bytes": 4, "shifts": [1, -2]}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            args = (path, state, save, params)
            with self.assertRaises(EOFError):
                b70.accept_segment(io.BytesIO(b"cut"), msg, *args)
            with self.assertRaises(RuntimeError):
                b70.accept_segment(io.BytesIO(b"data"), {**msg, "start": 6}, *args)
            with (
                patch.object(restoration, "probe_video_packets", return_value=2),
                self.assertRaises(RuntimeError),
            ):
                b70.accept_segment(io.BytesIO(b"data"), msg, *args)
            self.assertEqual(state["completed_frames"], 5)
            self.assertEqual(list(path.iterdir()), [])
            save.assert_not_called()
            with patch.object(restoration, "probe_video_packets", return_value=5):
                b70.accept_segment(io.BytesIO(b"data"), msg, *args)
            self.assertEqual(state["completed_frames"], 10)
            self.assertEqual(state["chroma_shifts"], [1, -2])
            self.assertEqual((path / "seg-0001.mp4").read_bytes(), b"data")
            save.assert_called_once()

    @unittest.skipUnless(os.getenv("TAPEHOUSE_B70_TEST"), "Needs the installed VM worker")
    def test_pause_resume_and_preview(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(
                engine, "encoder_works", side_effect=AssertionError("Unexpected local GPU access")
            ),
        ):
            tape = Path(d)
            sp.run(
                engine.FF
                + [
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=320x192:r=10",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=48000:cl=stereo",
                    "-t",
                    "1.5",
                    "-c:v",
                    "libx264",
                    "-c:a",
                    "flac",
                    str(tape / "Original.mkv"),
                ],
                check=True,
                creationflags=engine.HIDDEN,
            )
            engine.save(tape, {"title": "VM test", "clips": [[0, 1.5]]})
            pause = threading.Event()

            def report(kind, event):
                if kind == "progress" and "Frame 1 /" in event.get("detail", ""):
                    pause.set()

            with self.assertRaises(engine.PausedError):
                engine.clean(tape, threading.Event(), report, use_vm=True, pause=pause)
            _, job = engine.find_resumable_job(tape)
            completed = job["clips_state"][0]["completed_frames"]
            self.assertTrue(0 < completed < 15)
            args = (tape, threading.Event(), lambda *_: None)
            dest = engine.clean(*args, use_vm=True, resume=True)
            preview = engine.clean(*args, use_vm=True, sample=0)
            for out in (dest / "Clip-001.mp4", preview):
                self.assertEqual(restoration.probe_video_packets(out), 15)
                self.assertTrue(restoration.probe_audio_valid(out))
            self.assertIsNone(engine.find_resumable_job(tape))
