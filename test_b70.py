import io
import os
import subprocess as sp  # nosemgrep: gitlab.bandit.B404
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
import worker_sync


class WorkerSyncTests(unittest.TestCase):
    def startup(self, *responses):
        replies = io.BytesIO()
        for msg in responses:
            b70.send(replies, msg)
        replies.seek(0)
        self.stream = io.BytesIO()
        proc = Mock(stdin=self.stream, stdout=replies)
        self.emit = Mock()
        b70.prepare_worker(proc, b"bootstrap", threading.Event(), self.emit)
        self.stream.seek(len(b"bootstrap"))
        return self.stream

    def test_current_or_busy_worker_receives_no_files(self):
        self.assertEqual(self.startup({"type": "ready"}).read(), b"")
        self.emit.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "busy"):
            self.startup({"type": "busy"})
        self.assertEqual(self.stream.getvalue(), b"bootstrap")
        self.emit.assert_not_called()

    def test_busy_worker_stops_before_decoding(self):
        proc = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(b'{"type":"busy"}\n'))
        decoder = Mock()
        with (
            patch.object(b70, "HOST", "vm.example"),
            patch.object(sp, "Popen") as popen,
            self.assertRaisesRegex(RuntimeError, "busy"),
        ):
            popen.return_value.__enter__.return_value = proc
            b70.remote_video(
                decoder, None, {}, None, threading.Event(), None, Mock(), {"rw": 320, "rh": 192}
            )
        decoder.assert_not_called()
        self.assertEqual(proc.stdin.getvalue(), (b70.ROOT / "worker_sync.py").read_bytes())

    def test_active_shared_lock_blocks_update_before_upload(self):
        locks = Mock(LOCK_SH=1, LOCK_EX=2, LOCK_NB=4)
        locks.flock.side_effect = [None, BlockingIOError()]
        with (
            patch.dict("sys.modules", fcntl=locks),
            patch.object(os, "open", return_value=42),
            patch.object(worker_sync, "update") as update,
            self.assertRaises(BlockingIOError),
        ):
            worker_sync.start("different", [b70.ROOT / "b70.py"])
        locks.flock.assert_called_with(42, locks.LOCK_EX | locks.LOCK_NB)
        update.assert_not_called()

    @patch.object(worker_sync, "legacy_job_running", return_value=False)
    def test_sync_verified_sources_only(self, busy):
        upload = self.startup({"type": "sync"}, {"type": "ready"})
        self.emit.assert_called_once()
        self.assertEqual(set(b70.receive(upload)), set(b70.FILES))
        upload.seek(len(b"bootstrap"))
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d) / name for name in b70.FILES]
            paths[0].write_bytes(b"old")
            paths[1].write_bytes((b70.ROOT / paths[1].name).read_bytes())
            self.assertFalse(worker_sync.matches(paths, b70.version()))
            worker_sync.update(paths, b70.version(), upload)
            self.assertTrue(worker_sync.matches(paths, b70.version()))
            self.assertEqual(set(Path(d).iterdir()), set(paths))
            busy.assert_called_once()

    def test_failed_or_busy_sync_preserves_installed_code(self):
        with tempfile.TemporaryDirectory() as d, patch.object(worker_sync, "legacy_job_running") as busy:
            paths = [Path(d) / name for name in b70.FILES]
            for path in paths:
                path.write_bytes(b"original")
            upload = self.startup({"type": "sync"}, {"type": "ready"}).read()
            with self.assertRaises(ValueError):
                worker_sync.update(paths, b70.version(), io.BytesIO(upload[:-10]))
            with self.assertRaisesRegex(ValueError, "verification"):
                worker_sync.update(paths, "wrong", io.BytesIO(upload))
            busy.return_value = True
            with self.assertRaises(BlockingIOError):
                worker_sync.update(paths, b70.version(), io.BytesIO(upload))
            busy.return_value = False
            with (
                patch.object(worker_sync, "matches", side_effect=[True, False]),
                self.assertRaises(ValueError),
            ):
                worker_sync.update(paths, b70.version(), io.BytesIO(upload))
            self.assertTrue(all(p.read_bytes() == b"original" for p in paths))
            self.assertEqual(set(Path(d).iterdir()), set(paths))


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

        def render(pool, overlap=False):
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
                pipeline = restoration.FramePipeline(
                    model, read, dest, None, pool, overlap_denoise=overlap
                )
                for i in range(length):
                    prev, cur = cur, pipeline.step(prev, cur, length - i)
                pipeline.drain()
            self.assertIsNone(cur)
            self.assertEqual(dest.tell(), 8 * 480 * 288 * 3 // 2)
            return dest.getvalue()

        with ThreadPoolExecutor(3) as pool, patch.object(Path, "exists", return_value=True):
            reference = render(None)
            self.assertEqual(reference, render(pool))
            self.assertEqual(reference, render(pool, overlap=True))

    def test_gpu_cache_is_optional_and_cpu_does_not_use_it(self):
        core = Mock()
        shape = (1, 2, 192, 320)
        with patch.object(b70, "model_cache_dir", return_value="cache") as cache:
            cpu = b70.IntelNetwork(core, "model.onnx", shape, "CPU")
            cache.assert_not_called()
            self.assertFalse(cpu.overlap_denoise)
            core.compile_model.reset_mock()
            core.compile_model.side_effect = [RuntimeError("Cache unavailable"), Mock()]
            gpu = b70.IntelNetwork(core, "model.onnx", shape, "GPU.1")
            self.assertTrue(gpu.overlap_denoise)
            cached, fallback = core.compile_model.call_args_list
            self.assertEqual(cached.args[2], {"PERFORMANCE_HINT": "LATENCY", "CACHE_DIR": "cache"})
            self.assertEqual(fallback.args[2], {"PERFORMANCE_HINT": "LATENCY"})

    def test_gpu_cache_skips_low_space_and_large_directories(self):
        with tempfile.TemporaryDirectory() as d, patch.object(b70, "ROOT", Path(d)):
            (Path(d) / "tools").mkdir()
            with patch("shutil.disk_usage", return_value=Mock(free=0)):
                self.assertIsNone(b70.model_cache_dir())
            with patch("shutil.disk_usage", return_value=Mock(free=2 * 1024**3)):
                cache = Path(b70.model_cache_dir())
                self.assertTrue(cache.is_dir())
                with patch.object(Path, "iterdir", return_value=[Mock()]) as files:
                    files.return_value[0].stat.return_value.st_size = 512 * 1024**2
                    self.assertIsNone(b70.model_cache_dir())

    def test_delayed_denoise_failure_is_reported_before_checkpoint(self):
        model = Mock()
        model.denoise.side_effect = RuntimeError("Failed inference")
        dest = io.BytesIO()
        with ThreadPoolExecutor(4) as pool:
            pipeline = restoration.FramePipeline(
                model, lambda: None, dest, None, pool, overlap_denoise=True
            )
            pipeline.step(None, object(), 1)
            with self.assertRaisesRegex(RuntimeError, "Failed inference"):
                pipeline.drain()
        self.assertEqual(dest.getvalue(), b"")
        model.enhance.assert_not_called()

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
