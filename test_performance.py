"""Quality, cache lifetime, and ordered processing checks. No timing thresholds."""

import io
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

import app
import comparison
import disc_menu
import discs
import engine
import restoration


class PerformanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt = QApplication.instance() or QApplication([])

    def test_sources_are_cached_but_outputs_and_replacements_are_probed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            path.touch()
            info = {
                "streams": [
                    {"codec_type": "audio"},
                    {
                        "codec_type": "video",
                        "width": 720,
                        "height": 576,
                        "r_frame_rate": "25/1",
                    },
                ],
                "format": {"duration": "10.2"},
            }
            with patch.object(
                engine, "_probe_media", return_value=json.dumps(info)
            ) as probe:
                engine.video_stream(path)["width"] = 1
                self.assertEqual(engine.probe(path, reuse=True), 10.2)
                self.assertEqual(
                    restoration.video_info(path), (720, 576, "25/1", "unknown")
                )
                self.assertEqual(probe.call_count, 1)
                engine.probe(path)
                restoration.source_fingerprint(path)
                self.assertEqual(probe.call_count, 3)
                path.write_bytes(b"replacement")
                restoration.video_info(path)
                self.assertEqual(probe.call_count, 4)

    def test_thumbnail_cache_detaches_and_respects_frame_and_file_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            path.touch()
            data = {"cleaned": [path.name]}
            fields = {"thumbnail_frame": 1}
            cfg = {"clips": {path.name: fields}}
            stream = {"r_frame_rate": "30/1", "nb_frames": "60"}
            image = QImage(32, 18, QImage.Format_RGB888)
            image.fill("red")

            def load():
                return disc_menu.thumbnails(
                    [path], [2], threading.Event(), data, cfg, [0]
                )[1][0]

            with (
                patch.object(engine, "video_stream", return_value=stream),
                patch.object(disc_menu.ClipFrames, "read", return_value=image) as read,
            ):
                load().fill("green")
                self.assertEqual(load(), image)
                self.assertEqual(read.call_count, 1)
                fields["thumbnail_frame"] = 2
                load()
                read.assert_called_with(2)
                path.write_bytes(b"changed")
                load()
                self.assertEqual(read.call_count, 3)

    def test_selection_changes_do_not_rebuild_lists_and_refresh_rescans_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefs = QSettings(str(Path(tmp) / "prefs.ini"), QSettings.IniFormat)
            prefs.setValue("folder", tmp)
            folder = Path(tmp) / "Tape"
            folder.mkdir()
            files = ["one.mp4", "two.mp4"]
            for name in [*files, "Original.mkv"]:
                (folder / name).write_bytes(b"clip")
            engine.save(
                folder,
                {
                    "cleaned": files,
                    "cleaned_ranges": [[0, 2], [2, 5]],
                    "title": "Test",
                    "created": "2026-01-01",
                    "mode": "Demo",
                    "video": "Demo",
                    "status": "Ready",
                    "notes": "",
                },
            )
            with (
                patch.object(app, "QSettings", return_value=prefs),
                patch.object(engine, "devices", return_value=([], [])),
            ):
                window = app.Window()
                self.addCleanup(window.close)
                window.refresh_library()
                with patch.object(window, "_clip_item", side_effect=AssertionError):
                    window.clips.item(0).setCheckState(Qt.Unchecked)
                    self.assertEqual(window.selected_disc_clips(), [1])
                    self.assertEqual(
                        window.disc_clips.item(0).checkState(), Qt.Unchecked
                    )
                    window.set_disc_checks(True)
                    self.assertEqual(window.clips.item(0).checkState(), Qt.Checked)
                    window.set_library_checks(False)
                    self.assertEqual(window.selected_disc_clips(), [])
                    window.disc_clips.item(1).setCheckState(Qt.Checked)
                    self.assertEqual(window.clips.item(1).checkState(), Qt.Checked)
                (folder / files[1]).write_bytes(bytes(300))
                window.refresh_library()
                self.assertEqual(window.selected_disc_clips(), [1])
                paths = discs.payload(folder, [1])
                self.assertEqual(
                    window.archive_estimate.estimate([1], 100),
                    (len(discs.plan(paths, 100)), sum(p.stat().st_size for p in paths)),
                )
                with self.assertRaises(ValueError):
                    discs.ArchiveEstimate(folder, ["../outside.mp4"]).estimate([0], 100)

    def test_original_disc_without_restoration(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefs = QSettings(str(Path(tmp) / "prefs.ini"), QSettings.IniFormat)
            prefs.setValue("folder", tmp)
            tape = Path(tmp) / "Tape"
            tape.mkdir()
            (tape / "Original.mkv").touch()
            data = {
                "title": "Original test",
                "created": "2026-01-01",
                "mode": "Demo",
                "video": "Demo",
                "status": "Original saved",
                "notes": "",
                "clips": [[0, 3], [7, 12]],
                "duration": 12,
            }
            engine.save(tape, data)
            with (
                patch.object(app, "open_settings", return_value=prefs),
                patch.object(engine, "devices", return_value=([], [])),
                patch.object(app.Window, "refresh_writer"),
            ):
                window = app.Window()
                self.addCleanup(window.close)
                window.refresh_library()
                self.assertTrue(window.to_disc.isEnabled())
                self.assertFalse(window.regen_clip.isEnabled())
                window.clips.item(0).setCheckState(Qt.Unchecked)
                window.dest.setText(tmp)
                window.to_disc.click()
                self.assertEqual(window.disc_mode(), "originals")
                self.assertEqual(window.disc_hd_options(), (True, False))
                self.assertEqual(window.selected_disc_clips(), [1])
                self.assertIn("Originals.iso", window.estimate.text())
                self.assertIn("00:00:05", window.estimate.text())
                self.assertEqual(window.space_left.text(), "24.73 GB left")
                self.assertIn("0.27 of 25 GB", window.space_used.text())
                self.assertTrue(window.menu_button.isEnabled())
                self.assertFalse(window.capacity.model().item(2).isEnabled())
                self.assertTrue(window.create.isEnabled())
                window.set_disc_checks(False)
                self.assertEqual(window.space_bar.value(), 0)
                self.assertEqual(window.space_left.text(), "25.00 GB left")
                self.assertFalse(window.create.isEnabled())
                self.assertFalse(window.menu_button.isEnabled())
                window.set_disc_checks(True)
                self.assertFalse(window.regen_clip.isEnabled())
                data.update(cleaned=["one.mp4", "two.mp4"], cleaned_ranges=data["clips"], status="Ready")
                engine.save(tape, data)
                window.refresh_library()
                window.kind.setCurrentIndex(window.kind.findData("video"))
                window.disc_clips.item(1).setCheckState(Qt.Unchecked)
                self.assertEqual(window.disc_hd_options(), (False, True))
                self.assertIn("59.94 fps", window.restored_1080p.text())
                window.kind.setCurrentIndex(window.kind.findData("both"))
                self.assertEqual(window.disc_hd_options(), (True, True))
                self.assertEqual(window.space_left.text(), "24.74 GB left per disc")
                window.original_1080p.setChecked(False)
                self.assertIn("720p originals + 1080p restored", window.estimate.text())
                window.restored_1080p.setChecked(False)
                self.assertIn("720p H.264", window.estimate.text())
                self.assertNotIn("BD-RE", window.estimate.text())
                window.original_1080p.setChecked(True)
                self.assertIn("1080p originals + 720p restored", window.estimate.text())
                window.kind.setCurrentIndex(window.kind.findData("originals"))
                self.assertEqual(window.selected_disc_clips(), [0])
                self.assertIn("Original.mkv", window.disc_clips.item(0).toolTip())
                window.clips.setCurrentRow(1)
                window.kind.setCurrentIndex(window.kind.findData("archive"))
                window.capacity.setCurrentIndex(2)
                window.kind.setCurrentIndex(window.kind.findData("both"))
                window.capacity.setCurrentIndex(1)
                with patch.object(window, "clean_again") as regenerate:
                    window.regenerate_selected_clip()
                    regenerate.assert_called_once_with(clip_index=1, clip_indices=[0])
                window.close()
                prefs.sync()
                saved = QSettings(prefs.fileName(), QSettings.IniFormat)
                with patch.object(app, "open_settings", return_value=saved):
                    reopened = app.Window()
                self.addCleanup(reopened.close)
                reopened.refresh_library()
                self.assertEqual(reopened.disc_mode(), "both")
                self.assertEqual(reopened.gb(), 50)
                self.assertEqual(reopened.dest.text(), tmp)
                self.assertEqual(reopened.disc_hd_options(), (True, False))
                self.assertEqual(reopened.selected_disc_clips(), [0])
                self.assertEqual(reopened.clips.currentRow(), 1)
                reopened.kind.setCurrentIndex(reopened.kind.findData("archive"))
                self.assertEqual(reopened.gb(), 100)
                data.update(cleaned_ranges=[[0, 2], [5, 12]])
                engine.save(tape, data)
                reopened.refresh_library()
                self.assertEqual(reopened.selected_disc_clips(), [0, 1])

    def test_video_capacity_tracks_authoring_limit(self):
        for capacity in [25 * discs.GB, 50 * discs.GB]:
            limit = discs.max_video_seconds(capacity)
            kbps, used = discs.video_budget(capacity, 3600)
            self.assertEqual(kbps, discs.MAX_VIDEO_KBPS)
            self.assertAlmostEqual(used / discs.GB, 9.033, places=3)
            for duration in (3600, limit / 2, limit):
                kbps, used = discs.video_budget(capacity, duration)
                self.assertLessEqual(used, capacity)
                self.assertEqual(kbps, discs.video_bitrate(capacity, duration))
            self.assertGreater(discs.video_budget(capacity, limit + 1)[1], capacity)
            with self.assertRaisesRegex(ValueError, "too long"):
                discs.video_bitrate(capacity, limit + 1)

    def test_archive_meter_uses_last_volume_and_file_placement(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefs = QSettings(str(Path(tmp) / "prefs.ini"), QSettings.IniFormat)
            prefs.setValue("folder", tmp)
            folder = Path(tmp) / "Tape"
            folder.mkdir()
            (folder / "Original.mkv").touch()
            engine.save(folder, {
                "title": "Test", "created": "2026-01-01", "status": "Ready", "mode": "Demo",
                "video": "Demo", "notes": "", "cleaned": ["a.mp4"], "cleaned_ranges": [[0, 1]],
            })
            with (
                patch.object(app, "open_settings", return_value=prefs),
                patch.object(engine, "devices", return_value=([], [])),
                patch.object(app.Window, "refresh_writer"),
            ):
                window = app.Window()
                self.addCleanup(window.close)
                window.refresh_library()
                self.assertEqual(window.space_left.text(), "Space unavailable")
                sizes = [(folder / "Original.mkv", 18 * discs.GB), (folder / "a.mp4", 9 * discs.GB)]
                with patch.object(discs.ArchiveEstimate, "sizes_for", return_value=sizes):
                    window.estimate_disc()
                    self.assertIn("disc 2 of 2", window.space_note.text())
                    self.assertEqual(window.space_left.text(), "15.74 GB left")
                    window.capacity.setCurrentIndex(1)
                    self.assertEqual(window.space_left.text(), "22.74 GB left")
                    self.assertTrue(window.space_note.isHidden())

    def test_multiple_tapes_selection_order_and_combined_capacity(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefs = QSettings(str(Path(tmp) / "prefs.ini"), QSettings.IniFormat)
            prefs.setValue("folder", tmp)
            prefs.setValue("disc/mode", "video")
            a, b, c = [Path(tmp) / name for name in ("Zoo", "Park", "Home")]
            for folder in (a, b, c):
                folder.mkdir()
                (folder / "Original.mkv").touch()
                data = {"title": folder.name, "created": "2026-01-01", "status": "Ready", "mode": "Demo",
                            "video": "Demo", "notes": "", "clips": [[0, 5], [6, 30006]]}
                if folder != c:
                    data.update(cleaned=["a.mp4", "b.mp4"], cleaned_ranges=data["clips"])
                engine.save(folder, data)
            with (
                patch.object(app, "open_settings", return_value=prefs),
                patch.object(engine, "devices", return_value=([], [])),
                patch.object(app.Window, "refresh_writer"),
            ):
                window = app.Window()
                self.addCleanup(window.close)
                window.refresh_library()
                window.dest.setText(tmp)
                self.assertEqual(window.disc_selection(), [(a, [0, 1])])
                self.assertTrue(window.create.isEnabled())

                def choose(dialog):
                    choices = dialog.findChild(app.QListWidget)
                    self.assertEqual(choices.count(), 2)
                    choices.item(0).setCheckState(Qt.Checked)
                    return 1

                with patch.object(app.QDialog, "exec", choose):
                    window.add_tapes.click()
                self.assertEqual(window.disc_selection(), [(a, [0, 1]), (b, [0, 1])])
                self.assertIn("too long", window.estimate.text())
                self.assertIn("GB over", window.space_left.text())
                self.assertEqual(window.space_bar.property("state"), "over")
                self.assertEqual(window.space_bar.value(), window.space_bar.maximum())
                self.assertFalse(window.create.isEnabled())
                window.capacity.setCurrentIndex(1)
                self.assertTrue(window.create.isEnabled())
                self.assertEqual(window.space_bar.property("state"), "reduced")
                self.assertIn("Bitrate reduced", window.space_note.text())
                self.assertIn("of 50 GB", window.space_used.text())
                window.disc_clips.item(1).setCheckState(Qt.Unchecked)
                window.disc_list.setCurrentRow(0)
                window.disc_clips.item(1).setCheckState(Qt.Unchecked)
                self.assertEqual(window.space_bar.property("state"), "normal")
                self.assertEqual(window.space_left.text(), "49.72 GB left")
                window.disc_clips.item(1).setCheckState(Qt.Checked)
                window.disc_list.setCurrentRow(1)
                window.tape_up.click()
                window.disc_list.setCurrentRow(1)
                window.disc_clips.item(0).setCheckState(Qt.Unchecked)
                self.assertEqual(window.disc_selection(), [(b, [0]), (a, [1])])
                self.assertIn("08:20:05", window.estimate.text())
                window.set_disc_checks(False)
                self.assertFalse(window.create.isEnabled())
                self.assertFalse(window.menu_button.isEnabled())
                window.disc_clips.item(1).setCheckState(Qt.Checked)
                window.close()
                prefs.sync()
                saved = QSettings(prefs.fileName(), QSettings.IniFormat)
                with patch.object(app, "open_settings", return_value=saved):
                    reopened = app.Window()
                self.addCleanup(reopened.close)
                reopened.refresh_library()
                self.assertEqual(reopened.disc_selection(), [(b, [0]), (a, [1])])
                self.assertEqual(reopened.disc_mode(), "video")
                reopened.list.setCurrentRow(2)
                self.assertEqual(reopened.to_disc.text(), "Add to disc")
                reopened.to_disc.click()
                self.assertEqual(reopened.disc_order, [b, a, c])
                self.assertEqual(reopened.disc_mode(), "originals")
                self.assertFalse(reopened.add_tapes.isEnabled())
                with patch.object(reopened, "start_job") as start, patch.object(discs, "build_selection") as build:
                    reopened.create.click()
                    reopened.tape_remove.click()
                    start.call_args.args[1](threading.Event(), None)
                    self.assertEqual(build.call_args.args[0], [(b, [0]), (a, [1]), (c, [0, 1])])
                self.assertEqual(reopened.disc_mode(), "video")
                reopened.tape_remove.click()
                self.assertEqual(reopened.disc_selection(), [(b, [0])])
                self.assertFalse(reopened.tape_remove.isEnabled())
                reopened.refresh_library()
                self.assertEqual(reopened.disc_selection(), [(b, [0])])

    def test_blend_and_levels_match_float_reference(self):
        rng = np.random.default_rng(42)
        base, detail = rng.integers(0, 256, (2, 144, 256, 3), np.uint8)
        y, sr = [cv.cvtColor(p, cv.COLOR_RGB2GRAY).astype("f") for p in (base, detail)]
        edges = np.abs(cv.Sobel(y, cv.CV_32F, 1, 0)) > 25
        ring = cv.dilate(edges.astype(np.uint8), np.ones((1, 11), np.uint8))
        dy = sr - y
        limit = 10.0 * (1 - ring.astype("f"))
        for mix in engine.DETAIL_BOOST.values():
            shift = (np.clip(dy, -3 - limit, 2 + limit) - dy) * mix
            rgb = base.astype("f") * (1 - mix) + detail.astype("f") * mix
            expected = np.clip(rgb + shift[..., None] + 0.5, 0, 255).astype(np.uint8)
            np.testing.assert_array_equal(
                restoration.clamp_sr_halos(base, detail, mix), expected
            )

        x = np.arange(256, dtype=np.uint8)[None, :]
        settings = {
            "mode": "v4",
            "gain": 1.054,
            "knee": 200,
            "black_pull": 3,
            "wb_u": 4.5,
            "wb_v": -2.5,
            "sat": 1.08,
        }
        for gain in (1.054, 1.0):
            settings["gain"] = gain
            luma, u, v = restoration.apply_levels(x, x, x, settings)
            np.testing.assert_array_equal(
                luma, restoration._build_luma_lut(settings)[x]
            )
            for color, key in ((u, "wb_u"), (v, "wb_v")):
                value = (x.astype("f") + settings[key] - 128) * settings["sat"] + 128.5
                np.testing.assert_array_equal(
                    color, np.clip(value, 16, 240).astype(np.uint8)
                )

    def test_cpu_pipeline_matches_serial_with_eof_and_segment_boundaries(self):
        rng = np.random.default_rng(43)
        base = rng.integers(16, 220, (288, 320), dtype=np.uint8)
        frames = [(base + i).tobytes() for i in range(8)]
        levels = {"shift": 12, "gain": 1.05, "sat": 1.07}

        def render(pool, segments):
            model = restoration.VideoRepair(320, 192, False)
            src, out = iter(frames), io.BytesIO()

            def read():
                raw = next(src, None)
                return model.frame(raw) if raw is not None else None

            prev, cur = None, read()
            for length in segments:
                pipeline = restoration.FramePipeline(model, read, out, levels, pool)
                for i in range(length or len(frames)):
                    prev, cur = (
                        cur,
                        pipeline.step(prev, cur, length - i if length else None),
                    )
                pipeline.drain()
            self.assertIsNone(cur)
            return out.getvalue()

        reference = render(None, [None])
        with ThreadPoolExecutor(3) as pool:
            self.assertEqual(render(pool, [None]), reference)
            self.assertEqual(render(pool, [1, 2, 5]), reference)

    def test_resume_truncates_at_first_bad_packet_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            segments = []
            for i in range(11):
                name = f"seg-{i:04}.mp4"
                (folder / name).touch()
                segments.append({"file": name, "start_frame": i * 5, "frames": 5})
            state = {"segments": segments}
            stop = threading.Event()
            stop.set()
            with self.assertRaises(InterruptedError):
                restoration._validate_segments(folder, state, stop)
            self.assertEqual(len(list(folder.iterdir())), 11)
            stop.clear()
            with patch.object(
                restoration,
                "probe_video_packets",
                lambda p: 4 if p.stem == "seg-0008" else 5,
            ):
                self.assertEqual(
                    restoration._validate_segments(folder, state, stop), 40
                )
            self.assertEqual(state["segments"], segments[:8])
            self.assertEqual(len(list(folder.iterdir())), 8)

    def test_stereo_selection_is_bit_exact_without_a_switch(self):
        raw = np.arange(480 * 4, dtype="<f4").reshape(480, 2, 2)
        for track in (0, 1):
            self.assertEqual(
                comparison.stereo(raw.tobytes(), track, track), raw[:, track].tobytes()
            )
