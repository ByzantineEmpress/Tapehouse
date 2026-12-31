import itertools
import json
import os
import subprocess as sp  # nosemgrep: gitlab.bandit.B404
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
from win32com.shell import shell, shellcon

import app
import comparison
import discs
import engine as e
import restoration as restore


def seven_zip():
    folder = shell.SHGetFolderPath(0, shellcon.CSIDL_PROGRAM_FILES, None, 0)
    return Path(folder) / "7-Zip/7z.exe"


class TapeTests(unittest.TestCase):
    def test_comparison_offset_and_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            e.save(
                folder,
                {
                    "title": "Test",
                    "cleaned": ["one.mp4", "two.mp4"],
                    "cleaned_ranges": [[0, 2], [62.6, 77]],
                },
            )
            pair = comparison.Pair.clip(folder, 1)
            for cmd in comparison.commands(pair, 3.2, 50):
                offsets = [float(cmd[i + 1]) for i, arg in enumerate(cmd) if arg == "-ss"]
                self.assertEqual(offsets, [65.8, 3.2])
                self.assertEqual(float(cmd[cmd.index("-t") + 1]), 11.2)
            data = np.random.default_rng(8).normal(size=(480, 4)).astype("<f4")
            for track in [0, 1]:
                packet = comparison.stereo(data.tobytes(), track, 1 - track)
                pcm = np.frombuffer(packet, "<f4").reshape(-1, 2)
                np.testing.assert_array_equal(pcm[240:], data[240:, track * 2 : track * 2 + 2])
                np.testing.assert_array_equal(pcm[0], data[0, (1 - track) * 2 : (1 - track) * 2 + 2])

    def test_comparison_media(self):
        # The source turns blue after one second. A comparison starting there
        # must show blue on both sides and keep the two different tones separate.
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "Original.mkv"
            clip = Path(d) / "clip.mp4"
            for path, video, hz in [
                (src, "color=red:s=160x90:r=10:d=2,drawbox=c=blue:t=fill:enable='gte(t,1)'", 440),
                (clip, "color=blue:s=160x90:r=10:d=1", 880),
            ]:
                sp.run(
                    e.FF
                    + [
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        video,
                        "-f",
                        "lavfi",
                        "-i",
                        f"sine=f={hz}:r=48000:d=2",
                        "-shortest",
                        "-c:v",
                        "libx264",
                        "-c:a",
                        "aac",
                        str(path),
                    ],
                    check=True,
                    creationflags=e.HIDDEN,
                )
            pair = comparison.Pair(src, clip, 1, 0.5, "Example")
            v, a = comparison.commands(pair, 0.1, pair.validate())
            frame = np.frombuffer(sp.check_output(v, creationflags=e.HIDDEN), dtype=np.uint8).reshape(
                -1, comparison.H, 2 * comparison.W, 3
            )
            self.assertEqual(len(frame), 4)
            self.assertGreater(frame[..., 2].mean(), 240)
            pcm = sp.check_output(a, creationflags=e.HIDDEN)
            for i, hz in enumerate((440, 880)):
                selected = np.frombuffer(comparison.stereo(pcm, i, i), "<f4")[::2]
                peak = np.abs(np.fft.rfft(selected)).argmax() * 48000 / len(selected)
                self.assertAlmostEqual(peak, hz, delta=3)

    def test_compact_capture(self):
        for gpu in (True, False):
            with patch.object(e, "encoder_works", return_value=gpu):
                fmt = next(value for value in e.FORMATS if value.startswith("1080"))
                args = e.capture_cmd(e.Settings(mode=fmt), Path("test.mkv"))
                self.assertEqual(args[args.index("-c:v") + 1], "hevc_nvenc" if gpu else "libx264")
                self.assertEqual(args[args.index("-b:v") + 1], "9M")
                self.assertIn("flac", args)
                self.assertNotIn("ffv1", args)
                self.assertIn("-filter_complex", args)
                self.assertIn(
                    "[0:v:0]split=2[rec][prev]", args[args.index("-filter_complex") + 1]
                )
                self.assertEqual(args.count("0:v:0"), 0)

    def test_tear_repair(self):
        image = np.random.default_rng(7).integers(15, 240, (480, 720), dtype=np.uint8)
        damaged = image.copy()
        damaged[87:91] = np.roll(damaged[87:91], 10, axis=1)
        repaired, _ = restore.align_rows(damaged, image)
        np.testing.assert_array_equal(repaired, image)

    def test_adaptive_deripple_preserves_edge(self):
        base = np.full((120, 160), 90, dtype=np.uint8)
        base[60:] = 170
        rippled = base.copy()
        rippled[10:40:2] += 4
        rippled[11:40:2] -= 4
        cleaned = restore.adaptive_deripple(rippled, clamp=4.0, gain=0.75)
        self.assertLess(
            np.abs(cleaned[12:38].astype(float) - base[12:38]).mean(),
            np.abs(rippled[12:38].astype(float) - base[12:38]).mean() * 0.5,
        )
        np.testing.assert_array_equal(cleaned[58:62], base[58:62])

    def test_dropout_dehalo_and_levels(self):
        frame = np.full((120, 160), 100, dtype=np.uint8)
        frame[40, 20:50] = 220  # bright 1-px horizontal VHS dropout comet
        cleaned = restore.remove_dropouts(frame)
        self.assertLess(np.abs(cleaned[40, 22:48].astype(float) - 100.0).mean(), 2.0)
        # Edge step stays sharp
        step = np.full((120, 160), 60, dtype=np.uint8)
        step[60:, :] = 180
        np.testing.assert_array_equal(restore.remove_dropouts(step)[58:62], step[58:62])
        # Levels pull lifted blacks down without clipping
        y_in = np.full((40, 40), 50, dtype=np.uint8)
        u_in = np.full((20, 20), 140, dtype=np.uint8)
        v_in = np.full((20, 20), 120, dtype=np.uint8)
        y_out, u_out, v_out = restore.apply_levels(
            y_in, u_in, v_in, {"shift": 20.0, "gain": 1.1, "sat": 1.15}
        )
        self.assertLess(y_out.mean(), y_in.mean())
        self.assertGreater(u_out.mean(), u_in.mean())
        self.assertLess(v_out.mean(), v_in.mean())
        # Dehalo reduces bright overshoot beside a steep edge
        edge = np.full((80, 120), 50, dtype=np.uint8)
        edge[:, 60:] = 170
        edge[:, 58:60] = 235
        edge[:, 60:62] = 235
        dh = restore.dehalo_mild(edge, 0.7)
        self.assertLess(dh[:, 58:62].mean(), edge[:, 58:62].mean())
        # v4 soft-knee LUT prevents highlight clipping while pulling lifted blacks down
        y_hi = np.full((20, 20), 240, dtype=np.uint8)
        y_lo = np.full((20, 20), 50, dtype=np.uint8)
        lvl_v4 = {
            "mode": "v4",
            "black_pull": 15.0,
            "gain": 1.05,
            "knee": 200.0,
            "wb_u": 4.0,
            "wb_v": -2.0,
            "sat": 1.04,
        }
        yo_lo, uo, vo = restore.apply_levels(y_lo, u_in, v_in, lvl_v4)
        yo_hi, _, _ = restore.apply_levels(y_hi, u_in, v_in, lvl_v4)
        self.assertLess(yo_lo.mean(), y_lo.mean())
        self.assertLess(yo_hi.mean(), 236.0)
        self.assertGreater(uo.mean(), u_in.mean())
        self.assertLess(vo.mean(), v_in.mean())

    def test_chroma_alignment_and_working_size(self):
        y = np.zeros((160, 240), dtype=np.uint8)
        y[:, 80:160] = 200
        c = np.zeros((80, 120), dtype=np.uint8)
        c[:, 43:83] = 200  # shifted right by 3 px at chroma resolution
        shift, best, zero = restore.estimate_chroma_shift(y, c)
        self.assertEqual(shift, 3)
        self.assertGreater(best, zero + 0.2)
        aligned = restore.shift_plane(c, shift)
        self.assertEqual(restore.estimate_chroma_shift(y, aligned)[0], 0)
        bal = restore.get_profile("Balanced")
        self.assertEqual(restore.working_size(1920, 1080, 1920, True, bal), (1280, 720))
        self.assertEqual(restore.working_size(1920, 1080, 1440, True, bal), (960, 720))
        self.assertEqual(restore.working_size(1920, 1080, 1920, False, bal), (1920, 1080))

    def test_detail_conversion_matches_float_reference(self):
        values = np.arange(65536, dtype=np.uint16).view(np.float16).reshape(256, 256)
        values[~np.isfinite(values)] = 0
        out = np.stack([values, values.T, values[::-1]])
        for dtype in (np.float16, np.float32):
            channels = out.astype(dtype)
            rgb = channels.astype(np.float32).transpose(1, 2, 0)
            original = np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)
            for size in ((256, 256), (128, 128), (174, 110)):
                expected = cv.resize(original, size, interpolation=cv.INTER_AREA)
                np.testing.assert_array_equal(restore.detail_rgb(channels, size), expected)
            for invalid in (np.nan, np.inf, -np.inf):
                channels[2, -1, -1] = invalid
                with self.assertRaisesRegex(RuntimeError, "detail boost failed"):
                    restore.detail_rgb(channels, (128, 128))

    def test_model_inputs_match_original_precision(self):
        y = np.tile(np.arange(256, dtype=np.uint8), (194, 1))
        uv = np.full((97, 128), 128, dtype=np.uint8)
        with patch.object(Path, "exists", return_value=True):
            net = Mock()
            net.run.side_effect = lambda _, data: [data["input"]]
            denoiser = restore.NeuralDenoiser(256, 194, compile_net=lambda *_: net)
            booster = restore.DetailBooster(256, 194, 256, 194, 0.38, compile_net=lambda *_: net)
        denoiser(y)
        expected = (y.astype("f") * (1 / 255)).astype(np.float16)
        np.testing.assert_array_equal(denoiser.tensor[0, 0, :194], expected)
        np.testing.assert_array_equal(denoiser.tensor[0, 0, -1], expected[-1])
        base, tensor = booster.infer(y, uv, uv)
        small = cv.resize(base, (booster.sw, booster.sh), interpolation=cv.INTER_AREA)
        expected = small.astype(np.float16) * np.float16(1 / 255)
        np.testing.assert_array_equal(tensor, expected.transpose(2, 0, 1))

    def test_upscaler_specs_and_persistence(self):
        self.assertEqual(set(e.UPSCALERS), set(restore.UPSCALER_SPECS))
        self.assertEqual(e.Settings().upscaler, e.UPSCALERS[0])
        for name, (model_path, scale_in) in restore.UPSCALER_SPECS.items():
            self.assertGreater(scale_in, 0)
            self.assertLessEqual(scale_in, 1.0)
            if not model_path.is_file():
                continue
            import onnx

            meta = onnx.load(str(model_path), load_external_data=False)
            self.assertEqual(meta.graph.input[0].name, "input")
            self.assertEqual(meta.graph.input[0].type.tensor_type.elem_type, onnx.TensorProto.FLOAT16)
            dims = meta.graph.input[0].type.tensor_type.shape.dim
            overrides = {
                dims[axis].dim_param: val
                for axis, val in ((0, 1), (2, 270), (3, 360))
                if dims[axis].dim_param
            }
            if name == "Remacri (soft photo)":
                # Remacri swaps dim_param names; axis-based binding must still assign 270 to axis 2 and 360 to axis 3.
                self.assertEqual(overrides[dims[2].dim_param], 270)
                self.assertEqual(overrides[dims[3].dim_param], 360)
        summary = e.job_summary(
            {
                "job_id": "abc",
                "state": "paused",
                "options": {
                    "denoiser": e.DENOISERS[1],
                    "upscaler": e.UPSCALERS[1],
                    "detail_boost": "Balanced",
                },
                "clips_state": [{"index": 0, "total_frames": 100, "completed_frames": 50}],
            }
        )
        self.assertEqual(summary["denoiser"], e.DENOISERS[1])
        self.assertEqual(summary["upscaler"], e.UPSCALERS[1])
        self.assertEqual(summary["detail_boost"], "Balanced")
        self.assertEqual(set(e.DENOISERS), set(restore.DENOISER_SPECS))
        self.assertEqual(e.Settings().denoiser, e.DENOISERS[0])

    def test_luma_detail_conversion_and_guards(self):
        rng = np.random.default_rng(7)
        raw = rng.random((1, 24, 32), dtype=np.float32).astype(np.float16)
        ref = np.clip(raw[0].astype(np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        self.assertTrue(np.array_equal(restore.detail_luma(raw, (32, 24)), ref))
        resized = restore.detail_luma(raw, (16, 12))
        self.assertEqual(resized.shape, (12, 16))
        bad = raw.copy()
        bad[0, 3, 4] = np.float16("nan")
        with self.assertRaises(RuntimeError):
            restore.detail_luma(bad, (32, 24))
        bad_inf = raw.copy()
        bad_inf[0, 1, 2] = np.float16("inf")
        with self.assertRaises(RuntimeError):
            restore.detail_luma(bad_inf, (32, 24))
        self.assertIn("ArtCNN C4F32 (ultra-fast)", restore.LUMA_UPSCALERS)
        seen = []

        class FakeNet:
            def run(self, _outputs, inputs):
                seen.append(inputs["input"].shape)
                seen.append(float(inputs["input"].min()))
                return [np.full((1, 1, inputs["input"].shape[2] * 2, inputs["input"].shape[3] * 2), 0.5, np.float16)]

        with patch.object(Path, "exists", return_value=True):
            booster = restore.DetailBooster(
                256, 192, 256, 192, 0.38, "ArtCNN C4F32 (ultra-fast)",
                compile_net=lambda path, shape: (seen.append((path.name, shape)), FakeNet())[1],
            )
        # TV-range black (Y=16) must reach the luma upscaler as full-range black (0.0), not 16/255.
        y = np.full((192, 256), 16, np.uint8)
        uv = np.full((96, 128), 128, np.uint8)
        out = booster(y, uv, uv)
        self.assertEqual(len(out), 256 * 192 * 3 // 2)
        self.assertEqual(seen[0], ("artcnn-c4f32-fp16.onnx", (1, 1, 96, 128)))
        self.assertEqual(seen[1], (1, 1, 96, 128))
        self.assertEqual(seen[2], 0.0)

    def test_clip_restoration_badges_and_tracking(self):
        legacy_data = {
            "restoration": e.RESTORE[0],
            "strength": "Balanced",
            "cleaned": ["Clean-11111111/Clip-001.mp4", "Clean-11111111/Clip-002.mp4"],
            "cleaned_ranges": [[0.0, 5.0], [10.0, 15.0]],
        }
        badge, tip, kind = e.clip_status_badge(
            e.clip_restoration_info(legacy_data, "Clean-11111111/Clip-001.mp4")
        )
        self.assertEqual(kind, "legacy")
        self.assertIn("earlier", badge)
        self.assertIn("per-clip tracking", tip)
        self.assertEqual(e.tape_restoration_summary(legacy_data), "2 earlier pass")

        unfiltered = {**legacy_data, "restoration": e.RESTORE[2]}
        badge_u, _, kind_u = e.clip_status_badge(
            e.clip_restoration_info(unfiltered, "Clean-11111111/Clip-001.mp4")
        )
        self.assertEqual((badge_u, kind_u), ("No filters", "unrestored"))

        with tempfile.TemporaryDirectory() as d:
            tape = Path(d)
            (tape / "Original.mkv").write_bytes(b"orig")
            old_dir = tape / "Clean-11111111"
            old_dir.mkdir()
            (old_dir / "Clip-001.mp4").write_bytes(b"c1")
            (old_dir / "Clip-002.mp4").write_bytes(b"c2-old")
            e.save(
                tape,
                {
                    "title": "Mixed",
                    "status": "Ready",
                    **legacy_data,
                },
            )
            with (
                patch.object(e, "probe", return_value=20.0),
                patch(
                    "restoration.source_fingerprint",
                    return_value={
                        "size": 4,
                        "mtime_ns": 1,
                        "duration": 20.0,
                        "width": 640,
                        "height": 360,
                        "fps": "50/1",
                        "field_order": "progressive",
                    },
                ),
                patch(
                    "restoration.render_resumable",
                    side_effect=lambda src, dst, *a: dst.write_bytes(b"c2-new"),
                ),
            ):
                new_clip = e.clean(
                    tape,
                    threading.Event(),
                    lambda *a: None,
                    settings={
                        "restoration": e.RESTORE[0],
                        "strength": "Balanced",
                        "detail_boost": "Balanced",
                        "upscaler": e.UPSCALERS[1],
                        "auto_levels": True,
                    },
                    clip_index=1,
                )
            meta = e.load(tape)
            new_rel = new_clip.relative_to(tape).as_posix()
            badge_new, tip_new, kind_new = e.clip_status_badge(
                e.clip_restoration_info(meta, new_rel)
            )
            self.assertEqual(kind_new, "restored")
            self.assertEqual(badge_new, "Restored · Nomos8kSC")
            self.assertIn("Nomos8kSC (natural texture)", tip_new)
            self.assertIn("earlier pass", e.tape_restoration_summary(meta))
            self.assertIn("1/2 restored (v5)", e.tape_restoration_summary(meta))
            e.delete_cleaned(tape)
            self.assertNotIn("cleaned_info", e.load(tape))

    def test_multi_tape_video_menus_and_archive(self):
        from PySide6.QtCore import QThreadPool

        import disc_menu
        from bluray_video import chapter_times
        from menu_preview import MenuEditor

        qt = app.QApplication.instance() or app.QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root / "trip", root / "party"
            for tape, color, rate in [(first, "red", "50"), (second, "blue", "60000/1001")]:
                (tape / "Clean-deadbeef").mkdir(parents=True)
                clip = "Clean-deadbeef/Clip-001.mp4"
                sp.run(
                    e.FF + ["-v", "error", "-f", "lavfi", "-i", f"color={color}:s=320x180:r={rate}:d=2",
                            "-f", "lavfi", "-i", "sine=f=440:r=48000:d=2",
                            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "flac", str(tape / "Original.mkv"),
                            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(tape / clip)],
                    check=True, creationflags=e.HIDDEN,
                )
                e.save(tape, {"title": tape.name, "mode": f"{rate} fps", "status": "Ready",
                                  "cleaned": [clip], "cleaned_ranges": [[0, 2]]})
                cfg = disc_menu.read_settings(tape)
                cfg["clips"][disc_menu.clip_key(e.load(tape), 0)] = {"title": color}
                e.save_json(tape / disc_menu.SETTINGS, cfg)
            chosen = [(second, [0]), (first, [0])]
            editor = MenuEditor(None, *chosen[0], True, additional=chosen[1:])
            self.assertTrue(QThreadPool.globalInstance().waitForDone(10000))
            qt.processEvents()
            self.assertTrue(editor.pages, editor.info.text())
            self.assertEqual([editor.fields(i)["title"] for i in range(2)], ["blue", "red"])
            self.assertEqual(editor.originals[1], first / "Original.mkv")
            self.assertGreater(editor.thumbs[0].pixelColor(320, 180).blue(), 180)
            self.assertGreater(editor.thumbs[1].pixelColor(320, 180).red(), 180)
            with patch.object(editor, "play") as play:
                editor.activate("all")
                play.assert_called_with(0)
                self.assertEqual(editor.play_until, 2)
                editor.activate("tapes")
                self.assertEqual(editor.focus_id, "tape1")
                editor.activate()
                self.assertEqual(editor.play_until, 1)
                editor.activate("tape2")
                play.assert_called_with(1)
                editor.back()
                editor.activate("scenes")
                editor.activate("clip2")
                play.assert_called_with(1)
                self.assertEqual(editor.play_until, 0)
            editor.scene.setCurrentIndex(1)
            editor.name.setText("New title")
            editor.update_scene()
            editor.save()
            saved = disc_menu.MenuSelection([discs.VideoTape(p, idx, "originals")
                                             for p, idx in reversed(chosen)], True)
            self.assertEqual(disc_menu.caption(saved.data, saved.cfg, 0), ("New title", "trip"))
            self.assertEqual(disc_menu.caption(saved.data, saved.cfg, 1), ("blue", "party"))
            self.assertEqual(disc_menu.caption(e.load(first), disc_menu.read_settings(first), 0), ("red", ""))
            stop = threading.Event()
            out = discs.build_selection(chosen, root, 25, "both", stop, lambda *a: None)
            archive = discs.build_selection(chosen, root, 25, "archive", stop, lambda *a: None)
            self.assertEqual(len(list(archive.glob("*.iso"))), 1)
            self.assertEqual(len(list(out.glob("*.iso"))), 2)
            seven = seven_zip()
            if not seven.exists():
                return
            for name in ("Originals", "Restored"):
                ex = root / name
                sp.check_output([str(seven), "x", "-y", str(out / f"{name}.iso"), f"-o{ex}"])
                bd = ex / "BDMV"
                self.assertEqual(len(list((bd / "STREAM").glob("*.m2ts"))), 5)
                for n, rate in enumerate(["60000/1001", "50/1"], 1):
                    movie = bd / f"STREAM/{n:05}.m2ts"
                    self.assertEqual(e.video_stream(movie)["r_frame_rate"], rate)
                    self.assertEqual(chapter_times(bd / f"PLAYLIST/{n:05}.mpls"), [0])
                    scene = (bd / f"PLAYLIST/{n + 2:05}.mpls").read_bytes()
                    self.assertIn(f"{n:05}M2TS".encode(), scene)
                play_all = (bd / "PLAYLIST/00005.mpls").read_bytes()
                self.assertLess(play_all.index(b"00001M2TS"), play_all.index(b"00002M2TS"))
            ex = root / "extract"
            sp.check_output([str(seven), "x", "-y", str(next(archive.glob("*.iso"))), f"-o{ex}"])
            for n, (folder, _) in enumerate(chosen, 1):
                copy = ex / f"Tape-{n:03}"
                sp.check_output(["powershell.exe", "-NoProfile", "-File", str(copy / "Restore.ps1")])
                for path in discs.payload(folder):
                    # Windows may give TEMP an 8.3 alias while clip paths are already resolved.
                    relative = path.resolve().relative_to(folder.resolve())
                    self.assertEqual((copy / relative).read_bytes(), path.read_bytes())

    def test_two_disc_bluray_selected_clips(self):
        qt = app.QApplication.instance() or app.QApplication([])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tape = root / "tape"
            clean_dir = tape / "Clean-deadbeef"
            clean_dir.mkdir(parents=True)
            orig = tape / "Original.mkv"
            # 0-2s red, 2-4s green, 4-6s blue so we verify Clip 01 and Clip 03 without Clip 02.
            sp.run(
                e.FF
                + [
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    (
                        "color=red:s=320x180:r=50:d=6,"
                        + "drawbox=c=green:t=fill:enable='between(t,2,3.99)',"
                        + "drawbox=c=blue:t=fill:enable='gte(t,4)'"
                    ),
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=f=440:r=48000:d=6",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-pix_fmt",
                    "yuv420p",
                    "-g",
                    "25",
                    "-c:a",
                    "flac",
                    str(orig),
                ],
                check=True,
                creationflags=e.HIDDEN,
            )
            cleaned = []
            for idx, color in enumerate(("red", "green", "blue"), 1):
                clip = clean_dir / f"Clip-{idx:03}.mp4"
                sp.run(
                    e.FF
                    + [
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color={color}:s=320x180:r=50:d=2",
                        "-f",
                        "lavfi",
                        "-i",
                        "sine=f=880:r=48000:d=2",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-pix_fmt",
                        "yuv420p",
                        "-c:a",
                        "aac",
                        str(clip),
                    ],
                    check=True,
                    creationflags=e.HIDDEN,
                )
                cleaned.append(f"Clean-deadbeef/Clip-{idx:03}.mp4")
            e.save(
                tape,
                {
                    "title": "Two Disc Test",
                    "mode": "1080p  ·  50 fps",
                    "status": "Ready",
                    "cleaned": cleaned,
                    "cleaned_ranges": [[0.0, 2.0], [2.0, 4.0], [4.0, 6.0]],
                    "cleaned_info": {
                        cleaned[0]: {
                            "pipeline": e.RESTORE_PIPELINE,
                            "restoration": e.RESTORE[0],
                            "strength": "Balanced",
                            "detail_boost": "Balanced",
                            "upscaler": e.UPSCALERS[1],
                            "auto_levels": True,
                        },
                        cleaned[2]: {
                            "pipeline": e.RESTORE_PIPELINE,
                            "restoration": e.RESTORE[2],
                        },
                    },
                },
            )
            self.assertEqual(len(discs.payload(tape, [0, 2])), 4)
            import disc_menu

            cfg = disc_menu.read_settings(tape)
            cfg["clips"][disc_menu.clip_key(e.load(tape), 2)] = {
                "title": "The last frame",
                "thumbnail_frame": 99,
                "thumbnail_rate": "50",
            }
            e.save_json(tape / disc_menu.SETTINGS, cfg)
            with self.assertRaises(ValueError):
                discs.payload(tape, [])
            out = discs.build(tape, root, 25, "both", threading.Event(), lambda *a: None, [0, 2])
            orig_iso = out / "Originals.iso"
            rest_iso = out / "Restored.iso"
            info_txt = (out / "DISC_INFO.txt").read_text(encoding="utf8")
            self.assertTrue(orig_iso.is_file())
            self.assertTrue(rest_iso.is_file())
            self.assertIn("Restored.iso (1080p restored clips)", info_txt)
            self.assertIn("Clip 01", info_txt)
            self.assertIn("Clip 03", info_txt)
            self.assertNotIn("Clip 02", info_txt)
            self.assertIn("Restored · Nomos8kSC", info_txt)
            self.assertIn("No filters", info_txt)
            # A saved tape can make the same selection without any restored media.
            data = e.load(tape)
            data["clips"] = data["cleaned_ranges"]
            e.save(tape, data)
            e.delete_cleaned(tape)
            before = orig.read_bytes()
            from PySide6.QtCore import QThreadPool

            from menu_preview import MenuEditor

            editor = MenuEditor(None, tape, [0, 2], False, originals=True)
            self.assertTrue(QThreadPool.globalInstance().waitForDone(10000))
            qt.processEvents()
            self.assertTrue(editor.pages, editor.info.text())
            self.assertEqual(editor.source.currentText(), "Original video")
            self.assertEqual(editor.thumbs[0].size().toTuple(), (1920, 1080))
            self.assertEqual(editor.thumbs[1].size().toTuple(), (640, 360))
            self.assertEqual(editor.tracks[1].span, (4, 6))
            self.assertGreater(editor.thumbs[0].pixelColor(320, 180).red(), 180)
            self.assertGreater(editor.thumbs[1].pixelColor(320, 180).blue(), 180)
            editor.reject()
            single = discs.build(
                tape, root, 25, "originals", threading.Event(), lambda *a: None, [0, 2],
                original_1080p=False,
            )
            self.assertEqual(list(single.iterdir()), [single / "Originals.iso"])
            self.assertEqual(orig.read_bytes(), before)
            seven = seven_zip()
            if not seven.exists():
                return
            menu_streams = []
            for tag, iso in (("orig", orig_iso), ("rest", rest_iso), ("single", single / "Originals.iso")):
                ex = root / f"ex_{tag}"
                sp.check_output([str(seven), "x", "-y", str(iso), f"-o{ex}"])
                from bdmvkit.clip import read_clpi
                from bdmvkit.m2ts import stream_pids

                from bluray_video import chapter_times

                bd = ex / "BDMV"
                self.assertEqual(chapter_times(bd / "PLAYLIST/00001.mpls"), [0, 2])
                self.assertEqual(len(list((bd / "PLAYLIST").glob("*.mpls"))), 5)
                streams = [bd / f"STREAM/{i:05}.m2ts" for i in (2, 3)]
                for stream in streams:
                    self.assertEqual(stream_pids(stream)[0x1400], 0x91)
                    clip_info = read_clpi((bd / "CLIPINF" / f"{stream.stem}.clpi").read_bytes())
                    menu_video = next(s for s in clip_info.streams if s.kind == "video")
                    self.assertEqual(menu_video.attributes[1], 0x61)  # 1080p, 23.976 fps
                    # FFprobe can omit codec_type for the interactive graphics stream.
                    tracks = json.loads(e._probe_media(stream))["streams"]
                    picture = next(s for s in tracks if s.get("codec_type") == "video")
                    self.assertEqual((picture["width"], picture["height"]), (1920, 1080))
                    self.assertEqual(picture["field_order"], "progressive")
                    self.assertEqual(picture["r_frame_rate"], "24000/1001")
                menu_streams.append([s.read_bytes() for s in streams])
                m2ts = ex / "BDMV/STREAM/00001.m2ts"
                stream = e.video_stream(m2ts)
                self.assertEqual(stream["r_frame_rate"], "50/1")
                self.assertEqual(stream["field_order"], "progressive")
                self.assertEqual(restore.probe_video_packets(m2ts), 200)
                self.assertEqual(
                    (stream["width"], stream["height"], stream["level"]),
                    (1280, 720, 41) if tag == "single" else (1920, 1080, 42),
                )
                info = read_clpi((bd / "CLIPINF/00001.clpi").read_bytes())
                video = next(s for s in info.streams if s.kind == "video")
                self.assertEqual(video.attributes[1], 0x56 if tag == "single" else 0x66)
                self.assertAlmostEqual(e.probe(m2ts), 4.0, delta=0.45)
                for ts, chan in ((1.0, 0), (3.0, 2)):
                    raw = sp.check_output(
                        e.FF
                        + [
                            "-v",
                            "error",
                            "-i",
                            str(m2ts),
                            "-ss",
                            str(ts),
                            "-frames:v",
                            "1",
                            "-vf",
                            "scale=16:9",
                            "-f",
                            "rawvideo",
                            "-pix_fmt",
                            "rgb24",
                            "-",
                        ],
                        creationflags=e.HIDDEN,
                    )
                    rgb = np.frombuffer(raw, np.uint8).reshape(9, 16, 3)
                    self.assertGreater(rgb[..., chan].mean(), 180)
                    self.assertLess(rgb[..., 1].mean(), 60)
            self.assertTrue(menu_streams[0] == menu_streams[1])

    def test_gentle_hiss_preserves_quiet_tone(self):
        t = np.arange(48000 * 4) / 48000
        hiss = np.random.default_rng(7).normal(0, 0.002, len(t))
        tone = 0.00075 * np.sin(2 * np.pi * 6900 * t) * (t > 1) * (t < 2)
        source = np.column_stack([hiss + tone, hiss + tone]).astype("f")
        out = restore.suppress_hiss(source, 6)
        self.assertEqual(out.shape, source.shape)
        self.assertLess(np.std(out[t < 0.85, 0]), 0.75 * np.std(source[t < 0.85, 0]))
        self.assertAlmostEqual((out[:, 0] @ tone) / (source[:, 0] @ tone), 1, delta=0.05)
        np.testing.assert_array_equal(restore.suppress_hiss(source, 0), source)

    def test_burner_launch(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(discs.subprocess, "Popen") as regular,
        ):
            file = Path(d) / "Family video & audio.iso"
            file.touch()
            discs.burn(file)
            regular.assert_called_once()
            self.assertEqual(
                regular.call_args.args[0],
                [str(Path(discs.win32api.GetSystemDirectory()) / "isoburn.exe"), str(file.resolve())],
            )
            with self.assertRaises(ValueError):
                discs.burn(Path(__file__))
            regular.assert_called_once()

    def test_minute(self):
        b = e.Breaks()
        for i in range(200 * e.RATE):
            t = i / e.RATE
            _, stop = b.step(10 <= t < 70 or t >= 80, t)
            self.assertFalse(stop)
        self.assertTrue(b.step(True, 200)[1])
        self.assertEqual(b.clips(200), [[0, 10.4], [69.6, 80.4]])

    def test_leader_and_flash(self):
        b = e.Breaks()
        for t in range(250):
            self.assertFalse(b.step(True, t)[1])
        b.step(False, 250)
        b.step(True, 254)
        b.step(False, 256)
        self.assertEqual(b.clips(300), [[249.6, 300]])

    def test_signal(self):
        n = e.WIDTH * e.HEIGHT
        self.assertTrue(e.blue(bytes([20, 44, 182]) * n))
        self.assertFalse(e.blue(bytes([11, 22, 24]) * n))
        self.assertFalse(e.blue(bytes([0, 0, 255, 10, 100, 169]) * (n // 2)))

    def test_split(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "Original.mkv"
            file.write_bytes(bytes(range(255)))
            volumes = discs.plan([file], 100)
            self.assertEqual(len(volumes), 3)
            self.assertEqual(volumes[-1][0][2:], (200, 55))

    def test_delete_cleaned_and_tape(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tape = root / "tape-1"
            tape.mkdir()
            (tape / "Original.mkv").write_bytes(b"orig")
            clean_dir = tape / "Clean-deadbeef"
            clean_dir.mkdir()
            (clean_dir / "Clip-001.mp4").write_bytes(b"clip1")
            preview = tape / "Preview-0123abcd.mp4"
            preview.write_bytes(b"prev")
            e.save(
                tape,
                {
                    "title": "Family",
                    "status": "Ready",
                    "cleaned": ["Clean-deadbeef/Clip-001.mp4"],
                    "cleaned_ranges": [[0.0, 2.0]],
                },
            )
            freed = e.delete_cleaned(tape)
            self.assertEqual(freed, 9)
            self.assertTrue((tape / "Original.mkv").is_file())
            self.assertFalse(clean_dir.exists())
            self.assertFalse(preview.exists())
            meta = e.load(tape)
            self.assertEqual(meta["status"], "Original saved")
            self.assertNotIn("cleaned", meta)
            with self.assertRaises(ValueError):
                e.delete_tape(root, root.parent, permanent=True)
            with patch("win32com.shell.shell.SHFileOperation", return_value=(0, False)) as sh:
                # Existence check raises because the mock does not actually remove the folder.
                with self.assertRaises(OSError):
                    e.delete_tape(root, tape, permanent=False)
                sh.assert_called_once()
            e.delete_tape(root, tape, permanent=True)
            self.assertFalse(tape.exists())

    def test_regenerate_single_clip(self):
        with tempfile.TemporaryDirectory() as d:
            tape = Path(d)
            (tape / "Original.mkv").write_bytes(b"orig")
            old_dir = tape / "Clean-11111111"
            old_dir.mkdir()
            (old_dir / "Clip-001.mp4").write_bytes(b"c1")
            (old_dir / "Clip-002.mp4").write_bytes(b"c2-old")
            e.save(
                tape,
                {
                    "title": "Two clips",
                    "status": "Ready",
                    "cleaned": ["Clean-11111111/Clip-001.mp4", "Clean-11111111/Clip-002.mp4"],
                    "cleaned_ranges": [[0.0, 5.0], [10.0, 15.0]],
                },
            )
            with (
                patch.object(e, "probe", return_value=20.0),
                patch(
                    "restoration.source_fingerprint",
                    return_value={
                        "size": 4,
                        "mtime_ns": 1,
                        "duration": 20.0,
                        "width": 640,
                        "height": 360,
                        "fps": "50/1",
                        "field_order": "progressive",
                    },
                ),
                patch(
                    "restoration.render_resumable",
                    side_effect=lambda src, dst, *a: dst.write_bytes(b"c2-new"),
                ),
            ):
                new_clip = e.clean(
                    tape,
                    threading.Event(),
                    lambda *a: None,
                    settings={"strength": "Light"},
                    clip_index=1,
                )
            meta = e.load(tape)
            self.assertEqual(meta["cleaned"][0], "Clean-11111111/Clip-001.mp4")
            self.assertEqual(meta["cleaned"][1], new_clip.relative_to(tape).as_posix())
            self.assertTrue(new_clip.name == "Clip-002.mp4")
            self.assertTrue((old_dir / "Clip-002.mp4").is_file())
            self.assertEqual(new_clip.read_bytes(), b"c2-new")

    def test_regenerate_multiple_selected_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            tape = Path(d)
            (tape / "Original.mkv").write_bytes(b"orig")
            old_dir = tape / "Clean-11111111"
            old_dir.mkdir()
            old_rels = [f"Clean-11111111/Clip-{i:03}.mp4" for i in (1, 2, 3)]
            for idx, rel in enumerate(old_rels, 1):
                (tape / rel).write_bytes(f"old-{idx}".encode())
            e.save(
                tape,
                {
                    "title": "Three clips",
                    "status": "Ready",
                    "cleaned": old_rels,
                    "cleaned_ranges": [[0.0, 5.0], [10.0, 15.0], [20.0, 25.0]],
                    "cleaned_info": {
                        old_rels[1]: {
                            "pipeline": "v5",
                            "restoration": e.RESTORE[0],
                            "strength": "Light",
                            "detail_boost": "Off",
                            "upscaler": e.UPSCALERS[0],
                        }
                    },
                },
            )
            rendered = []
            pause = threading.Event()

            def fake_render(src, dst, start, end, opts, work_dir, state, save_state, stop, p_evt, emit, cache):
                if p_evt is not None and p_evt.is_set():
                    raise e.PausedError("Paused before clip.")
                rendered.append(dst.name)
                dst.write_bytes(f"new-{dst.name}".encode())
                state["status"] = "done"
                state["completed_frames"] = state["total_frames"]
                save_state()
                if dst.name == "Clip-001.mp4" and p_evt is not None:
                    p_evt.set()

            fp = {
                "size": 4,
                "mtime_ns": 1,
                "duration": 30.0,
                "width": 640,
                "height": 360,
                "fps": "50/1",
                "field_order": "progressive",
            }
            with (
                patch.object(e, "probe", return_value=5.0),
                patch("restoration.source_fingerprint", return_value=fp),
                patch("restoration.render_resumable", side_effect=fake_render),
            ):
                with self.assertRaises(ValueError):
                    e.clean(tape, threading.Event(), lambda *a: None, clip_indices=[])
                with self.assertRaises(e.PausedError):
                    e.clean(
                        tape,
                        threading.Event(),
                        lambda *a: None,
                        settings={
                            "restoration": e.RESTORE[0],
                            "strength": "Balanced",
                            "detail_boost": "Balanced",
                            "upscaler": e.UPSCALERS[1],
                        },
                        clip_indices=[2, 0, 0],
                        pause=pause,
                    )
                found = e.find_resumable_job(tape)
                self.assertIsNotNone(found)
                _, job = found
                self.assertEqual(job["kind"], "selected")
                self.assertEqual(job["clip_indices"], [0, 2])
                self.assertEqual(rendered, ["Clip-001.mp4"])
                self.assertEqual(e.load(tape)["cleaned"], old_rels)

                # Resume must skip already-completed Clip-001.mp4 and render only Clip-003.mp4.
                rendered.clear()
                e.clean(tape, threading.Event(), lambda *a: None, resume=True)

            self.assertEqual(rendered, ["Clip-003.mp4"])
            self.assertIsNone(e.find_resumable_job(tape))
            meta = e.load(tape)
            self.assertEqual(meta["cleaned"][1], old_rels[1])
            self.assertTrue(meta["cleaned"][0].endswith("/Clip-001.mp4"))
            self.assertTrue(meta["cleaned"][2].endswith("/Clip-003.mp4"))
            self.assertNotEqual(meta["cleaned"][0], old_rels[0])
            self.assertNotEqual(meta["cleaned"][2], old_rels[2])
            self.assertEqual(meta["cleaned_info"][old_rels[1]]["strength"], "Light")
            self.assertEqual(meta["cleaned_info"][meta["cleaned"][0]]["upscaler"], e.UPSCALERS[1])
            self.assertEqual(meta["cleaned_info"][meta["cleaned"][2]]["upscaler"], e.UPSCALERS[1])
            self.assertNotIn(old_rels[0], meta["cleaned_info"])
            self.assertNotIn(old_rels[2], meta["cleaned_info"])

    def test_structured_progress_across_clips(self):
        with tempfile.TemporaryDirectory() as d:
            tape = Path(d)
            (tape / "Original.mkv").write_bytes(b"orig")
            e.save(
                tape,
                {
                    "title": "Progress",
                    "status": "Original saved",
                    "clips": [[0.0, 10.0], [20.0, 50.0]],
                },
            )
            events = []

            def fake_render(src, dst, start, end, opts, work_dir, state, save_state, stop, pause, emit, cache):
                emit({"title": "Cleaning audio", "detail": "00:00:05", "fraction": 0.5})
                frames = state["total_frames"]
                emit({
                    "title": "AI restoration (Balanced)", "detail": "Frame complete", "fraction": 1.0,
                    "frames_done": frames, "session_frames": frames, "frames_per_second": 5,
                })
                dst.write_bytes(b"mp4")

            with (
                patch.object(e, "probe", return_value=60.0),
                patch(
                    "restoration.source_fingerprint",
                    return_value={
                        "size": 4,
                        "mtime_ns": 1,
                        "duration": 60.0,
                        "width": 640,
                        "height": 360,
                        "fps": "50/1",
                        "field_order": "progressive",
                    },
                ),
                patch("restoration.render_resumable", side_effect=fake_render),
            ):
                e.clean(tape, threading.Event(), lambda k, v: events.append((k, v)))
            fracs = [v["fraction"] for k, v in events if k == "progress"]
            self.assertEqual(len(fracs), 4)
            self.assertEqual(fracs, sorted(fracs))
            self.assertAlmostEqual(fracs[1], 0.25, places=3)
            self.assertAlmostEqual(fracs[-1], 1.0, places=3)
            self.assertIn("Clip 2 of 2", events[-1][1]["title"])
            self.assertIn("00:05:00 left in batch", events[1][1]["detail"])

    def test_pause_resume_and_crash_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            tape = Path(d)
            orig = tape / "Original.mkv"
            sp.run(
                e.FF
                + [
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=320x180:r=30:d=4",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=f=440:r=48000:d=4",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-g",
                    "15",
                    "-c:a",
                    "flac",
                    str(orig),
                ],
                check=True,
                creationflags=e.HIDDEN,
            )
            e.save(
                tape,
                {
                    "title": "Resume test",
                    "status": "Original saved",
                    "clips": [[0.0, 2.0], [2.0, 4.0]],
                    "restoration": "Fast restoration",
                    "strength": "Balanced",
                    "hiss": "Gentle",
                    "edge": 0,
                    "correct_aspect": False,
                },
            )
            pause = threading.Event()
            orig_render = restore.render_resumable

            def pause_early(*args, **kwargs):
                return orig_render(*args, chunk_frames=25, **kwargs)

            def on_event(kind, value):
                if kind == "progress" and isinstance(value, dict) and (
                    "Frame 18" in value.get("detail", "") or "Frame 20" in value.get("detail", "")
                ):
                    pause.set()

            with (
                patch("restoration.render_resumable", side_effect=pause_early),
                self.assertRaises(e.PausedError),
            ):
                e.clean(tape, threading.Event(), on_event, pause=pause)

            found = e.find_resumable_job(tape)
            self.assertIsNotNone(found)
            job_path, job = found
            self.assertEqual(job["state"], "paused")
            seg_count_before = len(job["clips_state"][0]["segments"])
            self.assertGreaterEqual(seg_count_before, 1)
            good_frames = job["clips_state"][0]["completed_frames"]
            self.assertGreater(good_frames, 0)
            self.assertLess(good_frames, 60)

            # Simulate a power loss: corrupt tail segment + orphan .tmp file
            work_dir = job_path.parent / job["clips_state"][0]["work"]
            bogus_name = f"seg-{seg_count_before:04}.mp4"
            (work_dir / bogus_name).write_bytes(b"corrupt-mp4-data")
            (work_dir / "seg-9999.mp4.tmp").write_bytes(b"partial")
            job["clips_state"][0]["segments"].append(
                {"file": bogus_name, "start_frame": good_frames, "frames": 15}
            )
            job["clips_state"][0]["completed_frames"] = good_frames + 15
            e.save_json(job_path, job)

            # Source mismatch must refuse resume
            with (
                patch(
                    "restoration.source_fingerprint",
                    return_value={
                        "size": 1,
                        "mtime_ns": 1,
                        "width": 320,
                        "height": 180,
                        "fps": "30/1",
                    },
                ),
                self.assertRaises(RuntimeError),
            ):
                e.clean(tape, threading.Event(), lambda *a: None, resume=True)

            # Clean resume recovers back to last valid segment and finishes cleanly
            with patch("restoration.render_resumable", side_effect=pause_early):
                e.clean(tape, threading.Event(), lambda *a: None, resume=True)

            self.assertIsNone(e.find_resumable_job(tape))
            meta = e.load(tape)
            self.assertEqual(meta["status"], "Ready")
            self.assertEqual(len(meta["cleaned"]), 2)
            for rel in meta["cleaned"]:
                clip_path = tape / rel
                self.assertEqual(restore.probe_video_packets(clip_path), 60)
                self.assertAlmostEqual(e.probe(clip_path), 2.0, delta=0.15)
                pts_raw = sp.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "packet=dts_time",
                        "-of",
                        "csv=p=0",
                        str(clip_path),
                    ],
                    creationflags=e.HIDDEN,
                ).decode().splitlines()
                dts = [float(x) for x in pts_raw if x]
                self.assertTrue(all(b > a for a, b in itertools.pairwise(dts)))

    @unittest.skipUnless(
        os.getenv("TAPEHOUSE_INTEGRATION"), "Set TAPEHOUSE_INTEGRATION=1 to run the demo"
    )
    def test_ui_to_discs(self):
        qt = app.QApplication.instance() or app.QApplication([])
        errors = []

        def wait_for(condition, seconds=90):
            end = time.monotonic() + seconds
            while not condition():
                qt.processEvents()
                self.assertLess(time.monotonic(), end)
                self.assertFalse(errors, errors)
                # Yield to the Qt event loop while the UI test waits.
                # nosemgrep: python.lang.best-practice.sleep.arbitrary-sleep
                time.sleep(0.025)

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(app, "open_settings", return_value=app.QSettings(
                str(Path(d) / "prefs.ini"), app.QSettings.IniFormat
            )),
            patch.object(app, "open_path"),
            patch.object(app.QMessageBox, "warning", side_effect=lambda *args: errors.append(args[-1])),
        ):
            w = app.Window()
            w.setAttribute(app.Qt.WA_DontShowOnScreen)
            w.root = Path(d)
            w.show()
            w.video.setCurrentText(e.DEMO)
            w.name.setText("UI test")
            w.preview.click()
            wait_for(lambda: w.screen.picture is not None)
            w.record.click()
            wait_for(lambda: w.stack.currentIndex() == 1 and not w.mode)
            self.assertEqual(w.list.count(), 1)
            self.assertEqual(w.clips.count(), 2)
            tape = w.selected()
            self.assertEqual(e.load(tape)["title"], "UI test")
            w.to_disc.click()
            self.assertEqual(w.disc_tape.currentData(), tape)
            from menu_preview import MenuEditor

            w.kind.setCurrentIndex(2)
            self.assertTrue(w.menu_button.isEnabled())
            editor = MenuEditor(w, tape, w.selected_disc_clips(), True)
            editor.setAttribute(app.Qt.WA_DontShowOnScreen)
            editor.show()
            wait_for(lambda: editor.pages, 10)
            editor.move_selection("right")
            editor.activate()
            self.assertEqual(editor.current, "page1")
            editor.move_selection("right")
            self.assertEqual(editor.focus_id, "clip2")
            self.assertEqual(editor.scene.currentIndex(), 1)
            editor.review.click()
            editor.timeline.setValue(editor.track.count - 1)
            editor.prev_frame.click()
            wait_for(lambda: editor.pick.isEnabled(), 10)
            frame = editor.track.count - 2
            self.assertEqual(editor.timeline.value(), frame)
            editor.pick.click()
            editor.name.setText("Second scene")
            editor.update_scene()
            self.assertEqual(editor.playing, 1)
            self.assertEqual(editor.fields(1)["thumbnail_frame"], frame)
            editor.back()
            self.assertEqual(editor.scene.currentIndex(), 1)
            editor.back()
            self.assertEqual(editor.current, "home")
            editor.save()
            self.assertTrue((tape / "DiscMenu.json").is_file())
            w.dest.setText(d)
            seven = seven_zip()
            originals = w.kind.findData("originals")
            restored = w.kind.findData("video")
            for kind in [originals, 0, restored]:
                w.kind.setCurrentIndex(kind)
                self.assertEqual(w.original_1080p.isHidden(), kind != originals)
                self.assertEqual(w.restored_1080p.isHidden(), kind != restored)
                if kind in (originals, restored):
                    option = w.original_1080p if kind == originals else w.restored_1080p
                    self.assertTrue(option.isChecked())
                    self.assertIn("1080p H.264", w.estimate.text())
                    self.assertIn("BD-RE", w.estimate.text())
                w.estimate_disc()
                self.assertEqual(w.menu_button.isHidden(), kind == 0)
                w.create.click()
                wait_for(lambda: not w.mode)
                self.assertTrue(list(w.result.glob("*.iso")))
                self.assertEqual(w.burn_originals.isHidden(), kind != originals)
                self.assertEqual(w.burn_restored.isHidden(), kind != restored)
                if kind == restored:
                    with patch.object(discs, "burn") as burn:
                        w.burn_restored.click()
                        burn.assert_called_once_with(w.result / "Blu-ray Video.iso")
                if kind == originals:
                    if seven.exists():
                        check = Path(d) / "originals-check"
                        sp.check_output([str(seven), "x", "-y", str(w.result / "Originals.iso"), f"-o{check}"])
                        stream = e.video_stream(check / "BDMV/STREAM/00001.m2ts")
                        self.assertEqual((stream["width"], stream["height"]), (1920, 1080))
                        self.assertEqual(stream["r_frame_rate"], "60000/1001")
                        self.assertEqual(stream["field_order"], "progressive")
                    with patch.object(discs, "burn") as burn:
                        w.burn_originals.click()
                        burn.assert_called_once_with(w.result / "Originals.iso")
            w.close()
            if not seven.exists():
                return
            out = Path(d) / "verify"
            with patch.object(discs, "RESERVE", 1_500_000):
                split = Path(d) / "split"
                split.mkdir()
                discs.archive(tape, split, 5_000_000, threading.Event(), lambda *a: None)
                self.assertGreater(len(list(split.glob("*.iso"))), 1)
            for iso in [*split.glob("*.iso"), *w.result.glob("*.iso")]:
                sp.check_output([str(seven), "x", "-y", str(iso), "-o" + str(out)])
            sp.check_output(["powershell.exe", "-NoProfile", "-File", str(out / "Restore.ps1")])
            self.assertEqual((out / "Original.mkv").read_bytes(), (tape / "Original.mkv").read_bytes())
            self.assertTrue(all(path.exists() for path in discs.payload(out)))
            movie = out / "BDMV/STREAM/00001.m2ts"
            self.assertAlmostEqual(e.probe(movie), 11.2, delta=0.5)
            stream = e.video_stream(movie)
            self.assertEqual((stream["width"], stream["height"]), (1920, 1080))
            self.assertEqual(stream["r_frame_rate"], "60000/1001")
            self.assertEqual(stream["field_order"], "progressive")


if __name__ == "__main__":
    unittest.main()
