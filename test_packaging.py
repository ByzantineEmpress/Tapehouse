"""Unit tests for frozen/portable/installed paths, CLI dispatch, and packaging helpers."""

import io
import json
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import app
import b70
import capture_worker
import engine
import setup_local
import title_ai
from release import build


class PackagingHelperTests(unittest.TestCase):
    def test_normalize_version(self):
        self.assertEqual(build.normalize_version("v1"), ("v1", "1.0.0"))
        self.assertEqual(build.normalize_version("1"), ("v1", "1.0.0"))
        self.assertEqual(build.normalize_version("v1.2"), ("v1.2", "1.2.0"))
        self.assertEqual(build.normalize_version("v1.2.3"), ("v1.2.3", "1.2.3"))
        for bad in ("", "alpha", "v1.2.3.4", "v1-beta", "../v1"):
            with self.assertRaises(ValueError):
                build.normalize_version(bad)

    def test_frozen_portable_and_installed_paths(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d).resolve()
            exe = base / "Tapehouse.exe"
            exe.write_bytes(b"")
            internal = base / "_internal"
            internal.mkdir()
            with (
                patch.object(sys, "frozen", True, create=True),
                patch.object(sys, "executable", str(exe)),
                patch.object(sys, "_MEIPASS", str(internal), create=True),
                patch.dict("os.environ", {"LOCALAPPDATA": str(base / "local")}),
            ):
                self.assertTrue(engine.is_frozen())
                self.assertFalse(engine.is_portable())
                self.assertEqual(engine.resource_dir(), internal)
                self.assertEqual(engine.app_dir(), base)
                self.assertEqual(engine.data_dir(), base / "local" / "Tapehouse")
                self.assertEqual(capture_worker.worker_command(), [str(exe), "--capture-worker"])
                self.assertEqual(
                    title_ai.local_worker_command(8080),
                    [str(exe), "--title-worker", "pictures", "8080"],
                )
                (base / "portable.txt").write_text("portable\n", encoding="utf-8")
                self.assertTrue(engine.is_portable())
                self.assertEqual(engine.data_dir(), base)

    def test_portable_settings_path_matches_mode(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d).resolve()
            with patch.object(engine, "is_portable", return_value=False):
                self.assertIsNone(engine.portable_settings_path())
            with (
                patch.object(engine, "is_portable", return_value=True),
                patch.object(engine, "DATA_DIR", base),
            ):
                self.assertEqual(engine.portable_settings_path(), base / "Tapehouse.ini")

    def test_frozen_install_ai_skips_pip(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(setup_local, "is_frozen", return_value=True),
            patch.object(setup_local.sp, "check_call") as run,
            patch.object(setup_local, "prepare_model") as prep_model,
            patch.object(setup_local, "prepare_detail_model") as prep_detail,
        ):
            tools = Path(d)
            (tools / "drunet_gray.onnx").write_bytes(b"present")
            setup_local.install_ai(tools)
            run.assert_not_called()
            prep_model.assert_called_once_with(tools)
            prep_detail.assert_called_once_with(tools)

    def test_cli_version_and_self_test(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(app.dispatch_cli(["--version"]), 0)
        self.assertEqual(out.getvalue().strip(), f"Tapehouse {engine.VERSION}")

        out = io.StringIO()
        with redirect_stdout(out):
            code = app.dispatch_cli(["--self-test"])
        report = json.loads(out.getvalue())
        self.assertEqual(code, 0, report)
        self.assertTrue(report["ok"])
        self.assertEqual(report["version"], engine.VERSION)

    def test_build_ico_has_multiple_png_frames(self):
        app.QApplication.instance() or app.QApplication([])
        with tempfile.TemporaryDirectory() as d:
            ico = Path(d) / "Tapehouse.ico"
            setup_local.write_ico(ico, sizes=(16, 48, 256))
            raw = ico.read_bytes()
            reserved, icon_type, count = struct.unpack_from("<HHH", raw, 0)
            self.assertEqual((reserved, icon_type, count), (0, 1, 3))
            self.assertGreater(len(raw), 100)

    def test_b70_tools_dir_source_mode(self):
        self.assertEqual(b70.tools_dir(), b70.ROOT / "tools")
