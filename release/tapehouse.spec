# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller onedir spec for Tapehouse (portable and installed Windows builds)."""

import os
import shutil
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules
from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo,
    StringFileInfo,
    StringStruct,
    StringTable,
    VarFileInfo,
    VarStruct,
    VSVersionInfo,
)

ROOT = Path(SPECPATH).resolve().parent
BUILD = ROOT / "build"
RAW_VERSION = os.environ.get("TAPEHOUSE_VERSION", "1.0.0")
PARTS = tuple((int(p) for p in RAW_VERSION.split(".")[:4]))
PARTS = (PARTS + (0, 0, 0, 0))[:4]
ICON_PATH = Path(os.environ.get("TAPEHOUSE_ICON", str(BUILD / "Tapehouse.ico")))


def find_ffmpeg_dir():
    configured = os.environ.get("TAPEHOUSE_FFMPEG_DIR")
    if configured:
        candidate = Path(configured)
        if (candidate / "ffmpeg.exe").is_file() and (candidate / "ffprobe.exe").is_file():
            return candidate
        raise FileNotFoundError(f"ffmpeg.exe/ffprobe.exe not found in {candidate}")
    found = shutil.which("ffmpeg")
    if found:
        candidate = Path(found).resolve().parent
        if (candidate / "ffprobe.exe").is_file():
            return candidate
    local_tools = ROOT / "tools"
    if (local_tools / "ffmpeg.exe").is_file() and (local_tools / "ffprobe.exe").is_file():
        return local_tools
    raise FileNotFoundError("Set TAPEHOUSE_FFMPEG_DIR or place ffmpeg.exe and ffprobe.exe on PATH.")


FFMPEG_DIR = find_ffmpeg_dir()

datas = [
    (str(ROOT / "theme.qss"), "."),
    (str(ROOT / "arrow.svg"), "."),
    (str(ROOT / "Restore.ps1"), "."),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "README.md"), "."),
    (str(ROOT / "tapehouse.local.example.json"), "."),
    # Bundled worker sources so frozen builds can sync and hash-verify SSH workers.
    (str(ROOT / "b70.py"), "."),
    (str(ROOT / "engine.py"), "."),
    (str(ROOT / "restoration.py"), "."),
    (str(ROOT / "worker_sync.py"), "."),
    (str(ICON_PATH), "."),
]
ffmpeg_notice = BUILD / "FFMPEG-SOURCE.txt"
if ffmpeg_notice.is_file():
    datas.append((str(ffmpeg_notice), "."))
datas += collect_data_files("bdmvkit")

binaries = [
    (str(FFMPEG_DIR / "ffmpeg.exe"), "tools"),
    (str(FFMPEG_DIR / "ffprobe.exe"), "tools"),
]
binaries += collect_dynamic_libs("onnxruntime")

hiddenimports = [
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtMultimedia",
    "PySide6.QtSvg",
    "PySide6.QtWidgets",
    "art",
    "b70",
    "bdmvkit",
    "bluray_video",
    "capture_worker",
    "comparison",
    "cryptography.hazmat.primitives.asymmetric.ed25519",
    "disc_menu",
    "discs",
    "engine",
    "menu_preview",
    "onnx",
    "onnx.checker",
    "onnx.numpy_helper",
    "onnxruntime",
    "processing",
    "pythoncom",
    "pywintypes",
    "restoration",
    "scene_review",
    "setup_local",
    "title_ai",
    "title_dialog",
    "title_worker",
    "updater",
    "win32api",
    "win32com",
    "win32com.client",
    "win32file",
    "win32job",
    "win32process",
    *collect_submodules("onnxconverter_common"),
]

excludes = [
    "PIL",
    "Pillow",
    "pytest",
    "ruff",
    "test_b70",
    "test_disc_menu",
    "test_hardware",
    "test_packaging",
    "test_performance",
    "test_processing",
    "test_setup_local",
    "test_tapehouse",
    "test_title_ai",
    "test_updater",
    "tkinter",
]

version_info = VSVersionInfo(
    ffi=FixedFileInfo(
        filevers=PARTS,
        prodvers=PARTS,
        mask=0x3F,
        flags=0x0,
        OS=0x40004,
        fileType=0x1,
        subtype=0x0,
        date=(0, 0),
    ),
    kids=[
        StringFileInfo(
            [
                StringTable(
                    "040904B0",
                    [
                        StringStruct("CompanyName", "ByzantineEmpress"),
                        StringStruct("FileDescription", "Tapehouse VHS Recorder"),
                        StringStruct("FileVersion", RAW_VERSION),
                        StringStruct("InternalName", "Tapehouse"),
                        StringStruct("LegalCopyright", "GPLv3 - Tapehouse contributors"),
                        StringStruct("OriginalFilename", "Tapehouse.exe"),
                        StringStruct("ProductName", "Tapehouse"),
                        StringStruct("ProductVersion", RAW_VERSION),
                    ],
                )
            ]
        ),
        VarFileInfo([VarStruct("Translation", [1033, 1200])]),
    ],
)

a = Analysis(
    [str(ROOT / "app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Tapehouse",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ICON_PATH),
    version=version_info,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="Tapehouse",
)
