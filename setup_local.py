"""Rebuild the local runtime and create a double-clickable Windows shortcut."""

import hashlib
import shutil
import struct
import subprocess as sp  # nosemgrep: gitlab.bandit.B404
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
BIN = ENV / "Scripts"
TOOLS = ROOT / "tools"


def is_frozen():
    return bool(getattr(sys, "frozen", False))


def target_tools_dir():
    if is_frozen():
        import engine

        return engine.TOOLS
    return TOOLS
MODEL_URL = "https://github.com/AmusementClub/vs-mlrt/releases/download/model-20211209/dpir_v3.7z"
MODEL_SHA = "36efca77d215e8281140c94f22e0d461d2db368ebe0919ccde652bc10160e1f9"
DETAIL_URL = "https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx"
DETAIL_SHA = "1940a93ee08283a0a7286183186357b1688fe9fa8ede74604b424586aaddf112"
EXTRA_UPSCALERS = [
    (
        "vhs2hd-fp16.onnx",
        "https://huggingface.co/kortique/photoview-ai-models/resolve/db2b050bcecf5c9b9398b92dd4fba38f573c9ae6/permissive/2xVHS2HD-RealPLKSR.onnx",
        "beeb4ef3a2fc0e0f8660310bebf18a22ef7a387c352e1630526b14cef0729faa",
        True,
    ),
    (
        "nomos8k-sc-x4-fp16.onnx",
        "https://huggingface.co/crj/dl-ws/resolve/main/nomos8k_sc_x4.onnx",
        "2331f1186d98b65564b84e0d84f1bf4b932db4071f1683311adcec4666e5046b",
        True,
    ),
    (
        "4x-ultrasharp-fp16.onnx",
        "https://huggingface.co/Kim2091/UltraSharp/resolve/main/ONNX/4x-UltraSharp-fp16-opset17.onnx",
        "7295b39b71f1d5882fec1ae02f55227f7ca6516f92eae6920ab2a28a39cade73",
        False,
    ),
    (
        "4x-remacri-fp16.onnx",
        "https://huggingface.co/yuvraj108c/ComfyUI-Upscaler-Onnx/resolve/6ac3a94caf3d35586dd0f3dcfd87b2c8c647baae/4x_foolhardy_Remacri.onnx",
        "6bb362a994e57a256347fb7e7d347d85f9ef7149665804a8e13bff5828b37f35",
        True,
    ),
]


def download_model(url, destination):
    """Only fetch the pinned model sources, including HTTPS-only redirects."""
    if url not in {MODEL_URL, DETAIL_URL, *(item[1] for item in EXTRA_UPSCALERS)}:
        raise ValueError("Unknown model source.")
    sp.check_call(  # nosemgrep: gitlab.bandit.B603
        [
            "curl.exe",
            "--disable",
            "--fail",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--remove-on-error",
            "--output",
            str(destination),
            url,
        ]
    )


def prepare_model(tools=None):
    """Convert only the DRUNet convolution weights and tensor types to half precision."""
    import numpy as np
    import onnx

    tools = Path(tools) if tools is not None else target_tools_dir()
    tools.mkdir(parents=True, exist_ok=True)
    raw = tools / "drunet_gray.onnx"
    if not raw.exists():
        seven = Path(shutil.which("7z") or "C:/Program Files/7-Zip/7z.exe")
        if not seven.is_file():
            raise RuntimeError("Install 7-Zip to extract the local AI model.")
        archive = tools / "dpir_v3.7z"
        download_model(MODEL_URL, archive)
        if (
            hashlib.sha256(archive.read_bytes()).hexdigest()
            != "010d267c9f6321d2aa4b88d9c99c01db12c215ef708a50385beb8e49cce38445"
        ):
            raise RuntimeError("Unexpected model package checksum.")
        sp.check_call(  # nosemgrep: gitlab.bandit.B603
            [str(seven), "e", "-o" + str(tools), str(archive), "-ir!drunet_gray.onnx"]
        )
        archive.unlink()
    if hashlib.sha256(raw.read_bytes()).hexdigest() != MODEL_SHA:
        raise RuntimeError("Unexpected DRUNet model checksum.")
    net = onnx.load(raw)
    for weight in net.graph.initializer:
        half = onnx.numpy_helper.to_array(weight).astype(np.float16)
        weight.CopyFrom(onnx.numpy_helper.from_array(half, weight.name))
    for port in (net.graph.input[0], net.graph.output[0]):
        port.type.tensor_type.elem_type = onnx.TensorProto.FLOAT16
        for i, key in [(0, "batch"), (2, "height"), (3, "width")]:
            port.type.tensor_type.shape.dim[i].dim_param = key
    onnx.checker.check_model(net)
    onnx.save(net, tools / "drunet-fp16.onnx")


def prepare_detail_model(tools=None):
    """Download and convert realesr-general-x4v3 to half precision for DirectML."""
    import onnx
    from onnxconverter_common import float16

    tools = Path(tools) if tools is not None else target_tools_dir()
    tools.mkdir(parents=True, exist_ok=True)
    raw = tools / "realesr-general-x4v3.onnx"
    if not raw.exists():
        tmp = raw.with_suffix(".download")
        download_model(DETAIL_URL, tmp)
        tmp.replace(raw)
    if hashlib.sha256(raw.read_bytes()).hexdigest() != DETAIL_SHA:
        raw.unlink()
        raise RuntimeError("Unexpected detail model checksum.")
    net = onnx.load(raw)
    half = float16.convert_float_to_float16(net, keep_io_types=False)
    onnx.checker.check_model(half)
    onnx.save(half, tools / "realesr-general-x4v3-fp16.onnx")
    raw.unlink(missing_ok=True)


def prepare_upscalers(only=None, tools=None):
    """Download and verify optional OpenModelDB FP16 ONNX upscalers for DirectML."""
    import onnx
    from onnxconverter_common import float16

    tools = Path(tools) if tools is not None else target_tools_dir()
    tools.mkdir(parents=True, exist_ok=True)
    for out_name, url, sha, convert_fp16 in EXTRA_UPSCALERS:
        if only and out_name != only:
            continue
        target = tools / out_name
        if target.exists():
            continue
        tmp = tools / (out_name + ".download")
        download_model(url, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != sha:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Unexpected checksum for {out_name}.")
        net = onnx.load(tmp)
        if out_name == "vhs2hd-fp16.onnx":
            # Adapt the Photoview-AI export to Tapehouse's shared ONNX input name.
            for node in net.graph.node:
                for i, name in enumerate(node.input):
                    if name == "image":
                        node.input[i] = "input"
            net.graph.input[0].name = "input"
        if convert_fp16:
            net = float16.convert_float_to_float16(net, keep_io_types=False)
        onnx.checker.check_model(net)
        onnx.save(net, tmp)
        tmp.replace(target)


def write_ico(destination, sizes=(16, 24, 32, 48, 64, 128, 256)):
    """Render a crisp multi-resolution Windows ICO using PNG frames via Qt."""
    from PySide6.QtCore import QBuffer, QIODevice, Qt
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    from art import CORAL, PATHS

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect width="24" height="24" rx="5" fill="#16181b"/>'
        f'<path d="{PATHS["tape"]}" fill="none" stroke="{CORAL}" stroke-width="1.65" '
        'stroke-linecap="round" stroke-linejoin="round" transform="translate(2.4 2.4) scale(0.8)"/>'
        "</svg>"
    ).encode()
    renderer = QSvgRenderer(svg)
    frames = []
    for size in sizes:
        image = QImage(size, size, QImage.Format_ARGB32)
        image.fill(Qt.transparent)
        painter = QPainter(image)
        renderer.render(painter)
        painter.end()
        buf = QBuffer()
        buf.open(QIODevice.WriteOnly)
        image.save(buf, "PNG")
        frames.append((size, bytes(buf.data())))
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<HHH", 0, 1, len(frames))
    offset = 6 + 16 * len(frames)
    entries = []
    payload = bytearray()
    for size, data in frames:
        dim = 0 if size >= 256 else size
        entries.append(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset))
        payload.extend(data)
        offset += len(data)
    destination.write_bytes(header + b"".join(entries) + bytes(payload))


def shortcut():
    from PySide6.QtWidgets import QApplication
    from win32com.client import Dispatch

    _app = QApplication([])
    logo = TOOLS / "Tapehouse.ico"
    write_ico(logo)
    link = Dispatch("WScript.Shell").CreateShortcut(str(ROOT / "Tapehouse.lnk"))
    link.TargetPath = str(BIN / "pythonw.exe")
    link.Arguments = '"' + str(ROOT / "app.py") + '"'
    link.WorkingDirectory = str(ROOT)
    link.IconLocation = str(logo)
    link.Save()


def setup():
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        raise RuntimeError("Tapehouse requires 64-bit Python on Windows.")
    for name in ["ffmpeg", "ffprobe"]:
        if not shutil.which(name) and not (TOOLS / f"{name}.exe").exists():
            raise RuntimeError(
                f"{name} is missing. Put ffmpeg.exe and ffprobe.exe in the tools folder or on PATH."
            )
    if not (BIN / "python.exe").exists():
        venv.create(ENV, with_pip=True)
    sp.check_call(  # nosemgrep: gitlab.bandit.B603
        [
            str(BIN / "python.exe"),
            "-m",
            "pip",
            "install",
            "-r",
            str(ROOT / "requirements.txt"),
        ]
    )
    TOOLS.mkdir(exist_ok=True)
    sp.check_call(  # nosemgrep: gitlab.bandit.B603
        [str(BIN / "python.exe"), __file__, "shortcut"]
    )


def install_ai(tools=None):
    """Run inside Tapehouse's environment. Keep optional neural models out of core setup."""
    tools = Path(tools) if tools is not None else target_tools_dir()
    tools.mkdir(parents=True, exist_ok=True)
    if not (tools / "drunet_gray.onnx").exists() and not (
        shutil.which("7z") or Path("C:/Program Files/7-Zip/7z.exe").is_file()
    ):
        raise RuntimeError("Install 7-Zip, then try again. Fast restoration works without it.")
    if not is_frozen():
        sp.check_call(  # nosemgrep: gitlab.bandit.B603
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-r",
                str(ROOT / "requirements-ai.txt"),
            ]
        )
    if not (tools / "drunet-fp16.onnx").is_file():
        print("Preparing the DRUNet denoiser…", flush=True)
        prepare_model(tools)
    if not (tools / "realesr-general-x4v3-fp16.onnx").is_file():
        print("Preparing Real-ESRGAN…", flush=True)
        prepare_detail_model(tools)


def run_cli(args):
    if args == ["ai"]:
        install_ai()
    elif args == ["shortcut"]:
        shortcut()
    elif args == ["model"]:
        prepare_model()
    elif args == ["detail"]:
        prepare_detail_model()
    elif args == ["upscalers"]:
        prepare_upscalers()
    elif args == ["vhs2hd"]:
        prepare_upscalers("vhs2hd-fp16.onnx")
    else:
        setup()


if __name__ == "__main__":
    run_cli(sys.argv[1:])
