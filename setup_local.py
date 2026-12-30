"""Rebuild the local runtime and create a double-clickable Windows shortcut."""

import hashlib
import shutil
import subprocess as sp
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
BIN = ENV / "Scripts"
TOOLS = ROOT / "tools"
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
    sp.check_call(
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


def prepare_model():
    """Convert only the DRUNet convolution weights and tensor types to half precision."""
    import numpy as np
    import onnx

    raw = TOOLS / "drunet_gray.onnx"
    if not raw.exists():
        seven = Path(shutil.which("7z") or "C:/Program Files/7-Zip/7z.exe")
        if not seven.is_file():
            raise RuntimeError("Install 7-Zip to extract the local AI model.")
        archive = TOOLS / "dpir_v3.7z"
        download_model(MODEL_URL, archive)
        if (
            hashlib.sha256(archive.read_bytes()).hexdigest()
            != "010d267c9f6321d2aa4b88d9c99c01db12c215ef708a50385beb8e49cce38445"
        ):
            raise RuntimeError("Unexpected model package checksum.")
        sp.check_call([str(seven), "e", "-o" + str(TOOLS), str(archive), "-ir!drunet_gray.onnx"])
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
    onnx.save(net, TOOLS / "drunet-fp16.onnx")


def prepare_detail_model():
    """Download and convert realesr-general-x4v3 to half precision for DirectML."""
    import onnx
    from onnxconverter_common import float16

    raw = TOOLS / "realesr-general-x4v3.onnx"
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
    onnx.save(half, TOOLS / "realesr-general-x4v3-fp16.onnx")
    raw.unlink(missing_ok=True)


def prepare_upscalers(only=None):
    """Download and verify optional OpenModelDB FP16 ONNX upscalers for DirectML."""
    import onnx
    from onnxconverter_common import float16

    for out_name, url, sha, convert_fp16 in EXTRA_UPSCALERS:
        if only and out_name != only:
            continue
        target = TOOLS / out_name
        if target.exists():
            continue
        tmp = TOOLS / (out_name + ".download")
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


def shortcut():
    from PySide6.QtWidgets import QApplication
    from win32com.client import Dispatch

    from art import CORAL, icon

    _app = QApplication([])
    logo = TOOLS / "Tapehouse.ico"
    icon("tape", CORAL).pixmap(48, 48).save(str(logo))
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
    sp.check_call(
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
    sp.check_call([str(BIN / "python.exe"), __file__, "shortcut"])


def install_ai():
    """Run inside Tapehouse's environment. Keep optional neural models out of core setup."""
    TOOLS.mkdir(exist_ok=True)
    if not (TOOLS / "drunet_gray.onnx").exists() and not (
        shutil.which("7z") or Path("C:/Program Files/7-Zip/7z.exe").is_file()
    ):
        raise RuntimeError("Install 7-Zip, then try again. Fast restoration works without it.")
    sp.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            str(ROOT / "requirements-ai.txt"),
        ]
    )
    if not (TOOLS / "drunet-fp16.onnx").is_file():
        print("Preparing the DRUNet denoiser…", flush=True)
        prepare_model()
    if not (TOOLS / "realesr-general-x4v3-fp16.onnx").is_file():
        print("Preparing Real-ESRGAN…", flush=True)
        prepare_detail_model()


if __name__ == "__main__":
    if sys.argv[1:] == ["ai"]:
        install_ai()
    elif sys.argv[1:] == ["shortcut"]:
        shortcut()
    elif sys.argv[1:] == ["model"]:
        prepare_model()
    elif sys.argv[1:] == ["detail"]:
        prepare_detail_model()
    elif sys.argv[1:] == ["upscalers"]:
        prepare_upscalers()
    elif sys.argv[1:] == ["vhs2hd"]:
        prepare_upscalers("vhs2hd-fp16.onnx")
    else:
        setup()
