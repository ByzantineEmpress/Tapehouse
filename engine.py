"""Tapehouse capture, gap detection, and non-destructive cleanup."""

import json
import math
import os
import re
import shutil
import subprocess as sp  # nosemgrep: gitlab.bandit.B404
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import numpy as np

VERSION = "1.3.1"
APP_ID = "ByzantineEmpress.Tapehouse"


def is_frozen():
    return bool(getattr(sys, "frozen", False))


def resource_dir():
    """Read-only app directory holding bundled assets (theme, scripts, icons)."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent


def app_dir():
    """Directory containing Tapehouse.exe when frozen, or the source checkout."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def is_portable():
    """Portable builds ship a portable.txt marker beside Tapehouse.exe."""
    return is_frozen() and (app_dir() / "portable.txt").is_file()


def data_dir():
    """Writable directory for optional AI models, SSH config, and caches."""
    if not is_frozen() or is_portable():
        return app_dir()
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return base / "Tapehouse"


def portable_settings_path():
    """Store settings beside the exe in portable mode; use OS prefs otherwise."""
    return DATA_DIR / "Tapehouse.ini" if is_portable() else None


HIDDEN = getattr(sp, "CREATE_NO_WINDOW", 0)
APP_DIR = resource_dir()
DATA_DIR = data_dir()
TOOLS = DATA_DIR / "tools"
BUNDLED_TOOLS = APP_DIR / "tools"
if os.name == "nt":
    for _dir in dict.fromkeys((BUNDLED_TOOLS, TOOLS)):
        if (_dir / "ffmpeg.exe").is_file() and (_dir / "ffprobe.exe").is_file():
            os.environ["PATH"] = str(_dir) + os.pathsep + os.environ.get("PATH", "")
DEMO = "Demo tape • simulated signal"
WIDTH, HEIGHT, RATE = 640, 360, 5
AUTO = "Automatic · device default"
DEFAULT_FORMAT = "1080p  ·  59.94 fps"
SILENT = "No audio · record silence"
INPUT_TYPES = {
    "Automatic": [],
    "MJPEG": ["-vcodec", "mjpeg"],
    "YUY2": ["-pixel_format", "yuyv422"],
    "NV12": ["-pixel_format", "nv12"],
    "UYVY": ["-pixel_format", "uyvy422"],
}
FORMATS = {
    AUTO: (None, None),
    "720p  ·  59.94 fps": ("1280x720", "60000/1001"),
    DEFAULT_FORMAT: ("1920x1080", "60000/1001"),
    "720p  ·  50 fps": ("1280x720", "50"),
    "1080p  ·  50 fps": ("1920x1080", "50"),
    "720p  ·  29.97 fps": ("1280x720", "30000/1001"),
    "1080p  ·  29.97 fps": ("1920x1080", "30000/1001"),
    "480p  ·  59.94 fps": ("720x480", "60000/1001"),
    "576p  ·  50 fps": ("720x576", "50"),
}
for height, width, rates in [
    (480, 720, ["30000/1001", "30"]),
    (576, 720, ["25"]),
    (480, 640, ["30000/1001", "30", "60"]),
    (720, 1280, ["25", "30", "60"]),
    (1080, 1920, ["25", "30", "60"]),
]:
    for rate in rates:
        label = "640×480" if width == 640 else f"{height}p"
        fps_label = f"{float(Fraction(rate)):.2f}".rstrip("0").rstrip(".")
        FORMATS[f"{label}  ·  {fps_label} fps"] = (f"{width}x{height}", rate)
FF = ["ffmpeg", "-hide_banner", "-nostats", "-n"]
SIZES = {"Compact": (3, 4, 6), "Balanced": (4, 6, 9), "High quality": (6, 9, 14)}
RESTORE = ["AI restoration", "Fast restoration", "No picture filters"]
RESTORE_PIPELINE = "v5"
STRENGTHS = ["Light", "Balanced", "Heavy"]
DENOISERS = ["DRUNet (default)", "FFDNet (fast)"]
DETAIL_BOOST = {"Off": 0.0, "Subtle": 0.25, "Balanced": 0.38, "Strong": 0.62}
UPSCALERS = [
    "Real-ESRGAN (fast)",
    "Nomos8kSC (natural texture)",
    "UltraSharp (crisp edges)",
    "Remacri (soft photo)",
    "VHS2HD (tape cleanup)",
    "SPAN x2 (fast, natural)",
    "ArtCNN C4F32 (ultra-fast)",
]
HISS = {"Gentle": 6, "Moderate": 9, "Off": 0}


def devices():
    result = sp.run(
        ["ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
        capture_output=True,
        check=False,
        creationflags=HIDDEN,
        timeout=12,
    )
    entries = re.findall(r'"(.+)" \((video|audio)\)', result.stderr.decode(errors="replace"))
    video, audio = [[name for name, kind in entries if kind == k] for k in ("video", "audio")]
    return sorted(
        video, key=lambda n: bool(re.search("webcam|integrated camera", n, re.IGNORECASE))
    ), audio


def matching_audio(video, inputs):
    """Prefer a matching device name, then a capture input over a built-in mic."""

    def score(name):
        common = set(re.findall(r"\w+", video.lower())) & set(re.findall(r"\w+", name.lower()))
        return (
            "not to use" not in name.lower(),
            len(common - {"video", "audio", "device", "usb"}),
            bool(re.search("hdmi|capture|line in|usb", name, re.IGNORECASE)),
        )

    best = max(inputs, key=score, default="")
    usable, overlap, capture_input = score(best)
    return best if usable and (overlap or capture_input) else ""


@dataclass
class Settings:
    video: str = DEMO
    audio: str = ""
    mode: str = DEFAULT_FORMAT
    title: str = ""
    notes: str = ""
    auto: bool = True
    stop_after: int = 120
    correct_aspect: bool = False
    gap: float = 3.0
    quality: str = "Balanced"
    restoration: str = RESTORE[1]
    strength: str = "Balanced"
    denoiser: str = DENOISERS[0]
    detail_boost: str = "Balanced"
    upscaler: str = UPSCALERS[0]
    auto_levels: bool = True
    hiss: str = "Gentle"
    edge: int = 0
    use_vm: bool = False
    input_type: str = "Automatic"
    encoder: str = "Auto"


def mbps(mode, quality):
    return SIZES[quality][
        2 if mode == AUTO or mode.startswith("1080") else 1 if mode.startswith("720") else 0
    ]


ENCODERS = {
    "Auto": "Automatic",
    "nvenc": "NVIDIA NVENC",
    "qsv": "Intel Quick Sync",
    "amf": "AMD AMF",
    "cpu": "CPU · software H.264",
}


def encoder_args(rate, codec):
    if codec.endswith("_nvenc"):
        pix = "p010le" if codec == "hevc_nvenc" else "yuv420p"
        args = [
            "-c:v",
            codec,
            "-preset",
            "p5",
            "-pix_fmt",
            pix,
            "-rc",
            "vbr",
            "-spatial-aq",
            "1",
            "-temporal-aq",
            "1",
            "-multipass",
            "qres",
        ]
    elif codec in ("h264_qsv", "h264_amf"):
        args = ["-c:v", codec, "-pix_fmt", "nv12"]
    else:
        args = ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
    return args + [
        "-b:v",
        f"{rate}M",
        "-maxrate",
        f"{int(rate * 1.5)}M",
        "-bufsize",
        f"{rate * 2}M",
        "-g",
        "100",
    ]


@lru_cache
def encoder_works(codec, size):
    # A build may list an encoder even when its driver or hardware is absent.
    try:
        test = sp.run(
            FF
            + ["-loglevel", "error", "-f", "lavfi", "-i", f"color=s={size}", "-frames:v", "6"]
            + encoder_args(6, codec)
            + ["-f", "null", "-"],
            capture_output=True,
            check=False,
            creationflags=HIDDEN,
            timeout=10,
        )
        return test.returncode == 0
    except (OSError, sp.TimeoutExpired):
        return False


def select_encoder(preference, size, original=False):
    for vendor in ("nvenc", "qsv", "amf"):
        if preference not in ("Auto", vendor):
            continue
        if original and vendor == "nvenc" and encoder_works("hevc_nvenc", size):
            return "hevc_nvenc"
        codec = "h264_" + vendor
        if encoder_works(codec, size):
            return codec
    return "libx264"


def capture_encoder(cfg):
    if cfg.use_vm:
        return "libx264"
    size = "640x360" if cfg.video == DEMO else FORMATS[cfg.mode][0] or "1920x1080"
    return select_encoder(cfg.encoder, size, original=True)


def timestamp(seconds):
    s = int(seconds)
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


class PausedError(InterruptedError):
    """Raised when restoration stops cooperatively after committing a checkpoint."""


def save_json(path, data):
    temp = path.with_name(path.name + ".tmp")
    text = json.dumps(data, indent=2, ensure_ascii=False)
    with temp.open("w", encoding="utf8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def save(folder, data):
    save_json(folder / "tape.json", data)


def load(folder):
    return json.loads((folder / "tape.json").read_text(encoding="utf8"))


def media_key(path):
    """Invalidate in-memory media caches on replacement or edits, even at the same size."""
    path = Path(path).absolute()
    st = path.stat()
    return path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _probe_media(path, timeout=None):
    return sp.check_output(
        ["ffprobe", "-v", "error", "-of", "json", "-show_format", "-show_streams", str(path)],
        creationflags=HIDDEN,
        stderr=sp.PIPE,
        timeout=timeout,
    )


@lru_cache(maxsize=64)
def _source_probe(key, timeout):
    # Cache bytes, never a caller's mutable dictionaries.
    return _probe_media(key[0], timeout)


def media_info(path, *, require_audio=True, reuse=False, timeout=None):
    # New outputs and resume verification always get a fresh probe by default.
    raw = _source_probe(media_key(path), timeout) if reuse else _probe_media(path, timeout)
    data = json.loads(raw)
    kinds = {s["codec_type"] for s in data["streams"]}
    if "video" not in kinds or (require_audio and "audio" not in kinds):
        raise ValueError("Missing picture or audio. Check the capture inputs.")
    return data


def video_stream(path, *, timeout=None):
    data = media_info(path, require_audio=False, reuse=True, timeout=timeout)
    return next(s for s in data["streams"] if s["codec_type"] == "video")


def probe(path, *, reuse=False):
    return float(media_info(path, reuse=reuse)["format"]["duration"])


def video_mode(stream):
    fps = float(Fraction(stream["r_frame_rate"]))
    rate = f"{fps:.2f}".rstrip("0").rstrip(".")
    return f"{stream['width']}×{stream['height']}  ·  {rate} fps"


def import_recording(source, root, settings, stop, emit):
    """Copy an existing capture into a new library entry without recompressing the picture."""
    info = media_info(source, require_audio=False)
    duration = float(info["format"].get("duration", 0))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Choose a finished recording with a known duration.")
    audio = any(s["codec_type"] == "audio" for s in info["streams"])
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < source.stat().st_size + 1_000_000_000:
        raise ValueError("Choose a library drive with space for a copy of the recording.")
    now = datetime.now()
    folder = root / (now.strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6])

    def progress(fraction):
        emit("progress", {"title": "Importing recording", "detail": source.name, "fraction": fraction})

    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        original = work / "Original.mkv"
        cmd = FF + ["-v", "error", "-progress", "pipe:1", "-i", str(source)]
        if not audio:
            cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        cmd += ["-map", "0:V:0", "-map", "0:a:0" if audio else "1:a", "-c:v", "copy"]
        cmd += ["-c:a", "copy"] if audio else ["-c:a", "flac", "-t", str(duration)]
        run([*cmd, str(original)], stop, progress, duration)
        copied = media_info(original)
        video = next(s for s in copied["streams"] if s["codec_type"] == "video")
        seconds = float(copied["format"]["duration"])
        if video["width"] % 2 or video["height"] % 2 or not 0 < Fraction(video["r_frame_rate"]) <= 120:
            raise ValueError("Use video with even dimensions and a frame rate up to 120 fps.")
        save(
            work,
            {
                **settings,
                "title": source.stem,
                "notes": "",
                "created": now.isoformat(timespec="seconds"),
                "video": "Imported recording",
                "capture_codec": video["codec_name"].upper(),
                "mode": video_mode(video),
                "duration": seconds,
                "clips": [[0, seconds]],
                "status": "Original saved",
                "warnings": [] if audio else ["Source has no audio. Added a silent track."],
            },
        )
        if stop.is_set():
            raise InterruptedError("Import cancelled.")
        work.rename(folder)
    emit("imported", folder)


def blue(frame):
    # Exclude pillarboxing, tracking noise at the edges and occasional VCR text.
    samples = np.frombuffer(frame, np.uint8).reshape(HEIGHT, WIDTH, 3)[
        54 : HEIGHT - 54 : 13, 128 : WIDTH - 128 : 17
    ].reshape(-1, 3)
    # Widen before subtraction to keep byte comparisons from wrapping around.
    r, g, b = samples.T.astype(np.int16)
    blue_mask = (b > 70) & (b - r > 45) & (b - g > 35)
    if np.count_nonzero(blue_mask) < len(samples) * 0.93:
        return False
    pixels = samples[blue_mask]
    close = np.abs(pixels - pixels.mean(axis=0)) < 22
    return np.count_nonzero(close.all(axis=1)) >= len(samples) * 0.90


class Breaks:
    def __init__(self, gap=3, timeout=120):
        self.gap, self.timeout = gap, timeout
        self.start = None
        self.intervals = []
        self.seen_video = False

    def step(self, is_blue, t):
        if not is_blue:
            if self.start is not None and t - self.start >= self.gap:
                self.intervals.append((self.start, t))
            self.start = None
            self.seen_video = True
            return "Recording", False
        if self.start is None:
            self.start = t
        length = t - self.start
        if not self.seen_video:
            return "Waiting for picture", False
        if length < self.gap:
            return "Recording", False
        if not self.timeout:
            return "Blue screen • waiting for picture", False
        return (
            f"Blue screen • stopping in {max(0, math.ceil(self.timeout - length))}s",
            length >= self.timeout,
        )

    def clips(self, duration):
        gaps = list(self.intervals)
        if self.start is not None and duration - self.start >= self.gap:
            gaps.append((self.start, duration))
        keep, cursor = [], 0.0
        for a, b in gaps:
            if a > cursor:
                keep.append([cursor, min(duration, a + 0.4)])
            cursor = max(0.0, b - 0.4) if b < duration else duration
        if duration > cursor:
            keep.append([cursor, duration])
        return keep


def capture_cmd(cfg, original=None):
    cmd = FF + ["-loglevel", "info"]
    if cfg.video == DEMO:
        # Two scenes with a four-second break, followed by a long blue tail.
        cmd += [
            "-re",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=640x360:r=30,drawbox=color=blue:t=fill:enable='between(t,5,9)+gte(t,14)'",
            "-re",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:r=48000,volume=0.25",
        ]
        audio = "1:a"
    else:
        size, fps = FORMATS[cfg.mode]
        if not cfg.audio:
            raise ValueError("Select an audio input or choose No audio to record silence.")
        cmd += [
            "-thread_queue_size",
            "256",
            "-f",
            "dshow",
            "-rtbufsize",
            "512M",
            *INPUT_TYPES[cfg.input_type],
        ]
        if size:
            cmd += ["-video_size", size, "-framerate", fps]
        if cfg.audio == SILENT:
            cmd += ["-i", f"video={cfg.video}", "-re", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
            audio = "1:a"
        else:
            cmd += ["-i", f"video={cfg.video}:audio={cfg.audio}"]
            audio = "0:a"
    if original:
        # Fan out inside one filtergraph; dual direct -map 0:v:0 outputs deadlock
        # with DirectShow when the encoder buffers >= 6 frames (NVENC/x264 defaults).
        cmd += [
            "-filter_complex",
            f"[0:v:0]split=2[rec][prev];[prev]fps={RATE}:start_time=0,scale={WIDTH}:{HEIGHT}:flags=bilinear[pv]",
            "-map",
            "[rec]",
            "-map",
            audio,
            *encoder_args(mbps(cfg.mode, cfg.quality), capture_encoder(cfg)),
            "-fps_mode",
            "passthrough",
            "-c:a",
            "flac",
            "-compression_level",
            "3",
            "-cluster_time_limit",
            "2000",
            str(original),
            "-map",
            "[pv]",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
    else:
        cmd += [
            "-map",
            "0:v:0",
            "-vf",
            f"fps={RATE}:start_time=0,scale={WIDTH}:{HEIGHT}:flags=bilinear",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
    cmd += [
        "-map",
        audio,
        "-af",
        "asetnsamples=n=9600,astats=metadata=1:reset=1:measure_perchannel=none:measure_overall=Peak_level,ametadata=mode=print:key=lavfi.astats.Overall.Peak_level",
        "-f",
        "null",
        "-",
    ]
    return cmd


def capture(cfg, root, record, stop, emit):
    folder = None
    if cfg.video != DEMO and not cfg.audio:
        raise ValueError("Select an audio input or choose No audio to record silence.")
    if record:
        root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(root).free < 5e9:
            raise RuntimeError("Less than 5 GB free. Choose a drive with more space.")
        now = datetime.now()
        folder = root / (now.strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6])
        folder.mkdir()
        codec = capture_encoder(cfg)
        data = dict(
            asdict(cfg),
            capture_codec="HEVC" if codec.startswith("hevc") else "H.264",
            capture_encoder=codec,
            video_mbps=mbps(cfg.mode, cfg.quality),
            created=now.isoformat(timespec="seconds"),
            status="Incomplete",
            title=cfg.title
            or ("Demo tape" if cfg.video == DEMO else now.strftime("Tape %Y-%m-%d %H.%M")),
        )
        save(folder, data)
    original = folder / "Original.mkv" if folder else None
    proc = sp.Popen(
        capture_cmd(cfg, original), stdout=sp.PIPE, stdin=sp.PIPE, stderr=sp.PIPE, creationflags=HIDDEN
    )
    detector = Breaks(cfg.gap, 6 if cfg.video == DEMO else cfg.stop_after)
    log, warnings = [], set()
    last_frame = time.monotonic()
    finished = threading.Event()
    reason = ""
    estimate = ""
    level = -100.0

    def monitor():
        nonlocal level
        for b in proc.stderr:
            line = b.decode(errors="replace").strip()
            if "lavfi.astats.Overall.Peak_level=" in line:
                try:
                    level = float(line.rsplit("=", 1)[1])
                except ValueError:
                    pass
            elif "Parsed_ametadata" not in line:
                log.append(line)
                del log[:-30]
                if any(
                    term in line.lower()
                    for term in ("frame dropped", "too full", "non-monotonic", "non monoton")
                ):
                    warnings.add(
                        "Input timing or buffer warning. Check sync and try a lower capture format."
                    )

    def guard():
        nonlocal reason
        while not finished.wait(0.25):
            if time.monotonic() - last_frame > 20:
                reason = "No video frames for 20 seconds. Check the converter, input format and other capture apps."
                stop.set()
            try:
                if folder and shutil.disk_usage(folder).free < 3e9:
                    reason = "Stopped because the drive has less than 3 GB free."
                    stop.set()
            except OSError:
                reason = "The recording drive is unavailable."
                stop.set()
            if stop.is_set():
                try:
                    proc.stdin.write(b"q\n")
                    proc.stdin.flush()
                except OSError:
                    pass
                if not finished.wait(12):
                    proc.kill()
                return

    readers = [threading.Thread(target=f, daemon=True) for f in (monitor, guard)]
    for th in readers:
        th.start()
    frame_size, count = WIDTH * HEIGHT * 3, 0
    auto_stopped = False
    try:
        while len(frame := proc.stdout.read(frame_size)) == frame_size:
            last_frame = time.monotonic()
            seconds = count / RATE
            count += 1
            status = "Recording" if record else "Preview"
            if cfg.auto and record:
                status, end = detector.step(blue(frame), seconds)
                if end:
                    auto_stopped = True
                    stop.set()
            if original and seconds >= 10 and seconds % 5 == 0 and original.exists():
                size = original.stat().st_size
                free = shutil.disk_usage(folder).free
                if size:
                    minutes = max(0, int((free - 3e9) * seconds / size / 60))
                    estimate = f"Original   ·   {size / 1e9:.2f} GB    /    about {minutes} min left at this rate"
            if not record and cfg.auto and blue(frame):
                status = "Preview • blue screen"
            emit("frame", (frame, seconds, level, status, bool(warnings), estimate))
        result = proc.wait(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        finished.set()
        for th in readers:
            th.join()
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            stream.close()
    if result or not count or not stop.is_set():
        if not record and stop.is_set() and not reason:
            return
        raise RuntimeError(
            reason or "Capture interrupted. Close other capture apps. Try Automatic format, "
            "MJPEG for a USB card, or CPU encoding in Hardware.\n" + "\n".join(log[-5:])
        )
    if folder:
        info = media_info(original)
        duration = float(info["format"]["duration"])
        if cfg.mode == AUTO and cfg.video != DEMO:
            stream = next(s for s in info["streams"] if s["codec_type"] == "video")
            data["mode"] = video_mode(stream)
        clips = detector.clips(duration) if cfg.auto else [[0.0, duration]]
        data.update(
            duration=duration,
            clips=clips,
            status="Original saved",
            warnings=sorted(warnings),
            stop_reason=reason or ("Blue screen" if auto_stopped else "Manual"),
        )
        save(folder, data)
        emit("saved", folder)
    if reason:
        raise RuntimeError(reason)
    return folder


def run(cmd, stop, progress, duration=None, cwd=None):
    """Run a bounded-memory background encode, with cooperative cancellation."""
    with sp.Popen(
        cmd, cwd=cwd, creationflags=HIDDEN, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.STDOUT
    ) as proc:
        last = []

        def read():
            for line in proc.stdout:
                text = line.decode(errors="replace").strip()
                if duration and text.startswith("out_time_us=") and text[12:].isdigit():
                    progress(min(1.0, int(text[12:]) / 1e6 / duration))
                last.append(text)
                del last[:-10]

        reader = threading.Thread(target=read)
        reader.start()
        while proc.poll() is None:
            if stop.wait(0.15):
                proc.kill()
                break
        reader.join()
        if stop.is_set():
            raise InterruptedError("Cancelled")
        if proc.wait():
            raise RuntimeError("\n".join(last) or "Media processing failed.")


def folder_size(path):
    total = 0
    for item in path.rglob("*"):
        if item.is_file() and not item.is_symlink():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def cleaned_artifacts(folder):
    root = folder.resolve()
    items = []
    for entry in folder.iterdir():
        if entry.is_symlink():
            continue
        if (
            (entry.is_dir() and re.fullmatch(r"(Clean|RestoreJob)-[0-9a-f]{8}", entry.name))
            or (entry.is_file() and re.fullmatch(r"Preview-[0-9a-f]{8}\.mp4", entry.name))
        ) and entry.resolve().is_relative_to(root):
            items.append(entry)
    return items


def find_resumable_job(folder):
    """Return (job_path, job_dict) for the newest resumable restoration job, or None."""
    if not folder or not folder.is_dir():
        return None
    root = folder.resolve()
    for path in sorted(folder.glob("RestoreJob-*/job.json"), reverse=True):
        if path.is_symlink() or not re.fullmatch(r"RestoreJob-[0-9a-f]{8}", path.parent.name):
            continue
        if not path.resolve().is_relative_to(root):
            continue
        try:
            job = json.loads(path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            continue
        if job.get("version") == 1 and isinstance(job.get("clips_state"), list):
            return path, job
    return None


def job_summary(job):
    states = job.get("clips_state") or []
    total_frames = sum(max(1, int(s.get("total_frames") or 1)) for s in states)
    done_frames = sum(
        min(int(s.get("total_frames") or 0), int(s.get("completed_frames") or 0))
        if s.get("status") != "done"
        else int(s.get("total_frames") or 0)
        for s in states
    )
    pct = min(1.0, done_frames / max(1, total_frames))
    active = next((s for s in states if s.get("status") != "done"), states[-1] if states else None)
    opts = job.get("options") or {}
    return {
        "job_id": job.get("job_id", ""),
        "state": job.get("state", "paused"),
        "error": job.get("error", ""),
        "percent": pct,
        "done_frames": done_frames,
        "total_frames": total_frames,
        "clip_index": active["index"] if active else 0,
        "clip_count": len(states),
        "kind": job.get("kind", "all"),
        "restoration": opts.get("restoration", RESTORE[0]),
        "strength": opts.get("strength", "Balanced"),
        "denoiser": opts.get("denoiser", DENOISERS[0]),
        "detail_boost": opts.get("detail_boost", "Off"),
        "upscaler": opts.get("upscaler", UPSCALERS[0]),
    }


def discard_job(folder, job_id=None):
    """Remove a paused restoration job and its unreferenced destination folder."""
    found = find_resumable_job(folder)
    if not found:
        return
    path, job = found
    if job_id and job.get("job_id") != job_id:
        return
    root = folder.resolve()
    dest_name = job.get("dest", "")
    if re.fullmatch(r"Clean-[0-9a-f]{8}", dest_name):
        referenced = set()
        try:
            for rel in load(folder).get("cleaned", []):
                parts = Path(rel).parts
                if parts:
                    referenced.add(parts[0])
        except (OSError, ValueError):
            pass
        dest = folder / dest_name
        if (
            dest_name not in referenced
            and dest.is_dir()
            and not dest.is_symlink()
            and dest.resolve().is_relative_to(root)
        ):
            shutil.rmtree(dest)
    if path.parent.is_dir() and path.parent.resolve().is_relative_to(root):
        shutil.rmtree(path.parent)


def delete_cleaned(folder):
    """Remove generated Clean-* folders and Preview-* files, keeping Original.mkv."""
    data = load(folder)
    freed = 0
    for item in cleaned_artifacts(folder):
        if item.is_dir():
            freed += folder_size(item)
            shutil.rmtree(item)
        else:
            freed += item.stat().st_size
            item.unlink()
    data.pop("cleaned", None)
    data.pop("cleaned_ranges", None)
    data.pop("cleaned_info", None)
    data["status"] = "Original saved" if (folder / "Original.mkv").is_file() else "Incomplete"
    save(folder, data)
    return freed


def delete_tape(root, folder, permanent=False):
    """Remove a library entry safely (Recycle Bin by default)."""
    resolved_root = root.resolve()
    target = folder.resolve()
    if (
        folder.is_symlink()
        or target.parent != resolved_root
        or not target.is_dir()
        or not (target / "tape.json").is_file()
    ):
        raise ValueError("Refusing to delete a folder outside the Tapehouse library.")
    if permanent:
        shutil.rmtree(target)
        return
    from win32com.shell import shell, shellcon

    flags = (
        shellcon.FOF_ALLOWUNDO
        | shellcon.FOF_NOCONFIRMATION
        | shellcon.FOF_NOERRORUI
        | shellcon.FOF_SILENT
    )
    result, aborted = shell.SHFileOperation((0, shellcon.FO_DELETE, str(target), None, flags, None, None))
    if result or aborted or target.exists():
        raise OSError(
            "Could not move the tape folder to the Recycle Bin. Try Delete permanently or remove it manually."
        )


def _build_job(
    folder, original, data, options, clips, kind, clip_index=None, full=False, clip_indices=None
):
    from restoration import expected_frames, source_fingerprint

    src = source_fingerprint(original, reuse=True)
    job_id = uuid4().hex[:8]
    dest_name = "Clean-" + uuid4().hex[:8]
    job_dir = folder / f"RestoreJob-{job_id}"
    job_dir.mkdir(parents=True, exist_ok=True)
    clips_state = []
    for pos, (a, b) in enumerate(clips, 1):
        if kind == "selected" and clip_indices:
            source_idx = clip_indices[pos - 1]
            out_idx = source_idx + 1
        elif kind == "clip" and clip_index is not None:
            source_idx = clip_index
            out_idx = clip_index + 1
        else:
            source_idx = pos - 1
            out_idx = pos
        clips_state.append(
            {
                "index": pos,
                "out_index": out_idx,
                "source_index": source_idx,
                "start": float(a),
                "end": float(b),
                "status": "pending",
                "target": f"{dest_name}/Clip-{out_idx:03}.mp4",
                "work": f"clip-{out_idx:03}",
                "audio_done": False,
                "total_frames": expected_frames(b - a, src["fps"]),
                "segments": [],
                "completed_frames": 0,
                "chroma_shifts": [0, 0],
            }
        )
    job = {
        "version": 1,
        "job_id": job_id,
        "dest": dest_name,
        "kind": kind,
        "clip_index": clip_index,
        "clip_indices": list(clip_indices) if clip_indices is not None else None,
        "full": bool(full),
        "clips": [[float(a), float(b)] for a, b in clips],
        "options": {
            key: options[key]
            for key in (
                "restoration",
                "strength",
                "denoiser",
                "detail_boost",
                "upscaler",
                "auto_levels",
                "hiss",
                "edge",
                "correct_aspect",
                "title",
            )
        },
        "source": src,
        "state": "running",
        "error": "",
        "updated": datetime.now().isoformat(timespec="seconds"),
        "clips_state": clips_state,
    }
    save_json(job_dir / "job.json", job)
    return job_dir / "job.json", job


def _validate_job_source(original, job):
    from restoration import source_fingerprint

    current = source_fingerprint(original)
    saved = job.get("source") or {}
    for key in ("size", "mtime_ns", "width", "height", "fps"):
        if current.get(key) != saved.get(key):
            raise RuntimeError(
                "Original.mkv changed since this restoration was paused. "
                "Discard the saved progress and start a new restoration."
            )
    return current


def clean(
    folder,
    stop,
    emit,
    full=False,
    settings=None,
    sample=None,
    clip_index=None,
    pause=None,
    resume=False,
    clip_indices=None,
    use_vm=False,
    encoder="Auto",
):
    from restoration import render, render_resumable

    data = load(folder)
    original = folder / "Original.mkv"
    if sample is not None:
        options = {
            "restoration": RESTORE[0],
            "strength": "Balanced",
            "denoiser": DENOISERS[0],
            "detail_boost": "Balanced",
            "upscaler": UPSCALERS[0],
            "auto_levels": True,
            "hiss": "Gentle",
            "edge": 0,
            "correct_aspect": False,
            **data,
            **(settings or {}),
            "use_vm": use_vm,
            "encoder": encoder,
        }
        duration = probe(original, reuse=True)
        start = max(0, min(float(sample), duration - 0.5))
        target = folder / ("Preview-" + uuid4().hex[:8] + ".mp4")

        def report_sample(payload):
            if isinstance(payload, dict):
                emit("progress", {**payload, "title": f"10s preview  ·  {payload['title']}"})
            else:
                emit("progress", payload)

        render(original, target, start, min(start + 10, duration), options, stop, report_sample, {})
        emit("sample", (target, start, min(10, duration - start)))
        return target

    if resume:
        found = find_resumable_job(folder)
        if not found:
            raise ValueError("No paused restoration job found for this tape.")
        job_path, job = found
        job_dir = job_path.parent
        _validate_job_source(original, job)
        dest_name = job.get("dest", "")
        if not re.fullmatch(r"Clean-[0-9a-f]{8}", dest_name):
            raise ValueError("Invalid saved job destination folder.")
        options = {
            "restoration": RESTORE[0],
            "strength": "Balanced",
            "denoiser": DENOISERS[0],
            "detail_boost": "Off",
            "upscaler": UPSCALERS[0],
            "auto_levels": False,
            "hiss": "Gentle",
            "edge": 0,
            "correct_aspect": False,
            "title": data.get("title", ""),
            **(job.get("options") or {}),
        }
        duration = float(job["source"]["duration"])
        kind = job.get("kind", "all")
        clip_index = job.get("clip_index")
        clip_indices = job.get("clip_indices")
        clips = job.get("clips") or []
    else:
        existing = find_resumable_job(folder)
        if existing:
            discard_job(folder, existing[1].get("job_id"))
        options = {
            "restoration": RESTORE[0],
            "strength": "Balanced",
            "denoiser": DENOISERS[0],
            "detail_boost": "Balanced",
            "upscaler": UPSCALERS[0],
            "auto_levels": True,
            "hiss": "Gentle",
            "edge": 0,
            "correct_aspect": False,
            **data,
            **(settings or {}),
        }
        duration = probe(original, reuse=True)
        if clip_indices is not None:
            ranges = data.get("cleaned_ranges") or []
            existing_cleaned = list(data.get("cleaned") or [])
            sel = sorted({int(i) for i in clip_indices})
            if not sel or any(not (0 <= i < len(ranges)) for i in sel) or len(existing_cleaned) != len(ranges):
                raise ValueError("Selected clip ranges are unavailable. Regenerate all clips instead.")
            clip_indices = sel
            clips = [ranges[i] for i in sel]
            if len(sel) == 1:
                clip_index = sel[0]
                kind = "clip"
            else:
                clip_index = None
                kind = "selected"
        elif clip_index is not None:
            ranges = data.get("cleaned_ranges") or []
            existing_cleaned = list(data.get("cleaned") or [])
            if not (0 <= clip_index < len(ranges) and len(existing_cleaned) == len(ranges)):
                raise ValueError("Selected clip range is unavailable. Regenerate all clips instead.")
            clips = [ranges[clip_index]]
            clip_indices = [clip_index]
            kind = "clip"
        else:
            clips = [[0.0, duration]] if full else data.get("clips")
            if not clips:
                raise ValueError(
                    "Only blue screen detected. Choose Full tape in the library to include everything."
                )
            clip_indices = None
            kind = "all"
        job_path, job = _build_job(
            folder, original, data, options, clips, kind, clip_index, full, clip_indices=clip_indices
        )
        job_dir = job_path.parent
        dest_name = job["dest"]

    # Processing location belongs to this run, never to imported tape metadata.
    options["use_vm"] = use_vm
    options["encoder"] = encoder

    def save_state():
        job["updated"] = datetime.now().isoformat(timespec="seconds")
        save_json(job_path, job)

    job["state"] = "running"
    job["error"] = ""
    save_state()

    dest = folder / dest_name
    dest.mkdir(parents=True, exist_ok=True)
    cache = {}
    states = job["clips_state"]
    total_frames = max(1, sum(max(1, int(s.get("total_frames") or 1)) for s in states))

    done_before = 0
    try:
        for state in states:
            this_total = max(1, int(state.get("total_frames") or 1))
            prior_frames = done_before
            done_before += this_total
            target = folder / state["target"]
            if state.get("status") == "done" and target.is_file():
                try:
                    if abs(probe(target) - (state["end"] - state["start"])) <= 0.65:
                        continue
                except (OSError, ValueError, sp.SubprocessError):
                    pass
                state["status"] = "pending"
                state["segments"] = []
                state["completed_frames"] = 0
                state["audio_done"] = False
                save_state()
            work_dir = job_dir / state["work"]
            work_dir.mkdir(parents=True, exist_ok=True)
            pos = state["index"]
            count_total = len(states)
            if kind == "selected":
                orig_idx = int(state.get("source_index", pos - 1))
                label = (
                    f"Clip {orig_idx + 1} (batch {pos} of {count_total})"
                    if count_total > 1
                    else f"Clip {orig_idx + 1} of {len(data.get('cleaned_ranges') or [1])}"
                )
            elif kind == "clip" and clip_index is not None:
                label = f"Clip {clip_index + 1} of {len(data.get('cleaned_ranges') or [1])}"
            else:
                label = f"Clip {pos} of {count_total}"

            def report(
                payload,
                label=label,
                done_before=prior_frames,
                this_total=this_total,
                count_total=count_total,
            ):
                if isinstance(payload, dict):
                    clip_frac = payload.get("fraction")
                    overall = (
                        None
                        if clip_frac is None
                        else min(1.0, (done_before + this_total * clip_frac) / total_frames)
                    )
                    detail = payload.get("detail", "")
                    if count_total > 1 and clip_frac is not None:
                        detail = (
                            f"Clip {clip_frac:.0%}   ·   {detail}" if detail else f"Clip {clip_frac:.0%}"
                        )
                        fps = payload.get("frames_per_second", 0)
                        if fps > 0 and payload.get("session_frames", 0) >= 50:
                            left = max(0, total_frames - done_before - payload["frames_done"])
                            detail = f"~{timestamp(left / fps)} left in batch   ·   {detail}"
                    emit(
                        "progress",
                        {
                            **payload,
                            "title": f"{label}  ·  {payload['title']}",
                            "detail": detail,
                            "fraction": overall,
                        },
                    )
                else:
                    emit("progress", f"{label}   ·   {payload}")

            state["status"] = "in_progress"
            save_state()
            render_resumable(
                original,
                target,
                state["start"],
                state["end"],
                options,
                work_dir,
                state,
                save_state,
                stop,
                pause,
                report,
                cache,
            )
    except (PausedError, InterruptedError):
        job["state"] = "paused"
        job["error"] = ""
        save_state()
        raise
    except Exception as exc:
        job["state"] = "failed"
        job["error"] = str(exc)
        save_state()
        raise

    save_keys = (
        "restoration",
        "strength",
        "denoiser",
        "detail_boost",
        "upscaler",
        "auto_levels",
        "hiss",
        "edge",
        "correct_aspect",
    )
    record = {
        "pipeline": RESTORE_PIPELINE,
        "restored_at": datetime.now().isoformat(timespec="seconds"),
        **{key: options[key] for key in save_keys},
    }
    if kind in ("clip", "selected"):
        latest_data = load(folder)
        outputs = list(latest_data.get("cleaned") or [])
        info_map = dict(latest_data.get("cleaned_info") or {})
        updated_paths = []
        for state in states:
            target_idx = state.get("source_index", clip_index)
            if target_idx is None or not (0 <= target_idx < len(outputs)):
                raise ValueError("Selected clip range is no longer present in tape.json.")
            old_rel = outputs[target_idx]
            new_rel = state["target"]
            outputs[target_idx] = new_rel
            if old_rel != new_rel:
                info_map.pop(old_rel, None)
            info_map[new_rel] = dict(record)
            updated_paths.append(folder / new_rel)
        latest_data.update({key: options[key] for key in save_keys})
        latest_data.update(cleaned=outputs, cleaned_info=info_map, status="Ready", duration=duration)
        save(folder, latest_data)
        result = updated_paths[0] if len(updated_paths) == 1 else dest
    else:
        latest_data = load(folder)
        outputs = [s["target"] for s in states]
        info_map = {rel: dict(record) for rel in outputs}
        latest_data.update({key: options[key] for key in save_keys})
        latest_data.update(
            cleaned=outputs,
            cleaned_ranges=clips,
            cleaned_info=info_map,
            status="Ready",
            duration=duration,
        )
        save(folder, latest_data)
        result = dest
    shutil.rmtree(job_dir, ignore_errors=True)
    return result


def scene_input(path, span=None):
    """FFmpeg input arguments for a whole clip or an interval on the original tape."""
    args = []
    if span is not None:
        start, end = span
        # Seeking to zero in a captured MKV can skip audio before the first video keyframe.
        if start > 0:
            args.extend(["-ss", f"{start:.6f}"])
        args.extend(["-t", f"{end - start:.6f}"])
    return [*args, "-i", str(path)]


def scene_ranges(data):
    """Keep disc scenes aligned with the library, even before the first restoration."""
    if data.get("cleaned") or data.get("cleaned_ranges"):
        return data.get("cleaned_ranges") or []
    ranges = data.get("clips")
    if ranges:
        return ranges
    duration = data.get("duration", 0)
    return [[0, duration]] if duration > 0 else []


def clip_restoration_info(data, rel_path):
    """Return tracked restoration metadata for one clip, or a legacy fallback."""
    info_map = data.get("cleaned_info") or {}
    if rel_path in info_map and isinstance(info_map[rel_path], dict):
        return {**info_map[rel_path], "legacy": False}
    if rel_path in (data.get("cleaned") or []):
        return {
            "legacy": True,
            "restoration": data.get("restoration", ""),
            "strength": data.get("strength", ""),
            "denoiser": data.get("denoiser", ""),
            "detail_boost": data.get("detail_boost", ""),
            "upscaler": data.get("upscaler", ""),
            "auto_levels": data.get("auto_levels", False),
            "hiss": data.get("hiss", ""),
            "edge": data.get("edge", 0),
            "correct_aspect": data.get("correct_aspect", False),
        }
    return None


def clip_status_badge(info):
    """Return (short_label, tooltip, state_kind) for a clip's restoration state."""
    if not info:
        return "Not restored", "No restored copy exists for this clip yet.", "missing"
    method = info.get("restoration", "")
    if method == RESTORE[2]:
        return (
            "No filters",
            "Saved without picture filters. Run restoration to clean up this clip.",
            "unrestored",
        )
    if info.get("legacy"):
        label = "AI · earlier pass" if method == RESTORE[0] else "Fast · earlier pass"
        return (
            label,
            "Restored before per-clip tracking was added. Regenerate to apply v5 filters or choose an AI upscaler.",
            "legacy",
        )
    strength = info.get("strength", "Balanced")
    detail = info.get("detail_boost", "Off")
    upscaler = info.get("upscaler", UPSCALERS[0])
    short_up = upscaler.split(" ", 1)[0]
    if method == RESTORE[0]:
        badge = f"Restored · {short_up}" if detail != "Off" else f"Restored · AI ({strength})"
    else:
        badge = f"Restored · Fast ({strength})"
    lines = [
        f"Pipeline: {info.get('pipeline', RESTORE_PIPELINE)}",
        f"Method: {method} ({strength})",
    ]
    if method == RESTORE[0] and detail != "Off":
        lines.append(f"AI upscaler: {upscaler} · Blend: {detail}")
    lines.append(f"Auto levels & color: {'On' if info.get('auto_levels') else 'Off'}")
    lines.append(f"4:3 aspect fix: {'On' if info.get('correct_aspect') else 'Off'}")
    if info.get("edge"):
        lines.append(f"Bottom trim: {info['edge']}%")
    if info.get("hiss"):
        lines.append(f"Tape hiss reduction: {info['hiss']}")
    if info.get("restored_at"):
        lines.append(f"Restored: {info['restored_at'].replace('T', ' ')}")
    return badge, "\n".join(lines), "restored"


def tape_restoration_summary(data, compact=False):
    """Short tape-level restoration status for the Library list and header."""
    cleaned = data.get("cleaned") or []
    if not cleaned:
        return "Unrestored"
    counts = {"restored": 0, "legacy": 0, "unrestored": 0, "missing": 0}
    for rel in cleaned:
        _, _, kind = clip_status_badge(clip_restoration_info(data, rel))
        counts[kind] += 1
    total = len(cleaned)
    if counts["restored"] == total:
        return f"All {total} restored" if compact else f"All {total} restored ({RESTORE_PIPELINE})"
    if compact:
        if counts["restored"]:
            return f"{counts['restored']}/{total} restored"
        if counts["legacy"]:
            return f"{counts['legacy']}/{total} earlier pass"
        return "No filters"
    parts = []
    if counts["restored"]:
        parts.append(f"{counts['restored']}/{total} restored ({RESTORE_PIPELINE})")
    if counts["legacy"]:
        parts.append(f"{counts['legacy']} earlier pass")
    if counts["unrestored"]:
        parts.append(f"{counts['unrestored']} no filters")
    return " · ".join(parts) or "Unrestored"
