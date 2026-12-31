"""Produce separate UDF data volumes and interactive Blu-ray Video images."""

import hashlib
import json
import math
import shutil
import struct
import subprocess  # nosemgrep: gitlab.bandit.B404
import tempfile
from pathlib import Path
from uuid import uuid4

import pythoncom
import pywintypes
import win32api
import win32file
from win32com.client import Dispatch, GetObject

from engine import (
    APP_DIR,
    FF,
    HIDDEN,
    clip_restoration_info,
    clip_status_badge,
    load,
    run,
    scene_ranges,
    timestamp,
)

HERE = APP_DIR
GB = 1_000_000_000
RESERVE = 256_000_000
BLOCK = 4 * 1024 * 1024
DEFAULT_1080P = True


def optical_profiles(letter):
    """Read the MMC profile list without acquiring exclusive access or writing media."""
    handle = win32file.CreateFile(
        "\\\\.\\" + letter,
        win32file.GENERIC_READ,
        win32file.FILE_SHARE_READ | win32file.FILE_SHARE_WRITE,
        None,
        win32file.OPEN_EXISTING,
        0,
        None,
    )
    try:
        # IOCTL_CDROM_GET_CONFIGURATION, feature 0 (profiles), single feature request
        raw = win32file.DeviceIoControl(handle, 0x24058, struct.pack("@IIPP", 0, 2, 0, 0), 4096)
    finally:
        handle.Close()
    if len(raw) < 12 or raw[8:10] != b"\x00\x00" or len(raw) < 12 + raw[11]:
        return set(), None
    profiles = {int.from_bytes(raw[i : i + 2], "big") for i in range(12, 12 + raw[11], 4)}
    return profiles, int.from_bytes(raw[6:8], "big")


def writer_status():
    """Distinguish optical hardware from recorders accessible in this Windows session."""
    pythoncom.CoInitialize()
    try:
        return _writer_status()
    except (pywintypes.com_error, OSError, AttributeError):
        return "Drive check unavailable. You can still create ISO files."
    finally:
        pythoncom.CoUninitialize()


def _writer_status():
    visible = set()
    denied = False
    try:
        master = Dispatch("IMAPI2.MsftDiscMaster2")
        for i in range(master.Count):
            try:
                recorder = Dispatch("IMAPI2.MsftDiscRecorder2")
                recorder.InitializeDiscRecorder(master.Item(i))
                if Dispatch("IMAPI2.MsftDiscFormat2Data").IsRecorderSupported(recorder):
                    visible.update(x[:2].upper() for x in recorder.VolumePathNames)
            except pywintypes.com_error as exc:
                denied |= -2147024891 in (exc.hresult, (exc.excepinfo or [None])[-1])
    except pywintypes.com_error:
        pass
    lines = []
    admin_required = denied and not visible
    for device in GetObject("winmgmts:root/cimv2").ExecQuery(
        "SELECT Drive, Name FROM Win32_CDROMDrive"
    ):
        letter = device.Drive
        if not letter:
            continue
        try:
            profiles, current = optical_profiles(letter)
        except (pywintypes.error, OSError):
            profiles, current = set(), None
        parts = [device.Name.removesuffix(" USB Device"), letter]
        if profiles & {0x41, 0x42}:
            parts.append("BD-R / BD-RE" if 0x43 in profiles else "BD-R")
        if current is not None:
            parts.append(
                {
                    0: "No media identified",
                    0x41: "BD-R loaded",
                    0x42: "BD-R loaded",
                    0x43: "BD-RE loaded",
                }.get(current, "Disc detected")
            )
        if letter.upper() in visible:
            access = "Windows recognizes this recorder."
        elif admin_required:
            access = "Windows denied write access to this drive. ISO creation is still available."
        else:
            access = "Unavailable in Windows Disc Image Burner."
        lines.append("   ·   ".join(parts) + "\n" + access)
    return "\n".join(lines) or "No optical drive detected. Connect a burner and refresh."


def _selected_indices(count, clip_indices=None):
    if clip_indices is None:
        return list(range(count))
    indices = sorted({int(i) for i in clip_indices if 0 <= int(i) < count})
    if not indices:
        raise ValueError("Select at least one clip to put on disc.")
    return indices


def _clip_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path.suffix != ".mp4":
        raise ValueError("Invalid clip path in tape.json.")
    return path


def payload(folder, clip_indices=None):
    data = load(folder)
    indices = _selected_indices(len(data.get("cleaned") or []), clip_indices)
    root = folder.resolve()
    return [folder / "Original.mkv", folder / "tape.json"] + [
        _clip_path(root, data["cleaned"][i]) for i in indices
    ]


class ArchiveEstimate:
    """One snapshot per disc list. Building a disc always revalidates the live files."""

    def __init__(self, folder, cleaned):
        self.root = folder.resolve()
        self.cleaned = cleaned
        self.sizes = {}

    def estimate(self, selected, budget):
        for i in selected:
            if i not in self.sizes:
                p = _clip_path(self.root, self.cleaned[i])
                self.sizes[i] = (p, p.stat().st_size)
        files = [(p, p.stat().st_size) for p in (self.root / "Original.mkv", self.root / "tape.json")]
        files.extend(self.sizes[i] for i in selected)
        return len(_pack(files, budget)), sum(size for _, size in files)


def plan(files, budget):
    return _pack([(p, p.stat().st_size) for p in files], budget)


def _pack(files, budget):
    """Pack intact files first when possible. Split only individual oversized files."""
    if budget <= 0:
        raise ValueError("Disc capacity must exceed the reserved space.")
    discs, remaining = [[]], budget
    for path, length in sorted(files, key=lambda item: item[1], reverse=True):
        pos = part = 0
        while pos < length:
            if not remaining or (length <= budget and length > remaining):
                discs.append([])
                remaining = budget
            size = min(length - pos, remaining)
            part += 1
            name = path.name if length <= budget else f"{path.name}.part{part:04}"
            discs[-1].append((path, name, pos, size))
            remaining -= size
            pos += size
    return discs


def check(stop):
    if stop.is_set():
        raise InterruptedError("Disc creation cancelled. Completed images are still available.")


def checksum(path, stop, emit):
    digest = hashlib.sha256()
    total = max(1, path.stat().st_size)
    with path.open("rb") as src:
        while chunk := src.read(BLOCK):
            check(stop)
            digest.update(chunk)
            pos = src.tell()
            emit(
                "progress",
                {
                    "title": f"Checking SHA-256  ·  {path.name}",
                    "detail": f"{pos / 1e9:.2f} / {total / 1e9:.2f} GB",
                    "fraction": min(1.0, pos / total),
                },
            )
    return digest.hexdigest()


def udf(source, target, label, capacity, stop, emit, revision=0x201):
    pythoncom.CoInitialize()
    try:
        image = Dispatch("IMAPI2FS.MsftFileSystemImage")
        image.FileSystemsToCreate = 4
        image.UDFRevision = revision
        image.VolumeName = label
        image.FreeMediaBlocks = capacity // 2048
        image.Root.AddTree(str(source.resolve()), False)
        result = image.CreateResultImage()
        size = result.TotalBlocks * result.BlockSize
        stream = result.ImageStream.QueryInterface(pythoncom.IID_IStream)
        if size > capacity:
            raise ValueError("Image exceeds disc capacity.")
        with target.open("xb") as out:
            while out.tell() < size:
                check(stop)
                chunk = stream.Read(min(BLOCK, size - out.tell()))
                if not chunk:
                    raise OSError("Incomplete UDF image stream.")
                out.write(chunk)
                pos = out.tell()
                emit(
                    "progress",
                    {
                        "title": f"Building archive ISO  ·  {label}",
                        "detail": f"{pos / 1e9:.2f} / {size / 1e9:.2f} GB",
                        "fraction": min(1.0, pos / size),
                    },
                )
        del stream, result, image
    finally:
        pythoncom.CoUninitialize()


def archive(folder, output, capacity, stop, emit, clip_indices=None):
    files = payload(folder, clip_indices)
    sizes = [(p, p.stat().st_size) for p in files]
    volumes = _pack(sizes, capacity - RESERVE)
    required = sum(size for _, size in sizes)
    pieces = {p: [] for p in files}
    for volume in volumes:
        for path, name, _, _ in volume:
            pieces[path].append(name)
    available = shutil.disk_usage(output).free
    if available < required + min(required, capacity) + len(volumes) * 10_000_000:
        raise ValueError("Not enough disk space to build all archive images and one temporary volume.")
    total_bytes = max(1, required)
    checked_done = 0

    def weighted_emit(base, span):
        def _emit(kind, payload):
            if kind == "progress" and isinstance(payload, dict) and payload.get("fraction") is not None:
                payload = {**payload, "fraction": min(1.0, base + span * payload["fraction"])}
            emit(kind, payload)

        return _emit

    manifest = []
    for p, size in sizes:
        span = 0.20 * (size / total_bytes)
        base = 0.20 * (checked_done / total_bytes)
        manifest.append(
            {
                "file": p.name,
                "sha256": checksum(p, stop, weighted_emit(base, span)),
                "directory": p.parent.name if p.suffix == ".mp4" else "",
                "pieces": pieces[p],
            }
        )
        checked_done += size
    staged_done = 0
    for i, volume in enumerate(volumes, 1):
        label = f"TAPE_{i:03}_OF_{len(volumes):03}"
        vol_bytes = max(1, sum(length for _, _, _, length in volume))
        vol_base = 0.20 + 0.80 * (staged_done / total_bytes)
        vol_span = 0.80 * (vol_bytes / total_bytes)
        with tempfile.TemporaryDirectory(dir=output) as temp:
            stage = Path(temp) / "data"
            stage.mkdir()
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
            shutil.copyfile(HERE / "Restore.ps1", stage / "Restore.ps1")
            (stage / "READ ME.txt").write_text(
                f"Tapehouse archive. Disc {i} of {len(volumes)}.\r\n"
                "Copy all discs in this set into one new folder. Repeated files are identical.\r\n"
                "Run Restore.ps1 in PowerShell there to reassemble split files and check SHA-256.\r\n"
                "Keep enough free space for the reconstructed original. Never delete the discs\r\n"
                "or source files until you check the restored video and have another backup.\r\n"
            )
            copied_in_vol = 0
            for path, name, pos, length in volume:
                with path.open("rb") as src, (stage / name).open("xb") as dest:
                    src.seek(pos)
                    while dest.tell() < length:
                        check(stop)
                        chunk = src.read(min(BLOCK, length - dest.tell()))
                        if not chunk:
                            raise OSError(f"Unexpected end of {path.name}")
                        dest.write(chunk)
                        written = dest.tell()
                        emit(
                            "progress",
                            {
                                "title": f"Preparing archive disc {i} of {len(volumes)}",
                                "detail": f"{name}   ·   {written / 1e9:.2f} / {length / 1e9:.2f} GB",
                                "fraction": min(
                                    1.0, vol_base + vol_span * 0.45 * ((copied_in_vol + written) / vol_bytes)
                                ),
                            },
                        )
                copied_in_vol += length
            iso = Path(temp) / "disc.iso"
            udf(stage, iso, label, capacity, stop, weighted_emit(vol_base + vol_span * 0.45, vol_span * 0.55))
            iso.rename(output / (label + ".iso"))
        staged_done += vol_bytes


def _weighted_progress(emit, base, span, prefix=""):
    def _emit(kind, payload_data):
        if kind == "progress" and isinstance(payload_data, dict):
            frac = payload_data.get("fraction")
            updated = {
                **payload_data,
                "title": f"{prefix}{payload_data['title']}" if prefix else payload_data["title"],
                "fraction": None if frac is None else min(1.0, base + span * frac),
            }
            emit(kind, updated)
        else:
            emit(kind, payload_data)

    return _emit


def video_rate(data):
    mode = data.get("mode", "")
    return (50, 1) if "50 fps" in mode or "25 fps" in mode else (60000, 1001)


def playable(
    folder,
    output,
    capacity,
    stop,
    emit,
    clip_indices=None,
    source_kind="restored",
    iso_name="Blu-ray Video.iso",
    label="TAPEHOUSE",
    menu=None,
    full_hd=DEFAULT_1080P,
):
    from bluray_video import author, design

    data = load(folder)
    if source_kind == "original":
        original = folder / "Original.mkv"
        if not original.is_file():
            raise ValueError("Original.mkv is missing for this tape.")
        ranges = scene_ranges(data)
        if not ranges:
            raise ValueError("Original clip timestamps are unavailable in tape.json.")
        indices = _selected_indices(len(ranges), clip_indices)
        selected_ranges = [(float(ranges[i][0]), float(ranges[i][1])) for i in indices]
        if any(not 0 <= a < b < math.inf for a, b in selected_ranges):
            raise ValueError("Invalid clip timestamp range in tape.json.")
        files = [original] * len(indices)
    else:
        indices = _selected_indices(len(data.get("cleaned") or []), clip_indices)
        files = payload(folder, indices)[2:]
    menu = menu or design(folder, data, indices, files, stop)
    duration = sum(menu.durations)
    # Leave room for transport packets, AC-3, mux overhead and encoder variation.
    kbps = min(16000, math.floor((capacity - RESERVE) * 8 * 0.84 / duration / 1000) - 384)
    if kbps < 3000:
        raise ValueError("Selected clips are too long for this disc at the minimum quality. Choose a larger disc or fewer clips.")
    if shutil.disk_usage(output).free < duration * (kbps + 384) * 1000 / 8 * 2.4 + RESERVE:
        raise ValueError("Not enough free space for the Blu-ray streams and disc image.")
    # High-rate 1080p uses AVC level 4.2 and falls outside standard BD-Video.
    rate = video_rate(data)
    fps = f"{rate[0]}/{rate[1]}"
    keyint = str(round(rate[0] / rate[1]))
    size = "1920:1080" if full_hd else "1280:720"
    resolution = "1080p" if full_hd else "720p"
    encoding = f"{resolution} {round(rate[0] / rate[1], 2):g} fps H.264 ({kbps} kb/s) + AC-3 stereo"
    scale_vf = (
        f"fps={fps},scale={size}:force_original_aspect_ratio=decrease:"
        f"force_divisible_by=2:reset_sar=1,pad={size}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )
    disc_tag = "originals" if source_kind == "original" else "restored clips"
    with tempfile.TemporaryDirectory(dir=output) as temp:
        d = Path(temp).resolve()
        if source_kind == "original":
            inputs = []
            parts = []
            joins = []
            for k, (a, b) in enumerate(selected_ranges):
                inputs += ["-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(original.resolve())]
                parts.append(f"[{k}:v]setpts=PTS-STARTPTS,{scale_vf}[v{k}]")
                parts.append(
                    f"[{k}:a]asetpts=PTS-STARTPTS,aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a{k}]"
                )
                joins.append(f"[v{k}][a{k}]")
            parts.append(f"{''.join(joins)}concat=n={len(selected_ranges)}:v=1:a=1[v][a]")
            src_args = inputs + ["-filter_complex", ";".join(parts), "-map", "[v]"]
            audio_map = "[a]"
        else:
            lines = []
            for path, length in zip(files, menu.durations, strict=True):
                escaped = path.as_posix().replace("'", "'\\''")
                lines.extend([f"file '{escaped}'", f"duration {length:.9f}"])
            (d / "clips.txt").write_text("\n".join(lines), encoding="utf8")
            # AAC priming can give the concat input a negative start time. Start both
            # decoded tracks at zero so constant-rate encoding doesn't repeat frame 1.
            src_args = [
                "-f", "concat", "-safe", "0", "-i", "clips.txt", "-map", "0:v",
                "-vf", f"setpts=PTS-STARTPTS,{scale_vf}", "-af", "asetpts=PTS-STARTPTS",
            ]
            audio_map = "0:a"
        emit(
            "progress",
            {
                "title": f"Encoding {disc_tag} Blu-ray…",
                "detail": f"{encoding}   ·   00:00:00 / {timestamp(duration)}",
                "fraction": 0.0,
            },
        )
        run(
            FF
            + ["-v", "error", "-progress", "pipe:1"]
            + src_args
            + ["-map", audio_map, "-r", fps, "-forced-idr", "1", "-force_key_frames",
               ",".join(f"{t:.9f}" for t in menu.chapters)]
            + [
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-profile:v",
                "high",
                "-level:v",
                "4.2" if full_hd else "4.1",
                "-bluray-compat",
                "1",
                "-aud",
                "1",
                "-b:v",
                f"{kbps}k",
                "-maxrate",
                "24000k",
                "-bufsize",
                "24000k",
                "-nal-hrd",
                "vbr",
                "-g",
                keyint,
                "-bf",
                "3",
                "-refs",
                "4",
                "-slices",
                "4",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-colorspace",
                "bt709",

                "-c:a",
                "ac3",
                "-ac",
                "2",
                "-ar",
                "48000",
                "-b:a",
                "384k",
                "-streamid", "0:4113", "-streamid", "1:4352",
                "-f", "mpegts", "-mpegts_m2ts_mode", "1", "-mpegts_pmt_start_pid", "256",
                "movie.m2ts",
            ],
            stop,
            lambda n: emit(
                "progress",
                {
                    "title": f"Encoding {disc_tag} Blu-ray…",
                    "detail": f"{encoding}   ·   {timestamp(n * duration)} / {timestamp(duration)}",
                    "fraction": min(0.85, n * 0.85),
                },
            ),
            duration,
            d,
        )
        author(
            d, menu, rate, output, capacity, stop, emit, iso_name, label,
            video="1080p" if full_hd else "720",
        )


def two_disc_set(
    folder, output, capacity, stop, emit, clip_indices=None, *,
    original_1080p=DEFAULT_1080P, restored_1080p=DEFAULT_1080P,
):
    """Build two playable Blu-ray Video ISOs for selected clips: Originals and Restored."""
    data = load(folder)
    if len(data.get("cleaned_ranges") or []) != len(data.get("cleaned") or []):
        raise ValueError("Original clip timestamps are unavailable in tape.json.")
    indices = _selected_indices(len(data.get("cleaned") or []), clip_indices)
    from bluray_video import design

    menu = design(folder, data, indices, payload(folder, indices)[2:], stop)
    playable(
        folder,
        output,
        capacity,
        stop,
        _weighted_progress(emit, 0.0, 0.5, "Disc 1 of 2 (Originals)  ·  "),
        clip_indices=indices,
        source_kind="original",
        full_hd=original_1080p,
        iso_name="Originals.iso",
        label="TAPE_ORIG",
        menu=menu,
    )
    playable(
        folder,
        output,
        capacity,
        stop,
        _weighted_progress(emit, 0.5, 0.5, "Disc 2 of 2 (Restored)  ·  "),
        clip_indices=indices,
        source_kind="restored",
        full_hd=restored_1080p,
        iso_name="Restored.iso",
        label="TAPE_RESTORED",
        menu=menu,
    )
    cleaned = data.get("cleaned") or []
    ranges = data.get("cleaned_ranges") or []
    lines = [
        f"Tapehouse Two-Disc Blu-ray Set — {data.get('title', folder.name)}",
        f"Disc 1: Originals.iso ({'1080p' if original_1080p else '720p'} from Original.mkv)",
        f"Disc 2: Restored.iso ({'1080p' if restored_1080p else '720p'} restored clips)",
    ]
    if original_1080p or restored_1080p:
        lines.append("High frame rate 1080p has limited player support.")
    lines.extend(["", "Included clips:"])
    for i in indices:
        a, b = ranges[i]
        rel = cleaned[i]
        badge, _, _ = clip_status_badge(clip_restoration_info(data, rel))
        lines.append(f"  Clip {i + 1:02}  {timestamp(a)} - {timestamp(b)}  ·  {badge}  ({Path(rel).name})")
    (output / "DISC_INFO.txt").write_text("\r\n".join(lines) + "\r\n", encoding="utf8")


def build(
    folder, destination, gb, video, stop, emit, clip_indices=None, *,
    original_1080p=DEFAULT_1080P, restored_1080p=DEFAULT_1080P,
):
    mode = "video" if video is True else "archive" if video is False else str(video)
    suffix = {
        "archive": "-Archive-",
        "video": "-Video-",
        "originals": "-Originals-",
        "both": "-TwoDiscs-",
    }[mode]
    output = destination / (folder.name + suffix + uuid4().hex[:6])
    output.mkdir(parents=True)
    emit("destination", output)
    if mode == "both":
        two_disc_set(
            folder, output, gb * GB, stop, emit, clip_indices=clip_indices,
            original_1080p=original_1080p,
            restored_1080p=restored_1080p,
        )
    elif mode == "originals":
        playable(
            folder, output, gb * GB, stop, emit, clip_indices=clip_indices,
            source_kind="original", iso_name="Originals.iso", label="TAPE_ORIG",
            full_hd=original_1080p,
        )
    elif mode == "video":
        playable(folder, output, gb * GB, stop, emit, clip_indices=clip_indices, full_hd=restored_1080p)
    else:
        archive(folder, output, gb * GB, stop, emit, clip_indices=clip_indices)
    return output


def burn(iso):
    """Open the interactive burner only. The user chooses the drive and confirms writing."""
    image = Path(iso).resolve(strict=True)
    if image.suffix.lower() != ".iso" or not image.is_file():
        raise ValueError("Choose an existing ISO file.")
    system = Path(win32api.GetSystemDirectory())
    burner = str(system / "isoburn.exe")
    subprocess.Popen([burner, str(image)], cwd=system, creationflags=HIDDEN)
