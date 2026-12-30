"""Local tape restoration. Work in YUV and preserve timing with CFR resampling at the input."""

import contextlib
import os
import re
import shutil
import subprocess as sp  # nosemgrep: gitlab.bandit.B404
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

import engine

SAMPLE_RATE = 48000
TOOLS = engine.TOOLS
MODEL = TOOLS / "drunet-fp16.onnx"
DETAIL_MODEL = TOOLS / "realesr-general-x4v3-fp16.onnx"
DENOISER_SPECS = {
    "DRUNet (default)": TOOLS / "drunet-fp16.onnx",
    "FFDNet (fast)": TOOLS / "ffdnet-fp16.onnx",
}
UPSCALER_SPECS = {
    "Real-ESRGAN (fast)": (TOOLS / "realesr-general-x4v3-fp16.onnx", 0.50),
    "Nomos8kSC (natural texture)": (TOOLS / "nomos8k-sc-x4-fp16.onnx", 0.375),
    "UltraSharp (crisp edges)": (TOOLS / "4x-ultrasharp-fp16.onnx", 0.375),
    "Remacri (soft photo)": (TOOLS / "4x-remacri-fp16.onnx", 0.375),
    "VHS2HD (tape cleanup)": (TOOLS / "vhs2hd-fp16.onnx", 0.50),
    "SPAN x2 (fast, natural)": (TOOLS / "spanx2-ch48-fp16.onnx", 0.50),
    "ArtCNN C4F32 (ultra-fast)": (TOOLS / "artcnn-c4f32-fp16.onnx", 0.50),
}
LUMA_UPSCALERS = {"ArtCNN C4F32 (ultra-fast)"}
cv.setNumThreads(3)

PROFILES = {
    "Light": {
        "rh": 720,
        "sigma": 2.4,
        "neural_mix": 0.50,
        "fast_bilateral": (5, 5, 1.0),
        "max_blend": 0.28,
        "flow_div": 11.0,
        "ripple_clamp": 2.5,
        "ripple_gain": 0.55,
        "dehalo": 0.55,
        "chroma_bilateral": (5, 8, 1.2),
        "cas": 0.26,
        "rates": (14, 10, 6),
    },
    "Balanced": {
        "rh": 720,
        "sigma": 3.2,
        "neural_mix": 0.60,
        "fast_bilateral": (5, 7, 1.2),
        "max_blend": 0.38,
        "flow_div": 12.0,
        "ripple_clamp": 3.0,
        "ripple_gain": 0.65,
        "dehalo": 0.72,
        "chroma_bilateral": (5, 10, 1.4),
        "cas": 0.18,
        "rates": (12, 8, 5),
    },
    "Heavy": {
        "rh": 540,
        "sigma": 5.0,
        "neural_mix": 0.78,
        "fast_bilateral": (5, 10, 1.6),
        "max_blend": 0.60,
        "flow_div": 15.0,
        "ripple_clamp": 4.0,
        "ripple_gain": 0.80,
        "dehalo": 0.78,
        "chroma_bilateral": (5, 12, 1.8),
        "cas": 0.18,
        "rates": (10, 7, 4),
    },
}


_K1_3 = np.ones((1, 3), np.uint8)
_K1_4 = np.ones((1, 4), np.uint8)
_K1_5 = np.ones((1, 5), np.uint8)
_K1_6 = np.ones((1, 6), np.uint8)
_K1_11 = np.ones((1, 11), np.uint8)
_K1_13 = np.ones((1, 13), np.uint8)
_K1_15 = np.ones((1, 15), np.uint8)
_K3_1 = np.ones((3, 1), np.uint8)
_K5_1 = np.ones((5, 1), np.uint8)
_K7_1 = np.ones((7, 1), np.uint8)
_STRIP = 32


@lru_cache
def _balance_thresholds():
    # Differences between byte samples are integers. Preserve the original float32 cutoff.
    return np.ceil(np.arange(256, dtype=np.float32) * 0.45).astype(np.uint8)


def remove_dropouts(y, thresh=12.0):
    """Remove thin (1-3 px tall) horizontal VHS dropout/comet streaks without nibbling rail edges."""
    h = y.shape[0]
    if h < 8:
        return y
    pad = cv.copyMakeBorder(y, 3, 3, 0, 0, cv.BORDER_REPLICATE)
    bt = _balance_thresholds()
    mask_all = rep = adjacent = None
    for r, kh, kv in ((1, _K1_4, _K3_1), (2, _K1_6, _K5_1), (3, _K1_6, _K7_1)):
        up, dn = pad[3 - r : 3 - r + h], pad[3 + r : 3 + r + h]
        # For neighbors on the same side, far - span is the nearer distance.
        # On opposite sides span >= far, so saturated subtraction rejects the edge.
        d_up = cv.absdiff(y, up)
        d_dn = cv.absdiff(y, dn)
        far = cv.max(d_up, d_dn, dst=d_up)
        mag = cv.subtract(far, cv.absdiff(up, dn, dst=d_dn), dst=d_dn)
        spike = cv.compare(mag, thresh + (r - 1) * 3.0, cv.CMP_GT)
        if not cv.countNonZero(spike):
            continue
        balanced = cv.compare(mag, cv.LUT(far, bt), cv.CMP_GE)
        cv.bitwise_and(spike, balanced, dst=spike)
        if not cv.countNonZero(spike):
            continue
        horiz = cv.erode(spike, kh)
        cv.dilate(horiz, kh, dst=horiz)
        thick = cv.erode(horiz, kv)
        cv.dilate(thick, kv, dst=thick)
        thin = cv.subtract(horiz, thick, dst=horiz)
        if r == 1:
            strong = cv.compare(mag, thresh + 14.0, cv.CMP_GT)
            cv.bitwise_and(balanced, strong, dst=strong)
            cv.bitwise_or(thin, strong, dst=thin)
        if not cv.countNonZero(thin):
            continue
        if rep is None:
            rep = y.copy()
            mask_all = thin.copy()
            new_px = thin
        else:
            new_px = cv.subtract(thin, mask_all)
            cv.bitwise_or(mask_all, thin, dst=mask_all)
        # A quarter-unit bias rounds half-integer averages up, even with ties-to-even.
        average = cv.addWeighted(up, 0.5, dn, 0.5, 0.25)
        if r == 1:
            adjacent = average
        cv.copyTo(average, new_px, rep)
    if mask_all is None:
        return y
    if adjacent is None:
        adjacent = cv.addWeighted(pad[2 : 2 + h], 0.5, pad[4 : 4 + h], 0.5, 0.25)
    tail = cv.subtract(cv.dilate(mask_all, _K1_3), mask_all)
    if cv.countNonZero(tail):
        cv.copyTo(adjacent, tail, rep)
    return rep


def dehalo_mild(y, strength=0.72):
    """Suppress wide bright HDMI ringing halos next to steep edges while protecting thin bright text."""
    if strength <= 0:
        return y
    # Morphology is min/max on byte samples. Sobel is integral and all thresholds
    # are below 255, so saturation of its absolute value cannot change the masks.
    h = y.shape[0]
    opened = cv.dilate(cv.erode(y, _K1_13), _K1_13)
    gx = cv.convertScaleAbs(cv.Sobel(y, cv.CV_16S, 1, 0, ksize=3))
    ring = cv.compare(cv.dilate(gx, _K1_15), 30, cv.CMP_GT)
    core = cv.compare(cv.dilate(gx, _K1_3), 65, cv.CMP_GT)
    bright = cv.compare(cv.dilate(opened, _K1_15), 110, cv.CMP_GT)
    # Process strictly 1D horizontal strips inside L2 cache, skipping empty strips.
    out_all = None
    s32 = np.float32(strength)
    core_val = np.float32(1) - np.float32(0.55)
    for y0 in range(0, h, _STRIP):
        y1 = min(h, y0 + _STRIP)
        b = bright[y0:y1]
        mask = cv.bitwise_and(ring[y0:y1], b)
        if not cv.countNonZero(mask):
            continue
        if out_all is None:
            out_all = y.copy()
        cmask = cv.bitwise_and(core[y0:y1], b)
        # Every core pixel also belongs to the wider ring.
        zone = (mask != 0).astype(np.float32)
        zone[cmask != 0] = core_val
        cv.GaussianBlur(zone, (5, 1), 1.0, dst=zone)
        ys = y[y0:y1]
        out = s32 * zone
        out *= cv.subtract(ys, opened[y0:y1])
        np.subtract(ys, out, out=out)
        low = cv.GaussianBlur(out, (9, 1), 1.8)
        clamped = cv.max(out, cv.erode(low, _K1_5))
        cv.min(clamped, cv.dilate(low, _K1_5), dst=clamped)
        clamped -= out
        zone *= 0.35
        clamped *= zone
        out += clamped
        out += 0.5
        out_all[y0:y1] = np.clip(out, 0, 255, out=out).astype(np.uint8)
    return y if out_all is None else out_all


def _build_luma_lut(levels):
    x = np.arange(256, dtype=np.float32)
    bp = float(levels["black_pull"])
    gain = float(levels["gain"])
    knee = float(levels["knee"])
    toe = bp * np.exp(-((np.maximum(0.0, x - 16.0)) / 58.0) ** 2)
    val = 16.0 + (np.maximum(0.0, x - 16.0) - toe * 0.85) * gain
    head = 234.0 - knee
    over = np.maximum(0.0, val - knee)
    val = np.where(val > knee, knee + head * np.tanh(over / (head * 1.15)), val)
    return np.clip(val + 0.5, 16, 235).astype(np.uint8)


def estimate_levels(source, start, end, edge_pct=0, h=1080):
    """Sample frames across a clip for a soft-knee highlight-safe LUT and clamped white balance."""
    duration = max(0.5, end - start)
    count = min(12, max(4, round(duration / 6)))
    times = [start + duration * (i + 0.5) / count for i in range(count)]
    p1s, p99s, p995s, sats, nu, nv = [], [], [], [], [], []
    trim = 2 * round(h * edge_pct / 200) if edge_pct else 0
    vf = (f"crop=iw:ih-{trim}:0:0," if trim else "") + "scale=160:120,format=yuv420p"
    sz = 160 * 120 * 3 // 2

    def sample(t):
        try:
            return sp.check_output(
                engine.FF
                + ["-v", "error", "-ss", f"{t:.3f}", "-i", str(source), "-frames:v", "1", "-an"]
                + ["-vf", vf, "-f", "rawvideo", "-"],
                creationflags=engine.HIDDEN,
                stderr=sp.DEVNULL,
                timeout=8,
            )
        except (OSError, sp.SubprocessError):
            return b""

    # Each exact seek is independent. Keep the same timestamps and sample order.
    with ThreadPoolExecutor(max_workers=3) as pool:
        samples = list(pool.map(sample, times))
    for raw in samples:
        if len(raw) != sz:
            continue
        arr = np.frombuffer(raw, np.uint8)
        y = arr[: 160 * 120].reshape(120, 160)
        u = arr[160 * 120 : 160 * 120 + 80 * 60].reshape(60, 80)
        v = arr[160 * 120 + 80 * 60 :].reshape(60, 80)
        if u.mean() > 160 and v.mean() < 115:
            continue
        p1, p99, p995 = np.percentile(y, (1, 99, 99.5))
        p1s.append(float(p1))
        p99s.append(float(p99))
        p995s.append(float(p995))
        chroma_mag = np.hypot(u.astype(np.float32) - 128.0, v.astype(np.float32) - 128.0)
        sats.append(float(chroma_mag.mean()))
        yh = y[::2, ::2]
        # Restrict white-balance sampling to truly near-grey mid-bright pixels (skip pastel blankets/sky)
        neutral = (yh >= 100) & (yh <= 228) & (chroma_mag < 16.0)
        if neutral.sum() >= 60:
            nu.append(float(np.median(u[neutral])))
            nv.append(float(np.median(v[neutral])))
    if not p1s:
        return None
    lo, hi99, hi995 = float(np.median(p1s)), float(np.median(p99s)), float(np.median(p995s))
    mean_sat = float(np.median(sats))
    black_pull = min(22.0, max(0.0, (lo - 18.0) * 0.55))
    gain = min(1.06, max(1.0, 224.0 / max(180.0, hi995)))
    wb_u = float(np.clip((128.0 - float(np.median(nu))) * 0.50, -5.5, 5.5)) if nu else 0.0
    wb_v = float(np.clip((128.0 - float(np.median(nv))) * 0.50, -5.5, 5.5)) if nv else 0.0
    if hi99 >= 220 or max(abs(wb_u), abs(wb_v)) >= 3.0:
        sat = 1.04
    else:
        sat = 1.08 if mean_sat < 16.0 else 1.05
    return {
        "mode": "v4",
        "black_pull": round(black_pull, 3),
        "gain": round(gain, 4),
        "knee": 200.0,
        "wb_u": round(wb_u, 3),
        "wb_v": round(wb_v, 3),
        "sat": round(sat, 3),
    }


@lru_cache(maxsize=32)
def _level_tables(black_pull, gain, knee, wb_u, wb_v, sat):
    y = _build_luma_lut({"black_pull": black_pull, "gain": gain, "knee": knee})
    x = np.arange(256, dtype=np.float32)

    def chroma(wb):
        return np.clip((x + wb - 128.0) * sat + 128.0 + 0.5, 16, 240).astype(np.uint8)

    return y, chroma(wb_u), chroma(wb_v)


def apply_levels(y, u, v, levels):
    if not levels:
        return y, u, v
    if levels.get("mode") == "v4":
        tables = _level_tables(
            levels["black_pull"], levels["gain"], levels["knee"],
            levels["wb_u"], levels["wb_v"], levels["sat"],
        )
    else:
        shift, gain, sat = levels["shift"], levels["gain"], levels["sat"]
        x = np.arange(256, dtype=np.float32)
        luma = np.clip((x - shift) * gain + shift * 0.08 + 0.5, 16, 238).astype(np.uint8)
        chroma = np.clip((x - 128.0) * sat + 128.0 + 0.5, 16, 240).astype(np.uint8)
        tables = luma, chroma, chroma
    return tuple(cv.LUT(plane, table) for plane, table in zip((y, u, v), tables))


@lru_cache(maxsize=16)
def _sr_mix_tables(mix):
    x = np.arange(256, dtype=np.float32)
    return x * (1.0 - mix), x * mix


def clamp_sr_halos(base_rgb, sr_rgb, mix):
    """Blend SR output while preventing halo amplification beside steep edges."""
    h = base_rgb.shape[0]
    base_y = cv.cvtColor(base_rgb, cv.COLOR_RGB2GRAY)
    sr_y = cv.cvtColor(sr_rgb, cv.COLOR_RGB2GRAY)
    gx = cv.convertScaleAbs(cv.Sobel(base_y, cv.CV_16S, 1, 0, ksize=3))
    ring = cv.compare(cv.dilate(gx, _K1_11), 25, cv.CMP_GT)
    # Keep the two float32 products separate. Fusing them changes half-byte ties.
    t0, t1 = _sr_mix_tables(float(mix))
    out = np.empty_like(base_rgb)
    # Process in L2-cache-sized horizontal strips using OpenCV SIMD operations.
    for y0 in range(0, h, _STRIP):
        y1 = min(h, y0 + _STRIP)
        dy = cv.subtract(sr_y[y0:y1], base_y[y0:y1], dtype=cv.CV_32F)
        shift = cv.min(cv.max(dy, -13.0), 12.0)
        cv.copyTo(cv.min(cv.max(dy, -3.0), 2.0), ring[y0:y1], shift)
        cv.subtract(shift, dy, dst=shift)
        cv.multiply(shift, mix, dst=shift)
        buf = cv.LUT(base_rgb[y0:y1], t0)
        cv.add(buf, cv.LUT(sr_rgb[y0:y1], t1), dst=buf)
        cv.add(buf, cv.merge((shift, shift, shift)), dst=buf)
        cv.add(buf, (0.5, 0.5, 0.5, 0.0), dst=buf)
        cv.threshold(buf, 0.0, 0.0, cv.THRESH_TOZERO, dst=buf)
        cv.threshold(buf, 255.0, 255.0, cv.THRESH_TRUNC, dst=buf)
        out[y0:y1] = buf.astype(np.uint8)
    return out


@lru_cache
def _half_to_byte():
    """Every possible float16 output, with a separate sentinel for NaN and infinity."""
    values = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)
    finite = np.isfinite(values)
    table = np.full(65536, 256, np.uint16)
    table[finite] = np.clip(values[finite] * 255.0 + 0.5, 0, 255).astype(np.uint16)
    return table


def detail_rgb(out, size):
    # Keep the network's planar layout through conversion. For exact 2:1 area
    # reduction OpenCV uses the same rounded four-pixel sum for one or three channels.
    if out.dtype == np.float16:
        halve = out.shape[1:] == (2 * size[1], 2 * size[0])
        planes = []
        for channel in out:
            values = cv.LUT(channel.view(np.uint16), _half_to_byte())
            if cv.minMaxLoc(values)[1] > 255:
                raise RuntimeError("GPU detail boost failed. Set AI detail boost to Off.")
            plane = cv.convertScaleAbs(values)
            planes.append(cv.resize(plane, size, interpolation=cv.INTER_AREA) if halve else plane)
        rgb = cv.merge(planes)
        if halve:
            return rgb
    else:
        if not np.isfinite(out).all():
            raise RuntimeError("GPU detail boost failed. Set AI detail boost to Off.")
        rgb = np.clip(out.astype(np.float32).transpose(1, 2, 0) * 255 + 0.5, 0, 255).astype(np.uint8)
    return cv.resize(rgb, size, interpolation=cv.INTER_AREA)


def detail_luma(out, size):
    """Convert a single-channel planar upscaler output to uint8 luma at target size."""
    if out.dtype == np.float16:
        values = cv.LUT(out[0].view(np.uint16), _half_to_byte())
        if cv.minMaxLoc(values)[1] > 255:
            raise RuntimeError("GPU detail boost failed. Set AI detail boost to Off.")
        plane = cv.convertScaleAbs(values)
    else:
        if not np.isfinite(out).all():
            raise RuntimeError("GPU detail boost failed. Set AI detail boost to Off.")
        plane = np.clip(out[0].astype(np.float32) * 255 + 0.5, 0, 255).astype(np.uint8)
    if plane.shape != (size[1], size[0]):
        return cv.resize(plane, size, interpolation=cv.INTER_AREA)
    return plane


class DetailBooster:
    """Half-precision ONNX upscaler with halo clamping and temporal delta stabilization."""

    def __init__(self, rw, rh, out_w, out_h, mix, upscaler=None, compile_net=None):
        name = upscaler if upscaler in UPSCALER_SPECS else engine.UPSCALERS[0]
        model_path, scale_in = UPSCALER_SPECS[name]
        if not model_path.exists():
            raise RuntimeError(
                f"Upscaler model missing ({model_path.name}). "
                "Run python setup_local.py upscalers or choose Real-ESRGAN (fast)."
            )
        self.rw, self.rh = rw, rh
        self.out_w, self.out_h = out_w, out_h
        self.luma_only = name in LUMA_UPSCALERS
        self.sw = max(128, round(rw * scale_in / 2) * 2)
        self.sh = max(96, round(rh * scale_in / 2) * 2)
        self.mix = float(mix)
        self.input_lut = (np.arange(256, dtype=np.float16) * np.float16(1 / 255)).view(np.uint16)
        # Compute flow and warp temporal detail delta at quarter output res (~9x faster than full-res).
        self.flow_size = (max(80, out_w // 4), max(60, out_h // 4))
        self.flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.flow_grid = np.stack(
            np.meshgrid(np.arange(self.flow_size[0]), np.arange(self.flow_size[1])), axis=-1
        ).astype("f")
        rng = np.random.default_rng(1995)
        self.grain_bank = rng.normal(0.0, 0.55, (16, 128, 128)).astype(np.float32)
        reps_x = (out_w + 127) // 128
        self.grain_strips = [
            cv.repeat(tile, (_STRIP + 255) // 128, reps_x)[:, :out_w] for tile in self.grain_bank
        ]
        self.reset()
        channels = 1 if self.luma_only else 3
        if compile_net:
            self.net = compile_net(model_path, (1, channels, self.sh, self.sw))
            return

        import onnx
        import onnxruntime as ort

        # Read dim_param names by axis so models with swapped labels (e.g. Remacri) still bind accurately.
        meta = onnx.load(str(model_path), load_external_data=False)
        dims = meta.graph.input[0].type.tensor_type.shape.dim
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.enable_mem_pattern = False
        for axis, val in ((0, 1), (2, self.sh), (3, self.sw)):
            if dims[axis].dim_param:
                opts.add_free_dimension_override_by_name(dims[axis].dim_param, val)
        self.net = ort.InferenceSession(str(model_path), opts, providers=["DmlExecutionProvider"])
        if self.net.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError("DirectML unavailable. Set AI detail boost to Off.")

    def reset(self):
        self.prev_thumb = None
        self.prev_delta_s = None
        self.frame_no = 0

    def __call__(self, y, u, v):
        return self.finish(*self.infer(y, u, v))

    def infer(self, y, u, v):
        yuv = np.concatenate([y.ravel(), u.ravel(), v.ravel()]).reshape(self.rh * 3 // 2, self.rw)
        base_rgb = cv.cvtColor(yuv, cv.COLOR_YUV2RGB_I420)
        small = cv.resize(base_rgb, (self.sw, self.sh), interpolation=cv.INTER_AREA)
        if self.luma_only:
            # Feed full-range Y matching RGB2YCrCb in finish() so ArtCNN doesn't lift TV-range blacks.
            small_y = cv.cvtColor(small, cv.COLOR_RGB2YCrCb)[:, :, 0]
            x = np.empty((1, 1, self.sh, self.sw), dtype=np.float16)
            cv.LUT(small_y, self.input_lut, dst=x[0, 0].view(np.uint16))
        else:
            x = np.empty((1, 3, self.sh, self.sw), dtype=np.float16)
            for i, plane in enumerate(cv.split(small)):
                cv.LUT(plane, self.input_lut, dst=x[0, i].view(np.uint16))
        out = self.net.run(None, {"input": x})[0][0]
        return base_rgb, out

    def finish(self, base_rgb, out):
        base_out = (
            base_rgb
            if (self.rw == self.out_w and self.rh == self.out_h)
            else cv.resize(base_rgb, (self.out_w, self.out_h), interpolation=cv.INTER_LANCZOS4)
        )
        if self.luma_only:
            sr_y = detail_luma(out, (self.out_w, self.out_h))
            ycrcb = cv.cvtColor(base_out, cv.COLOR_RGB2YCrCb)
            ycrcb[:, :, 0] = sr_y
            sr_out = cv.cvtColor(ycrcb, cv.COLOR_YCrCb2RGB)
        else:
            sr_out = detail_rgb(out, (self.out_w, self.out_h))
        # Fast quarter-res temporal delta stabilization cuts SR shimmer with minimal CPU cost
        delta_s = (
            cv.resize(sr_out, self.flow_size, interpolation=cv.INTER_AREA).astype(np.float32)
            - cv.resize(base_out, self.flow_size, interpolation=cv.INTER_AREA).astype(np.float32)
        )
        thumb = cv.resize(cv.cvtColor(base_out, cv.COLOR_RGB2GRAY), self.flow_size, interpolation=cv.INTER_AREA)
        stabilized_sr = sr_out
        if self.prev_thumb is not None and cv.absdiff(thumb, self.prev_thumb).mean() < 20.0:
            fl = self.flow.calc(thumb, self.prev_thumb, None)
            coords = self.flow_grid + fl
            warped_d = cv.remap(
                self.prev_delta_s, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
            )
            warped_t = cv.remap(
                self.prev_thumb, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
            )
            still = np.clip(1.0 - cv.absdiff(thumb, warped_t).astype(np.float32) / 10.0, 0.0, 1.0)
            correction = (warped_d - delta_s) * (still[..., None] * 0.30)
            corr = cv.resize(correction, (self.out_w, self.out_h), interpolation=cv.INTER_LINEAR)
            delta_s += correction
            corr += sr_out
            corr += 0.5
            stabilized_sr = np.clip(corr, 0, 255, out=corr).astype(np.uint8)
        self.prev_thumb = thumb
        self.prev_delta_s = delta_s
        blended = clamp_sr_halos(base_out, stabilized_sr, self.mix)
        i420 = cv.cvtColor(blended, cv.COLOR_RGB2YUV_I420)
        tile = self.grain_strips[self.frame_no % len(self.grain_strips)]
        ly = i420[: self.out_h]
        gx_all = cv.convertScaleAbs(cv.Sobel(ly, cv.CV_16S, 1, 0, ksize=3))
        flat_lut, mid_lut = _grain_tables()
        for y0 in range(0, self.out_h, _STRIP):
            y1 = min(self.out_h, y0 + _STRIP)
            oy = y0 % 128
            ys = ly[y0:y1]
            grain = tile[oy : oy + (y1 - y0)].copy()
            grain *= cv.LUT(gx_all[y0:y1], flat_lut)
            grain *= cv.LUT(ys, mid_lut)
            grain += ys
            grain += 0.5
            ys[:] = np.clip(grain, 16, 235, out=grain)
        self.frame_no += 1
        return i420.tobytes()


@lru_cache
def _grain_tables():
    x = np.arange(256, dtype=np.float32)
    flat = np.clip(1.0 - x / 24.0, 0.0, 1.0)
    mid = np.clip((x - 20.0) / 30.0, 0.0, 1.0) * np.clip((232.0 - x) / 30.0, 0.0, 1.0)
    return flat, mid


def get_profile(name):
    return PROFILES.get(name, PROFILES["Balanced"])


def working_size(w, h, out_width, enabled, profile):
    """Preserve output aspect ratio at the restoration working height."""
    if not enabled:
        return w, h
    rh = min(h, profile["rh"])
    if h == 576:
        rh = 576
    rw = min(out_width, max(2, round(out_width * rh / h / 2) * 2))
    return rw, rh


def adaptive_deripple(y, clamp=3.0, gain=0.65):
    """Suppress alternating scanline ripple while preserving monotonic horizontal edges."""
    h = y.shape[0]
    pad = cv.copyMakeBorder(y, 1, 1, 0, 0, cv.BORDER_REPLICATE)
    out = np.empty_like(y)
    # Two-row overlap keeps the opposite-sign check and (5, 3) blur exact per strip.
    for y0 in range(0, h, _STRIP):
        y1 = min(h, y0 + _STRIP)
        p0 = max(0, y0 - 2)
        p1 = min(h, y1 + 2)
        ys = y[p0:p1]
        residual = cv.addWeighted(pad[p0:p1], 0.5, pad[p0 + 2 : p1 + 2], 0.5, 0, dtype=cv.CV_32F)
        residual -= ys
        # Each adjacent pair contributes to two rows. Replicated ends never alternate.
        opposite = residual[:-1] * residual[1:] < 0
        alt = np.zeros_like(residual)
        alt[1:-1] = opposite[:-1] & opposite[1:]
        mask = cv.GaussianBlur(alt, (5, 3), 0.9)
        lo = y0 - p0
        hi = lo + (y1 - y0)
        res = np.clip(residual[lo:hi], -clamp, clamp)
        res *= gain
        res *= mask[lo:hi]
        res += y[y0:y1]
        res += 0.5
        out[y0:y1] = np.clip(res, 0, 255, out=res).astype(np.uint8)
    return out


def estimate_chroma_shift(y, c, max_shift=5):
    """Estimate horizontal chroma shift relative to luma edges using normalized correlation."""
    rh, rw = c.shape
    y0, y1 = rh // 10, rh - rh // 10
    x0, x1 = rw // 12, rw - rw // 12
    if y1 - y0 < 16 or x1 - x0 <= 2 * max_shift + 8:
        return 0, 0.0, 0.0
    yh = cv.resize(y, (rw, rh), interpolation=cv.INTER_AREA).astype(np.float32)
    ey = np.abs(cv.Sobel(yh[y0:y1, x0:x1], cv.CV_32F, 1, 0, ksize=3))
    ec = np.abs(cv.Sobel(c[y0:y1, x0:x1].astype(np.float32), cv.CV_32F, 1, 0, ksize=3))
    ey -= ey.mean()
    ec -= ec.mean()
    a = ey[:, max_shift:-max_shift]
    an = float(np.linalg.norm(a))
    if an < 1e-3:
        return 0, 0.0, 0.0
    scores = {}
    for s in range(-max_shift, max_shift + 1):
        b = ec[:, max_shift + s : ec.shape[1] - max_shift + s]
        bn = float(np.linalg.norm(b))
        scores[s] = float((a * b).sum() / (an * bn)) if bn > 1e-3 else 0.0
    best = max(scores, key=scores.get)
    return best, scores[best], scores[0]


def shift_plane(plane, shift):
    if shift == 0:
        return plane
    out = np.roll(plane, -shift, axis=1)
    if shift > 0:
        out[:, -shift:] = plane[:, -1:]
    else:
        out[:, :-shift] = plane[:, :1]
    return out


class ChromaAligner:
    """Smooth horizontal U/V shift estimation across a clip to avoid frame-to-frame jitter."""

    def __init__(self, interval=15, window=5, margin=0.02):
        self.interval = interval
        self.window = window
        self.margin = margin
        self.history = ([], [])
        self.shifts = [0, 0]
        self.index = 0

    def update(self, y, uv):
        if self.index % self.interval == 0:
            for ch in (0, 1):
                s, best, zero = estimate_chroma_shift(y, uv[ch])
                accepted = s if best >= zero + self.margin else 0
                hist = self.history[ch]
                hist.append(accepted)
                del hist[: -self.window]
                self.shifts[ch] = round(float(np.median(hist)))
        self.index += 1
        return self.shifts[0], self.shifts[1]


def suppress_hiss(samples, depth):
    """Linked stereo soft attenuation with local noise estimation and onset protection."""
    if depth == 0 or len(samples) < 4096:
        return samples
    # Video-only workers never use the SciPy audio stack.
    from scipy import signal
    from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter1d

    freq, _, z = signal.stft(samples.T, SAMPLE_RATE, nperseg=2048, noverlap=1536)
    power = (np.abs(z) ** 2).mean(0)
    smoothed = gaussian_filter(power, (1.6, 2.2))
    # Exclude digital silence from the per-band noise estimate.
    active = smoothed.sum(0) > 1e-10
    if active.sum() < 16:
        return samples
    floor = np.percentile(smoothed[:, active], 20, axis=1)
    floor = np.minimum(floor * 1.22, gaussian_filter1d(floor, 8) * 1.55)[:, None]
    ratio = smoothed / (floor + 1e-18)
    # Tones and sharp attacks get less attenuation, even in a quiet passage.
    tonal = power / (gaussian_filter1d(power, 6, axis=0) + 1e-18)
    detail = np.maximum(np.clip((tonal - 4) / 6, 0, 1), np.clip((ratio - 1.25) / 2.5, 0, 1))
    detail = maximum_filter1d(detail, 3, axis=1)
    weight = np.interp(freq, [0, 800, 2500, 5200, 24000], [0, 0.06, 0.38, 1, 1])[:, None]
    loss = depth * weight * (1 - detail) / (1 + (ratio / 2.25) ** 3)
    gain = 10 ** (-gaussian_filter(loss, (1.25, 1.6)) / 20)
    _, clean = signal.istft(z * gain[None], SAMPLE_RATE, nperseg=2048, noverlap=1536)
    return np.clip(clean.T[: len(samples)], -1, 1).astype("<f4")


@contextlib.contextmanager
def pipe(cmd, writing=False):
    """Close both media processes promptly on failure, including cancelled GPU jobs."""
    with tempfile.TemporaryFile() as log:
        proc = sp.Popen(
            engine.FF + ["-v", "error"] + cmd,
            creationflags=engine.HIDDEN,
            stdin=sp.PIPE if writing else sp.DEVNULL,
            stdout=sp.DEVNULL if writing else sp.PIPE,
            stderr=log,
        )
        stream = proc.stdin if writing else proc.stdout
        try:
            yield stream
            stream.close()
            if proc.wait(timeout=120):
                raise BrokenPipeError
        except BrokenPipeError as exc:
            if proc.poll() is None:
                proc.wait(timeout=10)
            log.seek(0)
            raise RuntimeError(
                log.read().decode(errors="replace")[-1800:] or "Media pipe failed."
            ) from exc
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if not stream.closed:
                stream.close()


def check(stop):
    if stop.is_set():
        raise InterruptedError("Restoration cancelled. Original saved.")


def audio(source, start, duration, target, depth, stop, progress):
    # Use bounded memory even for multi-hour LP tapes. Overlap and crossfade changes
    # in estimated hiss so that the noise floor does not jump at chunk boundaries.
    read_args = [
        "-ss",
        str(start),
        "-i",
        str(source),
        "-t",
        str(duration),
        "-vn",
        "-af",
        f"aresample=48000:async=1:first_pts=0,apad=whole_dur={duration}",
        "-ac",
        "2",
        "-f",
        "f32le",
        "-",
    ]
    write_args = [
        "-f",
        "f32le",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-i",
        "-",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        str(target),
    ]
    with pipe(read_args) as src, pipe(write_args, True) as dest:
        step, overlap = 6 * SAMPLE_RATE, SAMPLE_RATE // 2
        tail = np.empty((0, 2), np.float32)
        previous = None
        count = 0
        while True:
            check(stop)
            raw = src.read(step * 8)
            if not raw:
                if previous is not None:
                    dest.write(previous.tobytes())
                break
            samples = np.concatenate([tail, np.frombuffer(raw, "<f4").reshape(-1, 2)])
            cleaned = suppress_hiss(samples, depth)
            if previous is not None:
                f = np.linspace(0, 1, len(previous), dtype="f")[:, None]
                cleaned[: len(previous)] = previous * (1 - f) + cleaned[: len(previous)] * f
            count += len(raw) // 8
            progress(min(1, count / SAMPLE_RATE / duration))
            if len(raw) < step * 8:
                dest.write(cleaned.tobytes())
                break
            dest.write(cleaned[:-overlap].tobytes())
            previous = cleaned[-overlap:].copy()
            tail = samples[-overlap:].copy()


class NeuralDenoiser:
    def __init__(self, w, h, sigma=3.2, mix=0.60, compile_net=None, denoiser=None):
        name = denoiser if denoiser in DENOISER_SPECS else engine.DENOISERS[0]
        model_path = DENOISER_SPECS[name]
        if not model_path.exists():
            raise RuntimeError(
                f"AI denoiser missing ({model_path.name}). "
                "Run python setup_local.py model or choose Fast restoration."
            )
        padded = (h + 7) // 8 * 8
        self.mix = mix
        self.tensor = np.full((1, 2, padded, w), sigma / 255, dtype=np.float16)
        self.input_lut = (np.arange(256, dtype=np.float32) * (1 / 255)).astype(np.float16).view(np.uint16)
        if compile_net:
            self.net = compile_net(model_path, self.tensor.shape)
            return

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.enable_mem_pattern = False
        for dim_name, size in [("height", padded), ("width", w), ("batch", 1)]:
            opts.add_free_dimension_override_by_name(dim_name, size)
        self.net = ort.InferenceSession(str(model_path), opts, providers=["DmlExecutionProvider"])
        if self.net.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError("DirectML unavailable. Choose Fast restoration.")

    def __call__(self, y):
        h = len(y)
        cv.LUT(y, self.input_lut, dst=self.tensor[0, 0, :h].view(np.uint16))
        self.tensor[0, 0, h:] = self.tensor[0, 0, h - 1]
        clean = self.net.run(None, {"input": self.tensor})[0][0, 0, :h].astype("f")
        if not np.isfinite(clean).all():
            raise RuntimeError("GPU inference failed. Try Fast restoration.")
        return cv.addWeighted(
            y, 1.0 - self.mix, np.clip(clean * 255, 0, 255).astype("uint8"), self.mix, 0.4
        )


def align_rows(y, reference):
    """Correct short torn strips only when a horizontal shift wins by a wide margin."""
    h, w = y.shape

    # Compare per-row edge patterns at half width, independent of brightness shifts.
    def edges(frame):
        return cv.Sobel(
            cv.resize(frame, (w // 2, h), interpolation=cv.INTER_AREA), cv.CV_16S, 1, 0, ksize=1
        )

    a, b = edges(y), edges(reference)
    margin = 16
    ref = b[:, margin:-margin]
    rw = ref.shape[1]
    if rw <= 0:
        return y, None
    # Sobel(ksize=1) magnitudes are <= 510, so integer row sums fit exactly in float32 below 32k px wide.
    if rw * 510 < (1 << 24):
        diff0 = cv.absdiff(ref, a[:, margin : w // 2 - margin])
        sum0 = cv.reduce(diff0, 1, cv.REDUCE_SUM, dtype=cv.CV_32F).ravel()
        active = np.flatnonzero(sum0.astype(np.float64) / rw > 6)
        if not len(active):
            return y, None
        a_act = a[active]
        r_act = ref[active]
        n_act = len(active)
        costs = np.empty((2 * margin + 1, n_act), dtype=np.float64)
        costs[margin] = sum0[active] / rw
        diff_buf = np.empty_like(r_act)
        for k in range(-margin, margin + 1):
            if k == 0:
                continue
            cv.absdiff(r_act, a_act[:, margin + k : w // 2 - margin + k], dst=diff_buf)
            costs[k + margin] = cv.reduce(diff_buf, 1, cv.REDUCE_SUM, dtype=cv.CV_32F).ravel() / rw
        best = costs.argmin(axis=0)
        c0 = costs[margin]
        ok = (costs[best, np.arange(n_act)] < 0.59 * c0) & (c0 > 6)
        if not ok.any():
            return y, None
        pos = np.zeros(h, dtype=best.dtype)
        pos[active[ok]] = (best[ok] - margin) * 2
    else:
        costs = np.stack(
            [
                cv.absdiff(ref, a[:, margin + k : w // 2 - margin + k]).sum(1, dtype=np.int32) / rw
                for k in range(-margin, margin + 1)
            ]
        )
        best = costs.argmin(axis=0)
        offset = (best - margin) * 2
        ok = (costs.min(axis=0) < 0.59 * costs[margin]) & (costs[margin] > 6)
        pos = np.where(ok, offset, 0)
    # Ignore broad camera motion. Only transient groups of displaced rows are corrected.
    changes = np.flatnonzero(np.diff(np.r_[False, pos != 0, False]))
    if not len(changes):
        return y, None
    for top, bot in changes.reshape(-1, 2):
        if bot - top > h // 10:
            pos[top:bot] = 0
    rows = np.flatnonzero(pos)
    if not len(rows):
        return y, None
    corrected = y.copy()
    for row in rows:
        k = pos[row]
        corrected[row] = np.roll(y[row], -k)
        if k > 0:
            corrected[row, -k:] = reference[row, -k:]
        else:
            corrected[row, :-k] = reference[row, :-k]
    return corrected, pos


@lru_cache
def _blend_table(divisor, limit):
    return np.clip(1 - np.arange(256, dtype=np.float32) / divisor, 0, limit)


class VideoRepair:
    """Use neighboring frames only where optical flow and local agreement support it."""

    def __init__(
        self, w, h, ai, profile=None, out_size=None, detail_mix=0.0, upscaler=None,
        compile_net=None, denoiser=None,
    ):
        self.profile = profile or PROFILES["Balanced"]
        self.neural = (
            NeuralDenoiser(w, h, self.profile["sigma"], self.profile["neural_mix"], compile_net, denoiser)
            if ai else None
        )
        self.detail = (
            DetailBooster(w, h, out_size[0], out_size[1], detail_mix, upscaler, compile_net)
            if (detail_mix > 0 and out_size)
            else None
        )
        self.flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.small = (w // 2, h // 2)
        self.grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).astype("f")
        self.chroma_align = ChromaAligner()

    def reset_clip(self):
        self.chroma_align = ChromaAligner()
        if self.detail:
            self.detail.reset()

    def frame(self, raw):
        h, w = self.grid.shape[:2]
        planes = np.frombuffer(raw, np.uint8)
        y = remove_dropouts(planes[: w * h].reshape(h, w))
        uv = planes[w * h :].reshape(2, h // 2, w // 2)
        thumb = cv.resize(y, self.small, interpolation=cv.INTER_AREA)
        return y, uv, thumb

    def neighbor(self, current, other):
        if other is None or cv.absdiff(current[2], other[2]).mean() > 28:
            return None
        flow = self.flow.calc(current[2], other[2], None)
        coords = cv.resize(flow, (current[0].shape[1], current[0].shape[0]))
        coords *= 2
        coords += self.grid
        return cv.remap(other[0], coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT)

    def repair(self, prev, cur, nxt, levels=None):
        return self.finish(self.infer(self.prepare(prev, cur, nxt), levels))

    def prepare(self, prev, cur, nxt):
        y, uv, _ = cur
        prof = self.profile
        left, right = self.neighbor(cur, prev), self.neighbor(cur, nxt)
        shifts = None
        if left is not None and right is not None:
            ref = cv.addWeighted(left, 0.5, right, 0.5, 0)
            y, shifts = align_rows(y, ref)
            # Repair bright/dark dropouts when both neighbors agree and the damage
            # is thin horizontally. Keep moving objects and scene transitions intact.
            diff = cv.absdiff(y, ref)
            agree = cv.absdiff(left, right)
            mask = ((diff > 25) & (agree < 9)).astype("uint8")
            horizontal = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((1, 8), np.uint8))
            broad = cv.morphologyEx(horizontal, cv.MORPH_OPEN, np.ones((7, 1), np.uint8))
            y = y.copy()
            cv.copyTo(ref, cv.subtract(horizontal, broad), y)
            stable = cv.GaussianBlur(cv.max(agree, diff), (5, 5), 1.2)
            blend = cv.LUT(stable, _blend_table(prof["flow_div"], prof["max_blend"]))
            delta = cv.subtract(ref, y, dtype=cv.CV_32F)
            delta *= blend
            delta += y
            delta += 0.5
            y = np.clip(delta, 0, 255, out=delta).astype(np.uint8)
        # Suppress alternating-line ripple left by the HDMI scaler without blurring edges.
        y = adaptive_deripple(y, prof["ripple_clamp"], prof["ripple_gain"])
        return y, uv, shifts

    def denoise(self, prepared):
        y, uv, shifts = prepared
        if self.neural:
            y = self.neural(y)
        else:
            y = cv.bilateralFilter(y, *self.profile["fast_bilateral"])
        return y, uv, shifts

    def infer(self, prepared, levels):
        return self.enhance(self.denoise(prepared), levels)

    def enhance(self, denoised, levels):
        y, uv, shifts = denoised
        prof = self.profile
        y = dehalo_mild(y, prof["dehalo"])
        su, sv = self.chroma_align.update(y, uv)
        colors = []
        for plane, cshift in zip(uv, (su, sv)):
            plane = shift_plane(plane, cshift)
            if shifts is not None:
                plane = plane.copy()
                for j in np.flatnonzero(shifts[::2]):
                    plane[j] = np.roll(plane[j], -shifts[j * 2] // 2)
            colors.append(cv.bilateralFilter(plane, *prof["chroma_bilateral"]))
        y, u, v = apply_levels(y, colors[0], colors[1], levels)
        return self.detail.infer(y, u, v) if self.detail else (y, u, v)

    def finish(self, result):
        if self.detail:
            return self.detail.finish(*result)
        return b"".join(result)


def video_info(path):
    stream = engine.video_stream(path)
    return (
        stream["width"],
        stream["height"],
        stream["r_frame_rate"],
        stream.get("field_order", "unknown"),
    )


def render(source, target, start, end, options, stop, emit, model_cache):
    if options.get("use_vm"):
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            (Path(temp) / "preview").mkdir()
            render_resumable(
                source, target, start, end, options, Path(temp) / "preview",
                {"segments": []}, lambda: None, stop, None, emit, model_cache,
            )
        return
    w, h, fps, fields = video_info(source)
    duration = end - start
    method = options["restoration"]
    strength = options.get("strength", "Balanced")
    prof = get_profile(strength)
    enabled = method != engine.RESTORE[2]
    ai = method == engine.RESTORE[0]
    out_width = (h * 2 // 3) * 2 if options.get("correct_aspect") else w
    # Keep working resolution aligned with the output aspect ratio so edges and
    # fine texture aren't squashed before restoration.
    rw, rh = working_size(w, h, out_width, enabled, prof)
    filters = []
    if enabled and fields in ("tt", "bb", "tb", "bt"):
        filters.append("bwdif=mode=send_frame:parity=auto:deint=all")
    if enabled and options.get("edge"):
        trim = 2 * round(h * options["edge"] / 200)
        filters.append(f"crop=iw:ih-{trim}:0:0")
    filters += [f"fps={fps}:start_time=0", f"scale={rw}:{rh}:flags=lanczos", "format=yuv420p"]
    read_args = [
        "-ss",
        str(start),
        "-i",
        str(source),
        "-t",
        str(duration),
        "-an",
        "-vf",
        ",".join(filters),
        "-f",
        "rawvideo",
        "-",
    ]
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        scratch = Path(temp)
        sound = scratch / "sound.m4a"
        tmp = scratch / "clip.mp4"
        audio_weight = 0.05 if enabled else 0.35
        video_weight = 1.0 - audio_weight
        hiss_label = (
            f"Cleaning audio ({options['hiss']} hiss reduction)"
            if engine.HISS[options["hiss"]]
            else "Preparing audio track"
        )
        audio(
            source,
            start,
            duration,
            sound,
            engine.HISS[options["hiss"]],
            stop,
            lambda f: emit(
                {
                    "title": hiss_label,
                    "detail": f"{engine.timestamp(f * duration)} / {engine.timestamp(duration)}",
                    "fraction": f * audio_weight,
                }
            ),
        )
        check(stop)
        denoiser = options.get("denoiser", engine.DENOISERS[0])
        detail_name = options.get("detail_boost", "Off") if ai else "Off"
        detail_mix = engine.DETAIL_BOOST.get(detail_name, 0.0)
        upscaler = options.get("upscaler", engine.UPSCALERS[0])
        auto_levels = bool(options.get("auto_levels", False)) and enabled
        levels = (
            estimate_levels(source, start, end, options.get("edge", 0), h) if auto_levels else None
        )
        cache_key = (rw, rh, out_width, h, ai, strength, denoiser, detail_name, upscaler)
        if enabled and cache_key not in model_cache:
            emit(
                {
                    "title": (
                        "Loading AI restoration models on GPU (DirectML)…"
                        if (ai or detail_mix > 0)
                        else "Preparing video filters…"
                    ),
                    "detail": (
                        f"Working {rw}×{rh} → {out_width}×{h}"
                        + (f"   ·   {denoiser}" if ai else "")
                        + (f"   ·   {upscaler} ({detail_name})" if detail_mix > 0 else "")
                    ),
                    "fraction": audio_weight,
                    "busy": True,
                }
            )
            model_cache[cache_key] = VideoRepair(
                rw, rh, ai, prof, (out_width, h), detail_mix, upscaler, denoiser=denoiser
            )
        model = model_cache.get(cache_key) if enabled else None
        if model:
            model.reset_clip()
        pipe_w, pipe_h = (out_width, h) if (model and model.detail) else (rw, rh)
        r1080, r720, rsd = prof["rates"]
        rate = r1080 if h >= 1080 else r720 if h >= 720 else rsd
        out_vf = (
            "setsar=1"
            if (pipe_w == out_width and pipe_h == h)
            else f"scale={out_width}:{h}:flags=lanczos,setsar=1"
        )
        if enabled and detail_mix == 0 and prof["cas"] > 0:
            out_vf += f",cas=strength={prof['cas']:.2f}"
        write_args = [
            "-f",
            "rawvideo",
            "-pixel_format",
            "yuv420p",
            "-video_size",
            f"{pipe_w}x{pipe_h}",
            "-framerate",
            fps,
            "-i",
            "-",
            "-i",
            str(sound),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-vf",
            out_vf,
            *engine.encoder_args(rate, engine.select_encoder(options.get("encoder", "Auto"), f"{out_width}x{h}")),
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            "-metadata",
            "title=" + options["title"],
            str(tmp),
        ]
        size = rw * rh * 3 // 2
        total = max(1, round(duration * float(Fraction(fps))))
        count = 0
        clock = time.monotonic()
        workers = ThreadPoolExecutor(3) if model else contextlib.nullcontext()
        with pipe(read_args) as src, pipe(write_args, True) as dest, workers as pool:

            def frame():
                raw = src.read(size)
                if len(raw) != size:
                    return None
                return model.frame(raw) if model else raw

            prev, cur = None, frame()
            pipeline = FramePipeline(model, frame, dest, levels, pool)
            while cur is not None:
                check(stop)
                # Previews are bounded by decoder EOF, with no checkpoint boundary.
                nxt = pipeline.step(prev, cur, remaining=None)
                prev, cur = cur, nxt
                count += 1
                if count == 1 or count % 10 == 0:
                    elapsed = max(0.001, time.monotonic() - clock)
                    fps_now = count / elapsed
                    remaining = max(0, total - count) * elapsed / count
                    stage = f"{method} ({strength})" if enabled else method
                    detail = (
                        f"Frame {count:,} / {total:,}   ·   {fps_now:.1f} fps   ·   "
                        f"~{engine.timestamp(remaining)} left   ·   {rw}×{rh} → {out_width}×{h}"
                    )
                    if model:
                        su, sv = model.chroma_align.shifts
                        if su or sv:
                            detail += f"   ·   Chroma shift U{su:+d} V{sv:+d}"
                    emit(
                        {
                            "title": stage,
                            "detail": detail,
                            "fraction": audio_weight + video_weight * min(1.0, count / total),
                        }
                    )
            pipeline.drain()
        emit(
            {
                "title": "Verifying output clip…",
                "detail": f"Checking {target.name} duration and audio sync",
                "fraction": 0.995,
                "busy": True,
            }
        )
        if (
            abs(count - total) > max(3, float(Fraction(fps)) * 0.5)
            or abs(engine.probe(tmp) - duration) > 0.55
        ):
            raise RuntimeError("The restored clip and source durations differ. Check the original.")
        check(stop)
        tmp.rename(target)


def expected_frames(duration, fps):
    return max(1, round(float(duration) * float(Fraction(fps))))


def source_fingerprint(path, *, reuse=False):
    stat = path.stat()
    info = engine.media_info(path, reuse=reuse)
    stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    duration = float(info["format"]["duration"])
    return {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "duration": duration,
        "width": stream["width"],
        "height": stream["height"],
        "fps": stream["r_frame_rate"],
        "field_order": stream.get("field_order", "unknown"),
    }


def probe_video_packets(path):
    """Return exact decoded/muxed video packet count, or None if invalid."""
    try:
        raw = sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_packets",
                "-show_entries",
                "stream=nb_read_packets",
                "-of",
                "csv=p=0",
                str(path),
            ],
            creationflags=engine.HIDDEN,
            stderr=sp.DEVNULL,
            timeout=15,
        )
        text = raw.decode().strip().splitlines()[0]
        return int(text)
    except (OSError, ValueError, IndexError, sp.SubprocessError):
        return None


def probe_audio_valid(path):
    try:
        raw = sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_name",
                "-of",
                "csv=p=0",
                str(path),
            ],
            creationflags=engine.HIDDEN,
            stderr=sp.DEVNULL,
            timeout=10,
        )
        return bool(raw.decode().strip())
    except (OSError, sp.SubprocessError):
        return False


def _validate_segments(work_dir, state, stop=None):
    """Check packets concurrently, but only commit the contiguous valid prefix."""
    def verify(seg):
        if stop is not None:
            check(stop)
        name = seg.get("file", "")
        count = int(seg.get("frames", 0))
        if not re.fullmatch(r"seg-[0-9]{4}\.mp4", name) or count <= 0:
            return None
        path = work_dir / name
        if not path.is_file() or probe_video_packets(path) != count:
            return None
        return {"file": name, "start_frame": int(seg.get("start_frame", -1)), "frames": count}

    valid = []
    expected_start = 0
    segments = state.get("segments") or []
    with ThreadPoolExecutor(max_workers=4) as pool:
        # Batches bound outstanding reads on multi-hour tapes. Join before removing files.
        for start in range(0, len(segments), 8):
            for seg in pool.map(verify, segments[start : start + 8]):
                if not seg or seg["start_frame"] != expected_start:
                    break
                valid.append(seg)
                expected_start += seg["frames"]
            else:
                continue
            break
    if stop is not None:
        check(stop)
    keep_names = {s["file"] for s in valid} | {"sound.m4a"}
    for entry in list(work_dir.iterdir()):
        if entry.is_file() and entry.name not in keep_names:
            try:
                entry.unlink()
            except OSError:
                pass
    state["segments"] = valid
    state["completed_frames"] = expected_start
    return expected_start


def render_resumable(
    source,
    target,
    start,
    end,
    options,
    work_dir,
    state,
    save_state,
    stop,
    pause,
    emit,
    model_cache,
    chunk_frames=None,
):
    """Restore one clip in atomic MP4 segments so it can pause/crash and resume frame-exact."""
    w, h, fps, fields = video_info(source)
    fps_frac = Fraction(fps)
    fps_val = float(fps_frac)
    duration = end - start
    total = expected_frames(duration, fps)
    state["total_frames"] = total
    # Commit VM output every GOP so an interrupted SSH session costs at most 100 frames.
    chunk_frames = chunk_frames or (100 if options.get("use_vm") else max(100, round(10 * fps_val)))

    method = options["restoration"]
    strength = options.get("strength", "Balanced")
    prof = get_profile(strength)
    enabled = method != engine.RESTORE[2]
    out_width = (h * 2 // 3) * 2 if options.get("correct_aspect") else w
    rw, rh = working_size(w, h, out_width, enabled, prof)
    audio_weight = 0.05 if enabled else 0.35


    sound = work_dir / "sound.m4a"
    if not state.get("audio_done") or not sound.is_file() or not probe_audio_valid(sound):
        state["audio_done"] = False
        sound_tmp = work_dir / "sound.tmp.m4a"
        if sound_tmp.exists():
            sound_tmp.unlink()
        hiss_label = (
            f"Cleaning audio ({options['hiss']} hiss reduction)"
            if engine.HISS[options["hiss"]]
            else "Preparing audio track"
        )
        audio(
            source,
            start,
            duration,
            sound_tmp,
            engine.HISS[options["hiss"]],
            stop,
            lambda f: emit(
                {
                    "title": hiss_label,
                    "detail": f"{engine.timestamp(f * duration)} / {engine.timestamp(duration)}",
                    "fraction": f * audio_weight,
                }
            ),
        )
        if not probe_audio_valid(sound_tmp):
            raise RuntimeError("Audio cleanup output failed verification.")
        os.replace(sound_tmp, sound)
        state["audio_done"] = True
        save_state()
    check(stop)
    if pause is not None and pause.is_set():
        raise engine.PausedError("Restoration paused. Progress saved safely.")

    done_frames = _validate_segments(work_dir, state, stop)
    save_state()

    auto_levels = bool(options.get("auto_levels", False)) and enabled
    if auto_levels and "levels" not in state:
        state["levels"] = estimate_levels(source, start, end, options.get("edge", 0), h)
        save_state()
    levels = state.get("levels") if auto_levels else None
    if done_frames < total:
        filters = []
        if enabled and fields in ("tt", "bb", "tb", "bt"):
            filters.append("bwdif=mode=send_frame:parity=auto:deint=all")
        if enabled and options.get("edge"):
            trim = 2 * round(h * options["edge"] / 200)
            filters.append(f"crop=iw:ih-{trim}:0:0")
        filters += [f"fps={fps}:start_time=0", f"scale={rw}:{rh}:flags=lanczos", "format=yuv420p"]
        f0_prev = max(0, done_frames - 1)
        seek_t = start + (f0_prev / fps_val)
        read_args = [
            "-ss",
            f"{seek_t:.6f}",
            "-i",
            str(source),
            "-frames:v",
            str(total - f0_prev + 1),
            "-an",
            "-vf",
            ",".join(filters),
            "-f",
            "rawvideo",
            "-",
        ]
        params = {
            "rw": rw, "rh": rh, "out_width": out_width, "h": h, "fps": fps, "total": total,
            "chunk_frames": chunk_frames, "method": method, "strength": strength,
            "denoiser": options.get("denoiser", engine.DENOISERS[0]),
            "detail_boost": options.get("detail_boost", "Off"),
            "upscaler": options.get("upscaler", engine.UPSCALERS[0]), "levels": levels,
        }

        def open_frames():
            return pipe(read_args)

        if options.get("use_vm"):
            from b70 import remote_video

            remote_video(open_frames, work_dir, state, save_state, stop, pause, emit, params)
        else:
            render_video(open_frames, work_dir, state, save_state, stop, pause, emit, model_cache,
                         encoder=options.get("encoder", "Auto"), **params)
        done_frames = state["completed_frames"]

    check(stop)
    if abs(done_frames - total) > max(3, fps_val * 0.5):
        raise RuntimeError(
            f"Decoded {done_frames} of {total} expected frames. Check the original recording."
        )

    emit(
        {
            "title": "Joining segments and verifying output…",
            "detail": f"Combining {len(state['segments'])} segment(s) into {target.name}",
            "fraction": 0.995,
            "busy": True,
        }
    )
    list_file = work_dir / "concat.txt"
    lines = [
        "file '" + (work_dir / seg["file"]).resolve().as_posix().replace("'", "'\\''") + "'"
        for seg in state["segments"]
    ]
    list_file.write_text("\n".join(lines), encoding="utf8")
    target.parent.mkdir(parents=True, exist_ok=True)
    final_tmp = target.with_name(target.name + ".tmp")
    if final_tmp.exists():
        final_tmp.unlink()
    engine.run(
        engine.FF
        + [
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-i",
            str(sound),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            "-metadata",
            "title=" + options["title"],
            "-f",
            "mp4",
            str(final_tmp),
        ],
        stop,
        lambda _p: None,
    )
    if (
        probe_video_packets(final_tmp) != done_frames
        or abs(engine.probe(final_tmp) - duration) > 0.65
    ):
        final_tmp.unlink(missing_ok=True)
        raise RuntimeError("The restored clip and source durations differ. Check the original.")
    os.replace(final_tmp, target)
    state["status"] = "done"
    state["completed_frames"] = done_frames
    save_state()
    shutil.rmtree(work_dir, ignore_errors=True)


class FramePipeline:
    """Read the next frame and finish the last while processing this one.

    Each stage has a single owner. Motion, chroma and grain histories therefore
    advance strictly in order, with no read-ahead beyond the current segment.
    """

    def __init__(self, model, read, dest, levels, pool, *, overlap_denoise=False):
        self.model, self.read, self.dest = model, read, dest
        self.levels, self.pool = levels, pool
        self.pending = self.writing = self.prefetched = None
        self.overlap_denoise = overlap_denoise
        self.denoising = None

    def prepare(self, prev, cur, remaining):
        nxt = self.prefetched.result() if self.prefetched else self.read()
        # Overlap the next transfer with motion repair. Keep exactly one reader
        # and never request a frame the serial pipeline would skip at a boundary.
        if (remaining is None or remaining > 1) and nxt is not None:
            self.prefetched = self.pool.submit(self.read)
        return nxt, self.model.prepare(prev, cur, nxt)

    def write(self, result):
        self.dest.write(self.model.finish(result))

    def step(self, prev, cur, remaining):
        if self.pool is None:
            nxt = self.read()
            self.dest.write(self.model.repair(prev, cur, nxt, self.levels) if self.model else cur)
            return nxt
        nxt, prepared = self.pending.result() if self.pending else self.prepare(prev, cur, remaining)
        if (remaining is None or remaining > 1) and nxt is not None:
            following = None if remaining is None else remaining - 1
            self.pending = self.pool.submit(self.prepare, cur, nxt, following)
        if self.overlap_denoise:
            # One in-flight DRUNet request. Its input tensor belongs exclusively to
            # this stage. Color, upscaling and temporal detail stay in frame order.
            last = self.denoising.result() if self.denoising else None
            self.denoising = self.pool.submit(self.model.denoise, prepared)
            if last is not None:
                self.queue_write(self.model.enhance(last, self.levels))
        else:
            self.queue_write(self.model.infer(prepared, self.levels))
        return nxt

    def queue_write(self, result):
        if self.writing:
            self.writing.result()
        self.writing = self.pool.submit(self.write, result)

    def drain(self):
        # A pause can end a segment on any frame, including the first one.
        if self.denoising:
            self.queue_write(self.model.enhance(self.denoising.result(), self.levels))
            self.denoising = None
        if self.writing:
            self.writing.result()
            self.writing = None


def render_video(
    open_frames, work_dir, state, save_state, stop, pause, emit, model_cache, *,
    rw, rh, out_width, h, fps, total, chunk_frames, method, strength, detail_boost,
    upscaler, levels, compile_net=None, encoder="Auto", denoiser=None,
):
    """Shared segment pipeline. Only the worker supplies an OpenVINO compiler."""
    done_frames = state["completed_frames"]
    fps_frac = Fraction(fps)
    prof = get_profile(strength)
    enabled = method != engine.RESTORE[2]
    ai = method == engine.RESTORE[0]
    audio_weight = 0.05 if enabled else 0.35
    video_weight = 1.0 - audio_weight
    denoiser_name = denoiser if denoiser in DENOISER_SPECS else engine.DENOISERS[0]
    detail_name = detail_boost if ai else "Off"
    detail_mix = engine.DETAIL_BOOST.get(detail_name, 0.0)
    cache_key = (rw, rh, out_width, h, ai, strength, denoiser_name, detail_name, upscaler)
    if done_frames < total:
        if enabled and cache_key not in model_cache:
            emit(
                {
                    "title": (
                        ("Loading OpenVINO models…" if compile_net else "Loading AI restoration models on GPU (DirectML)…")
                        if (ai or detail_mix > 0)
                        else "Preparing video filters…"
                    ),
                    "detail": (
                        f"Working {rw}×{rh} → {out_width}×{h}"
                        + (f"   ·   {denoiser_name}" if ai else "")
                        + (f"   ·   {upscaler} ({detail_name})" if detail_mix > 0 else "")
                    ),
                    "fraction": audio_weight + video_weight * (done_frames / total),
                    "busy": True,
                }
            )
            model_cache[cache_key] = VideoRepair(
                rw, rh, ai, prof, (out_width, h), detail_mix, upscaler, compile_net, denoiser_name
            )
        model = model_cache.get(cache_key) if enabled else None
        if model:
            model.reset_clip()
            saved_shifts = state.get("chroma_shifts") or [0, 0]
            if len(saved_shifts) == 2:
                model.chroma_align.shifts = [int(saved_shifts[0]), int(saved_shifts[1])]
                for ch in (0, 1):
                    if saved_shifts[ch]:
                        model.chroma_align.history[ch] = [int(saved_shifts[ch])]

        pipe_w, pipe_h = (out_width, h) if (model and model.detail) else (rw, rh)
        r1080, r720, rsd = prof["rates"]
        rate = r1080 if h >= 1080 else r720 if h >= 720 else rsd
        out_vf = (
            "setsar=1"
            if (pipe_w == out_width and pipe_h == h)
            else f"scale={out_width}:{h}:flags=lanczos,setsar=1"
        )
        if enabled and detail_mix == 0 and prof["cas"] > 0:
            out_vf += f",cas=strength={prof['cas']:.2f}"
        size = rw * rh * 3 // 2
        start_frames = last_report = done_frames
        clock = time.monotonic()

        with open_frames() as src:

            def read_frame():
                raw = src.read(size)
                if len(raw) != size:
                    return None
                return model.frame(raw) if model else raw

            if done_frames > 0:
                prev = read_frame()
                cur = read_frame() if prev is not None else None
            else:
                prev, cur = None, read_frame()

            while cur is not None and done_frames < total:
                check(stop)
                if pause is not None and pause.is_set():
                    raise engine.PausedError("Restoration paused. Progress saved safely.")
                seg_idx = len(state["segments"])
                seg_start = done_frames
                seg_target = min(chunk_frames, total - done_frames)
                seg_name = f"seg-{seg_idx:04}.mp4"
                seg_tmp = work_dir / (seg_name + ".tmp")
                seg_final = work_dir / seg_name
                if seg_tmp.exists():
                    seg_tmp.unlink()
                write_args = [
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "yuv420p",
                    "-video_size",
                    f"{pipe_w}x{pipe_h}",
                    "-framerate",
                    fps,
                    "-i",
                    "-",
                    "-an",
                    "-vf",
                    out_vf,
                    *engine.encoder_args(
                        rate,
                        engine.select_encoder(encoder, f"{out_width}x{h}")
                        if (not compile_net or encoder == "qsv")
                        else "libx264",
                    ),
                    "-video_track_timescale",
                    str(fps_frac.numerator),
                    "-f",
                    "mp4",
                    str(seg_tmp),
                ]
                seg_frames = 0
                paused = False
                overlap = bool(
                    model and model.neural and getattr(model.neural.net, "overlap_denoise", False)
                )
                workers = ThreadPoolExecutor(4 if overlap else 3) if model else contextlib.nullcontext()
                with pipe(write_args, True) as dest, workers as pool:
                    pipeline = FramePipeline(model, read_frame, dest, levels, pool, overlap_denoise=overlap)
                    while cur is not None and seg_frames < seg_target:
                        check(stop)
                        nxt = pipeline.step(prev, cur, seg_target - seg_frames)
                        prev, cur = cur, nxt
                        seg_frames += 1
                        done_frames += 1
                        # Do not report a frame still queued for DRUNet. At a segment
                        # boundary, flush every stage before reporting completion.
                        if overlap and (seg_frames == seg_target or cur is None):
                            pipeline.drain()
                        reported = done_frames - int(pipeline.denoising is not None)
                        session_done = reported - start_frames
                        if reported > last_report and (
                            session_done == 1 or session_done % 10 == 0 or reported == total
                        ):
                            last_report = reported
                            elapsed = max(0.001, time.monotonic() - clock)
                            fps_now = session_done / elapsed
                            remaining = max(0, total - reported) * elapsed / session_done
                            stage = f"{method} ({strength})" if enabled else method
                            detail = (
                                f"Frame {reported:,} / {total:,}   ·   {fps_now:.1f} fps   ·   "
                                f"~{engine.timestamp(remaining)} left in clip   ·   {rw}×{rh} → {out_width}×{h}"
                            )
                            if model:
                                su, sv = model.chroma_align.shifts
                                if su or sv:
                                    detail += f"   ·   Chroma shift U{su:+d} V{sv:+d}"
                            emit(
                                {
                                    "title": stage,
                                    "detail": detail,
                                    "frames_done": reported,
                                    "frames_per_second": fps_now,
                                    "session_frames": session_done,
                                    "fraction": audio_weight + video_weight * min(1.0, reported / total),
                                }
                            )
                        if pause is not None and pause.is_set():
                            paused = True
                            break
                    pipeline.drain()
                if seg_frames == 0:
                    if seg_tmp.exists():
                        seg_tmp.unlink()
                    if paused:
                        raise engine.PausedError("Restoration paused. Progress saved safely.")
                    break
                if probe_video_packets(seg_tmp) != seg_frames:
                    seg_tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"Saved segment {seg_name} failed verification.")
                os.replace(seg_tmp, seg_final)
                state["segments"].append(
                    {"file": seg_name, "start_frame": seg_start, "frames": seg_frames}
                )
                state["completed_frames"] = done_frames
                if model:
                    state["chroma_shifts"] = list(model.chroma_align.shifts)
                save_state()
                if paused:
                    raise engine.PausedError("Restoration paused. Progress saved safely.")
                if cur is None:
                    break
