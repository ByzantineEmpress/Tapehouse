"""Frame-paired comparison player. No rendered proxy or temporary media files."""

import queue
import subprocess as sp
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRect, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QShortcut
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices, QtAudio
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QVBoxLayout,
    QWidget,
)

import engine
from art import CORAL, GREY, INK, WHITE, icon

RATE = 48000
BLOCK = 480  # 10 ms of stereo for each track
W, H = 960, 540
FRAME_BYTES = W * 2 * H * 3


@dataclass(frozen=True)
class Pair:
    original: Path
    cleaned: Path
    start: float
    duration: float
    title: str

    @classmethod
    def clip(cls, folder, index):
        data = engine.load(folder)
        filename = data["cleaned"][index]
        start, end = data["cleaned_ranges"][index]
        return cls(
            folder / "Original.mkv",
            folder / filename,
            start,
            end - start,
            f"{data['title']}   ·   Clip {index + 1:02}",
        )

    def validate(self):
        if self.start < 0 or self.duration <= 0:
            raise ValueError("This clip has an invalid time range.")
        if not self.original.is_file() or not self.cleaned.is_file():
            raise FileNotFoundError("The original and cleaned clip must both be in the tape folder.")
        if self.cleaned.suffix.lower() != ".mp4" or not self.cleaned.resolve().is_relative_to(
            self.original.parent.resolve()
        ):
            raise ValueError("Invalid cleaned clip path.")
        rate = sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=r_frame_rate",
                "-of",
                "csv=p=0",
                str(self.cleaned),
            ],
            timeout=8,
            stderr=sp.PIPE,
            creationflags=engine.HIDDEN,
        )
        try:
            fps = Fraction(rate.decode().strip())
        except (ZeroDivisionError, ValueError) as exc:
            raise ValueError("No readable video frame rate in this clip.") from exc
        if fps <= 0:
            raise ValueError("Invalid frame rate in this clip.")
        return min(fps, Fraction(60))


def commands(pair, offset, fps):
    # Offset both inputs at the demuxer for fast long-tape seeks. The original's
    # timestamp is on the tape timeline, while the MP4 begins at the scene cut.
    inputs = engine.FF + ["-nostdin", "-loglevel", "error", "-filter_complex_threads", "4"]
    for file, at in ((pair.original, pair.start + offset), (pair.cleaned, offset)):
        inputs += ["-ss", f"{at:.7f}", "-threads", "4", "-i", str(file)]
    duration = f"{pair.duration - offset:.7f}"
    resize = (
        f"fps={fps}:start_time=0,scale={W}:{H}:force_original_aspect_ratio=decrease:"
        f"force_divisible_by=2:reset_sar=1:flags=bicubic,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,"
        "setsar=1,format=yuv420p,tpad=stop_mode=clone:stop_duration=1"
    )
    video = f"[0:v:0]{resize}[a];[1:v:0]{resize}[b];[a][b]hstack=inputs=2:shortest=1[v]"
    normalize = (
        f"aresample={RATE}:async=1:first_pts=0,aformat=sample_fmts=flt:channel_layouts=stereo,apad"
    )
    audio = (
        f"[0:a:0]{normalize}[a];[1:a:0]{normalize}[b];"
        "[a][b]join=inputs=2:channel_layout=quad:map=0.0-FL|0.1-FR|1.0-BL|1.1-BR[s]"
    )
    return (
        inputs
        + [
            "-filter_complex",
            video,
            "-map",
            "[v]",
            "-t",
            duration,
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        inputs
        + [
            "-filter_complex",
            audio,
            "-map",
            "[s]",
            "-t",
            duration,
            "-c:a",
            "pcm_f32le",
            "-f",
            "f32le",
            "pipe:1",
        ],
    )


def stereo(raw, track, previous):
    """Choose a stereo pair, fading over 5 ms to avoid a click at the switch."""
    both = np.frombuffer(raw, "<f4").reshape(-1, 2, 2)
    chosen = both[:, track].copy()
    if previous != track:
        n = min(len(chosen), RATE // 200)
        fade = np.linspace(0, 1, n, dtype=np.float32)[:, None]
        chosen[:n] = both[:n, previous] * (1 - fade) + chosen[:n] * fade
    return chosen.tobytes()


class Reader:
    """Bounded decode queue. Each seek replaces the reader, discarding old frames."""

    def __init__(self, cmd, chunk, capacity):
        self.items = queue.Queue(capacity)
        self.done = False
        self.error = ""
        self.closed = threading.Event()
        self.proc = sp.Popen(
            cmd, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.PIPE, creationflags=engine.HIDDEN
        )
        self.chunk = chunk
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        errors = []

        def log():
            for line in self.proc.stderr:
                errors.append(line.decode(errors="replace").strip())
                del errors[:-4]

        logger = threading.Thread(target=log, daemon=True)
        logger.start()
        try:
            while not self.closed.is_set():
                data = self.proc.stdout.read(self.chunk)
                if not data or (self.chunk == FRAME_BYTES and len(data) != self.chunk):
                    break
                while not self.closed.is_set():
                    try:
                        self.items.put(data, timeout=0.1)
                        break
                    except queue.Full:
                        continue
            code = self.proc.wait()
            logger.join()
            if code and not self.closed.is_set():
                self.error = "\n".join(errors) or "FFmpeg could not decode this clip."
        finally:
            self.proc.stdout.close()
            self.proc.stderr.close()
            self.done = True

    def close(self):
        self.closed.set()
        if self.proc.poll() is None:
            self.proc.kill()


class Canvas(QWidget):
    image = None
    message = "Loading comparison…"

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#08090b"))
        if self.image is None:
            p.setPen(QColor(GREY))
            p.drawText(
                self.rect().adjusted(18, 5, -18, -5), Qt.AlignCenter | Qt.TextWordWrap, self.message
            )
            return
        size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
        rect = QRect(0, 0, size.width(), size.height())
        rect.moveCenter(self.rect().center())
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(rect, self.image)
        p.fillRect(self.width() // 2 - 1, 0, 2, self.height(), QColor("#363a40"))


class Timeline(QSlider):
    def wheelEvent(self, event):
        event.ignore()

    def seek_at(self, event):
        options = QStyleOptionSlider()
        self.initStyleOption(options)
        rect = self.style().subControlRect
        groove = rect(QStyle.CC_Slider, options, QStyle.SC_SliderGroove, self)
        handle = rect(QStyle.CC_Slider, options, QStyle.SC_SliderHandle, self)
        x = round(event.position().x() - groove.left() - handle.width() / 2)
        self.setValue(QStyle.sliderValueFromPosition(
            self.minimum(), self.maximum(), x, groove.width() - handle.width()
        ))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.setSliderDown(True)
            self.seek_at(event)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            self.seek_at(event)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.isSliderDown():
            self.setSliderDown(False)
            event.accept()
        else:
            super().mouseReleaseEvent(event)


def text(value, style=""):
    w = QLabel(value)
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(style)
    return w


def timecode(seconds):
    tenths = round(seconds * 10)
    return f"{engine.timestamp(tenths // 10)}.{tenths % 10}"


def button(title, action, symbol=None):
    b = QPushButton(title)
    b.setAutoDefault(False)
    b.setCursor(Qt.PointingHandCursor)
    if symbol:
        b.setIcon(icon(symbol))
    b.clicked.connect(lambda: action())
    return b


class Comparison(QDialog):
    def __init__(self, parent, pair):
        super().__init__(parent)
        self.pair = pair
        self.fps = pair.validate()
        self.setWindowTitle("Compare recordings  ·  Tapehouse")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.setMinimumSize(810, 445)
        size = self.screen().availableGeometry().size()
        self.resize(min(1440, size.width() - 64), min(740, size.height() - 90))
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.video = self.audio = self.sink = self.device = None
        self.playing = True
        self.track = 1
        self.offset = self.position = 0.0
        self.ended = False
        self.dragging = False
        self.silent_since = None
        self.make_ui()
        self.select_audio(1)
        self.finished.connect(lambda _: self.shutdown())
        self.seek(0)

    def make_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 18, 22, 20)
        outer.setSpacing(14)
        top = QHBoxLayout()
        title = text(self.pair.title, "heading")
        title.setMinimumWidth(0)
        top.addWidget(title, 1)
        top.addWidget(text("Tape start   " + timecode(self.pair.start), "hint"))
        outer.addLayout(top)
        headers = QHBoxLayout()
        headers.setSpacing(2)
        self.headings = []
        for name in ("Original", "Cleaned"):
            heading = text(name, "subhead")
            heading.setAlignment(Qt.AlignCenter)
            headers.addWidget(heading, 1)
            self.headings.append(heading)
        outer.addLayout(headers)
        self.canvas = Canvas()
        outer.addWidget(self.canvas, 1)
        ruler = QHBoxLayout()
        self.clock = text("00:00:00", "caption")
        ruler.addWidget(self.clock)
        self.timeline = Timeline(Qt.Horizontal)
        self.timeline.setRange(0, round(self.pair.duration * 1000))
        self.timeline.setFocusPolicy(Qt.NoFocus)
        self.timeline.setAccessibleName("Comparison position")
        self.timeline.sliderPressed.connect(self.begin_drag)
        self.timeline.valueChanged.connect(self.scrub)
        self.timeline.sliderReleased.connect(self.end_drag)
        ruler.addWidget(self.timeline, 1)
        ruler.addWidget(text(timecode(self.pair.duration), "caption"))
        outer.addLayout(ruler)
        controls = QHBoxLayout()
        self.play_button = button("Pause", self.toggle)
        self.play_button.setObjectName("main")
        self.play_button.setFixedWidth(108)
        controls.addWidget(self.play_button)
        controls.addWidget(button("−5 s", lambda: self.skip(-5)))
        controls.addWidget(button("+5 s", lambda: self.skip(5)))
        controls.addStretch()
        controls.addWidget(text("Audio", "caption"))
        self.tracks = []
        for i, name in enumerate(("Original", "Cleaned")):
            b = button(name, lambda i=i: self.select_audio(i))
            b.setObjectName("track")
            b.setCheckable(True)
            b.setFixedWidth(118)
            b.setToolTip("Switch audio without interrupting playback (A)")
            self.tracks.append(b)
            controls.addWidget(b)
        controls.addStretch()
        controls.addWidget(button("Done", self.accept))
        outer.addLayout(controls)
        self.hint = text("", "hint")
        outer.addWidget(self.hint)
        for key, action in [
            ("Space", self.toggle),
            ("A", lambda: self.select_audio(1 - self.track)),
            ("Left", lambda: self.skip(-5)),
            ("Right", lambda: self.skip(5)),
        ]:
            QShortcut(QKeySequence(key), self, activated=action)

    def select_audio(self, track):
        self.track = track
        for i, b in enumerate(self.tracks):
            b.setChecked(i == track)
            b.setIcon(icon("audio", CORAL if i == track else GREY))
            self.headings[i].setStyleSheet("color:" + (CORAL if i == track else WHITE))

    def shutdown(self):
        self.timer.stop()
        if self.sink is not None:
            self.sink.reset()
            self.sink.deleteLater()
        for reader in (self.video, self.audio):
            if reader:
                reader.close()
        self.video = self.audio = self.sink = self.device = None

    def fail(self, message):
        self.shutdown()
        self.canvas.image = None
        self.canvas.message = message
        self.canvas.update()
        self.playing = False
        self.ended = True
        self.update_play()

    def update_play(self):
        self.play_button.setText("Replay" if self.ended else "Pause" if self.playing else "Play")
        self.play_button.setIcon(icon("pause" if self.playing else "play", INK))

    def seek(self, seconds):
        self.shutdown()
        self.ended = False
        self.offset = self.position = min(
            max(0, seconds), max(0, self.pair.duration - 1 / float(self.fps))
        )
        self.sent = self.shown = 0
        self.previous = self.track
        self.silent_since = None
        self.update_play()
        self.display_time()
        self.canvas.message = "Loading comparison…"
        self.canvas.image = None
        self.canvas.update()
        self.hint.setText("Space   Play / pause       ← →   Skip 5 seconds       A   Switch audio")
        v, a = commands(self.pair, self.offset, self.fps)
        try:
            self.video = Reader(v, FRAME_BYTES, 7)
            self.audio = Reader(a, BLOCK * 16, 50)
        except OSError as exc:
            self.fail(str(exc))
            return
        self.timer.start(6)

    def skip(self, delta):
        self.seek(self.position + delta)

    def begin_drag(self):
        self.dragging = True
        if self.sink:
            self.sink.suspend()

    def scrub(self, value):
        if self.dragging:
            self.clock.setText(timecode(value / 1000))

    def end_drag(self):
        self.dragging = False
        self.seek(self.timeline.value() / 1000)

    def toggle(self):
        if self.ended:
            self.playing = True
            self.seek(0)
            return
        self.playing = not self.playing
        if self.sink:
            if self.playing:
                self.sink.resume()
            else:
                self.sink.suspend()
        elif self.silent_since is not None:
            self.silent_since = time.monotonic() - (self.position - self.offset)
        self.update_play()

    def display_time(self):
        self.timeline.setValue(round(self.position * 1000))
        self.clock.setText(timecode(self.position))

    def start_audio(self):
        fmt = QAudioFormat()
        fmt.setChannelCount(2)
        fmt.setSampleRate(RATE)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Float)
        output = QMediaDevices.defaultAudioOutput()
        if not output.isNull():
            self.sink = QAudioSink(output, fmt, self)
            self.sink.setBufferSize(BLOCK * 8 * 6)
            self.device = self.sink.start()
            if self.device is not None:
                return
        self.silent_playback()

    def silent_playback(self):
        if self.sink:
            self.sink.reset()
            self.sink.deleteLater()
            self.sink = self.device = None
        self.silent_since = time.monotonic() - (self.position - self.offset)
        self.audio.close()
        self.hint.setText("No audio output available. Reopen comparison after connecting speakers.")

    def tick(self):
        if self.dragging:
            return
        if self.video.error or self.audio.error:
            self.fail(self.video.error or self.audio.error)
            return
        if not self.shown:
            if self.video.items.empty():
                if self.video.done:
                    self.fail("This section has no matching video frames.")
                return
            self.show_frame()
        if not self.playing:
            return
        if self.sink is None and self.silent_since is None:
            if self.audio.items.empty() and not self.audio.done:
                return
            self.start_audio()
        if self.sink is not None and self.sink.state() == QtAudio.State.StoppedState:
            self.silent_playback()
        if self.sink is not None:
            # Don't feed sound beyond the decoded picture buffer on a slow disk.
            buffered = (self.shown + self.video.items.qsize()) / float(self.fps)
            while self.sink.bytesFree() >= BLOCK * 8 and not self.audio.items.empty():
                if not self.video.done and self.sent / RATE >= buffered:
                    break
                packet = self.audio.items.get_nowait()
                data = stereo(packet, self.track, self.previous)
                self.previous = self.track
                if self.device.write(data) != len(data):
                    self.silent_playback()
                    break
                self.sent += len(data) // 8
        if self.sink is not None:
            elapsed = min(self.sent / RATE, self.sink.processedUSecs() / 1e6)
            if self.audio.done and self.audio.items.empty() and elapsed >= self.sent / RATE - 0.0001:
                elapsed = self.pair.duration - self.offset
        else:
            elapsed = time.monotonic() - self.silent_since
        self.position = min(self.pair.duration, self.offset + elapsed)
        target = int(elapsed * float(self.fps))
        while self.shown <= target and not self.video.items.empty():
            self.show_frame()
        self.display_time()
        if self.position >= self.pair.duration - 0.00001:
            self.ended = True
            self.playing = False
            self.shutdown()
            self.update_play()

    def show_frame(self):
        raw = self.video.items.get_nowait()
        self.canvas.image = QImage(raw, 2 * W, H, 6 * W, QImage.Format_RGB888)
        self.canvas.update()
        self.shown += 1
