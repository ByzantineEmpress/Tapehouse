"""Responsive, local still-frame review for the Blu-ray editor."""

import subprocess
from collections import OrderedDict

from PySide6.QtCore import QObject, QRect, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QWidget

import engine


def timecode(ms):
    return f"{engine.timestamp(ms // 1000)}.{ms % 1000:03}"


def picture(image):
    return QImage(image.tobytes(), *image.size, QImage.Format_RGB888).copy()


class Still(QWidget):
    def __init__(self):
        super().__init__()
        self.image = None
        self.setMinimumSize(400, 225)
        self.setFocusPolicy(Qt.StrongFocus)

    def display(self, image):
        self.image = picture(image) if image is not None else None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.black)
        if self.image:
            size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
            rect = QRect(0, 0, size.width(), size.height())
            rect.moveCenter(self.rect().center())
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.drawImage(rect, self.image)
        painter.end()


class Filmstrip(QWidget):
    """A handful of seek targets across the whole scene, including long recordings."""

    jump = Signal(int)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(72)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Click a picture to jump to that moment in the scene.")
        self.setAccessibleName("Scene highlights")
        self.samples = []
        self.images = {}

    def reset(self, track, first, last):
        self.track = track
        self.images.clear()
        self.samples = [
            first + round((last - first) * f) for f in (0.01, 0.15, 0.29, 0.43, 0.57, 0.71, 0.85, 0.99)
        ]
        self.update()

    def add(self, number, image):
        self.images[number] = picture(image).scaled(
            192, 108, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.samples:
            i = min(len(self.samples) - 1, int(event.position().x() * len(self.samples) / self.width()))
            self.jump.emit(self.samples[i])

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.setPen(QColor("#c7cbd0"))
        for i, number in enumerate(self.samples):
            width = self.width() / len(self.samples)
            rect = QRect(round(i * width) + 2, 0, round(width) - 4, 52)
            painter.fillRect(rect, QColor("#202328"))
            if number in self.images:
                img = self.images[number]
                size = img.size().scaled(rect.size(), Qt.KeepAspectRatio)
                target = QRect(0, 0, size.width(), size.height())
                target.moveCenter(rect.center())
                painter.drawImage(target, img)
            stamp = engine.timestamp(number / self.track.rate)
            painter.drawText(QRect(rect.x(), 53, rect.width(), 19), Qt.AlignCenter, stamp)
        painter.end()


class FrameLoader(QObject):
    """Serialize FFmpeg reads. A new scrub replaces any waiting seek and takes priority over samples."""

    result = Signal(object, int, object, str)
    ready = Signal(int, object, str)

    def __init__(self, strip):
        super().__init__(strip)
        self.strip = strip
        self.cache = OrderedDict()
        self.track = self.pending = None
        self.busy = False
        self.result.connect(self.complete, Qt.QueuedConnection)

    def begin(self, track, chosen, image):
        self.clear()
        self.track = track
        self.cache[chosen] = image
        self.window(0, track.count - 1)

    def window(self, first, last):
        self.strip.reset(self.track, first, last)
        self.remaining = list(dict.fromkeys(self.strip.samples))

    def clear(self):
        self.track = self.pending = None
        self.cache.clear()
        self.remaining = []

    def request(self, number):
        self.pending = number
        self.pump()

    def pump(self):
        track = self.track
        if not track:
            return
        if self.pending in self.cache:
            number, self.pending = self.pending, None
            self.cache.move_to_end(number)
            self.ready.emit(number, self.cache[number], "")
        if self.busy:
            return
        while self.remaining and self.remaining[0] in self.cache:
            number = self.remaining.pop(0)
            self.strip.add(number, self.cache[number])
        number = self.pending
        if number is None:
            if not self.remaining:
                return
            number = self.remaining.pop(0)
        self.busy = True
        result = self.result

        def read():
            try:
                image = track.read(number)
                error = ""
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                image, error = None, str(exc)
            try:
                result.emit(track, number, image, error)
            except RuntimeError:
                pass  # The dialog was destroyed during this read.

        QThreadPool.globalInstance().start(read)

    def complete(self, track, number, image, error):
        self.busy = False
        if self.track is track:
            if image is not None:
                self.cache[number] = image
                if len(self.cache) > 18:
                    self.cache.popitem(last=False)
                if number in self.strip.samples:
                    self.strip.add(number, image)
            if self.pending is not None:
                if self.pending == number:
                    self.pending = None
                if image is not None or self.pending is None:
                    self.ready.emit(number, image, error)
        self.pump()
