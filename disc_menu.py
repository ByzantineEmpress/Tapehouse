"""One set of menu artwork, links and remote controls for preview and HDMV."""

import base64
import hashlib
import json
import math
import subprocess as sp  # nosemgrep: gitlab.bandit.B404
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, QRect, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QImageReader,
    QLinearGradient,
    QPainter,
    QPen,
)

import engine

SIZE = (1920, 1080)
LAYOUT = (1280, 720)
THUMB_SIZE = (640, 360)
PER_PAGE = 6
THEMES = {
    "Midnight": ("#111D31", "#22334C", "#FFB791", "#FDF6EA", "#C9D5E3"),
    "Evergreen": ("#0D2927", "#1C403B", "#F3D38B", "#FCFAE8", "#C1DBD3"),
    "Plum": ("#2C1629", "#47283E", "#FFACAE", "#FFF5E7", "#E1C5D6"),
}
SETTINGS = "DiscMenu.json"


def read_settings(folder):
    path = folder / SETTINGS
    if not path.exists():
        return {"theme": "Midnight", "clips": {}}
    cfg = json.loads(path.read_text(encoding="utf8"))
    if (
        not isinstance(cfg, dict)
        or cfg.get("theme") not in THEMES
        or not isinstance(cfg.get("clips"), dict)
    ):
        raise ValueError("The saved Blu-ray menu settings could not be read.")
    return cfg


def pixel_bytes(image):
    # RGB video frames and RGBA highlights have no row padding at our output sizes.
    return bytes(image.constBits())


def jpeg_data(image, quality):
    buf = QBuffer()
    buf.open(QIODevice.WriteOnly)
    if not image.save(buf, "JPEG", quality):
        raise ValueError("Cannot encode the scene image.")
    return bytes(buf.data().toBase64()).decode("ascii")


def cover_image(image):
    if image.isNull():
        raise ValueError("Cannot read the menu photo.")
    w, h = SIZE
    # Crop before enlarging so a panorama cannot require a huge intermediate image.
    scale = min(image.width() / w, image.height() / h)
    rect = QRect(0, 0, max(1, round(w * scale)), max(1, round(h * scale)))
    rect.moveCenter(image.rect().center())
    return (
        image.copy(rect)
        .scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        .convertToFormat(QImage.Format_RGB32)
    )


def photo_data(path):
    # Copy just the pixels so saved menus carry no source path or photo metadata.
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    image = cover_image(reader.read())
    clean = QImage(*SIZE, QImage.Format_RGB32)
    with QPainter(clean) as painter:
        painter.drawImage(0, 0, image)
    return jpeg_data(clean, 95)


class MenuSelection:
    """Share the same ordered scenes, artwork and source paths in preview and authoring."""

    def __init__(self, tapes, originals):
        self.originals = [t.original for t in tapes for _ in t.indices]
        self.paths = self.originals if originals else [p for t in tapes for p in t.restored]
        self.ranges = [span for t in tapes for span in t.ranges]
        self.lengths = [b - a for a, b in self.ranges]
        first = tapes[0]
        self.folder = first.folder
        if len(tapes) == 1:
            self.data, self.indices = first.data, first.indices
            self.cfg = read_settings(self.folder)
            return

        # Reordering tapes keeps the collection design. Never overwrite a tape's own menu.
        ids = [hashlib.sha256(json.dumps([t.folder.name, t.data.get("created")]).encode()).hexdigest()
               for t in tapes]
        key = hashlib.sha256("".join(sorted(ids)).encode()).hexdigest()
        self.folder = first.folder.parent / ".disc-menus" / key
        self.cfg = read_settings(self.folder)
        self.indices = list(range(len(self.paths)))
        groups, keys, labels = [], [], []
        for tape, identity in zip(tapes, ids, strict=True):
            groups.append((len(keys), len(tape.indices), tape.title))
            saved = read_settings(tape.folder)["clips"]
            for index in tape.indices:
                local = clip_key(tape.data, index)
                key = f"{identity}/{local}"
                keys.append(key)
                labels.append((tape.title, index))
                if local in saved:
                    self.cfg["clips"].setdefault(key, saved[local].copy())
        self.data = {
            "title": "Family movies", "clips": self.ranges, "tape_groups": groups,
            "scene_keys": keys, "scene_labels": labels,
        }


def clip_key(data, index):
    if "scene_keys" in data:
        return data["scene_keys"][index]
    ranges = engine.scene_ranges(data)
    if index < len(ranges):
        a, b = ranges[index]
        return f"{a:.6f}-{b:.6f}"
    return data["cleaned"][index]


def caption(data, cfg, index):
    item = cfg["clips"].get(clip_key(data, index), {})
    title, date = item.get("title", "").strip(), item.get("date", "").strip()
    if "scene_labels" in data:
        tape_title, index = data["scene_labels"][index]
        date = f"{tape_title}  ·  {date}" if date else tape_title
    return title or f"Clip {index + 1:02}", date


def heading(data, cfg):
    return cfg.get("title", "").strip() or data.get("title", "").strip() or "Family movies"


@dataclass(frozen=True)
class ClipFrames:
    path: Path
    rate: Fraction
    count: int
    span: tuple[float, float] | None = None

    @classmethod
    def probe(cls, path, span=None):
        try:
            stream = engine.video_stream(path, timeout=10)
            rate = Fraction(stream["r_frame_rate"])
            # MKV captures often omit nb_frames. Limit review to the selected tape interval.
            count = max(1, round((span[1] - span[0]) * rate)) if span else int(stream["nb_frames"])
            if not 0 < rate <= 240 or count < 1:
                raise ValueError
        except (KeyError, IndexError, ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"Cannot read frame timing from {path.name}.") from exc
        return cls(path, rate, count, span)

    def index(self, seconds):
        return min(self.count - 1, max(0, round(seconds * self.rate)))

    def automatic(self, duration):
        return min(self.count - 1, math.ceil(min(3.0, duration * 0.35) * self.rate))

    def saved(self, fields):
        number = fields.get("thumbnail_frame")
        if number is None:
            return None
        try:
            rate = Fraction(fields.get("thumbnail_rate", str(self.rate)))
            if type(number) is not int or number < 0 or rate <= 0:
                raise ValueError
            return self.index(number / rate)
        except (ValueError, ZeroDivisionError, TypeError) as exc:
            raise ValueError("Invalid saved thumbnail position.") from exc

    def read(self, number, size=THUMB_SIZE):
        if not 0 <= number < self.count:
            raise ValueError("Frame outside this scene.")
        # Seek just before the requested presentation time, so microsecond rounding
        # at rates such as 60000/1001 can't discard the requested frame.
        start = self.span[0] if self.span else 0
        return read_still(self.path, start + max(0, (number - 0.25) / self.rate), size)


def read_still(path, seek, size=THUMB_SIZE):
    w, h = size
    cmd = engine.FF + [
        "-loglevel",
        "error",
        "-nostdin",
        "-ss",
        f"{seek:.6f}",
        "-threads",
        "4",
        "-i",
        str(path),
        "-frames:v",
        "1",
        "-an",
        "-fps_mode",
        "passthrough",
        "-vf",
        f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    p = sp.run(cmd, capture_output=True, creationflags=engine.HIDDEN, timeout=20, check=False)
    if not p.returncode and len(p.stdout) == w * h * 3:
        return QImage(p.stdout, w, h, w * 3, QImage.Format_RGB888).copy()
    raise ValueError(f"Could not read a menu thumbnail from {path.name}.")


@lru_cache(maxsize=48)
def _thumbnail(key, track, number):
    # ~32 MiB maximum. QImage copies share pixels until a caller paints on one.
    return track.read(number)


@lru_cache(maxsize=2)
def _cover_frame(key, track, number):
    return track.read(number, SIZE)


def thumbnails(paths, durations, stop, data, cfg, indices, *, full_cover=False):
    def load(row):
        if stop.is_set():
            raise InterruptedError("Cancelled")
        path, duration, index = row
        key = engine.media_key(path)
        span = tuple(engine.scene_ranges(data)[index]) if path.name == "Original.mkv" else None
        track = ClipFrames.probe(path, span)
        number = track.saved(cfg["clips"].get(clip_key(data, index), {}))
        if number is None:
            number = track.automatic(duration)
        read = _cover_frame if full_cover and index == indices[0] else _thumbnail
        return track, QImage(read(key, track, number))

    rows = list(zip(paths, durations, indices, strict=True))
    if len(rows) > 1:
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(load, rows))
    else:
        results = list(map(load, rows))
    return [t for t, _ in results], [image for _, image in results]


@dataclass(frozen=True)
class Button:
    id: str
    rect: tuple
    action: str


@dataclass
class Page:
    id: str
    background: QImage
    buttons: list
    accent: str

    def __post_init__(self):
        # Keep left/right in the same row, even on a partially filled last page.
        # Up/down choose the closest control in the adjacent row.
        rows = {}
        for b in self.buttons:
            rows.setdefault(b.rect[1], []).append(b)
        rows = list(rows.values())
        self.moves = {}
        for i, row in enumerate(rows):
            for j, b in enumerate(row):
                x = b.rect[0] + b.rect[2] / 2

                def distance(other, x=x):
                    return abs(other.rect[0] + other.rect[2] / 2 - x)

                self.moves[b.id] = {
                    "left": row[max(0, j - 1)].id,
                    "right": row[min(len(row) - 1, j + 1)].id,
                    "up": min(rows[i - 1], key=distance).id if i else b.id,
                    "down": min(rows[i + 1], key=distance).id if i + 1 < len(rows) else b.id,
                }
        if self.id == "home":
            self.moves["all"]["down"] = "scenes"
            self.moves["scenes"]["up"] = "all"

    def highlight(self, button, active=False):
        _, _, w, h = button.rect
        image = QImage(w, h, QImage.Format_RGBA8888)
        image.fill(Qt.transparent)
        with QPainter(image) as painter:
            painter.setPen(QPen(QColor("white" if active else self.accent), 8))
            painter.drawRoundedRect(4, 4, w - 8, h - 8, 18, 18)
        return image

    def preview(self, current):
        image = self.background.copy()
        button = next(b for b in self.buttons if b.id == current)
        with QPainter(image) as painter:
            painter.drawImage(*button.rect[:2], self.highlight(button))
        return image


@lru_cache(maxsize=48)
def font(size, face="segoeui"):
    result = QFont("Georgia" if face == "georgia" else "Segoe UI")
    result.setBold(face == "segoeuib")
    result.setPixelSize(size)
    return result


def fit(text, face, width):
    return QFontMetricsF(face).elidedText(" ".join(text.split()), Qt.ElideRight, width)


def label(draw, xy, text, font, fill, anchor="lm"):
    x, y = xy
    draw.setFont(font)
    draw.setPen(QColor(fill))
    align = {"lm": Qt.AlignLeft, "mm": Qt.AlignHCenter, "rm": Qt.AlignRight}[anchor]
    rect = QRect(0, 0, LAYOUT[0], 120)
    rect.moveTop(round(y) - rect.height() // 2)
    rect.moveLeft(round(x) - {"lm": 0, "mm": rect.width() // 2, "rm": rect.width()}[anchor])
    draw.drawText(rect, align | Qt.AlignVCenter, text)


def panel_rect(draw, x, y, w, h, radius, color):
    draw.setPen(Qt.NoPen)
    draw.setBrush(QColor(color))
    draw.drawRoundedRect(x, y, w, h, radius, radius)


def cover_title(draw, title, color):
    words = " ".join(title.split()).split()
    for size in (78, 68, 58, 50, 44):
        face = font(size, "georgia")
        metrics = QFontMetricsF(face)
        lines = [""]
        for word in words:
            trial = (lines[-1] + " " + word).strip()
            if lines[-1] and metrics.horizontalAdvance(trial) > 630:
                lines.append(word)
            else:
                lines[-1] = trial
        if len(lines) <= 3 and all(metrics.horizontalAdvance(line) <= 630 for line in lines):
            break
    if len(lines) > 3:
        lines = lines[:2] + [" ".join(lines[2:])]
    for k, line in enumerate(lines):
        label(
            draw,
            (85, 275 + (k - (len(lines) - 1) / 2) * (size + 12)),
            fit(line, face, 630),
            font=face,
            fill=color,
            anchor="lm",
        )


def render_pages(data, cfg, indices, thumbs, durations):
    bg, panel, accent, ink, dim = THEMES[cfg["theme"]]
    title = heading(data, cfg)
    n = len(indices)
    if n == 0 or len(thumbs) != n:
        raise ValueError("Select clips before previewing the disc menu.")
    photo = cfg.get("photo")
    if photo:
        cover = cover_image(QImage.fromData(base64.b64decode(photo, validate=True), "JPEG"))
    else:
        cover = cover_image(thumbs[0])
    home = cover.copy()
    gradient = QLinearGradient(0, 0, SIZE[0], 0)
    for pos, alpha in [(0, 255), (0.215, 255), (0.79, 28), (1, 28)]:
        color = QColor(bg)
        color.setAlpha(alpha)
        gradient.setColorAt(pos, color)
    draw = QPainter(home)
    draw.setRenderHint(QPainter.Antialiasing)
    draw.fillRect(home.rect(), gradient)
    # Paint text and controls directly at output resolution. The same transform
    # maps the logical layout to physical pixels for both HDMV and preview hits.
    draw.setWindow(0, 0, *LAYOUT)
    draw.fillRect(88, 104, 63, 4, QColor(accent))
    label(draw, (167, 105), "F A M I L Y    A R C H I V E", font(19, "segoeuib"), accent)
    cover_title(draw, title, ink)
    summary = f"{n} scene{'s' if n != 1 else ''}     /     {engine.timestamp(sum(durations))}"
    groups = data.get("tape_groups")
    if groups:
        summary = f"{len(groups)} tapes     /     {summary}"
    label(draw, (89, 425), summary, fill=dim, font=font(25), anchor="lm")

    def add_button(key, rect, action):
        pixels = draw.combinedTransform().mapRect(rect)
        buttons.append(Button(key, pixels.getRect(), action))

    def control(x, y, width, text, key, action):
        add_button(key, QRect(x, y, width, 66), action)
        panel_rect(draw, x + 4, y + 4, width - 8, 58, 10, panel)
        label(
            draw,
            (x + width / 2, y + 31),
            text,
            font=font(24, "segoeuib"),
            fill=ink,
            anchor="mm",
        )

    buttons = []
    control(84, 506, 196, "Play All", "all", "playall" if groups else "title:tape1")
    control(300, 506, 264, "Scene Selection", "scenes", "menu:page1")
    if groups:
        control(584, 506, 252, "Tape Selection", "tapes", "menu:tapes1")
    draw.end()
    pages = [Page("home", home, buttons, accent)]
    scenes = [
        (f"clip{k}", f"playlist:scene{k}", *caption(data, cfg, idx), thumb, length)
        for k, (idx, thumb, length) in enumerate(zip(indices, thumbs, durations, strict=True), 1)
    ]
    sections = [("page", "Scene Selection", scenes)]
    if groups:
        tapes = [
            (f"tape{k}", f"title:tape{k}", title, f"{count} scene{'s' if count != 1 else ''}",
             thumbs[start], sum(durations[start:start + count]))
            for k, (start, count, title) in enumerate(groups, 1)
        ]
        sections.append(("tapes", "Tape Selection", tapes))
    for prefix, section, items in sections:
        count = (len(items) + PER_PAGE - 1) // PER_PAGE
        for page in range(count):
            image = cover.copy()
            draw = QPainter(image)
            draw.setRenderHint(QPainter.Antialiasing)
            tint = QColor(bg)
            tint.setAlphaF(0.91)
            draw.fillRect(image.rect(), tint)
            draw.setWindow(0, 0, *LAYOUT)
            draw.setRenderHint(QPainter.SmoothPixmapTransform)
            label(
                draw,
                (76, 69),
                section,
                font=font(38, "georgia"),
                fill=ink,
                anchor="lm",
            )
            label(
                draw,
                (1204, 70),
                fit(title, font(23), 660),
                font=font(23),
                fill=dim,
                anchor="rm",
            )
            buttons = []
            for k in range(PER_PAGE):
                pos = page * PER_PAGE + k
                if pos >= len(items):
                    break
                x, y = 73 + 385 * (k % 3), 115 + 241 * (k // 3)
                w, h = 362, 225
                key, action, name, date, thumb, length = items[pos]
                add_button(key, QRect(x, y, w, h), action)
                panel_rect(draw, x + 4, y + 4, w - 8, h - 8, 10, panel)
                area = QRectF(x + 12, y + 12, 338, 139)
                draw.fillRect(area, QColor(bg))
                target = QRectF(thumb.rect())
                target.setSize(target.size().scaled(area.size(), Qt.KeepAspectRatio))
                target.moveCenter(area.center())
                draw.drawImage(target, thumb)
                panel_rect(draw, x + 21, y + 21, 57, 36, 6, bg)
                label(
                    draw,
                    (x + 49, y + 37),
                    f"{pos + 1:02}",
                    font=font(20, "segoeuib"),
                    fill=ink,
                    anchor="mm",
                )
                face = font(23, "segoeuib")
                label(
                    draw,
                    (x + 17, y + 170),
                    fit(name, face, 328),
                    font=face,
                    fill=ink,
                    anchor="lm",
                )
                label(
                    draw,
                    (x + 17, y + 200),
                    fit(date, font(18), 215),
                    font=font(18),
                    fill=accent,
                    anchor="lm",
                )
                label(
                    draw,
                    (x + w - 17, y + 200),
                    engine.timestamp(length),
                    font=font(18),
                    fill=dim,
                    anchor="rm",
                )
            control(73, 605, 188, "Back", "back", "menu:home")
            if page:
                control(695, 605, 174, "Previous", "prev", f"menu:{prefix}{page}")
            if count > 1:
                label(
                    draw,
                    (960, 636),
                    f"{page + 1} / {count}",
                    font=font(23),
                    fill=dim,
                    anchor="mm",
                )
            if page + 1 < count:
                control(1051, 605, 154, "Next", "next", f"menu:{prefix}{page + 2}")
            draw.end()
            pages.append(Page(f"{prefix}{page + 1}", image, buttons, accent))
    return pages
