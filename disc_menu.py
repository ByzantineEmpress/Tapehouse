"""One set of menu artwork, links and remote controls for preview and HDMV."""

import base64
import io
import json
import math
import os
import subprocess as sp
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

import engine

SIZE = (1280, 720)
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


def photo_data(path):
    # A portable, metadata-free copy. Never follow an image path from an imported tape.
    with Image.open(path) as image:
        image = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), SIZE)
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=95)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def clip_key(data, index):
    ranges = data.get("cleaned_ranges") or []
    if index < len(ranges):
        a, b = ranges[index]
        return f"{a:.6f}-{b:.6f}"
    return data["cleaned"][index]


def caption(data, cfg, index):
    item = cfg["clips"].get(clip_key(data, index), {})
    return item.get("title", "").strip() or f"Clip {index + 1:02}", item.get("date", "").strip()


def heading(data, cfg):
    return cfg.get("title", "").strip() or data.get("title", "").strip() or "Family movies"


@dataclass(frozen=True)
class ClipFrames:
    path: Path
    rate: Fraction
    count: int

    @classmethod
    def probe(cls, path):
        # Tapehouse restores to CFR MP4. The container average can include edit-list padding.
        raw = sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=r_frame_rate,nb_frames",
                "-of",
                "json",
                str(path),
            ],
            creationflags=engine.HIDDEN,
            stderr=sp.PIPE,
            timeout=10,
        )
        try:
            stream = json.loads(raw)["streams"][0]
            rate = Fraction(stream["r_frame_rate"])
            count = int(stream["nb_frames"])
            if not 0 < rate <= 240 or count < 1:
                raise ValueError
        except (KeyError, IndexError, ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"Cannot read frame timing from {path.name}.") from exc
        return cls(path, rate, count)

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

    def read(self, number):
        if not 0 <= number < self.count:
            raise ValueError("Frame outside this scene.")
        # Seek just before the requested presentation time, so microsecond rounding
        # at rates such as 60000/1001 can't discard the requested frame.
        return read_still(self.path, max(0, (number - 0.25) / self.rate))


def read_still(path, seek):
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
        "scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    p = sp.run(cmd, capture_output=True, creationflags=engine.HIDDEN, timeout=20, check=False)
    if not p.returncode and len(p.stdout) == 640 * 360 * 3:
        return Image.frombytes("RGB", (640, 360), p.stdout)
    raise ValueError(f"Could not read a menu thumbnail from {path.name}.")


def thumbnails(paths, durations, stop, data, cfg, indices):
    tracks, result = [], []
    for path, duration, index in zip(paths, durations, indices, strict=True):
        if stop.is_set():
            raise InterruptedError("Cancelled")
        track = ClipFrames.probe(path)
        tracks.append(track)
        number = track.saved(cfg["clips"].get(clip_key(data, index), {}))
        if number is None:
            number = track.automatic(duration)
        result.append(track.read(number))
    return tracks, result


@dataclass(frozen=True)
class Button:
    id: str
    rect: tuple
    action: str


@dataclass
class Page:
    id: str
    background: Image.Image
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
        image = Image.new("RGBA", (w, h))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle(
            (0, 0, w - 1, h - 1), 14, outline="white" if active else self.accent, width=5
        )
        return image

    def preview(self, current):
        image = self.background.copy()
        button = next(b for b in self.buttons if b.id == current)
        mark = self.highlight(button)
        image.paste(mark, button.rect[:2], mark)
        return image


@lru_cache(maxsize=48)
def font(size, face="segoeui"):
    return ImageFont.truetype(
        str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / (face + ".ttf")), size
    )


def fit(text, face, width):
    text = " ".join(text.split())
    if face.getlength(text) <= width:
        return text
    while text and face.getlength(text + "…") > width:
        text = text[:-1]
    return text.rstrip() + "…"


def cover_title(draw, title, color):
    words = " ".join(title.split()).split()
    for size in (78, 68, 58, 50, 44):
        face = font(size, "georgia")
        lines = [""]
        for word in words:
            trial = (lines[-1] + " " + word).strip()
            if lines[-1] and face.getlength(trial) > 630:
                lines.append(word)
            else:
                lines[-1] = trial
        if len(lines) <= 3 and all(face.getlength(line) <= 630 for line in lines):
            break
    if len(lines) > 3:
        lines = lines[:2] + [" ".join(lines[2:])]
    for k, line in enumerate(lines):
        draw.text(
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
        with Image.open(io.BytesIO(base64.b64decode(photo, validate=True))) as source:
            cover = ImageOps.fit(source.convert("RGB"), SIZE)
    else:
        cover = ImageOps.fit(thumbs[0], SIZE)
    gradient = Image.linear_gradient("L").rotate(90).resize(SIZE)
    mask = gradient.point(lambda v: min(255, max(28, 340 - v * 1.55)))
    home = Image.composite(Image.new("RGB", SIZE, bg), cover, mask)
    draw = ImageDraw.Draw(home)
    draw.line((88, 106, 150, 106), fill=accent, width=4)
    draw.text(
        (167, 105), "F A M I L Y    A R C H I V E", fill=accent, font=font(19, "segoeuib"), anchor="lm"
    )
    cover_title(draw, title, ink)
    summary = f"{n} scene{'s' if n != 1 else ''}     /     {engine.timestamp(sum(durations))}"
    draw.text((89, 425), summary, fill=dim, font=font(25), anchor="lm")

    def control(x, y, width, text, key, action):
        buttons.append(Button(key, (x, y, width, 66), action))
        draw.rounded_rectangle((x + 4, y + 4, x + width - 5, y + 61), 10, fill=panel)
        draw.text((x + width / 2, y + 31), text, font=font(24, "segoeuib"), fill=ink, anchor="mm")

    buttons = []
    control(84, 506, 196, "Play All", "all", "title:film")
    control(300, 506, 264, "Scene Selection", "scenes", "menu:page1")
    pages = [Page("home", home, buttons, accent)]
    count = (n + PER_PAGE - 1) // PER_PAGE
    for page in range(count):
        image = Image.blend(cover, Image.new("RGB", SIZE, bg), 0.91)
        draw = ImageDraw.Draw(image)
        draw.text((76, 69), "Scene Selection", font=font(38, "georgia"), fill=ink, anchor="lm")
        draw.text((1204, 70), fit(title, font(23), 660), font=font(23), fill=dim, anchor="rm")
        buttons = []
        for k in range(PER_PAGE):
            pos = page * PER_PAGE + k
            if pos >= n:
                break
            x, y = 73 + 385 * (k % 3), 115 + 241 * (k // 3)
            w, h = 362, 225
            buttons.append(Button(f"clip{pos + 1}", (x, y, w, h), f"playlist:scene{pos + 1}"))
            draw.rounded_rectangle((x + 4, y + 4, x + w - 5, y + h - 5), 10, fill=panel)
            thumb = ImageOps.pad(thumbs[pos], (338, 139), color=bg)
            image.paste(thumb, (x + 12, y + 12))
            draw.rounded_rectangle((x + 21, y + 21, x + 77, y + 56), 6, fill=bg)
            draw.text(
                (x + 49, y + 37), f"{pos + 1:02}", font=font(20, "segoeuib"), fill=ink, anchor="mm"
            )
            name, date = caption(data, cfg, indices[pos])
            face = font(23, "segoeuib")
            draw.text((x + 17, y + 170), fit(name, face, 328), font=face, fill=ink, anchor="lm")
            draw.text(
                (x + 17, y + 200), fit(date, font(18), 215), font=font(18), fill=accent, anchor="lm"
            )
            draw.text(
                (x + w - 17, y + 200),
                engine.timestamp(durations[pos]),
                font=font(18),
                fill=dim,
                anchor="rm",
            )
        control(73, 605, 188, "Back", "back", "menu:home")
        if page:
            control(695, 605, 174, "Previous", "prev", f"menu:page{page}")
        if count > 1:
            draw.text((960, 636), f"{page + 1} / {count}", font=font(23), fill=dim, anchor="mm")
        if page + 1 < count:
            control(1051, 605, 154, "Next", "next", f"menu:page{page + 2}")
        pages.append(Page(f"page{page + 1}", image, buttons, accent))
    return pages
