"""Local vector assets and custom controls."""

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QAbstractButton, QWidget

CORAL = "#ff755e"
INK = "#16181b"
GREY = "#a3a8ae"
WHITE = "#f3f1eb"

PATHS = {
    "capture": "M3 5H16V19H3Z M16 10L22 6V18L16 14",
    "library": "M3 4V20 M7 4V20 M11 5V20 M15 5L20 19",
    "disc": "M22 12a10 10 0 1 1-20 0a10 10 0 1 1 20 0 M15 12a3 3 0 1 1-6 0a3 3 0 1 1 6 0 M5 12A7 7 0 0 1 12 5 M19 12A7 7 0 0 1 12 19",
    "folder": "M2 5H10L12 7H22V20H2Z M2 10H22",
    "storage": "M2 14L5 5H19L22 14V20H2Z M2 14H22 M17 17H18 M13 17H13.2",
    "signal": "M4 20V17 M9 20V13 M14 20V9 M19 20V4",
    "tape": "M2 5H22V19H2Z M6 19L8 15H16L18 19 M10 10a2 2 0 1 1-4 0a2 2 0 1 1 4 0 M18 10a2 2 0 1 1-4 0a2 2 0 1 1 4 0 M8 12H16",
    "options": "M3 7H6 M10 7H21 M3 17H14 M18 17H21 M10 7a2 2 0 1 1-4 0a2 2 0 1 1 4 0 M18 17a2 2 0 1 1-4 0a2 2 0 1 1 4 0",
    "refresh": "M20 5V10H15 M4 19V14H9 M20 10A8 8 0 0 0 5 8 M4 14A8 8 0 0 0 19 16",
    "audio": "M2 10V14 M6 6V18 M10 3V21 M14 7V17 M18 5V19 M22 10V14",
    "play": "M7 4L20 12L7 20Z",
    "pause": "M7 5H10V19H7Z M14 5H17V19H14Z",
    "compare": "M2 5H22V19H2Z M12 3V21 M8 10L6 12L8 14 M16 10L18 12L16 14",
    "stop": "M6 6H18V18H6Z",
    "record": "M19 12a7 7 0 1 1-14 0a7 7 0 1 1 14 0",
    "preview": "M2 4H22V17H2Z M8 21H16 M12 17V21",
    "check": "M4 12L10 18L21 6",
    "plus": "M5 12H19 M12 5V19",
    "edit": "M4 16L17 3L21 7L8 20L3 21Z M14 6L18 10",
    "trash": "M3 6H21 M8 6V4H16V6 M6 6L7 20H17L18 6 M10 10V16 M14 10V16",
    "split": "M3 12H8Q12 12 12 9V8Q12 5 16 5H21 M18 2L21 5L18 8 M8 12Q12 12 12 16Q12 19 16 19H21 M18 16L21 19L18 22",
}


def icon(key, color=WHITE):
    fill = color if key in ("record", "stop", "play", "pause") else "none"
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{PATHS[key]}" fill="{fill}" stroke="{color}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    surface = QPixmap(48, 48)
    surface.fill(Qt.transparent)
    painter = QPainter(surface)
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    return QIcon(surface)


def cassette():
    teeth = "".join(
        f'<rect x="-3" y="-17" width="6" height="6" rx="1" fill="#aaa9a1" transform="rotate({a})"/>'
        for a in range(0, 360, 60)
    )
    hub = f'<circle r="23" fill="#6f7373"/><circle r="20" fill="#c6c5ba"/><circle r="15" fill="#16191e"/>{teeth}'
    spools = "".join(f'<g transform="translate({x} 68)">{hub}</g>' for x in (69, 211))
    ridges = "".join(
        f'<path d="M17 {y}h12 M251 {y}h12" stroke="#595d60" stroke-width="1"/>'
        for y in range(30, 109, 4)
    )
    ticks = "".join(
        f'<path d="M{x} 82v{4 if x % 10 else 7}" stroke="#818582"/>' for x in range(115, 166, 5)
    )
    stripes = "".join(
        f'<path d="M{179 + i * 10} 21h10l-8 11h-10Z" fill="{c}"/>'
        for i, c in enumerate(("#6bb4ae", "#efcb76", "#f29a53", "#fd6f5a", "#b05354"))
    )
    return QSvgRenderer(
        f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 280 166">
    <defs><linearGradient id="body" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#42464c"/><stop offset="1" stop-color="#292d33"/></linearGradient>
    </defs>
    <rect x="7" y="12" width="266" height="151" rx="7" fill="#08090b"/>
    <rect x="5" y="6" width="270" height="150" rx="6" fill="url(#body)" stroke="#5c6066"/>
    <rect x="9" y="10" width="262" height="107" rx="4" fill="#292c31" stroke="#191c20"/>
    {ridges}
    <rect x="35" y="17" width="210" height="86" rx="4" fill="#1a1c20" stroke="#4b4e53"/>
    <rect x="39" y="21" width="202" height="11" rx="1" fill="#d4cdbb"/>{stripes}
    <g><rect x="39" y="41" width="202" height="54" fill="#494e52"/>
    <path d="M39 41H120Q135 68 120 95H39Z M241 41H177Q159 68 177 95H241Z" fill="#121316" stroke="#6b5044" stroke-width="1.5"/>{spools}
    <path d="M148 40h23l-23 56h-23Z" fill="#ffffff" opacity=".06"/></g>
    <path d="M107 38v60 M173 38v60" stroke="#292c30" stroke-width="7"/>{ticks}
    <path d="M6 122H274 M6 149H274" stroke="#111316" stroke-width="2"/>
    <path d="M6 124H274" stroke="#555961"/>
    <path d="M134 110h12l-6 4Z" fill="#85878a"/>
    <rect x="23" y="130" width="24" height="13" rx="2" fill="#171a1e"/>
    <path d="M26 133l2 7 2-7m3 0v7m0-4h4m0-3v7m6-7h-3v3h3v4h-3" stroke="#bcbeb9" fill="none"/>
    <rect x="228" y="131" width="22" height="9" fill="#16181b"/><rect x="230" y="133" width="12" height="6" fill="#464a4f"/>
    </svg>""".encode()
    )


class Logo(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(40, 34)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.translate(10, 6)
        p.shear(-0.32, 0)
        for i, c in enumerate(("#ff735d", "#f2b565", "#80c5b0")):
            p.setBrush(QColor(c))
            p.drawRoundedRect(i * 10, 0, 8, 22, 1.5, 1.5)


class Switch(QAbstractButton):
    def __init__(self):
        super().__init__()
        self.setCheckable(True)
        self.setChecked(True)
        self.setFixedSize(40, 24)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName("Automatic breaks")

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QColor(WHITE) if self.hasFocus() else Qt.NoPen)
        p.setBrush(QColor(CORAL if self.isChecked() else "#474c55"))
        p.drawRoundedRect(1, 1, 38, 22, 11, 11)
        p.setBrush(QColor(INK if self.isChecked() else WHITE))
        p.drawEllipse(19 if self.isChecked() else 5, 5, 14, 14)


class Meter(QWidget):
    level = -100.0

    def __init__(self):
        super().__init__()
        self.setMinimumSize(96, 20)
        self.setMaximumSize(200, 22)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setPen(Qt.NoPen)
        w = self.width() / 26
        for i in range(26):
            color = "#7bceb0" if i < 19 else "#fbb762" if i < 23 else CORAL
            p.setBrush(QColor(color if i < (self.level + 60) * 26 / 60 else "#3d4149"))
            p.drawRoundedRect(QRectF(i * w, 4, w - 2, 13), 1, 1)


class Screen(QWidget):
    picture = None
    live = False

    def __init__(self):
        super().__init__()
        self.tape = cassette()
        self.setMinimumSize(420, 275)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#0a0b0d"))
        if self.picture:
            r = self.picture.size().scaled(self.size(), Qt.KeepAspectRatio)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(
                QRectF((w - r.width()) / 2, (h - r.height()) / 2, r.width(), r.height()), self.picture
            )
            return
        p.setPen(QColor("#14161a"))
        for y in range(0, h, 4):
            p.drawLine(0, y, w, y)
        p.setPen(QColor("#494d51"))
        for x, dx in [(22, 1), (w - 22, -1)]:
            for y, dy in [(22, 1), (h - 22, -1)]:
                p.drawLine(x, y, x + dx * 18, y)
                p.drawLine(x, y, x, y + dy * 18)
        s = min(1.0, h / 435)
        p.translate(w / 2, h / 2 - 25)
        p.scale(s, s)
        p.rotate(-7)
        self.tape.render(p, QRectF(-121, -72, 242, 144))
        p.resetTransform()
        p.setPen(QColor("#a4a7ae"))
        font = QFont("Segoe UI")
        font.setPixelSize(14)
        p.setFont(font)
        p.drawText(
            QRectF(0, h / 2 + 80 * s, w, 28),
            Qt.AlignCenter,
            "Connecting to input…" if self.live else "Start preview to check your signal",
        )
