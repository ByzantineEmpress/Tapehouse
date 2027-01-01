import ctypes
import hashlib
import shutil
import subprocess  # nosemgrep: gitlab.bandit.B404
import sys
import threading
import time
import traceback
from pathlib import Path
from urllib.parse import quote

from PySide6.QtCore import (
    QLockFile,
    QObject,
    QProcess,
    QSettings,
    QSignalBlocker,
    QSize,
    QStandardPaths,
    Qt,
    QThreadPool,
    QTime,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QImage
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTextEdit,
    QTimeEdit,
    QVBoxLayout,
    QWidget,
)

import b70
import capture_worker
import discs
import engine as eng
import processing
import updater
from art import CORAL, GREY, INK, WHITE, Logo, Meter, Screen, Switch, icon
from comparison import Comparison, Pair

BASE = eng.APP_DIR


def open_settings():
    ini = eng.portable_settings_path()
    if ini is not None:
        return QSettings(str(ini), QSettings.IniFormat)
    return QSettings("Tapehouse", "Recorder")


def app_icon():
    ico = BASE / "Tapehouse.ico"
    if ico.is_file():
        return QIcon(str(ico))
    return icon("tape", CORAL)


def box(horizontal=False, gap=12, pad=0):
    layout = QHBoxLayout() if horizontal else QVBoxLayout()
    layout.setSpacing(gap)
    layout.setContentsMargins(pad, pad, pad, pad)
    return layout


def row(*items, gap=10):
    layout = box(True, gap)
    for item in items:
        if item is None:
            layout.addStretch()
        elif isinstance(item, tuple):
            layout.addWidget(*item)
        else:
            layout.addWidget(item)
    return layout


def label(text, style="", wrap=False):
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(style)
    w.setWordWrap(wrap)
    return w


def glyph(name, color=GREY, size=18):
    w = label("")
    w.setPixmap(icon(name, color).pixmap(size, size))
    w.setFixedSize(size, size)
    return w


def button(text, action, symbol="", style=""):
    w = QPushButton(text)
    w.setObjectName(style)
    if symbol:
        w.setIcon(icon(symbol, INK if style == "main" else GREY if style == "plain" else WHITE))
        w.setIconSize(QSize(18, 18))
    w.setCursor(Qt.PointingHandCursor)
    w.clicked.connect(lambda: action())
    return w


def panel(pad=22, gap=14):
    w = QFrame()
    w.setObjectName("panel")
    layout = box(False, gap, pad)
    w.setLayout(layout)
    return w, layout


def combo(values):
    w = QComboBox()
    w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    w.addItems(list(values))
    return w


def field(layout, title, control, stretch=0):
    pair = box(False, 6)
    caption = label(title, "caption")
    pair.addWidget(caption)
    pair.addWidget(control)
    layout.addLayout(pair, stretch)
    return caption


def divider():
    w = QFrame()
    w.setObjectName("divider")
    w.setFixedHeight(1)
    return w


def open_path(path):
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))


def details(parent, title, notes):
    dialog = QDialog(parent)
    dialog.setWindowTitle("Tape details")
    dialog.setMinimumWidth(450)
    layout = box(False, 18, 24)
    dialog.setLayout(layout)
    name = QLineEdit(title)
    name.setPlaceholderText("Untitled tape")
    body = QTextEdit()
    body.setPlainText(notes)
    body.setPlaceholderText("Dates, people, places, tape label…")
    field(layout, "Tape name", name)
    field(layout, "Notes", body)
    layout.addLayout(
        row(
            None,
            button("Cancel", dialog.reject),
            button("Save details", dialog.accept, "check", "main"),
        )
    )
    if dialog.exec():
        return name.text().strip(), body.toPlainText().strip()


def ai_available():
    return all((eng.TOOLS / filename).is_file() for filename in (
        "drunet-fp16.onnx", "realesr-general-x4v3-fp16.onnx"
    ))


EDGE_LABELS = [
    "Keep full frame",
    "Trim bottom 1%",
    "Trim bottom 2%",
    "Trim bottom 4%",
    "Trim bottom 6%",
]
OPTION_GUIDE = {
    "restoration": {
        "AI restoration": (
            "Fast → Slow (GPU recommended)",
            "Runs the selected AI denoiser, optical-flow alignment, and optional AI upscaler.",
            "Best for noisy, soft, or dimly lit VHS tapes such as indoor family gatherings.",
            "Preview 10 seconds first if faces move quickly or lighting is very dark.",
        ),
        "Fast restoration": (
            "Fast (CPU only)",
            "Uses motion/line repair and classic filters without neural models.",
            "Good quick pass on older PCs or for checking timing, trims, and audio first.",
            "Removes less grain and recovers less fine texture than AI restoration.",
        ),
        "No picture filters": (
            "Fastest",
            "Leaves picture pixels unfiltered; audio hiss, trim, and 4:3 settings still apply.",
            "Use when you want a near-untouched viewing copy or only want tape hiss reduced.",
            "Snow, halos, and color noise stay visible.",
        ),
    },
    "strength": {
        "Light": (
            "Same speed",
            "Gentle denoising, lower blend, and lighter sharpening.",
            "Clean SP recordings where you want to keep natural grain and fast motion crisp.",
            "Heavy snow or strong chroma blotches may still show.",
        ),
        "Balanced": (
            "Default",
            "Middle-ground noise reduction, halo suppression, and edge sharpening.",
            "Safe starting point for most home movies and mixed indoor/outdoor tapes.",
            "Compare with Light if faces look slightly soft.",
        ),
        "Heavy": (
            "Same speed",
            "Stronger noise smoothing, temporal blending, and dehalo.",
            "Very noisy EP/SLP recordings, static-heavy copies, or multi-generation dubs.",
            "Can blur fast pans or make skin look overly smooth.",
        ),
    },
    "denoiser": {
        "DRUNet (default)": (
            "Medium / Slow",
            "Higher-capacity neural denoiser that preserves fine structure while cleaning noise.",
            "Best for dim indoor rooms, dark shadows, and heavy color noise.",
            "Noticeably slower than FFDNet on long tapes.",
        ),
        "FFDNet (fast)": (
            "Fast",
            "Lighter neural denoiser tuned for speed.",
            "Great for bright outdoor scenes, cleaner studio tapes, or long batches.",
            "Can leave more fine grain in very noisy dark scenes.",
        ),
    },
    "upscaler": {
        "Real-ESRGAN (fast)": (
            "Fast (default)",
            "Balanced general-purpose detail recovery with good speed.",
            "All-around pick for everyday home video, mixed scenes, and first previews.",
            "Can slightly over-sharpen already noisy edges at Strong blend.",
        ),
        "Nomos8kSC (natural texture)": (
            "Slow",
            "Restores restrained, organic surface texture instead of harsh sharpening.",
            "Scenic footage, clothing, foliage, and films where natural look matters most.",
            "Takes longer per minute of video than Real-ESRGAN.",
        ),
        "UltraSharp (crisp edges)": (
            "Slow",
            "Emphasizes high-contrast edges, outlines, and fine linework.",
            "On-screen titles, signage, camcorder date stamps, or animated content.",
            "Try Subtle detail blend on close-up faces to avoid a waxy look.",
        ),
        "Remacri (soft photo)": (
            "Slow",
            "Gentle photographic detail tuned for smooth skin tones and gradients.",
            "Portraits, weddings, recitals, and close-up interviews.",
            "Not as crisp as UltraSharp on text or architecture.",
        ),
        "VHS2HD (tape cleanup)": (
            "Medium / Slow",
            "VHS-specific model targeting halos, ringing, and patterned tape noise.",
            "Tapes with bright ghosts around edges or diagonal interference patterns.",
            "Trained primarily on PAL footage—compare a 10 s preview on NTSC tapes.",
        ),
        "SPAN x2 (fast, natural)": (
            "Fast",
            "Lightweight 2x model with restrained, natural-looking sharpening.",
            "Long tapes when you want subtle polish close to Real-ESRGAN speed.",
            "Less aggressive on heavy mushiness or severe tape softness.",
        ),
        "ArtCNN C4F32 (ultra-fast)": (
            "Ultra-fast",
            "Sharpens brightness (luma) only and leaves color channels untouched.",
            "Quick previews, animation, or cleaner tapes where color is already solid.",
            "Does not reconstruct color detail or remove chroma bleed.",
        ),
    },
    "detail_boost": {
        "Off": (
            "Fastest AI",
            "Skips the AI upscaler completely; only the AI denoiser and cleanup run.",
            "Maximum faithfulness when you want zero synthesized texture.",
            "Locks the AI upscaler dropdown because no upscaler is used.",
        ),
        "Subtle": (
            "25% blend",
            "Mixes in a light touch of upscaler detail.",
            "Safest setting for faces, talking heads, and low-light footage.",
            "Very subtle difference on already soft distant shots.",
        ),
        "Balanced": (
            "38% blend (default)",
            "Even blend of original cleaned frame and upscaler detail.",
            "Good default for most home movies and general family tapes.",
            "Reduce to Subtle if text or hair shimmers in motion.",
        ),
        "Strong": (
            "62% blend",
            "Pushes crisper estimated texture and sharper edges.",
            "Very soft tapes, distant subjects, or low-resolution transfers.",
            "Most likely to invent false detail or look waxy/shimmery.",
        ),
    },
    "hiss": {
        "Gentle": (
            "Up to 6 dB reduction (default)",
            "Reduces steady background tape hiss while backing off on voices and transients.",
            "Most VHS recordings with audible quiet hiss between lines of speech.",
            "Leaves heavy hum or loud buzz mostly untouched.",
        ),
        "Moderate": (
            "Up to 9 dB reduction",
            "Stronger steady hiss reduction for noisier audio tracks.",
            "Very hissy EP/SLP tapes or quiet outdoor recordings.",
            "Check quiet dialogue and music for faint muffling.",
        ),
        "Off": (
            "No noise reduction",
            "Keeps the captured audio track as-is (no hiss filter).",
            "Music tapes, clean hi-fi stereo tracks, or archival reference copies.",
            "Steady hiss stays audible during quiet moments.",
        ),
    },
    "edge": {
        "Keep full frame": (
            "0% crop",
            "Preserves every captured pixel from top to bottom.",
            "Clean HDMI captures or tapes without bottom tracking fuzz.",
            "Head-switching noise bar stays visible if present.",
        ),
        "Trim bottom 1%": (
            "Thin bottom strip",
            "Crops a tiny strip off the bottom edge only.",
            "Faint 4–10 px flicker along the bottom border.",
            "May miss wider VHS head-switching bars.",
        ),
        "Trim bottom 2%": (
            "Typical VHS bar",
            "Crops the common ~12–20 px head-switching distortion band.",
            "Most composite/S-Video VCR captures with a flickering bottom bar.",
            "Slightly crops subtitles if positioned at the very bottom.",
        ),
        "Trim bottom 4%": (
            "Wide bottom bar",
            "Crops a thicker band of persistent tracking noise.",
            "Worn tapes or older decks with heavy bottom tearing.",
            "Removes more of the lower picture area.",
        ),
        "Trim bottom 6%": (
            "Heavy crop",
            "Aggressive crop for severe bottom-edge damage.",
            "Last resort when tracking distortion reaches higher into the frame.",
            "Visibly zooms/cuts into the bottom of the frame.",
        ),
    },
}


def apply_combo_tooltips(widget, category, availability=None):
    for i in range(widget.count()):
        name = widget.itemText(i)
        entry = OPTION_GUIDE.get(category, {}).get(name)
        if not entry:
            continue
        speed, summary, example, caveat = entry
        tip = f"{name}  ·  {speed}\n{summary}\nExample: {example}\nWatch out: {caveat}"
        if availability and name in availability and not availability[name]:
            tip = f"Not installed on this PC yet.\n{tip}"
        widget.setItemData(i, tip, Qt.ToolTipRole)


def show_option_guide(parent, denoiser_avail, upscaler_avail, vm=False):
    dlg = QDialog(parent)
    dlg.setWindowTitle("Restoration options & examples")
    dlg.resize(740, 620)
    outer = box(False, 12, 20)
    dlg.setLayout(outer)
    outer.addWidget(label("Restoration options & examples", "heading"))
    outer.addWidget(
        label(
            "Compare speed, look, and typical use cases. Hover over any option in the dropdowns for a quick summary.",
            "hint",
            True,
        )
    )
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    body = QWidget()
    content = box(False, 14, 4)
    body.setLayout(content)
    scroll.setWidget(body)
    outer.addWidget(scroll, 1)

    sections = [
        ("Picture cleanup", "restoration", None),
        ("Cleanup strength", "strength", None),
        ("AI denoiser (requires AI restoration)", "denoiser", denoiser_avail),
        ("AI upscaler / detail model (requires AI restoration + Detail blend)", "upscaler", upscaler_avail),
        ("Detail blend (requires AI restoration)", "detail_boost", None),
        ("Tape hiss (audio)", "hiss", None),
        ("Tracking noise (bottom edge crop)", "edge", None),
    ]
    for title, category, avail in sections:
        content.addWidget(label(title, "subhead"))
        card = QFrame()
        card.setObjectName("optionGuide")
        card_layout = box(False, 8, 12)
        card.setLayout(card_layout)
        for name, (speed, summary, example, caveat) in OPTION_GUIDE[category].items():
            status = ""
            if avail is not None:
                if vm:
                    status = "  ·  SSH worker"
                elif avail.get(name):
                    status = "  ·  Installed"
                else:
                    status = "  ·  Not installed"
            card_layout.addWidget(label(f"{name}  ({speed}){status}", "caption", True))
            card_layout.addWidget(
                label(f"{summary}\nExample: {example}\nWatch out: {caveat}", "hint", True)
            )
        content.addWidget(card)
    outer.addLayout(row(None, button("Close", dlg.accept, "check", "main")))
    dlg.exec()
    dlg.deleteLater()


def restoration_fields(ui, opts, vm=False):
    method = combo(eng.RESTORE)
    ready = vm or ai_available()
    method.model().item(0).setEnabled(ready)
    method.setCurrentText(opts.get("restoration", eng.RESTORE[1]))
    if not ready and method.currentIndex() == 0:
        method.setCurrentIndex(1)
    apply_combo_tooltips(method, "restoration")

    strength = combo(eng.STRENGTHS)
    strength.setCurrentText(opts.get("strength", "Balanced"))
    apply_combo_tooltips(strength, "strength")

    top = box(True, 12)
    field(top, "Picture cleanup", method)
    strength_label = field(top, "Cleanup strength", strength)
    ui.addLayout(top)

    denoiser = combo(eng.DENOISERS)
    denoiser_avail = {}
    if vm:
        denoiser_avail = {name: True for name in eng.DENOISERS}
    else:
        from restoration import DENOISER_SPECS

        for i, name in enumerate(eng.DENOISERS):
            ok = DENOISER_SPECS[name].is_file()
            denoiser_avail[name] = ok
            denoiser.model().item(i).setEnabled(ok)
    denoiser.setCurrentText(opts.get("denoiser", eng.DENOISERS[0]))
    if not denoiser.model().item(denoiser.currentIndex()).isEnabled():
        denoiser.setCurrentIndex(0)
    apply_combo_tooltips(denoiser, "denoiser", denoiser_avail)

    detail_boost = combo(eng.DETAIL_BOOST)
    detail_boost.setCurrentText(opts.get("detail_boost", "Balanced"))
    apply_combo_tooltips(detail_boost, "detail_boost")

    upscaler = combo(eng.UPSCALERS)
    upscaler_avail = {}
    if vm:
        upscaler_avail = {name: True for name in eng.UPSCALERS}
    else:
        from restoration import UPSCALER_SPECS

        for i, name in enumerate(eng.UPSCALERS):
            ok = UPSCALER_SPECS[name][0].is_file()
            upscaler_avail[name] = ok
            upscaler.model().item(i).setEnabled(ok)
    upscaler.setCurrentText(opts.get("upscaler", eng.UPSCALERS[0]))
    if not upscaler.model().item(upscaler.currentIndex()).isEnabled():
        upscaler.setCurrentIndex(0)
    apply_combo_tooltips(upscaler, "upscaler", upscaler_avail)

    hiss = combo(eng.HISS)
    hiss.setCurrentText(opts.get("hiss", "Gentle"))
    apply_combo_tooltips(hiss, "hiss")

    edge = combo(EDGE_LABELS)
    edges = [0, 1, 2, 4, 6]
    edge_val = opts.get("edge", 0)
    edge.setCurrentIndex(edges.index(edge_val) if edge_val in edges else 0)
    apply_combo_tooltips(edge, "edge")

    ai_notice = label("", "lockNotice", True)
    ui.addWidget(ai_notice)

    mid = box(True, 12)
    denoiser_label = field(mid, "AI denoiser", denoiser, 1)
    blend_label = field(mid, "Detail blend", detail_boost, 1)
    ui.addLayout(mid)
    upscaler_label = field(ui, "AI upscaler (detail texture model)", upscaler)

    pair = box(True, 12)
    field(pair, "Tape hiss", hiss)
    edge_label = field(pair, "Tracking noise", edge)
    ui.addLayout(pair)

    guide_card = QFrame()
    guide_card.setObjectName("optionGuide")
    guide_layout = box(False, 6, 12)
    guide_card.setLayout(guide_layout)
    guide_title = label("Selected settings guide", "caption")
    guide_btn = button(
        "Compare options…",
        lambda: show_option_guide(guide_card, denoiser_avail, upscaler_avail, vm=vm),
        "",
        "plain",
    )
    guide_layout.addLayout(row(guide_title, None, guide_btn))
    guide_body = label("", "hint", True)
    guide_layout.addWidget(guide_body)
    ui.addWidget(guide_card)

    levels = QCheckBox("Auto levels and color recovery (highlight roll-off, white balance)")
    levels.setChecked(bool(opts.get("auto_levels", True)))
    levels.setToolTip(
        "Balances brightness range, softens blown-out whites, and corrects mild color casts."
    )
    ui.addWidget(levels)

    def sync_box_tip(widget, category, enabled, lock_reason=""):
        name = widget.currentText()
        entry = OPTION_GUIDE.get(category, {}).get(name)
        if not entry:
            return
        speed, summary, example, caveat = entry
        text = f"{name}  ·  {speed}\n{summary}\nExample: {example}\nWatch out: {caveat}"
        if not enabled and lock_reason:
            text = f"Locked: {lock_reason}\n\n{text}"
        widget.setToolTip(text)

    def update():
        active = method.currentIndex() != 2
        ai = method.currentIndex() == 0
        upscale_on = ai and detail_boost.currentText() != "Off"

        edge.setEnabled(active)
        edge_label.setEnabled(active)
        strength.setEnabled(active)
        strength_label.setEnabled(active)
        denoiser.setEnabled(ai)
        denoiser_label.setEnabled(ai)
        detail_boost.setEnabled(ai)
        blend_label.setEnabled(ai)
        upscaler.setEnabled(upscale_on)
        upscaler_label.setEnabled(upscale_on)
        levels.setEnabled(active)

        lock_reason = ""
        if not ready:
            lock_reason = (
                "AI models aren't installed on this PC yet. Open Hardware → Install AI "
                "(or configure an SSH worker) to unlock AI options."
            )
            ai_notice.setText(f"AI options locked: {lock_reason}")
            ai_notice.show()
        elif not ai:
            lock_reason = (
                f"Picture cleanup is set to {method.currentText()}. "
                "Switch Picture cleanup to AI restoration to adjust AI denoiser, upscaler, and Detail blend."
            )
            ai_notice.setText(f"AI options locked: {lock_reason}")
            ai_notice.show()
        elif not upscale_on:
            lock_reason = "Detail blend is set to Off, so the AI upscaler is skipped."
            ai_notice.setText(lock_reason)
            ai_notice.show()
        else:
            ai_notice.hide()

        sync_box_tip(method, "restoration", True)
        sync_box_tip(strength, "strength", active, "Select AI or Fast restoration to adjust strength.")
        sync_box_tip(denoiser, "denoiser", ai, lock_reason)
        sync_box_tip(detail_boost, "detail_boost", ai, lock_reason)
        sync_box_tip(upscaler, "upscaler", upscale_on, lock_reason)
        sync_box_tip(hiss, "hiss", True)
        sync_box_tip(edge, "edge", active, "Select AI or Fast restoration to crop bottom tracking noise.")

        lines = [f"• {method.currentText()}: {OPTION_GUIDE['restoration'][method.currentText()][2]}"]
        if ai:
            lines.append(
                f"• {denoiser.currentText()}: {OPTION_GUIDE['denoiser'][denoiser.currentText()][1]}"
            )
            if upscale_on:
                lines.append(
                    f"• {upscaler.currentText()} · {detail_boost.currentText()} blend: "
                    f"{OPTION_GUIDE['upscaler'][upscaler.currentText()][2]}"
                )
            else:
                lines.append("• Detail blend Off: skips the AI upscaler for maximum faithfulness.")
        elif active:
            lines.append(
                f"• Strength ({strength.currentText()}): {OPTION_GUIDE['strength'][strength.currentText()][1]}"
            )
        lines.append(
            f"• Tape hiss ({hiss.currentText()}): {OPTION_GUIDE['hiss'][hiss.currentText()][1]}"
        )
        guide_body.setText("\n".join(lines))

    for widget in (method, strength, denoiser, detail_boost, upscaler, hiss, edge):
        widget.currentIndexChanged.connect(update)
    update()
    aspect = QCheckBox("Restore stretched picture to 4:3 in cleaned clips")
    aspect.setChecked(opts.get("correct_aspect", False))
    aspect.setToolTip(
        "Fixes horizontally stretched 16:9 captures of 4:3 VHS tapes. Leave off if black side bars are already present."
    )
    ui.addWidget(aspect)
    return lambda: {
        "restoration": method.currentText(),
        "strength": strength.currentText(),
        "denoiser": denoiser.currentText(),
        "detail_boost": detail_boost.currentText(),
        "upscaler": upscaler.currentText(),
        "auto_levels": levels.isChecked(),
        "hiss": hiss.currentText(),
        "edge": edges[edge.currentIndex()],
        "correct_aspect": aspect.isChecked(),
    }


class Events(QObject):
    update = Signal(str, object)
    input_update = Signal(str, object)
    drive = Signal(str)
    encoder_result = Signal(str)


class Window(QMainWindow):
    def __init__(self, external=None):
        super().__init__()
        self.setWindowTitle("Tapehouse  ·  VHS Recorder")
        self.setWindowIcon(app_icon())
        self.setMinimumSize(960, 620)
        self.resize(1230, 820)
        self.prefs = open_settings()
        videos = Path(QStandardPaths.writableLocation(QStandardPaths.MoviesLocation))
        self.root = Path(self.prefs.value("folder", str(videos / "Tapehouse")))
        self.events = Events()
        self.events.update.connect(self.event_received)
        self.events.input_update.connect(self.input_received)
        self.events.drive.connect(self.drive_result)
        self.mode = ""
        self.input_mode = ""
        self.input_stopping = False
        self.input_stop = threading.Event()
        self.recorded = None
        self.queue = processing.Queue(self.prefs)
        self.external = external
        self.yielding = False
        self.queue_message = ""
        self.queue_dialog = None
        self.notes = ""
        self.pending = None
        self.latest = None
        self.pending_sample = None
        self.result = None
        self.stop = threading.Event()
        self.pause_event = threading.Event()
        self.stopping = False
        self.pausing = False
        self.is_sample = False
        self.discard_on_cancel = False
        self.close_after_pause = False
        self.active_job_folder = None
        self.clip_checks = {}
        self.clip_keys = {}
        self._syncing_clips = False
        self.job_started = 0.0
        self.job_detail = ""
        self.job_busy = False
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        layout = box(False, 0)
        root.setLayout(layout)
        self.stack = QStackedWidget()
        header = QFrame()
        header.setObjectName("header")
        nav = row(Logo(), label("Tapehouse", "brand"), None, gap=7)
        self.tabs = []
        for idx, (title, symbol) in enumerate(
            [("Capture", "capture"), ("Library", "library"), ("Blu-ray", "disc")]
        ):
            # Semgrep's return-in-init rule misclassifies lambdas in __init__.
            # nosemgrep: python.lang.correctness.return-in-init.return-in-init
            w = button(title, lambda i=idx: self.switch(i), symbol, "nav")
            w.setCheckable(True)
            nav.addWidget(w)
            self.tabs.append(w)
        nav.addStretch()
        self.encoder = self.prefs.value("encoder", "Auto")
        if self.encoder not in eng.ENCODERS:
            self.encoder = "Auto"
        self.hardware_btn = button("Hardware", self.hardware, "options", "plain")
        nav.addWidget(self.hardware_btn)
        self.update_btn = button("Updates", self.check_updates, "refresh", "plain")
        self.update_btn.setToolTip(f"Tapehouse v{eng.VERSION} · Check for signed updates")
        if not (eng.is_frozen() and not eng.is_portable()):
            self.update_btn.hide()
        nav.addWidget(self.update_btn)
        self.processor = combo(["This PC"] + (["SSH worker"] if b70.HOST else []))
        if not b70.HOST:
            self.processor.hide()
        self.processor.setAccessibleName("Recording and restoration processor")
        self.processor.setFixedWidth(122)
        self.processor.setToolTip(
            "SSH worker uses CPU capture and runs video restoration on your remote computer.\n"
            "This PC uses local acceleration. Pause a restoration to switch."
        )
        self.use_vm = bool(b70.HOST) and self.prefs.value("processor", "local") == "b70"
        self.processor.setCurrentIndex(int(self.use_vm))
        self.processor.currentIndexChanged.connect(self.change_processor)
        nav.addWidget(self.processor)
        self.storage = button("", self.storage_dialog, "storage", "plain")
        nav.addWidget(self.storage)
        nav.setContentsMargins(28, 14, 28, 14)
        header.setLayout(nav)
        layout.addWidget(header)
        layout.addWidget(self.stack, 1)
        self.capture_page()
        self.library_page()
        self.disc_page()
        footer = box(False, 8)
        footer.setContentsMargins(30, 6, 30, 14)
        self.status = label("", "hint", True)
        self.queue_btn = button("Restoration queue", self.show_queue, "library")
        footer.addLayout(row(self.preview, self.record, (self.status, 1), self.queue_btn))
        self.progress_panel = QFrame()
        self.progress_panel.setObjectName("progressPanel")
        p_layout = box(False, 5, 10)
        self.progress_title = label("", "subhead")
        self.progress_percent = label("", "percent")
        self.progress_percent.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.progress_percent.setMinimumWidth(48)
        self.pause_btn = button("Pause", self.pause_job, "pause")
        self.pause_btn.hide()
        self.cancel = button("Cancel", self.cancel_job, "stop", "plain")
        p_layout.addLayout(
            row(
                (self.progress_title, 1),
                self.progress_percent,
                self.pause_btn,
                self.cancel,
                gap=10,
            )
        )
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("taskProgress")
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setRange(0, 1000)
        p_layout.addWidget(self.progress_bar)
        self.progress_detail = label("", "hint", True)
        p_layout.addWidget(self.progress_detail)
        self.progress_panel.setLayout(p_layout)
        self.progress_panel.hide()
        footer.addWidget(self.progress_panel)
        layout.addLayout(footer)
        self.switch(0)
        self.refresh_devices()
        self.update_storage()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_storage)
        self.timer.start(5000)
        self.elapsed_timer = QTimer(self)
        self.elapsed_timer.timeout.connect(self.refresh_progress_detail)
        self.elapsed_timer.start(1000)
        self.timer.timeout.connect(self.check_external)
        self.controls()

    def switch(self, i):
        self.stack.setCurrentIndex(i)
        self.preview.setVisible(i == 0)
        self.record.setVisible(i == 0)
        for j, b in enumerate(self.tabs):
            b.setChecked(j == i)
            b.setIcon(icon(["capture", "library", "disc"][j], CORAL if i == j else GREY))
        if i:
            self.refresh_library()
        if i == 2:
            self.refresh_writer()

    def page(self):
        page = QWidget()
        layout = box(True, 22)
        layout.setContentsMargins(30, 26, 30, 12)
        page.setLayout(layout)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        self.stack.addWidget(scroll)
        return layout

    def capture_page(self):
        layout = self.page()
        layout.setContentsMargins(30, 15, 30, 6)
        left = box(False, 18)
        monitor, area = panel(0, 0)
        top = row(glyph("preview"), label("Input monitor", "subhead"), None)
        top.setContentsMargins(20, 15, 20, 15)
        self.badge = label("STANDBY", "tag")
        top.addWidget(self.badge)
        area.addLayout(top)
        self.screen = Screen()
        area.addWidget(self.screen, 1)
        self.counter = label("00:00:00", "mono")
        self.meter = Meter()
        self.db = label("– dB", "hint")
        self.db.setFixedWidth(52)
        indicators = row(self.counter, None, glyph("audio"), (self.meter, 1), self.db)
        indicators.setContentsMargins(22, 16, 15, 16)
        area.addLayout(indicators)
        left.addWidget(monitor, 1)
        self.preview = button("Start preview", self.preview_pressed, "play")
        self.record = button("Start recording", self.record_pressed, "record", "main")
        for w in (self.preview, self.record):
            w.setMinimumSize(155, 45)
        layout.addLayout(left, 7)
        right = box(False, 12)
        self.sources, setup = panel(14, 8)
        setup.addLayout(
            row(
                glyph("options", CORAL, 20),
                label("Capture setup", "heading"),
                None,
                button("", self.refresh_devices, "refresh", "plain"),
            )
        )
        self.video = combo([])
        self.audio = combo([])
        self.video.currentTextChanged.connect(self.select_video)
        self.fmt = combo(eng.FORMATS)
        self.fmt.setCurrentText(eng.DEFAULT_FORMAT)
        self.fmt.currentTextChanged.connect(lambda value: self.save_input("format", value))
        self.audio.currentTextChanged.connect(lambda value: self.save_input("audio", value))
        self.input_type = "Automatic"
        field(setup, "Video input", self.video)
        field(setup, "Audio input", self.audio)
        field(setup, "Capture format", self.fmt)
        right.addWidget(self.sources)
        self.settings, tape = panel(14, 8)
        self.notes_btn = button("Add notes", self.edit_notes, "plus", "plain")
        tape.addLayout(
            row(glyph("tape", CORAL, 20), label("Tape details", "heading"), None, self.notes_btn)
        )
        self.name = QLineEdit()
        self.name.setPlaceholderText("Tape name  (optional)")
        tape.addWidget(self.name)
        tape.addWidget(divider())
        self.auto = Switch()
        self.auto.setChecked(self.prefs.value("capture/breaks", True, type=bool))
        self.auto.toggled.connect(lambda enabled: self.prefs.setValue("capture/breaks", enabled))
        self.auto.toggled.connect(self.break_summary)
        tape.addLayout(row(label("Automatic breaks", "subhead"), None, self.auto))
        self.explain = label("", "hint", True)
        self.explain.setMinimumHeight(34)
        tape.addWidget(self.explain)
        self.timeout = int(self.prefs.value("timeout", 120))
        self.quality = self.prefs.value("quality", "Balanced")
        self.fmt.currentTextChanged.connect(self.size_summary)
        self.cleanup_settings = {
            "restoration": self.prefs.value("restoration", eng.RESTORE[0] if ai_available() else eng.RESTORE[1]),
            "strength": self.prefs.value("strength", "Balanced"),
            "denoiser": self.prefs.value("denoiser", eng.DENOISERS[0]),
            "detail_boost": self.prefs.value("detail_boost", "Balanced"),
            "upscaler": self.prefs.value("upscaler", eng.UPSCALERS[0]),
            "auto_levels": self.prefs.value("auto_levels", "yes") == "yes",
            "hiss": self.prefs.value("hiss", "Gentle"),
            "edge": int(self.prefs.value("edge", 0)),
            "correct_aspect": self.prefs.value("aspect", "no") == "yes",
        }
        if not (self.use_vm or ai_available()) and self.cleanup_settings["restoration"] == eng.RESTORE[0]:
            self.cleanup_settings["restoration"] = eng.RESTORE[1]
        tape.addLayout(row(button("Recording and cleanup", self.options, "options", "plain"), None))
        self.break_summary()
        right.addWidget(self.settings)
        right.addStretch(1)
        layout.addLayout(right, 4)

    def select_video(self, video):
        self.prefs.setValue("capture/video", video)
        self.video_change()

    def save_input(self, key, value):
        if value and self.video.currentText() not in ("", eng.DEMO):
            self.prefs.setValue("capture/video", self.video.currentText())
            self.prefs.setValue(self.device_key(key), value)

    def video_change(self):
        video = self.video.currentText()
        demo = video == eng.DEMO
        if video and not demo:
            same = video == self.prefs.value("video", "")
            fmt = self.prefs.value(self.device_key("format"), self.prefs.value("format") if same else None)
            self.input_type = self.prefs.value(self.device_key("type"), "Automatic")
            if self.input_type not in eng.INPUT_TYPES:
                self.input_type = "Automatic"
            audio = self.prefs.value(self.device_key("audio"), self.prefs.value("audio", "") if same else "")
            if self.audio.findText(audio) < 0:
                audio = eng.matching_audio(video, self.audio_inputs)
            # Device discovery and temporary fallbacks must not replace saved choices.
            with QSignalBlocker(self.fmt), QSignalBlocker(self.audio):
                self.fmt.setCurrentText(fmt if fmt in eng.FORMATS else eng.DEFAULT_FORMAT)
                self.audio.setCurrentIndex(self.audio.findText(audio))
            self.size_summary()
        self.audio.setEnabled(not demo)
        self.fmt.setEnabled(not demo)
        if hasattr(self, "auto"):
            self.break_summary()

    def device_key(self, key):
        return f"devices/{quote(self.video.currentText(), safe='')}/{key}"

    def refresh_devices(self):
        error = ""
        try:
            video, audio = eng.devices()
        except (OSError, subprocess.SubprocessError) as exc:
            error = f"Unable to list inputs. {exc}"
            video, audio = [], []
        self.audio_inputs = audio
        preferred = self.prefs.value("capture/video", self.prefs.value("video", ""))
        with QSignalBlocker(self.audio), QSignalBlocker(self.video):
            self.audio.clear()
            self.audio.addItems([*audio, eng.SILENT])
            self.audio.setPlaceholderText("Select audio or record silence")
            self.video.clear()
            self.video.addItems([*video, eng.DEMO])
            if preferred in video or preferred == eng.DEMO:
                self.video.setCurrentText(preferred)
        self.video_change()
        if not video:
            self.status.setText(
                error or "No capture card detected. Try Demo tape or import a recording in Library."
            )

    def break_summary(self):
        if not self.auto.isChecked():
            msg = "Keep the whole tape in both copies. Stop recording manually."
        elif self.video.currentText() == eng.DEMO:
            msg = "Demo plays two scenes with a 4-second break, then stops after 6 seconds of blue."
        else:
            end = (
                f"Stop after {self.timeout // 60} minutes of blue."
                if self.timeout
                else "Stop manually."
            )
            msg = "Skip blue screens of 3 seconds or more in cleaned clips. " + end
        self.explain.setText(msg)

    def edit_notes(self):
        result = details(self, self.name.text(), self.notes)
        if result:
            name, self.notes = result
            self.name.setText(name)
            self.notes_btn.setText("Edit notes" if self.notes else "Add notes")

    def change_processor(self, index):
        self.use_vm = index == 1
        self.prefs.setValue("processor", "b70" if self.use_vm else "local")
        if (
            not self.use_vm
            and not ai_available()
            and self.cleanup_settings["restoration"] == eng.RESTORE[0]
        ):
            self.cleanup_settings["restoration"] = eng.RESTORE[1]
        self.size_summary()

    def hardware(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Hardware")
        dlg.setFixedWidth(510)
        ui = box(False, 12, 22)
        dlg.setLayout(ui)
        ui.addWidget(label("Capture device", "heading"))
        if b70.CONFIG_ERROR:
            ui.addWidget(label(b70.CONFIG_ERROR, "hint", True))
        signal = combo(eng.INPUT_TYPES)
        signal.setCurrentText(self.input_type)
        signal.setEnabled(self.video.currentText() != eng.DEMO)
        field(ui, "Video format from the device", signal)
        ui.addWidget(
            label(
                "Start with Automatic. If the picture stalls over USB, try MJPEG. "
                "For an analog adapter, try YUY2 or UYVY.",
                "hint",
                True,
            )
        )
        ui.addWidget(divider())
        encoder = combo(eng.ENCODERS.values())
        encoder.setCurrentText(eng.ENCODERS[self.encoder])
        field(ui, "Video encoder on this PC", encoder)
        report = label(
            "Automatic tests your GPU and falls back to the CPU. Choose CPU to skip GPU encoding.",
            "hint",
            True,
        )
        events = Events()
        events.encoder_result.connect(report.setText)
        size = eng.FORMATS[self.fmt.currentText()][0] or "1920x1080"

        def check_encoders():
            check.setEnabled(False)
            report.setText("Testing short video samples…")

            def probe():
                results = []
                for vendor in ("nvenc", "qsv", "amf", "cpu"):
                    codec = eng.select_encoder(vendor, size, original=True)
                    if (vendor != "cpu" and codec != "libx264") or (
                        vendor == "cpu" and eng.encoder_works(codec, size)
                    ):
                        results.append(eng.ENCODERS[vendor])
                events.encoder_result.emit(
                    f"Working at {size}  ·  " + (", ".join(results) or "Check your FFmpeg installation.")
                )

            QThreadPool.globalInstance().start(probe)

        check = button("Check encoders", check_encoders)
        ui.addLayout(row(check, (report, 1)))
        ui.addWidget(divider())
        ui.addWidget(label("Optional AI restoration", "heading"))
        ai_status = label("", "hint", True)
        ui.addWidget(ai_status)

        def refresh_models():
            ready = ai_available()
            extra = (eng.TOOLS / "vhs2hd-fp16.onnx").is_file()
            install.setText("Install VHS2HD" if ready else "Install AI")
            install.setVisible(not (ready and extra))
            if not ready:
                ai_status.setText(
                    "Fast restoration works on the CPU. AI needs 7-Zip for setup and a DirectML GPU. "
                    "Install AI downloads the denoiser and Real-ESRGAN."
                )
            elif not extra:
                ai_status.setText(
                    "AI installed. Optional VHS2HD targets tape noise and halos. "
                    "It runs slower than Real-ESRGAN. Try a short preview first."
                )
            else:
                ai_status.setText("AI and VHS2HD installed. Choose your upscaler in Recording and cleanup.")

        def setup_ai():
            self.install_ai("vhs2hd" if ai_available() else "ai")
            refresh_models()

        install = button("Install AI", setup_ai)
        refresh_models()
        ui.addLayout(
            row(install, None, button("Cancel", dlg.reject), button("Save", dlg.accept, "check", "main"))
        )
        if dlg.exec():
            self.encoder = list(eng.ENCODERS)[encoder.currentIndex()]
            self.prefs.setValue("encoder", self.encoder)
            if signal.isEnabled():
                self.input_type = signal.currentText()
                self.prefs.setValue(self.device_key("type"), self.input_type)
            self.size_summary()
        dlg.deleteLater()

    def install_ai(self, package="ai"):
        dlg = QDialog(self)
        dlg.setWindowTitle("Install AI restoration")
        dlg.setFixedWidth(440)
        ui = box(False, 14, 24)
        dlg.setLayout(ui)
        status = label(
            "Downloading optional AI models…"
            if eng.is_frozen()
            else "Installing Python packages and downloading models…",
            "caption",
            True,
        )
        ui.addWidget(status)
        bar = QProgressBar()
        bar.setRange(0, 0)
        ui.addWidget(bar)
        ui.addWidget(button("Cancel", dlg.reject))
        process = QProcess(dlg)
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.finished.connect(dlg.accept)
        process.errorOccurred.connect(dlg.accept)
        if eng.is_frozen():
            process.start(sys.executable, ["--setup-ai", package])
        else:
            process.start(str(BASE / ".venv/Scripts/python.exe"), [str(BASE / "setup_local.py"), package])
        if not dlg.exec():
            process.kill()
            process.waitForFinished()
        elif process.exitCode() or not ai_available() or (
            package == "vhs2hd" and not (eng.TOOLS / "vhs2hd-fp16.onnx").is_file()
        ):
            log = bytes(process.readAll()).decode(errors="replace")
            QMessageBox.warning(self, "AI setup failed", log[-550:] or process.errorString())
        else:
            message = "Select AI restoration under Recording and cleanup."
            if package == "vhs2hd":
                message = "Choose VHS2HD under AI upscaler with detail boost enabled."
                if b70.HOST:
                    message += " Run the SSH worker installer again before using it remotely."
            QMessageBox.information(self, "AI installed", message)
        dlg.deleteLater()

    def check_updates(self):
        class UpdateSignals(QObject):
            checked = Signal(object, str)
            progress = Signal(int, int)
            downloaded = Signal(str, str)

        dlg = QDialog(self)
        dlg.setWindowTitle("Tapehouse updates")
        dlg.setFixedWidth(480)
        ui = box(False, 14, 24)
        dlg.setLayout(ui)
        heading = label(f"Checking for updates (current v{eng.VERSION})…", "heading", True)
        ui.addWidget(heading)
        detail = label(f"Source: {updater.REPO} · Ed25519 signature verification", "hint", True)
        ui.addWidget(detail)
        notes = QTextEdit()
        notes.setReadOnly(True)
        notes.setFixedHeight(140)
        notes.hide()
        ui.addWidget(notes)
        bar = QProgressBar()
        bar.setRange(0, 0)
        ui.addWidget(bar)
        install_btn = button("Install update", lambda: None, "check", "main")
        install_btn.hide()
        close_btn = button("Close", dlg.reject)
        ui.addLayout(row(None, close_btn, install_btn))

        signals = UpdateSignals(dlg)
        state = {"info": None, "stop": threading.Event(), "downloading": False}

        def on_checked(info, error):
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.hide()
            if error:
                heading.setText("Update check failed")
                detail.setText(error)
                return
            if info is None:
                heading.setText(f"Tapehouse v{eng.VERSION} is up to date")
                detail.setText(f"Verified against {updater.REPO}.")
                return
            state["info"] = info
            size_mb = info.expected_size / (1024 * 1024)
            heading.setText(f"Tapehouse {info.tag} is available")
            detail.setText(
                f"Current v{eng.VERSION} → v{info.version} ({size_mb:.1f} MB) · "
                f"Verified signature from {updater.REPO}"
            )
            if info.notes:
                notes.setPlainText(info.notes)
                notes.show()
            install_btn.show()

        def on_progress(done, total):
            if total > 0:
                bar.setRange(0, 100)
                bar.setValue(min(100, int(done * 100 / total)))
                detail.setText(
                    f"Downloading update… {done / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB"
                )

        def on_downloaded(path, error):
            state["downloading"] = False
            if error:
                bar.hide()
                close_btn.setEnabled(True)
                install_btn.setEnabled(True)
                heading.setText("Update blocked")
                detail.setText(error)
                return
            try:
                updater.launch_installer(path, state["info"].expected_sha256)
            except (OSError, updater.UpdateError) as exc:
                bar.hide()
                close_btn.setEnabled(True)
                install_btn.setEnabled(True)
                heading.setText("Could not launch installer")
                detail.setText(str(exc))
                return
            dlg.accept()
            QTimer.singleShot(0, self.close)

        def start_download():
            if self.input_mode or self.mode:
                QMessageBox.information(
                    dlg,
                    "Tapehouse busy",
                    "Stop recording, restoration, or disc creation before installing an update.",
                )
                return
            info = state["info"]
            if info is None or state["downloading"]:
                return
            state["downloading"] = True
            install_btn.setEnabled(False)
            close_btn.setText("Cancel")
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.show()
            detail.setText("Starting verified download…")

            def worker():
                try:
                    path = updater.download_and_verify(
                        info,
                        progress=lambda d, t: signals.progress.emit(d, t),
                        stop=state["stop"],
                    )
                except InterruptedError:
                    try:
                        signals.downloaded.emit("", "Update cancelled.")
                    except RuntimeError:
                        return
                except (OSError, updater.UpdateError) as exc:
                    try:
                        signals.downloaded.emit("", str(exc))
                    except RuntimeError:
                        return
                else:
                    try:
                        signals.downloaded.emit(str(path), "")
                    except RuntimeError:
                        return

            threading.Thread(target=worker, daemon=True).start()

        install_btn.clicked.disconnect()
        install_btn.clicked.connect(start_download)
        signals.checked.connect(on_checked)
        signals.progress.connect(on_progress)
        signals.downloaded.connect(on_downloaded)

        def check_worker():
            try:
                info = updater.check_for_update()
            except updater.UpdateError as exc:
                try:
                    signals.checked.emit(None, str(exc))
                except RuntimeError:
                    return
            else:
                try:
                    signals.checked.emit(info, "")
                except RuntimeError:
                    return

        dlg.rejected.connect(state["stop"].set)
        threading.Thread(target=check_worker, daemon=True).start()
        dlg.exec()
        dlg.deleteLater()

    def size_summary(self):
        rate = eng.mbps(self.fmt.currentText(), self.quality)
        backend = "CPU capture  ·  SSH cleanup" if self.use_vm else eng.ENCODERS[self.encoder]
        self.status.setText(
            f"{backend}   ·   {self.quality}   ·   About {rate * 0.45 + 0.35:.1f} GB/hour   ·   "
            f"{self.cleanup_settings['restoration']}   ·   Tape hiss reduction {self.cleanup_settings['hiss'].lower()}"
        )

    def options(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Recording and cleanup")
        dlg.setFixedWidth(620)
        ui = box(False, 14, 24)
        dlg.setLayout(ui)
        quality = combo(eng.SIZES)
        quality.setCurrentText(self.quality)
        field(ui, "Original recording", quality)
        estimate = label("", "hint", True)

        def update():
            rate = eng.mbps(self.fmt.currentText(), quality.currentText())
            estimate.setText(
                f"About {rate * 0.45 + 0.35:.1f} GB/hour including FLAC audio. The separate viewing copy uses H.264 and AAC."
            )

        quality.currentTextChanged.connect(update)
        update()
        ui.addWidget(estimate)
        times = [120, 180, 300, 600, 0]
        end = combo(["2 minutes", "3 minutes", "5 minutes", "10 minutes", "Never • manual stop"])
        end.setCurrentIndex(times.index(self.timeout))
        field(ui, "Stop after continuous blue screen", end)
        ui.addWidget(divider())
        settings = restoration_fields(ui, self.cleanup_settings, self.use_vm)
        ui.addLayout(
            row(None, button("Cancel", dlg.reject), button("Save options", dlg.accept, "check", "main"))
        )
        if dlg.exec():
            self.timeout = times[end.currentIndex()]
            self.quality = quality.currentText()
            self.cleanup_settings = settings()
            self.prefs.setValue("quality", self.quality)
            for k in ("restoration", "strength", "denoiser", "detail_boost", "upscaler", "hiss", "edge"):
                self.prefs.setValue(k, self.cleanup_settings[k])
            self.prefs.setValue("timeout", self.timeout)
            self.prefs.setValue("auto_levels", "yes" if self.cleanup_settings["auto_levels"] else "no")
            self.prefs.setValue("aspect", "yes" if self.cleanup_settings["correct_aspect"] else "no")
            self.break_summary()
            self.size_summary()

    def update_storage(self):
        try:
            parent = next(p for p in [self.root, *self.root.parents] if p.exists())
            size = shutil.disk_usage(parent).free / 1e9
            self.storage.setText(f"{size:,.0f} GB free")
        except (OSError, StopIteration):
            self.storage.setText("Check storage")
        self.storage.setToolTip(f"Recording folder\n{self.root}")

    def storage_dialog(self):
        dest = QFileDialog.getExistingDirectory(
            self, "Choose recording and library folder", str(self.root)
        )
        if dest:
            self.root = Path(dest)
            self.prefs.setValue("folder", dest)
            self.update_storage()
            self.refresh_library()
            self.status.setText(f"Recording folder   ·   {dest}")

    def config(self):
        cfg = eng.Settings(
            self.video.currentText(),
            self.audio.currentText(),
            self.fmt.currentText(),
            self.name.text().strip(),
            self.notes,
            self.auto.isChecked(),
            self.timeout,
            quality=self.quality,
            use_vm=self.use_vm,
            input_type=self.input_type,
            encoder=self.encoder,
            **self.cleanup_settings,
        )
        if cfg.video == eng.DEMO:
            cfg.audio = "Generated tone"
            cfg.mode = "360p  ·  30 fps"
            cfg.stop_after = 6
        else:
            self.save_input("format", cfg.mode)
            if not self.prefs.contains(self.device_key("audio")):
                self.save_input("audio", cfg.audio)
        return cfg

    def library_page(self):
        layout = self.page()
        catalog, ui = panel()
        ui.addLayout(
            row(
                glyph("library", CORAL),
                label("Tape library", "heading"),
                None,
                button("", self.refresh_library, "refresh", "plain"),
            )
        )
        self.list = QListWidget()
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.currentRowChanged.connect(self.select)
        ui.addWidget(self.list)
        ui.addWidget(button("Import recording", self.import_recording, "plus"))
        ui.addWidget(button("Open library folder", self.open_root, "folder"))
        layout.addWidget(catalog, 4)
        detail, ui = panel(22, 13)
        self.title = label("", "heading", True)
        self.info = label("", "hint", True)
        self.summary = label("", "", True)
        self.edit = button("Edit details", self.edit_selected, "edit", "plain")
        self.delete = button("Delete", self.delete_selected, "trash", "plain")
        ui.addLayout(row((self.title, 1), self.edit, self.delete))
        ui.addWidget(self.info)
        ui.addWidget(self.summary)
        self.resume_panel = QFrame()
        self.resume_panel.setObjectName("resumePanel")
        r_layout = box(True, 12, 14)
        r_text = box(False, 3)
        self.resume_title = label("", "subhead")
        self.resume_info = label("", "hint", True)
        r_text.addWidget(self.resume_title)
        r_text.addWidget(self.resume_info)
        r_layout.addLayout(r_text, 1)
        self.resume_btn = button("Resume", self.resume_job, "play", "main")
        self.discard_btn = button("Discard", self.discard_resumable, "trash", "plain")
        r_layout.addWidget(self.resume_btn)
        r_layout.addWidget(self.discard_btn)
        self.resume_panel.setLayout(r_layout)
        self.resume_panel.hide()
        ui.addWidget(self.resume_panel)
        ui.addWidget(divider())
        ui.addWidget(label("Original recording", "subhead"))
        self.original = button(
            "Play original", lambda: open_path(self.selected() / "Original.mkv"), "play"
        )
        self.directory = button("Show files", lambda: open_path(self.selected()), "folder")
        ui.addLayout(row(self.original, self.directory, None))
        self.clip_heading = label("Cleaned clips", "subhead")
        self.regen_clip = button("Regenerate selected", self.regenerate_selected_clip, "refresh")
        self.regen_clip.setToolTip(
            "Restore or regenerate all checked clips in one resumable batch from Original.mkv"
        )
        self.compare = button("Compare", self.compare_clip, "compare")
        self.compare.setToolTip("Play the selected clip beside the original and switch audio")
        ui.addLayout(
            row(
                self.clip_heading,
                button("All", lambda: self.set_library_checks(True), style="plain"),
                button("None", lambda: self.set_library_checks(False), style="plain"),
                None,
                self.regen_clip,
                self.compare,
                gap=6,
            )
        )
        self.clips = QListWidget()
        self.clips.itemDoubleClicked.connect(lambda _: self.play_clip())
        self.clips.itemChanged.connect(self.library_clip_checked)
        self.clips.currentRowChanged.connect(self.remember_clip)
        ui.addWidget(self.clips)
        self.play = button("Play clip", self.play_clip, "play")
        self.reclean = button("Regenerate all", self.clean_again, "refresh")
        self.to_disc = button("Create disc", self.open_selected_disc, "disc", "main")
        ui.addLayout(row(self.play, self.reclean, None, self.to_disc))
        layout.addWidget(detail, 7)

    def import_recording(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Import a recording into the library", "",
            "Recordings (*.mkv *.mp4 *.avi *.mov *.mpg *.mpeg *.ts *.m2ts *.m4v *.vob *.webm);;All files (*)"
        )
        if filename:
            self.start_job("import", lambda stop, emit: eng.import_recording(
                Path(filename), self.root, self.cleanup_settings, stop, emit
            ))

    def open_root(self):
        self.root.mkdir(parents=True, exist_ok=True)
        open_path(self.root)

    def refresh_library(self):
        current = self.latest or self.selected() or Path(self.prefs.value("library/tape", ""))
        prev_disc = self.latest or self.disc_tape.currentData() or Path(self.prefs.value("disc/tape", ""))
        self.latest = None
        with QSignalBlocker(self.list), QSignalBlocker(self.disc_tape):
            self._populate_tapes(current)
            saved = self.prefs.value(self.disc_order_key(), [], type=list)
            available = {p.name: p for p in self.disc_data}
            self.disc_order = list(dict.fromkeys(available[name] for name in saved if name in available))
            self.missing_tapes = len(saved) - len(self.disc_order)
            self.select()
            if self.disc_order and prev_disc not in self.disc_order:
                prev_disc = self.disc_order[0]
            self.choose_disc_tape(prev_disc)
        self.populate_disc_clips()

    def choose_disc_tape(self, tape):
        for i in range(self.disc_tape.count()):
            if self.disc_tape.itemData(i) == tape:
                self.disc_tape.setCurrentIndex(i)
                break

    def open_selected_disc(self):
        tape = self.selected()
        if len(self.disc_order) > 1 and tape not in self.disc_order:
            self.set_disc_order([*self.disc_order, tape], tape)
        else:
            self.choose_disc_tape(tape)
        self.switch(2)

    def _populate_tapes(self, current):
        self.list.clear()
        self.tapes = []
        self.disc_tape.clear()
        self.disc_data.clear()
        for p in sorted(self.root.glob("*/tape.json"), reverse=True):
            try:
                d = eng.load(p.parent)
                status_text = d["status"]
                found = eng.find_resumable_job(p.parent)
                if p.parent in self.queue:
                    status_text = "Queue paused" if self.queue.held else "Queued for restoration"
                elif found:
                    summary = eng.job_summary(found[1])
                    tag = "Failed" if summary["state"] == "failed" else "Paused"
                    status_text = f"{tag} · {summary['percent']:.0%}"
                elif d.get("cleaned"):
                    status_text = eng.tape_restoration_summary(d, compact=True)
                text = d["title"] + "\n" + d["created"][:16].replace("T", " ") + "  ·  " + status_text
            except (OSError, ValueError, KeyError):
                continue
            self.tapes.append(p.parent)
            self.list.addItem(text)
            if d.get("cleaned") or self.has_original_scenes(p.parent, d):
                self.disc_data[p.parent] = d
                self.disc_tape.addItem(f"{d['title']}   ·   {d['created'][:10]}", p.parent)
        self.list.setCurrentRow(self.tapes.index(current) if current in self.tapes else 0)

    @staticmethod
    def has_original_scenes(folder, data):
        return bool(
            data.get("status") != "Incomplete"
            and eng.scene_ranges(data)
            and (folder / "Original.mkv").is_file()
        )

    def _clip_item(self, d, index, checked, *, original=False):
        a, b = eng.scene_ranges(d)[index]
        if original:
            rel = "Original.mkv"
            badge, tip, kind = "Original", "Recorded video and audio without restoration", "unrestored"
        else:
            rel = d["cleaned"][index]
            info = eng.clip_restoration_info(d, rel)
            badge, tip, kind = eng.clip_status_badge(info)
        item = QListWidgetItem(
            f"Clip {index + 1:02}    {eng.timestamp(a)} – {eng.timestamp(b)}    ·    {badge}"
        )
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
        item.setData(Qt.UserRole, index)
        item.setToolTip(f"{tip}\nFile: {rel}")
        color = {
            "restored": "#85d9ba",
            "legacy": "#f0be73",
            "unrestored": "#a5acb5",
            "missing": "#a5acb5",
        }[kind]
        item.setForeground(QColor(color))
        return item

    def _checked_set(self, tape, data, count):
        # A full-tape render can replace several scenes. Never transfer checks
        # to different footage just because the new clips have the same indices.
        identity = (tape, data.get("created"), eng.scene_ranges(data)[:count])
        key = "clips/" + hashlib.sha256(repr(identity).encode()).hexdigest()
        self.clip_keys[tape] = key
        bits = self.prefs.value(key + "/checks", "")
        if len(bits) != count or set(bits) - {"0", "1"}:
            bits = "1" * count
        self.clip_checks[tape] = {i for i, bit in enumerate(bits) if bit == "1"}
        return self.clip_checks[tape]

    def remember_checks(self, tape, count):
        bits = "".join("1" if i in self.clip_checks[tape] else "0" for i in range(count))
        self.prefs.setValue(self.clip_keys[tape] + "/checks", bits)

    def remember_clip(self, row):
        if row >= 0 and not self._syncing_clips:
            self.prefs.setValue(self.clip_keys[self.selected()] + "/row", row)

    def _update_disc_button(self, tape, count):
        if not tape or not count:
            self.to_disc.setText("Create disc")
            self.to_disc.setEnabled(False)
            self.regen_clip.setText("Regenerate selected")
            self.regen_clip.setEnabled(False)
            return
        checked = len(self.clip_checks[tape])
        self.to_disc.setEnabled(checked > 0)
        action = "Add to disc" if len(self.disc_order) > 1 and tape not in self.disc_order else "Create disc"
        self.to_disc.setText(f"{action} ({checked})" if 0 < checked < count else action)
        regenerate = self.can_regenerate and checked > 0
        self.regen_clip.setEnabled(regenerate)
        self.regen_clip.setText(f"Regenerate ({checked})" if regenerate else "Regenerate selected")

    def set_library_checks(self, state):
        p = self.selected()
        if not p:
            return
        self._set_all_checks(p, self.clips.count(), state)

    def _set_all_checks(self, tape, count, state):
        if not count:
            return
        self.clip_checks[tape] = set(range(count)) if state else set()
        self.remember_checks(tape, count)
        for widget, folder in ((self.clips, self.selected()), (self.disc_clips, self.disc_tape.currentData())):
            if folder == tape:
                with QSignalBlocker(widget):
                    for i in range(widget.count()):
                        widget.item(i).setCheckState(Qt.Checked if state else Qt.Unchecked)
        if self.selected() == tape:
            self._update_disc_button(tape, count)
        if tape in self.disc_order:
            self.estimate_disc()

    def library_clip_checked(self, item):
        if self._syncing_clips:
            return
        p = self.selected()
        if not p:
            return
        idx = item.data(Qt.UserRole)
        if idx is None:
            return
        chosen = self.clip_checks[p]
        if item.checkState() == Qt.Checked:
            chosen.add(int(idx))
        else:
            chosen.discard(int(idx))
        self.remember_checks(p, self.clips.count())
        self._update_disc_button(p, self.clips.count())
        if self.disc_tape.currentData() == p:
            if int(idx) >= self.disc_clips.count():
                self.populate_disc_clips()
                return
            with QSignalBlocker(self.disc_clips):
                self.disc_clips.item(int(idx)).setCheckState(item.checkState())
        if p in self.disc_order:
            self.estimate_disc()

    def selected(self):
        idx = self.list.currentRow()
        if idx >= 0 and idx < len(self.tapes):
            return self.tapes[idx]
        return None

    def select(self):
        p = self.selected()
        self._syncing_clips = True
        self.clips.clear()
        self._syncing_clips = False
        d = eng.load(p) if p else {}
        original = p and (p / "Original.mkv").is_file()
        for w in (self.original, self.reclean):
            w.setEnabled(bool(original))
        for w in (self.directory, self.edit, self.delete):
            w.setEnabled(bool(p))
        ready = bool(d.get("cleaned"))
        original_only = bool(p and not ready and self.has_original_scenes(p, d))
        self.clip_heading.setText("Original scenes" if original_only else "Cleaned clips")
        self.reclean.setText("Regenerate all" if ready else "Restore tape")
        self.can_regenerate = bool(original and ready and d.get("cleaned_ranges"))
        if p in self.queue:
            self.delete.setEnabled(False)
            self.delete.setToolTip("Remove this tape from the restoration queue before deleting it.")
        else:
            self.delete.setToolTip("")
        self.reclean.setToolTip(
            "Regenerate restored clips from Original.mkv. Existing files stay in the tape folder."
        )
        self.play.setEnabled(ready)
        self.compare.setEnabled(self.can_regenerate)
        if not p:
            self.title.setText("No tapes yet")
            self.info.setText("Record a tape, import an existing recording or try the demo.")
            self.summary.clear()
            self._update_disc_button(None, 0)
            return
        self.prefs.setValue("library/tape", str(p))
        self.title.setText(d["title"])
        size = (p / "Original.mkv").stat().st_size / 1e9 if original else 0
        rest_summary = eng.tape_restoration_summary(d)
        self.info.setText(
            f"{eng.timestamp(d.get('duration', 0))}   ·   {d['mode']}   ·   {size:.2f} GB original\n"
            f"{d['video']}   ·   {d.get('capture_codec', 'FFV1')}   ·   {rest_summary}"
        )
        notes = d["notes"][:250]
        self.summary.setText("\n".join(d.get("warnings", []) + ([notes] if notes else [])))
        found = eng.find_resumable_job(p)
        if found:
            info = eng.job_summary(found[1])
            state_label = {
                "failed": "Restoration stopped",
                "running": "Interrupted restoration",
            }.get(info["state"], "Paused restoration")
            self.resume_title.setText(f"{state_label}  ·  {info['percent']:.0%}")
            detail = (
                f"Clip {info['clip_index']} of {info['clip_count']}   ·   "
                f"{info['restoration']} ({info['strength']})   ·   "
                f"{info['done_frames']:,} / {info['total_frames']:,} frames saved"
            )
            if info["error"]:
                detail += f"\n{info['error'][:180]}"
            self.resume_info.setText(detail)
            self.resume_panel.show()
        else:
            self.resume_panel.hide()
        ranges = eng.scene_ranges(d)
        count = len(ranges) if original_only else min(len(d.get("cleaned") or []), len(ranges))
        checked = self._checked_set(p, d, count)
        self._syncing_clips = True
        try:
            for i in range(count):
                self.clips.addItem(self._clip_item(d, i, i in checked, original=original_only))
        finally:
            self._syncing_clips = False
        row_index = self.prefs.value(self.clip_keys[p] + "/row", 0, type=int)
        self.clips.setCurrentRow(row_index if 0 <= row_index < count else 0)
        self._update_disc_button(p, count)
        if (ready or original_only) and (len(self.disc_order) < 2 or p in self.disc_order):
            self.choose_disc_tape(p)

    def play_clip(self):
        p = self.selected()
        if p and self.play.isEnabled() and self.clips.currentRow() >= 0:
            target = (p / eng.load(p)["cleaned"][self.clips.currentRow()]).resolve()
            if target.suffix == ".mp4" and target.is_relative_to(p.resolve()):
                open_path(target)

    def show_comparison(self, pair):
        dialog = Comparison(self, pair)
        try:
            dialog.select_audio(int(self.prefs.value("compare/cleaned", True, type=bool)))
            dialog.exec()
        finally:
            self.prefs.setValue("compare/cleaned", bool(dialog.track))
            dialog.shutdown()
            dialog.deleteLater()

    def compare_clip(self):
        p = self.selected()
        index = self.clips.currentRow()
        if p and index >= 0:
            try:
                self.show_comparison(Pair.clip(p, index))
            except (OSError, ValueError, IndexError, KeyError, subprocess.SubprocessError) as exc:
                QMessageBox.warning(self, "Compare recordings", f"Cannot open this clip. {exc}")

    def edit_selected(self):
        p = self.selected()
        d = eng.load(p)
        change = details(self, d["title"], d["notes"])
        if change:
            title, notes = change
            d.update(title=title or d["title"], notes=notes)
            eng.save(p, d)
            self.refresh_library()

    def delete_selected(self):
        if self.mode or self.selected() in self.queue:
            return
        p = self.selected()
        if not p:
            return
        try:
            d = eng.load(p)
        except (OSError, ValueError):
            d = {"title": p.name}
        total_gb = eng.folder_size(p) / 1e9
        artifacts = eng.cleaned_artifacts(p)
        cleaned_gb = (
            sum(eng.folder_size(a) if a.is_dir() else a.stat().st_size for a in artifacts) / 1e9
        )
        dlg = QDialog(self)
        dlg.setFixedWidth(500)
        dlg.setWindowTitle("Delete tape")
        ui = box(False, 14, 24)
        dlg.setLayout(ui)
        ui.addWidget(label(d.get("title", p.name), "heading", True))
        ui.addWidget(label(str(p), "hint", True))
        details_text = f"Entire tape folder: {total_gb:.2f} GB"
        if artifacts:
            details_text += f"\nCleaned clips and previews: {cleaned_gb:.2f} GB (Original.mkv is kept)"
        ui.addWidget(label(details_text, "", True))
        permanent = QCheckBox("Permanently delete instead of moving to Recycle Bin")
        ui.addWidget(permanent)
        clean_btn = button("Delete cleaned clips", lambda: dlg.done(2), "trash")
        clean_btn.setEnabled(bool(artifacts))
        ui.addLayout(
            row(
                None,
                button("Cancel", dlg.reject),
                clean_btn,
                button("Delete entire tape", lambda: dlg.done(1), "trash"),
            )
        )
        action = dlg.exec()
        if not action:
            return
        try:
            if action == 2:
                freed = eng.delete_cleaned(p)
                self.latest = p
                self.status.setText(
                    f"Deleted cleaned clips ({freed / 1e9:.2f} GB freed). Original.mkv kept."
                )
            else:
                eng.delete_tape(self.root, p, permanent=permanent.isChecked())
                self.status.setText(
                    f"Deleted {d.get('title', p.name)}"
                    + (" permanently." if permanent.isChecked() else " (moved to Recycle Bin).")
                )
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Delete tape", str(exc))
            return
        self.update_storage()
        self.refresh_library()

    def regenerate_selected_clip(self):
        p = self.selected()
        if not p:
            return
        checked = sorted(self.clip_checks[p])
        if not checked:
            return
        idx = self.clips.currentRow()
        self.clean_again(clip_index=idx if idx >= 0 else None, clip_indices=checked)

    def clean_again(self, clip_index=None, clip_indices=None):
        p = self.selected()
        if not p:
            return
        if p in self.queue:
            self.show_queue()
            return
        d = eng.load(p)
        dlg = QDialog(self)
        dlg.setFixedWidth(620)
        dlg.setWindowTitle("Regenerate clips from original")
        ui = box(False, 14, 24)
        dlg.setLayout(ui)
        key = self.clip_keys[p] + "/restore/"
        previous = self.prefs.value(key + "options", {})
        settings = restoration_fields(ui, {**self.cleanup_settings, **d, **previous}, self.use_vm)
        ui.addWidget(
            label(
                "Original.mkv is never modified; old cleaned versions stay in the folder until deleted.",
                "hint",
                True,
            )
        )
        ui.addWidget(divider())
        when = QTimeEdit()
        when.setDisplayFormat("HH:mm:ss")
        zero = QTime(0, 0, 0)
        when.setMaximumTime(zero.addSecs(min(86399, max(0, int(d.get("duration", 0)) - 1))))
        cleaned_ranges = d.get("cleaned_ranges") or []
        sel = sorted({int(i) for i in (clip_indices or []) if 0 <= int(i) < len(cleaned_ranges)})
        if sel:
            when.setTime(zero.addSecs(int(cleaned_ranges[sel[0]][0])))
        elif clip_index is not None and 0 <= clip_index < len(cleaned_ranges):
            when.setTime(zero.addSecs(int(cleaned_ranges[clip_index][0])))
        elif d.get("clips"):
            when.setTime(zero.addSecs(int(d["clips"][0][0])))
        if not sel and clip_index is None:
            when.setTime(zero.addSecs(self.prefs.value(key + "start", zero.secsTo(when.time()), type=int)))
        ui.addWidget(label("Preview start", "caption"))
        ui.addLayout(row((when, 1), button("Preview 10 seconds", lambda: dlg.done(2), "play")))
        modes = []
        if len(sel) > 1:
            names = ", ".join(f"{i + 1:02}" for i in sel[:6]) + (", …" if len(sel) > 6 else "")
            modes.append(
                (
                    f"Selected clips ({len(sel)}): Clip {names}",
                    ("selected", sel),
                )
            )
        elif len(sel) == 1:
            a, b = cleaned_ranges[sel[0]]
            modes.append(
                (
                    f"Clip {sel[0] + 1:02} only  ({eng.timestamp(a)} – {eng.timestamp(b)})",
                    ("clip", sel[0]),
                )
            )
        if clip_index is not None and 0 <= clip_index < len(cleaned_ranges) and [clip_index] != sel:
            a, b = cleaned_ranges[clip_index]
            modes.append(
                (
                    f"Clip {clip_index + 1:02} only  ({eng.timestamp(a)} – {eng.timestamp(b)})",
                    ("clip", clip_index),
                )
            )
        has_scenes = bool(d.get("clips")) and d.get("clips") != [[0, d.get("duration")]]
        if has_scenes:
            modes.append(("All detected scenes", ("scenes", None)))
        modes.append(("Full tape (one clip)", ("full", None)))
        ranges = combo([m[0] for m in modes])
        if not sel and clip_index is None and self.prefs.value(key + "range") == "full":
            ranges.setCurrentIndex(len(modes) - 1)
        ranges.setEnabled(len(modes) > 1)
        field(ui, "What to regenerate", ranges)
        ui.addLayout(
            row(None, button("Cancel", dlg.reject), button("Regenerate", dlg.accept, "refresh", "main"))
        )
        action = dlg.exec()
        if not action:
            return
        opts = settings()
        kind, target_sel = modes[ranges.currentIndex()][1]
        self.prefs.setValue(key + "options", opts)
        if not sel and clip_index is None:
            self.prefs.setValue(key + "start", zero.secsTo(when.time()))
            self.prefs.setValue(key + "range", kind)
        full = kind == "full"
        sample = zero.secsTo(when.time()) if action == 2 else None
        if sample is None and eng.find_resumable_job(p):
            choice = QMessageBox(self)
            choice.setWindowTitle("Paused restoration found")
            choice.setText("This tape already has saved restoration progress.")
            choice.setInformativeText(
                "Resume it instead, or discard the saved progress and start over?"
            )
            resume_b = choice.addButton("Resume saved", QMessageBox.AcceptRole)
            fresh_b = choice.addButton("Discard & start over", QMessageBox.DestructiveRole)
            choice.addButton("Cancel", QMessageBox.RejectRole)
            choice.exec()
            if choice.clickedButton() == resume_b:
                self.resume_job()
                return
            if choice.clickedButton() != fresh_b:
                return
        self.latest = p
        self.is_sample = sample is not None
        self.active_job_folder = None if self.is_sample else p
        self.start_job(
            "cleanup",
            lambda stop, emit: processing.restore(
                p,
                stop,
                emit,
                full=full,
                settings=opts,
                use_vm=self.use_vm,
                encoder=self.encoder,
                sample=sample,
                clip_index=target_sel if sample is None and kind == "clip" else None,
                clip_indices=target_sel if sample is None and kind == "selected" else None,
                pause=self.pause_event,
            ),
        )

    def resume_job(self):
        if self.mode:
            return
        p = self.selected()
        if not p or not eng.find_resumable_job(p):
            return
        if p in self.queue:
            self.queue.add(p, self.use_vm, first=True)
            self.queue.hold(False)
            self.start_next()
            return
        self.latest = p
        self.is_sample = False
        self.active_job_folder = p
        self.start_job(
            "cleanup",
            lambda stop, emit: processing.restore(
                p, stop, emit, pause=self.pause_event, resume=True, use_vm=self.use_vm, encoder=self.encoder
            ),
        )

    def discard_resumable(self):
        if self.mode:
            return
        p = self.selected()
        if not p:
            return
        found = eng.find_resumable_job(p)
        if not found:
            return
        info = eng.job_summary(found[1])
        reply = QMessageBox.question(
            self,
            "Discard saved progress",
            f"Delete the saved restoration checkpoint ({info['percent']:.0%}, {info['done_frames']:,} frames)?\n"
            "Original.mkv and any finished clips in the library will not be affected.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        if p in self.queue:
            self.queue.remove(p)
            self.controls()
        eng.discard_job(p, info["job_id"])
        self.update_storage()
        self.refresh_library()
        self.status.setText("Discarded paused restoration progress.")

    def disc_page(self):
        layout = self.page()
        setup, ui = panel(20, 8)
        ui.addLayout(row(glyph("disc", CORAL, 22), label("Create a Blu-ray", "heading"), None))
        self.disc_order = []
        self.missing_tapes = 0
        self.disc_data = {}
        self.disc_tape = combo([])
        self.kind = combo([])
        self.kind.addItem("Archive  ·  Original + cleaned clips", "archive")
        self.kind.addItem("Blu-ray Video  ·  Restored clips", "video")
        self.kind.addItem("Two Blu-ray discs  ·  Originals + Restored", "both")
        self.kind.addItem("Blu-ray Video  ·  Originals only", "originals")
        self.kind.setCurrentIndex(max(0, self.kind.findData(self.prefs.value("disc/mode", "archive"))))
        self.capacity = combo(["25 GB", "50 GB", "100 GB  ·  BDXL"])
        self.restore_capacity()
        self.dest = QLineEdit()
        self.dest.setReadOnly(True)
        self.dest.setPlaceholderText("Choose a folder for the ISO files")
        destination = self.prefs.value("disc/destination", "")
        if destination and Path(destination).is_dir():
            self.dest.setText(destination)
        self.tape_label = field(ui, "Tape", self.disc_tape)
        formats = box(True)
        field(formats, "Disc type", self.kind, 3)
        field(formats, "Disc capacity", self.capacity, 1)
        self.capacity.setMinimumWidth(140)
        ui.addLayout(formats)
        self.original_1080p = QCheckBox("1080p originals")
        self.restored_1080p = QCheckBox("1080p restored clips")
        for option, key in (
            (self.original_1080p, "disc/original_1080p"),
            (self.restored_1080p, "disc/restored_1080p"),
        ):
            option.setChecked(self.prefs.value(key, discs.DEFAULT_1080P, type=bool))
            option.setToolTip(
                "1080p at 59.94 or 50 fps exceeds standard Blu-ray Video. Uncheck for 720p."
            )
            option.toggled.connect(lambda enabled, key=key: self.prefs.setValue(key, enabled))
            option.toggled.connect(self.estimate_disc)
            ui.addWidget(option)
        self.disc_clip_heading = label("Clips to include", "caption")
        self.disc_clip_summary = label("", "hint")
        ui.addLayout(
            row(
                self.disc_clip_heading,
                self.disc_clip_summary,
                None,
                button("All", lambda: self.set_disc_checks(True), style="plain"),
                button("None", lambda: self.set_disc_checks(False), style="plain"),
                gap=6,
            )
        )
        self.disc_clips = QListWidget()
        self.disc_clips.setObjectName("compactList")
        self.disc_clips.setMinimumHeight(106)
        self.disc_clips.setMaximumHeight(156)
        self.disc_clips.itemChanged.connect(self.disc_clip_checked)
        ui.addWidget(self.disc_clips)
        self.menu_button = button("Menu && preview", self.edit_disc_menu, "play")
        ui.addWidget(self.menu_button)
        ui.addLayout(row((self.dest, 1), button("Browse", self.browse, "folder")))
        self.estimate = label("", "hint", True)
        ui.addWidget(self.estimate)
        ui.addStretch()
        self.create = button("Create disc image", self.make_disc, "disc", "main")
        ui.addWidget(self.create)
        self.disc_tape.currentIndexChanged.connect(self.populate_disc_clips)
        self.kind.currentIndexChanged.connect(self.change_disc_mode)
        self.capacity.currentIndexChanged.connect(self.change_capacity)
        self.dest.textChanged.connect(self.change_destination)
        layout.addWidget(setup, 6)
        guide, ui = panel(22, 12)
        self.add_tapes = button("Add tapes…", self.pick_disc_tapes, style="track")
        ui.addLayout(row(label("Tapes on this disc", "heading"), None, self.add_tapes))
        space = box(False, 6)
        self.space_left = label("", "subhead")
        self.space_used = label("", "hint")
        space.addLayout(row(self.space_left, None, self.space_used))
        self.space_bar = QProgressBar()
        self.space_bar.setObjectName("discSpace")
        self.space_bar.setRange(0, 1000)
        self.space_bar.setTextVisible(False)
        self.space_bar.setAccessibleName("Estimated Blu-ray space used")
        self.space_bar.setToolTip(
            "Estimated usage includes reserved space for disc structures and, for video, "
            "audio and encoding overhead. The final ISO size can vary."
        )
        space.addWidget(self.space_bar)
        self.space_note = label("", "hint", True)
        space.addWidget(self.space_note)
        ui.addLayout(space)
        self.disc_list = QListWidget()
        self.disc_list.setAccessibleName("Tapes in playback order")
        self.disc_list.setObjectName("compactList")
        self.disc_list.setMinimumHeight(142)
        self.add_tapes.setEnabled(False)
        self.disc_list.currentRowChanged.connect(self.focus_disc_tape)
        ui.addWidget(self.disc_list, 1)
        self.tape_up = button("Move up", lambda: self.move_disc_tape(-1), style="plain")
        self.tape_down = button("Move down", lambda: self.move_disc_tape(1), style="plain")
        self.tape_remove = button("Remove", self.remove_disc_tape, style="plain")
        self.tape_remove.setToolTip("Remove this tape from the disc. Library files stay unchanged.")
        ui.addLayout(row(self.tape_up, self.tape_down, None, self.tape_remove, gap=6))
        self.order_hint = label("", "hint", True)
        ui.addWidget(self.order_hint)
        ui.addWidget(divider())
        self.check_writer = button("Refresh", self.refresh_writer, "refresh", "plain")
        ui.addLayout(row(label("Disc burner", "heading"), None, self.check_writer))
        self.writer_info = label("", "hint", True)
        self.writer_info.setMinimumHeight(64)
        ui.addWidget(self.writer_info)
        ui.addWidget(divider())
        ui.addWidget(label(
            "Try a rewritable BD-RE in your player first. Open the ISO in Windows Disc Image Burner, "
            "choose your drive and enable verification. Keep a separate backup.",
            "hint", True,
        ))
        self.burn_originals = button(
            "Burn Originals.iso", lambda: self.burn_specific("Originals.iso"), "disc"
        )
        self.restored_iso = "Restored.iso"
        self.burn_restored = button(
            "Burn Restored.iso", lambda: self.burn_specific(self.restored_iso), "disc"
        )
        self.burn_originals.hide()
        self.burn_restored.hide()
        ui.addLayout(row((self.burn_originals, 1), (self.burn_restored, 1), gap=10))
        self.burn_button = button("Open ISO in Windows burner", self.choose_iso, "disc")
        ui.addWidget(self.burn_button)
        layout.addWidget(guide, 5)
        self.estimate_disc()

    def refresh_writer(self):
        if not self.check_writer.isEnabled():
            return
        self.check_writer.setEnabled(False)
        self.burn_button.setEnabled(False)
        self.writer_info.setText("Checking Windows recording access…")
        signal = self.events.drive
        threading.Thread(target=lambda: signal.emit(discs.writer_status()), daemon=True).start()

    def drive_result(self, text):
        self.writer_info.setText(text)
        self.burn_button.setEnabled(True)
        self.check_writer.setEnabled(True)

    def browse(self):
        path = QFileDialog.getExistingDirectory(self, "Save disc images in", str(self.root))
        if path:
            self.dest.setText(path)

    def change_destination(self, path):
        self.prefs.setValue("disc/destination", path)
        self.estimate_disc()

    def change_disc_mode(self):
        self.prefs.setValue("disc/mode", self.disc_mode())
        self.restore_capacity()
        self.populate_disc_clips()

    def capacity_key(self):
        return "disc/archive_gb" if self.disc_mode() == "archive" else "disc/video_gb"

    def restore_capacity(self):
        gb = self.prefs.value(self.capacity_key(), 25, type=int)
        sizes = [25, 50, 100] if self.disc_mode() == "archive" else [25, 50]
        with QSignalBlocker(self.capacity):
            self.capacity.setCurrentIndex(sizes.index(gb) if gb in sizes else 0)

    def change_capacity(self):
        self.prefs.setValue(self.capacity_key(), self.gb())
        self.estimate_disc()

    def disc_order_key(self):
        return "disc/order/" + hashlib.sha256(str(self.root.resolve()).encode()).hexdigest()

    def set_disc_order(self, order, active):
        self.disc_order = order
        self.missing_tapes = 0
        self.prefs.setValue(self.disc_order_key(), [p.name for p in order] if len(order) > 1 else [])
        with QSignalBlocker(self.disc_tape):
            self.choose_disc_tape(active)
        self.populate_disc_clips()

    def pick_disc_tapes(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Add tapes to this disc")
        dialog.resize(510, 410)
        ui = QVBoxLayout(dialog)
        ui.addWidget(label("Choose tapes to add in library order.", "subhead"))
        ui.addWidget(label(
            "Each tape uses its checked clips. Tapes without restored clips require Originals only.",
            "hint", True,
        ))
        choices = QListWidget()
        ui.addWidget(choices)
        for p, data in self.disc_data.items():
            if p in self.disc_order:
                continue
            item = QListWidgetItem(f"{data['title']}   ·   {data['created'][:10]}")
            item.setData(Qt.UserRole, p)
            item.setToolTip(p.name)
            item.setCheckState(Qt.Unchecked)
            choices.addItem(item)
        add = button("Add selected", dialog.accept, style="main")
        add.setEnabled(False)

        def selected():
            return [item.data(Qt.UserRole) for i in range(choices.count())
                    if (item := choices.item(i)).checkState() == Qt.Checked]

        choices.itemChanged.connect(lambda: add.setEnabled(bool(selected())))
        ui.addLayout(row(None, button("Cancel", dialog.reject, style="plain"), add))
        if dialog.exec() and (extra := selected()):
            self.set_disc_order(self.disc_order + extra, extra[0])
        dialog.deleteLater()

    def focus_disc_tape(self, row):
        if 0 <= row < len(self.disc_order):
            self.choose_disc_tape(self.disc_order[row])

    def move_disc_tape(self, step):
        i = self.disc_list.currentRow()
        order = self.disc_order.copy()
        if i >= 0 and 0 <= i + step < len(order):
            order.insert(i + step, order.pop(i))
            self.set_disc_order(order, order[i + step])

    def remove_disc_tape(self):
        i = self.disc_list.currentRow()
        if i >= 0 and len(self.disc_order) > 1:
            order = self.disc_order.copy()
            order.pop(i)
            self.set_disc_order(order, order[min(i, len(order) - 1)])

    def disc_selection(self):
        return [(p, sorted(self.clip_checks[p])) for p in self.disc_order]

    def populate_disc_clips(self):
        p = self.disc_tape.currentData()
        self.disc_clips.clear()
        if not p or len(self.disc_order) < 2:
            self.disc_order = [p] if p else []
        multi = len(self.disc_order) > 1
        self.tape_label.setVisible(not multi)
        self.disc_tape.setVisible(not multi)
        self.add_tapes.setEnabled(len(self.disc_data) > len(self.disc_order))
        row = self.disc_order.index(p) if p else -1
        self.disc_clip_heading.setText(f"Clips from tape {row + 1:02}" if multi else "Clips to include")
        with QSignalBlocker(self.disc_list):
            while self.disc_list.count() > len(self.disc_order):
                self.disc_list.takeItem(self.disc_list.count() - 1)
            for i, folder in enumerate(self.disc_order):
                if i >= self.disc_list.count():
                    self.disc_list.addItem(QListWidgetItem())
                self.disc_list.item(i).setToolTip(folder.name)
            self.disc_list.setCurrentRow(row)
        self.tape_up.setEnabled(row > 0)
        self.tape_down.setEnabled(0 <= row < len(self.disc_order) - 1)
        self.tape_remove.setEnabled(multi)
        if not p:
            self.order_hint.setText("Record or import a tape to get started.")
            self.estimate_disc()
            return
        self.prefs.setValue("disc/tape", str(p))
        originals = all(self.has_original_scenes(t, self.disc_data[t]) for t in self.disc_order)
        restored = all(self.disc_data[t].get("cleaned") for t in self.disc_order)
        available = {
            "archive": originals and restored,
            "video": restored,
            "both": originals and restored,
            "originals": originals,
        }
        with QSignalBlocker(self.kind):
            for i in range(self.kind.count()):
                self.kind.model().item(i).setEnabled(available[self.kind.itemData(i)])
            preferred = self.prefs.value("disc/mode", "archive")
            if not available.get(preferred):
                preferred = "originals" if originals else "video"
            self.kind.setCurrentIndex(self.kind.findData(preferred))
        self.restore_capacity()
        rates = {discs.video_rate(self.disc_data[t]) for t in self.disc_order}
        rate = " / ".join(f"{round(n / d, 2):g}" for n, d in sorted(rates))
        self.original_1080p.setText(f"1080p originals at {rate} fps  ·  Limited player support")
        self.restored_1080p.setText(f"1080p restored clips at {rate} fps  ·  Limited player support")
        if not any(available.values()):
            hint = "All tapes need a common format. Restore missing clips or remove a tape."
        elif multi and not restored:
            hint = "Select a tape to edit its clips. Only originals are available until all tapes have restored clips."
        elif self.disc_mode() == "archive":
            hint = "Archives include each full original and its checked clips. Choose Blu-ray Video for playback."
        elif multi:
            hint = "Select a tape to edit its clips. Play All follows the order above."
        else:
            hint = "Add tapes to combine them on one disc. Each tape gets its own menu entry."
        if self.missing_tapes:
            hint = f"{self.missing_tapes} saved tape(s) unavailable. Check the list before burning. " + hint
        self.order_hint.setText(hint)
        self.archive_estimates = {}
        original_mode = self.disc_mode() == "originals"
        with QSignalBlocker(self.disc_clips):
            for folder in self.disc_order:
                data = self.disc_data[folder]
                cleaned = data.get("cleaned") or []
                ranges = eng.scene_ranges(data)
                count = len(ranges) if original_mode else min(len(cleaned), len(ranges))
                checked = self._checked_set(folder, data, count)
                self.archive_estimates[folder] = discs.ArchiveEstimate(folder, cleaned)
                if folder == p:
                    for i in range(count):
                        self.disc_clips.addItem(self._clip_item(data, i, i in checked, original=original_mode))
        self.archive_estimate = self.archive_estimates[p]
        self.estimate_disc()

    def set_disc_checks(self, state):
        p = self.disc_tape.currentData()
        if not p:
            return
        self._set_all_checks(p, self.disc_clips.count(), state)

    def disc_clip_checked(self, item):
        if self._syncing_clips:
            return
        p = self.disc_tape.currentData()
        if not p:
            return
        idx = item.data(Qt.UserRole)
        if idx is None:
            return
        chosen = self.clip_checks[p]
        if item.checkState() == Qt.Checked:
            chosen.add(int(idx))
        else:
            chosen.discard(int(idx))
        self.remember_checks(p, self.disc_clips.count())
        if self.selected() == p:
            self._syncing_clips = True
            try:
                if 0 <= int(idx) < self.clips.count():
                    self.clips.item(int(idx)).setCheckState(item.checkState())
            finally:
                self._syncing_clips = False
            self._update_disc_button(p, self.clips.count())
        self.estimate_disc()

    def selected_disc_clips(self):
        if not self.disc_clips.count():
            return []
        return sorted(self.clip_checks[self.disc_tape.currentData()])

    def disc_mode(self):
        return self.kind.currentData()

    def disc_hd_options(self):
        mode = self.disc_mode()
        return (
            mode in ("originals", "both") and self.original_1080p.isChecked(),
            mode in ("video", "both") and self.restored_1080p.isChecked(),
        )

    def edit_disc_menu(self):
        from menu_preview import MenuEditor

        selection = self.disc_selection()
        if not selection or not all(indices for _, indices in selection):
            return
        try:
            mode = self.disc_mode()
            editor = MenuEditor(
                self, *selection[0], mode == "both", originals=mode == "originals", additional=selection[1:]
            )
            if editor.exec():
                self.status.setText(
                    "Menu saved. Create a new image to include your changes."
                )
            editor.deleteLater()
        except (OSError, ValueError, KeyError, IndexError) as exc:
            QMessageBox.warning(self, "Cannot open disc menu", str(exc))

    def show_disc_space(self, used, *, volumes=1, reduced=False, duration=0):
        if used is None:
            self.space_bar.setValue(0)
            self.space_bar.setAccessibleDescription("Space unavailable")
            self.space_left.setText("Space unavailable")
            self.space_used.clear()
            self.space_note.hide()
            return
        capacity = self.gb() * discs.GB
        remaining = capacity - used
        note = ""
        if volumes > 1:
            note = f"Showing archive disc {volumes} of {volumes}."
        elif remaining < 0:
            note = "Over capacity even at the minimum bitrate."
        elif reduced:
            extra = max(0, discs.max_video_seconds(capacity) - duration)
            note = f"Bitrate reduced to fit. Up to {eng.timestamp(extra)} more at minimum quality."
        amount = abs(remaining) / discs.GB
        value = "<0.01" if 0 < amount < 0.005 else f"{amount:.2f}"
        suffix = "over" if remaining < 0 else "left"
        each = " per disc" if self.disc_mode() == "both" else ""
        self.space_left.setText(f"{value} GB {suffix}{each}")
        self.space_used.setText(f"Est. {used / discs.GB:.2f} of {self.gb()} GB")
        self.space_bar.setValue(min(1000, round(used * 1000 / capacity)))
        self.space_bar.setAccessibleDescription(self.space_left.text() + ". " + self.space_used.text())
        state = "over" if remaining < 0 else "reduced" if reduced else "normal"
        if self.space_bar.property("state") != state:
            self.space_bar.setProperty("state", state)
            self.space_bar.style().unpolish(self.space_bar)
            self.space_bar.style().polish(self.space_bar)
        self.space_note.setText(note)
        self.space_note.setVisible(bool(note))

    def estimate_archive_space(self, selection):
        files = [
            entry for p, indices in selection if indices
            for entry in self.archive_estimates[p].sizes_for(indices)
        ]
        volumes = discs.archive_usage(files, self.gb() * discs.GB - discs.RESERVE)
        self.show_disc_space(volumes[-1] + discs.RESERVE, volumes=len(volumes))
        n = len(volumes)
        self.estimate.setText(
            f"{sum(volumes) / discs.GB:.2f} GB   ·   {n} archive disc{'s' if n > 1 else ''}   ·   SHA-256 verification"
        )

    def estimate_disc(self):
        mode = self.disc_mode()
        video = mode != "archive"
        self.original_1080p.setVisible(mode in ("originals", "both"))
        self.restored_1080p.setVisible(mode in ("video", "both"))
        self.capacity.model().item(2).setEnabled(not video)
        if video and self.capacity.currentIndex() == 2:
            self.capacity.setCurrentIndex(0)
        selection = self.disc_selection()
        duration = 0
        missing = None
        for i, (p, indices) in enumerate(selection):
            data = self.disc_data[p]
            ranges = eng.scene_ranges(data)
            runtime = sum(ranges[j][1] - ranges[j][0] for j in indices)
            duration += runtime
            if not indices and missing is None:
                missing = data["title"]
            count = f"{len(indices)} clip{'s' if len(indices) != 1 else ''}"
            self.disc_list.item(i).setText(
                f"{i + 1:02}    {data['title']}    ·    {count}    ·    {eng.timestamp(runtime)}"
            )
        total = self.disc_clips.count()
        self.disc_clip_summary.setText(f" ·  {len(self.selected_disc_clips())} of {total} selected" if total else "")
        self.menu_button.setVisible(video)
        compatible = self.kind.model().item(self.kind.currentIndex()).isEnabled()
        valid = bool(selection and missing is None and compatible)
        self.menu_button.setEnabled(valid)
        self.create.setText("Create disc images" if mode == "both" else "Create disc image")
        self.create.setEnabled(valid and bool(self.dest.text()))
        capacity = self.gb() * discs.GB
        try:
            if not any(indices for _, indices in selection):
                self.show_disc_space(0)
            elif video:
                kbps, used = discs.video_budget(capacity, duration)
                self.show_disc_space(used, reduced=kbps < discs.MAX_VIDEO_KBPS, duration=duration)
            else:
                self.estimate_archive_space(selection)
        except (OSError, ValueError) as exc:
            self.show_disc_space(None)
            self.create.setEnabled(False)
            self.estimate.setText(str(exc))
            return
        if not selection:
            self.estimate.setText("Record or import a tape in the library to enable disc creation.")
        elif not compatible:
            self.estimate.setText("These tapes have no common disc type.")
        elif missing is not None:
            action = " or remove that tape" if len(selection) > 1 else ""
            self.estimate.setText(f"Select at least one clip from {missing}{action}.")
        elif video and used > capacity:
            self.create.setEnabled(False)
            self.estimate.setText(f"{eng.timestamp(duration)} · {discs.VIDEO_TOO_LONG}")
        elif video:
            images = {
                "both": "2 Blu-ray Video images · Originals.iso + Restored.iso",
                "originals": "1 Blu-ray Video image · Originals.iso",
                "video": "1 Blu-ray Video image · Blu-ray Video.iso",
            }[mode]
            original_hd, restored_hd = self.disc_hd_options()
            resolution = "1080p" if original_hd or restored_hd else "720p"
            if mode == "both" and original_hd != restored_hd:
                resolution = (
                    "1080p originals + 720p restored" if original_hd else "720p originals + 1080p restored"
                )
            note = ""
            if original_hd or restored_hd:
                note = "\nOutside standard Blu-ray Video. Test on your player with a rewritable BD-RE first."
            self.estimate.setText(
                f"{images} · {eng.timestamp(duration)}{' each' if mode == 'both' else ''} · "
                f"{resolution} H.264 at {kbps / 1000:g} Mb/s + AC-3 stereo · 1080p menus{note}"
            )

    def gb(self):
        return [25, 50, 100][self.capacity.currentIndex()]

    def make_disc(self):
        selection = self.disc_selection()
        dest, gb, mode = Path(self.dest.text()), self.gb(), self.disc_mode()
        original_hd, restored_hd = self.disc_hd_options()
        self.start_job(
            "disc", lambda stop, emit: discs.build_selection(
                selection, dest, gb, mode, stop, emit,
                original_1080p=original_hd, restored_1080p=restored_hd,
            )
        )

    def burn_specific(self, filename):
        if not self.result:
            return
        iso = self.result / filename
        try:
            discs.burn(iso)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Disc burner", str(exc))
            return
        self.status.setText(
            f"Opened {filename} in Windows Disc Image Burner. Enable verification before burning."
        )

    def choose_iso(self):
        iso, _ = QFileDialog.getOpenFileName(
            self, "Choose disc image", str(self.result or self.root), "Disc images (*.iso)"
        )
        if iso:
            try:
                discs.burn(Path(iso))
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Disc burner", str(exc))
                return
            self.status.setText(
                "Choose the drive in Windows Disc Image Burner and enable verification."
            )

    def check_external(self):
        # A pre-upgrade window may still own the B70. Only observe its saved checkpoints.
        if not self.external:
            return
        job = eng.find_resumable_job(self.external)
        if job and job[1].get("state") == "running":
            return
        try:
            if not job and eng.load(self.external).get("status") != "Ready":
                return
        except (OSError, ValueError):
            return
        self.external = None
        if job:
            self.queue.hold()
            self.queue_message = "Other restoration stopped. Check the original window before resuming."
        self.controls()
        self.start_next()

    def queue_status(self):
        n = len(self.queue.jobs) - int(self.active_job_folder in self.queue)
        if self.external:
            return f"Other window restoring  ·  {n} waiting"
        if self.yielding:
            return "Recording priority  ·  Saving progress"
        if self.queue.held:
            return f"Queue paused  ·  {n} waiting"
        if self.input_mode and not self.mode and n:
            return f"After capture  ·  {n} waiting"
        return f"Queue  ·  {n} waiting" if n or self.mode == "cleanup" else "Restoration queue"

    def show_queue(self):
        dlg = QDialog(self)
        self.queue_dialog = dlg
        dlg.setWindowTitle("Restoration queue")
        dlg.resize(650, 460)
        layout = box(False, 12, 20)
        dlg.setLayout(layout)
        layout.addWidget(label("Restoration queue", "heading"))
        layout.addWidget(
            label(
                "New recordings join in order. Recording has priority. Removing a waiting tape keeps its files and saved progress.",
                "hint",
                True,
            )
        )
        self.saved_choice = combo([])
        self.saved_choice.setAccessibleName("Saved originals and paused restorations")
        self.add_saved = button("Add to queue", self.enqueue_saved, "plus")
        layout.addLayout(row((self.saved_choice, 1), self.add_saved))
        self.queue_list = QListWidget()
        self.queue_list.setSelectionMode(QListWidget.SingleSelection)
        layout.addWidget(self.queue_list, 1)
        self.queue_hint = label("", "caption", True)
        layout.addWidget(self.queue_hint)
        self.queue_toggle = button("", self.toggle_queue)
        self.remove_btn = button("Remove from queue", self.remove_waiting, "", "plain")
        self.queue_list.currentItemChanged.connect(self.queue_selected)
        layout.addLayout(row(self.queue_toggle, self.remove_btn, None, button("Done", dlg.accept)))
        self.refresh_queue()
        dlg.exec()
        self.queue_dialog = None
        dlg.deleteLater()

    def queue_selected(self):
        item = self.queue_list.currentItem()
        self.remove_btn.setEnabled(bool(item and item.data(Qt.UserRole)))

    def saved_choices(self):
        current = self.saved_choice.currentData()
        self.saved_choice.clear()
        for tape in sorted(self.root.glob("*/tape.json")):
            path = tape.parent
            if path in self.queue or path in (self.active_job_folder, self.external):
                continue
            if path.is_symlink() or not (path / "Original.mkv").is_file():
                continue
            try:
                data = eng.load(path)
                job = eng.find_resumable_job(path)
                if job:
                    if job[1].get("state") not in ("paused", "failed"):
                        continue
                    percent = eng.job_summary(job[1])["percent"]
                    state = f"Resume at {percent:.0%}"
                elif data.get("status") == "Original saved" and data.get("clips"):
                    state = f"Start fresh  ·  {data.get('mode', '').split(' ')[0]}".rstrip(" ·")
                else:
                    continue
                name = data.get("title") or path.name
            except (OSError, ValueError, TypeError, KeyError):
                continue
            self.saved_choice.addItem(f"{state}   ·   {name}", path)
            if path == current:
                self.saved_choice.setCurrentIndex(self.saved_choice.count() - 1)
        available = self.saved_choice.count() > 0
        self.saved_choice.setVisible(available)
        self.add_saved.setVisible(available)

    def enqueue_saved(self):
        path = self.saved_choice.currentData()
        if not path or path in self.queue or path in (self.active_job_folder, self.external):
            return
        # Let the user assemble a batch before starting an idle queue.
        if not self.queue.jobs and not self.mode and not self.external:
            self.queue.hold()
        self.queue.add(path, self.use_vm)
        self.controls()
        if self.stack.currentIndex() == 1:
            self.refresh_library()

    def refresh_queue(self):
        self.queue_btn.setText(self.queue_status())
        if self.queue_dialog is None:
            return
        self.saved_choices()
        self.queue_list.clear()
        active = self.active_job_folder or self.external
        rows = ([(active, None)] if active else []) + [
            (p, vm) for p, vm in self.queue.jobs if p != active
        ]
        for idx, (path, vm) in enumerate(rows):
            try:
                name = eng.load(path).get("title") or path.name
            except (OSError, ValueError):
                name = path.name
            state = "Restoring" if path == active else ("SSH worker" if vm else "This PC")
            item = QListWidgetItem(f"{idx + 1:02}    {name}    ·    {state}")
            if path != active:
                item.setData(Qt.UserRole, path)
            self.queue_list.addItem(item)
        hint = self.queue_status() if rows else "No tapes waiting."
        if not rows and self.saved_choice.count():
            hint = "Add saved tapes in the order you want, then click Resume queue."
        self.queue_hint.setText(self.queue_message or hint)
        self.queue_toggle.setText("Resume queue" if self.queue.held else "Pause queue")
        self.queue_toggle.setEnabled(
            not self.external
            and not self.pausing
            and not self.stopping
            and bool(rows or self.queue.held)
        )
        self.queue_selected()

    def toggle_queue(self):
        if self.queue.held:
            self.queue.hold(False)
            self.queue_message = ""
            self.start_next()
        elif self.mode == "cleanup":
            self.pause_job()
        else:
            self.queue.hold()
        self.controls()

    def remove_waiting(self):
        item = self.queue_list.currentItem()
        path = item.data(Qt.UserRole) if item else None
        if path and path != self.active_job_folder and path in self.queue:
            self.queue.remove(path)
            self.queue_message = ""
            self.controls()
            if self.stack.currentIndex() == 1:
                self.refresh_library()

    def start_next(self):
        if self.mode or self.input_mode or self.queue.held or self.external or self.close_after_pause:
            return
        while self.queue.jobs:
            path, vm = self.queue.jobs[0]
            try:
                if path.parent.resolve() != self.root.resolve() or path.is_symlink():
                    raise ValueError("Queued tape is outside this library.")
                data = eng.load(path)
                resume = bool(eng.find_resumable_job(path))
                if not resume and data.get("status") == "Ready":
                    self.queue.remove(path)
                    continue
                if not (path / "Original.mkv").is_file() or (
                    not resume and data.get("status") != "Original saved"
                ):
                    raise ValueError("Original recording is missing or incomplete.")
            except (OSError, ValueError) as exc:
                self.queue.hold()
                self.queue_message = f"{path.name}  ·  {exc}"
                self.status.setText(self.queue_message)
                self.controls()
                return
            self.queue_message = ""
            self.active_job_folder = path
            self.start_job(
                "cleanup",
                lambda stop, emit, path=path, vm=vm, resume=resume: processing.restore(
                    path, stop, emit, pause=self.pause_event, use_vm=vm, resume=resume, encoder=self.encoder
                ),
                vm=vm,
            )
            return
        self.controls()

    def preview_pressed(self):
        if self.input_mode == "preview":
            self.stop_input()
        elif not self.input_mode:
            self.start_capture(False)

    def record_pressed(self):
        if self.input_mode == "preview":
            self.pending = True
            self.stop_input()
        elif self.input_mode == "capture":
            self.stop_input()
        else:
            self.start_capture(True)

    def stop_input(self):
        self.input_stopping = True
        self.input_stop.set()
        self.controls()
        self.status.setText(
            "Finishing recording…" if self.input_mode == "capture" else "Stopping preview…"
        )

    def start_capture(self, record):
        if self.input_mode or self.mode in ("disc", "import") or self.is_sample:
            return
        if self.video.currentText() != eng.DEMO and not self.audio.currentText():
            self.audio.setFocus()
            self.status.setText("Select an audio input or choose No audio to record silence.")
            return
        cfg, root = self.config(), self.root
        self.input_mode = "capture" if record else "preview"
        self.input_stop = threading.Event()
        self.health = processing.CaptureHealth()
        self.recorded = None
        self.input_vm = cfg.use_vm
        self.input_priority = True
        self.screen.live = True
        self.screen.update()
        self.badge.setText("CONNECTING")
        self.badge.setStyleSheet(
            "color:#ff8d78;background:#482e2b" if record else "color:#85d9ba;background:#253933"
        )
        self.status.setText("Opening input…")
        self.controls()
        self.run_worker(
            lambda stop, emit: capture_worker.capture(cfg, root, record, stop, emit),
            self.input_stop,
            self.events.input_update.emit,
        )

    def start_job(self, mode, work, vm=None):
        if self.mode or self.input_mode or self.external:
            return
        self.mode = mode
        self.active_vm = self.use_vm if vm is None else vm
        if mode == "cleanup" and self.active_job_folder:
            try:
                name = eng.load(self.active_job_folder).get("title") or self.active_job_folder.name
            except (OSError, ValueError):
                name = self.active_job_folder.name
            self.status.setText(f"Restoring {name}   ·   Capture is available.")
        elif mode == "disc":
            self.status.setText("Creating disc images…")
        elif mode == "import":
            self.status.setText("Copying recording into the library…")
        self.stopping = False
        self.pausing = False
        self.discard_on_cancel = False
        self.stop = threading.Event()
        self.pause_event = threading.Event()
        self.job_started = time.monotonic()
        self.job_detail = "Starting…"
        self.job_busy = True
        self.progress_title.setText(
            {"cleanup": "Preparing restoration…", "disc": "Preparing disc image…", "import": "Checking recording…"}[mode]
        )
        self.progress_percent.setText("")
        self.progress_bar.setRange(0, 0)
        self.refresh_progress_detail()
        self.controls()
        self.run_worker(work, self.stop, self.events.update.emit, background=mode == "cleanup")

    @staticmethod
    def run_worker(work, stop, emit, background=False):
        def worker():
            kernel = ctypes.windll.kernel32
            kernel.SetThreadExecutionState(0x80000001)
            if background:
                kernel.SetThreadPriority(ctypes.c_void_p(-2), -1)  # current thread, below normal
            try:
                work(stop, emit)
            except eng.PausedError as exc:
                emit("paused", str(exc))
            except InterruptedError as exc:
                emit("cancelled", str(exc))
            except Exception as exc:  # noqa: BLE001 - report worker failures to the UI
                traceback.print_exc()
                emit("error", str(exc))
            else:
                emit("done", None)
            finally:
                kernel.SetThreadExecutionState(0x80000000)

        threading.Thread(target=worker, daemon=False).start()

    def controls(self):
        record, preview = self.input_mode == "capture", self.input_mode == "preview"
        processing_now = bool(self.mode)
        exclusive = self.mode in ("disc", "import") or self.is_sample
        busy = self.stopping or self.pausing
        idle = not (self.input_mode or processing_now or self.external)
        for i, tab in enumerate(self.tabs):
            tab.setEnabled(idle or (i == 0 and not exclusive))
        self.processor.setEnabled(idle)
        self.hardware_btn.setEnabled(idle)
        self.storage.setEnabled(idle and not self.queue.jobs)
        self.stack.setEnabled(not exclusive)
        for i in (1, 2):
            self.stack.widget(i).setEnabled(idle)
        for w in (self.sources, self.settings):
            w.setEnabled(not self.input_mode and not exclusive)
        self.progress_panel.setVisible(processing_now)
        self.pause_btn.setVisible(self.mode == "cleanup" and not self.is_sample)
        self.pause_btn.setEnabled(not busy)
        self.cancel.setEnabled(not busy)
        self.cancel.setText(
            "Cancel restoration" if self.mode == "cleanup" and not self.is_sample else "Cancel"
        )
        self.preview.setEnabled(not record and not self.input_stopping and not exclusive)
        self.record.setEnabled(not self.input_stopping and not exclusive)
        self.preview.setText("Stop preview" if preview else "Start preview")
        self.preview.setIcon(icon("stop" if preview else "play"))
        self.record.setText("Stop recording" if record else "Start recording")
        self.record.setIcon(icon("stop" if record else "record", INK))
        self.queue_btn.setEnabled(not exclusive)
        self.refresh_queue()

    def refresh_progress_detail(self):
        if self.mode not in ("cleanup", "disc", "import"):
            return
        elapsed = eng.timestamp(max(0.0, time.monotonic() - self.job_started))
        parts = [f"Elapsed {elapsed}"]
        if self.job_detail:
            parts.append(self.job_detail)
        self.progress_detail.setText("   ·   ".join(parts))

    def show_progress(self, value):
        if isinstance(value, dict):
            title = value.get("title", "Working…")
            detail = value.get("detail", "")
            fraction = value.get("fraction")
            busy = bool(value.get("busy"))
        else:
            title, detail, fraction, busy = str(value), "", None, True
        self.progress_title.setText(title)
        self.job_detail = detail
        self.job_busy = busy
        if fraction is not None:
            pct = max(0, min(1000, round(float(fraction) * 1000)))
            self.progress_percent.setText(f"{pct / 10:.0f}%")
            if busy:
                self.progress_bar.setRange(0, 0)
            else:
                self.progress_bar.setRange(0, 1000)
                self.progress_bar.setValue(pct)
        else:
            self.progress_percent.setText("")
            self.progress_bar.setRange(0, 0)
        self.refresh_progress_detail()

    def pause_job(self, for_recording=False):
        if self.mode != "cleanup" or self.is_sample or self.pausing or self.stopping:
            return
        self.yielding = for_recording
        self.pause_event.set()
        self.pausing = True
        self.controls()
        self.progress_title.setText(
            "Giving recording priority…" if for_recording else "Pausing… saving safe checkpoint"
        )
        self.progress_bar.setRange(0, 0)

    def cancel_job(self):
        if not self.mode or self.stopping or self.pausing:
            return
        if self.mode == "cleanup" and not self.is_sample:
            token = self.stop
            choice = QMessageBox(self)
            choice.setWindowTitle("Stop restoration")
            choice.setText("Do you want to save your progress so you can resume later?")
            pause_b = choice.addButton("Pause and save progress", QMessageBox.AcceptRole)
            discard_b = choice.addButton("Cancel and discard progress", QMessageBox.DestructiveRole)
            choice.addButton("Keep running", QMessageBox.RejectRole)
            choice.exec()
            if not self.mode or token is not self.stop or self.pausing:
                return
            if choice.clickedButton() == pause_b:
                self.pause_job()
                return
            if choice.clickedButton() != discard_b:
                return
            self.discard_on_cancel = True
        self.stop.set()
        self.stopping = True
        self.controls()
        self.progress_title.setText(
            "Cancelling and discarding progress…" if self.discard_on_cancel else "Cancelling…"
        )
        self.progress_bar.setRange(0, 0)

    def input_received(self, kind, value):
        if kind == "priority":
            self.input_priority = value
        elif kind == "frame":
            raw, seconds, peak, status, warn, estimate = value
            self.screen.picture = QImage(raw, eng.WIDTH, eng.HEIGHT, QImage.Format_RGB888)
            self.screen.update()
            self.counter.setText(eng.timestamp(seconds))
            self.meter.level = peak
            self.meter.update()
            self.db.setText(f"{peak:.0f} dB" if peak > -95 else "– dB")
            self.badge.setText(status.upper())
            recording = self.input_mode == "capture"
            if not self.input_stopping:
                pressure = self.health.pressure(seconds, warn) or not self.input_priority
                if recording and pressure and self.mode == "cleanup":
                    self.pause_job(for_recording=True)
                if not recording:
                    msg = "Preview only. Start recording before pressing Play on the VCR."
                elif warn:
                    msg = "Input timing warning. Check the recording for dropped frames."
                elif not self.input_priority:
                    msg = "Windows priority unavailable. Background restoration will wait."
                elif self.yielding or (self.queue.jobs and not self.mode and not self.queue.held):
                    msg = "Recording has priority. Restoration will resume after capture."
                elif pressure:
                    msg = "Capture is falling behind. Check the input format and system load."
                else:
                    msg = (
                        estimate or "Recording has priority. This tape will join the restoration queue."
                    )
                self.status.setText(msg)
        elif kind == "saved":
            self.recorded = value
        else:
            mode, self.input_mode = self.input_mode, ""
            self.input_stopping = False
            self.screen.live = False
            self.screen.picture = None
            self.screen.update()
            self.counter.setText("00:00:00")
            self.meter.level = -100
            self.meter.update()
            self.db.setText("– dB")
            self.badge.setText("STANDBY")
            self.badge.setStyleSheet("")
            self.controls()
            if kind == "error":
                self.pending = None
                self.status.setText("Input stopped. Check saved files in the library.")
                QMessageBox.warning(self, "Tapehouse capture", value)
            elif mode == "capture" and self.recorded:
                self.name.clear()
                self.notes = ""
                self.notes_btn.setText("Add notes")
                self.queue.add(self.recorded, self.input_vm)
                self.status.setText("Original saved. Added to the restoration queue.")
            elif self.pending:
                self.pending = None
                self.start_capture(True)
                return
            else:
                self.status.setText("Preview stopped.")
            self.start_next()
            self.controls()

    def event_received(self, kind, value):
        if kind == "imported":
            self.latest = value
            return
        if kind == "progress":
            if not self.pausing and not self.stopping:
                self.show_progress(value)
            return
        if kind == "destination":
            self.result = value
            self.burn_originals.hide()
            self.burn_restored.hide()
            return
        if kind == "sample":
            self.pending_sample = value
            return
        mode, self.mode = self.mode, ""
        job_folder, self.active_job_folder = self.active_job_folder, None
        was_discard, self.discard_on_cancel = self.discard_on_cancel, False
        yielded, self.yielding = self.yielding, False
        self.stopping = self.pausing = self.is_sample = False
        if job_folder:
            if kind == "done" or was_discard:
                self.queue.remove(job_folder)
                if was_discard and kind != "done":
                    eng.discard_job(job_folder)
                    self.update_storage()
            elif kind == "paused":
                self.queue.add(job_folder, self.active_vm, first=True)
                if not yielded:
                    self.queue.hold()
            elif kind == "error":
                self.queue_message = str(value)
                if self.queue.jobs:
                    self.queue.hold()
            self.latest = job_folder
        self.controls()
        if kind == "error":
            self.close_after_pause = False
            message = "Task stopped. Check the library for saved files and checkpoints."
            if not self.input_mode:
                QMessageBox.warning(self, "Tapehouse", str(value))
        elif kind == "paused":
            message = "Progress saved. Resume from the queue or library."
        elif kind == "cancelled":
            message = (
                "Restoration cancelled and temporary progress discarded." if was_discard else value
            )
        elif mode == "import":
            self.refresh_library()
            message = "Recording imported. Choose Create disc for original video or Restore tape to clean it."
        elif mode == "cleanup":
            message = (
                "Preview ready. Your saved clips are unchanged."
                if self.pending_sample
                else "Cleanup complete. Your original is unchanged."
            )
        elif mode == "disc":
            originals = bool(self.result and (self.result / "Originals.iso").is_file())
            two = originals and (self.result / "Restored.iso").is_file()
            self.burn_originals.setVisible(originals)
            self.restored_iso = "Restored.iso" if two else "Blu-ray Video.iso"
            self.burn_restored.setText(f"Burn {self.restored_iso}")
            self.burn_restored.setVisible(bool(self.result and (self.result / self.restored_iso).is_file()))
            if two:
                message = f"Both Blu-ray images ready (Originals.iso + Restored.iso)   ·   {self.result}"
            elif originals:
                message = f"Originals.iso ready   ·   {self.result}"
            else:
                message = f"Disc images ready   ·   {self.result}"
            open_path(self.result)
        else:
            message = ""
        if self.close_after_pause:
            self.close_after_pause = False
            QTimer.singleShot(0, self.close)
            return
        if not self.input_mode:
            self.status.setText(message)
            self.start_next()
            if mode == "cleanup" and not self.mode and not self.name.text() and not self.notes:
                self.switch(1)
        if self.pending_sample is not None:
            path, start, duration = self.pending_sample
            self.pending_sample = None
            try:
                self.show_comparison(
                    Pair(path.parent / "Original.mkv", path, start, duration, "Restoration preview")
                )
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                QMessageBox.warning(self, "Compare recordings", str(exc))

    def closeEvent(self, event):
        if self.input_mode:
            event.ignore()
            if self.input_mode == "preview":
                self.pending = None
                self.stop_input()
            else:
                self.status.setText("Stop recording and wait for the original to save before closing.")
        elif self.mode == "cleanup" and not self.is_sample:
            event.ignore()
            if self.pausing or self.stopping:
                self.status.setText("Saving checkpoint before closing…")
                return
            token = self.stop
            choice = QMessageBox(self)
            choice.setWindowTitle("Restoration in progress")
            choice.setText("Pause restoration and save your progress before closing?")
            choice.setInformativeText(
                "You can resume from the exact checkpoint next time you open Tapehouse."
            )
            pause_b = choice.addButton("Pause & close", QMessageBox.AcceptRole)
            choice.addButton("Keep running", QMessageBox.RejectRole)
            choice.exec()
            if choice.clickedButton() == pause_b and token is self.stop and self.mode == "cleanup":
                self.close_after_pause = True
                self.pause_job()
        elif self.mode:
            event.ignore()
            self.status.setText("Stop or cancel the current task before closing Tapehouse.")
        else:
            event.accept()


def self_test():
    import importlib
    import json

    missing = []
    required_files = (
        "theme.qss",
        "arrow.svg",
        "Restore.ps1",
        "b70.py",
        "engine.py",
        "restoration.py",
        "worker_sync.py",
    )
    if eng.is_frozen():
        required_files = (*required_files, "Tapehouse.ico")
    for name in required_files:
        if not (BASE / name).is_file():
            missing.append(f"file:{name}")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            missing.append(f"tool:{tool}")
    modules = (
        "PySide6.QtWidgets",
        "PySide6.QtMultimedia",
        "PySide6.QtSvg",
        "bdmvkit",
        "cv2",
        "numpy",
        "scipy",
        "onnx",
        "onnxconverter_common",
        "onnxruntime",
        "capture_worker",
        "title_worker",
        "setup_local",
        "discs",
        "restoration",
        "b70",
        "comparison",
        "menu_preview",
        "bluray_video",
        "title_ai",
        "title_dialog",
        "updater",
    )
    providers = []
    for mod in modules:
        try:
            loaded = importlib.import_module(mod)
            if mod == "onnxruntime":
                providers = loaded.get_available_providers()
            elif mod == "updater":
                loaded.load_public_key()
        except Exception as exc:  # noqa: BLE001 - report missing runtime dependencies in JSON
            missing.append(f"import:{mod}:{exc}")
    report = {
        "ok": not missing,
        "version": eng.VERSION,
        "frozen": eng.is_frozen(),
        "portable": eng.is_portable(),
        "app_dir": str(eng.APP_DIR),
        "data_dir": str(eng.DATA_DIR),
        "tools_dir": str(eng.TOOLS),
        "providers": providers,
        "missing": missing,
    }
    print(json.dumps(report, indent=2), flush=True)
    return 0 if not missing else 1


def dispatch_cli(args):
    if args == ["--version"]:
        print(f"Tapehouse {eng.VERSION}", flush=True)
        return 0
    if args == ["--self-test"]:
        return self_test()
    if args[:1] == ["--capture-worker"]:
        capture_worker.worker()
        return 0
    if args[:1] == ["--title-worker"]:
        import title_worker

        title_worker.main(args[1:])
        return 0
    if args[:1] == ["--setup-ai"]:
        import setup_local

        setup_local.run_cli(args[1:])
        return 0
    return None


def main():
    code = dispatch_cli(sys.argv[1:])
    if code is not None:
        raise SystemExit(code)
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(eng.APP_ID)
        except (AttributeError, OSError):
            pass
    app = QApplication(sys.argv)
    app.setApplicationName("Tapehouse")
    app.setApplicationVersion(eng.VERSION)
    app.setWindowIcon(app_icon())
    app.setStyle("Fusion")
    app.setStyleSheet(
        (BASE / "theme.qss").read_text().replace("arrow.svg", (BASE / "arrow.svg").as_posix())
    )
    # Only one queue owner. An older, pre-queue release may still be restoring a tape.
    lock = QLockFile(str(Path.home() / ".tapehouse-queue.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        QMessageBox.information(
            None, "Tapehouse", "The restoration queue is already open in another window."
        )
        return
    older = ctypes.windll.user32.FindWindowW(None, "Tapehouse  ·  VHS Recorder")
    window = Window()
    if older:
        for path in window.root.glob("*/tape.json"):
            job = eng.find_resumable_job(path.parent)
            if job and job[1].get("state") == "running":
                window.external = path.parent
                window.controls()
                break
    window.show()
    QTimer.singleShot(0, window.start_next)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
