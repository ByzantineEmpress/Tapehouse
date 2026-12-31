"""Interactive Blu-ray editor and preview. The author uses the same pages and actions."""

import subprocess  # nosemgrep: gitlab.bandit.B404
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QRect, Qt, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

import disc_menu as menu
import discs
import engine
from comparison import Timeline
from scene_review import Filmstrip, FrameLoader, Still, timecode


def label(text, style):
    widget = QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setObjectName(style)
    return widget


def button(text, handler, style=""):
    widget = QPushButton(text)
    widget.setAutoDefault(False)
    widget.setObjectName(style)
    widget.setCursor(Qt.PointingHandCursor)
    widget.clicked.connect(lambda: handler())
    return widget


def field(layout, text, widget):
    layout.addWidget(label(text, "caption"))
    layout.addWidget(widget)


class Canvas(QWidget):
    picked = Signal(str)
    pointed = Signal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 270)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("Blu-ray menu preview")
        self.page = None

    def display(self, page, current):
        self.page = page
        picture = page.preview(current)
        self.frame = picture
        self.update()

    def bounds(self):
        w = min(self.width(), self.height() * 16 // 9)
        h = w * 9 // 16
        return QRect((self.width() - w) // 2, (self.height() - h) // 2, w, h)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.black)
        if self.page:
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.drawImage(self.bounds(), self.frame)
        else:
            painter.setPen(Qt.white)
            painter.drawText(self.rect(), Qt.AlignCenter, "Preparing scene thumbnails…")
        painter.end()

    def hit(self, pos):
        rect = self.bounds()
        if self.page and rect.contains(pos):
            x = (pos.x() - rect.x()) * self.frame.width() / rect.width()
            y = (pos.y() - rect.y()) * self.frame.height() / rect.height()
            for b in self.page.buttons:
                left, top, w, h = b.rect
                if left <= x < left + w and top <= y < top + h:
                    return b.id
        return None

    def mouseMoveEvent(self, event):
        key = self.hit(event.position().toPoint())
        self.setCursor(Qt.PointingHandCursor if key else Qt.ArrowCursor)
        if key:
            self.pointed.emit(key)

    def mousePressEvent(self, event):
        self.setFocus()
        key = self.hit(event.position().toPoint())
        if key and event.button() == Qt.LeftButton:
            self.picked.emit(key)


class Results(QObject):
    loaded = Signal(object)
    failed = Signal(str)


class MenuEditor(QDialog):
    def __init__(self, parent, folder, indices, both, *, originals=False, additional=()):
        super().__init__(parent)
        self.setWindowTitle("1080p Blu-ray menu & preview")
        self.resize(1170, 735)
        mode = "both" if both else "originals" if originals else "video"
        tapes = [discs.VideoTape(p, chosen, mode) for p, chosen in [(folder, indices), *additional]]
        selection = menu.MenuSelection(tapes, originals)
        self.folder, self.indices = selection.folder, selection.indices
        self.data, self.cfg = selection.data, selection.cfg
        self.paths, self.originals = selection.paths, selection.originals
        self.ranges, self.lengths = selection.ranges, selection.lengths
        self.groups = self.data.get("tape_groups")
        indices = self.indices
        self.thumbs = None
        self.suggestions = {}
        self.pages = {}
        self.current, self.focus_id = "home", "all"
        self.playing = None
        self.player = None
        self.play_until = 0
        self.reviewing = False
        self.stop = threading.Event()
        self.delay = QTimer(self, singleShot=True, interval=170)
        self.delay.timeout.connect(self.refresh)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 20, 22, 18)
        outer.setSpacing(14)
        content = QHBoxLayout()
        content.setSpacing(20)
        outer.addLayout(content, 1)
        side = QFrame()
        side.setObjectName("panel")
        side.setFixedWidth(294)
        content.addWidget(side)
        form = QVBoxLayout(side)
        form.setContentsMargins(18, 16, 18, 16)
        form.setSpacing(6)
        form.addWidget(label("Disc menu", "heading"))
        self.title = QLineEdit(self.cfg.get("title", ""))
        self.title.setPlaceholderText(menu.heading(self.data, self.cfg))
        self.title.setMaxLength(90)
        field(form, "Disc title", self.title)
        self.theme = QComboBox()
        self.theme.addItems(list(menu.THEMES))
        self.theme.setCurrentText(self.cfg["theme"])
        field(form, "Theme", self.theme)
        photo = QHBoxLayout()
        self.photo = button("Choose photo", self.choose_photo)
        self.reset = button("Reset", self.clear_photo, "plain")
        photo.addWidget(self.photo, 1)
        photo.addWidget(self.reset)
        form.addLayout(photo)
        form.addSpacing(8)
        details = QHBoxLayout()
        details.addWidget(label("Scene details", "subhead"))
        details.addStretch()
        self.untitled = button("Next untitled →", self.next_untitled, "plain")
        details.addWidget(self.untitled)
        form.addLayout(details)
        self.scene = QComboBox()
        self.scene.addItems([self.scene_label(n) for n in range(len(indices))])
        form.addWidget(self.scene)
        self.name, self.date = QLineEdit(), QLineEdit()
        self.name.setMaxLength(60)
        self.date.setMaxLength(32)
        self.date.setPlaceholderText("e.g. Summer 1998")
        field(form, "Scene title", self.name)
        field(form, "Date or occasion", self.date)
        self.review = button("Review && choose thumbnail", self.review_scene)
        self.review.setEnabled(False)
        form.addWidget(self.review)
        status = QHBoxLayout()
        self.mini = QLabel()
        self.mini.setFixedSize(80, 45)
        status.addWidget(self.mini)
        self.chosen = label("", "hint")
        status.addWidget(self.chosen, 1)
        self.auto = button("Reset", self.reset_thumbnail, "plain")
        self.auto.setToolTip("Restore the automatic thumbnail for this scene")
        status.addWidget(self.auto)
        form.addLayout(status)
        self.scene.currentIndexChanged.connect(self.edit_scene)
        self.title.textEdited.connect(self.update_cover)
        self.theme.currentTextChanged.connect(self.update_cover)
        self.name.textEdited.connect(self.update_scene)
        self.date.textEdited.connect(self.update_scene)
        self.edit_scene(0, show=False)
        self.photo_state()
        form.addStretch()
        preview = QVBoxLayout()
        preview.setSpacing(10)
        content.addLayout(preview, 1)
        head = QHBoxLayout()
        self.heading = label("Menu preview", "heading")
        head.addWidget(self.heading)
        head.addStretch()
        self.zoom = QComboBox()
        self.zoom.setAccessibleName("Timeline zoom")
        self.zoom.setToolTip("Zoom the timeline and pictures around the current frame")
        for title, seconds in [("Whole scene", 0), ("1 minute", 60), ("10 seconds", 10)]:
            self.zoom.addItem(title, seconds)
        self.zoom.currentIndexChanged.connect(self.change_zoom)
        self.zoom.hide()
        head.addWidget(self.zoom)
        self.source = QComboBox()
        if not originals:
            self.source.addItem("Restored video", False)
        if both or originals:
            self.source.addItem("Original video", True)
        if parent is not None:
            prefs = parent.prefs
            if both:
                self.source.setCurrentIndex(int(prefs.value("menu/original", False, type=bool)))
                self.source.currentIndexChanged.connect(
                    lambda index: prefs.setValue("menu/original", bool(index))
                )
            self.zoom.setCurrentIndex(max(0, self.zoom.findData(prefs.value("menu/zoom", 0, type=int))))
            self.zoom.currentIndexChanged.connect(
                lambda index: prefs.setValue("menu/zoom", self.zoom.itemData(index))
            )
        head.addWidget(self.source)
        preview.addLayout(head)
        self.stack = QStackedWidget()
        self.canvas = Canvas()
        self.canvas.pointed.connect(self.select)
        self.canvas.picked.connect(self.activate)
        self.stack.addWidget(self.canvas)
        self.still = Still()
        self.stack.addWidget(self.still)
        preview.addWidget(self.stack, 1)
        self.strip = Filmstrip()
        self.strip.jump.connect(self.seek)
        self.loader = FrameLoader(self.strip)
        self.loader.ready.connect(self.frame_ready)
        self.timeline = Timeline(Qt.Horizontal)
        self.timeline.setAccessibleName("Frame in this scene")
        self.timeline.valueChanged.connect(self.seek)
        self.strip.hide()
        self.timeline.hide()
        preview.addWidget(self.strip)
        preview.addWidget(self.timeline)
        self.info = label("Reading the selected clips…", "hint")
        self.info.setWordWrap(True)
        preview.addWidget(self.info)
        remote = QHBoxLayout()
        preview.addLayout(remote)
        self.back_button = button("Back", self.back)
        self.home_button = button("Top Menu", lambda: self.open_page("home"))
        self.pause_button = button("Pause", self.pause)
        self.pause_button.hide()
        remote.addWidget(self.back_button)
        remote.addWidget(self.home_button)
        remote.addWidget(self.pause_button)
        remote.addStretch()
        self.prev_frame = button("← Frame", lambda: self.step(-1))
        self.next_frame = button("Frame →", lambda: self.step(1))
        self.pick = button("Use this frame", self.use_frame, "track")
        self.pick.setToolTip("Use the displayed frame for this scene’s menu thumbnail")
        for control in [self.prev_frame, self.next_frame, self.pick]:
            remote.addWidget(control)
            control.hide()
        self.arrows = []
        for icon, name in [("←", "left"), ("↑", "up"), ("↓", "down"), ("→", "right")]:
            key = button(icon, lambda direction=name: self.move_selection(direction))
            key.setAccessibleName(name)
            key.setFixedWidth(46)
            remote.addWidget(key)
            self.arrows.append(key)
        self.enter_button = button("OK", self.activate)
        remote.addWidget(self.enter_button)
        foot = QHBoxLayout()
        self.ai_button = button("Suggest titles", self.suggest_titles)
        self.ai_button.setEnabled(False)
        foot.addWidget(self.ai_button)
        note = label(
            "Changes apply only to this collection." if self.groups else
            "Both discs share these menus." if both else "Changes apply to this tape’s video discs.",
            "hint",
        )
        foot.addWidget(note)
        foot.addStretch()
        foot.addWidget(button("Cancel", self.reject, "plain"))
        self.save_button = button("Save menu", self.save, "main")
        self.save_button.setEnabled(False)
        foot.addWidget(self.save_button)
        outer.addLayout(foot)
        self.finished.connect(self.cleanup)
        self.canvas.setFocus()
        results = Results()
        self.results = results
        results.loaded.connect(self.loaded)
        results.failed.connect(self.failed)
        paths, lengths, stop = self.paths, self.lengths, self.stop
        data, cfg = self.data, {"clips": self.cfg["clips"].copy()}
        full_cover = not self.cfg.get("photo")

        def load():
            try:
                thumbs = menu.thumbnails(paths, lengths, stop, data, cfg, indices, full_cover=full_cover)
                if not stop.is_set():
                    results.loaded.emit(thumbs)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                if not stop.is_set():
                    results.failed.emit(str(exc))

        QThreadPool.globalInstance().start(load)

    def loaded(self, thumbs):
        if not self.stop.is_set():
            self.tracks, self.thumbs = thumbs
            self.review.setEnabled(True)
            self.ai_button.setEnabled(True)
            self.thumbnail_status()
            self.refresh()

    def failed(self, reason):
        self.info.setText(reason)
        self.save_button.setEnabled(False)

    def refresh(self):
        if self.thumbs is None:
            return
        try:
            pages = menu.render_pages(self.data, self.cfg, self.indices, self.thumbs, self.lengths)
        except (ValueError, OSError) as exc:
            self.failed(f"Menu unavailable. Reset the photo or try another image. {exc}")
            return
        self.pages = {p.id: p for p in pages}
        self.save_button.setEnabled(True)
        self.show_selection()

    def photo_state(self):
        active = bool(self.cfg.get("photo"))
        self.photo.setText("Change photo" if active else "Choose photo")
        self.reset.setEnabled(active)

    def choose_photo(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a menu photo", "", "Pictures (*.jpg *.jpeg *.png *.webp *.bmp)"
        )
        if path:
            try:
                self.cfg["photo"] = menu.photo_data(Path(path))
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, "Cannot read photo", str(exc))
                return
            self.photo_state()
            self.update_cover()

    def clear_photo(self):
        self.cfg.pop("photo", None)
        self.photo_state()
        self.update_cover()

    def update_cover(self):
        self.cfg.update(title=self.title.text().strip(), theme=self.theme.currentText())
        self.open_page("home", focus=False)
        self.delay.start()

    def fields(self, pos):
        return self.cfg["clips"].get(menu.clip_key(self.data, self.indices[pos]), {})

    def scene_label(self, pos):
        name, detail = menu.caption(self.data, self.cfg, self.indices[pos])
        if self.groups:
            name = f"{detail}  ·  {name}"
        return f"Scene {pos + 1:02}   /   {name}"

    def next_untitled(self):
        pos = self.scene.currentIndex()
        for offset in range(1, len(self.indices)):
            target = (pos + offset) % len(self.indices)
            if not self.fields(target).get("title"):
                self.scene.setCurrentIndex(target)
                if self.playing is None:
                    self.review_scene()
                self.name.setFocus()
                return

    def thumbnail_status(self):
        pos = self.scene.currentIndex()
        self.untitled.setEnabled(
            self.thumbs is not None
            and any(i != pos and not self.fields(i).get("title") for i in range(len(self.indices)))
        )
        if self.thumbs is None:
            self.auto.setEnabled(False)
            return
        self.mini.setPixmap(
            QPixmap.fromImage(self.thumbs[pos]).scaled(
                self.mini.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        )
        number = self.tracks[pos].saved(self.fields(pos))
        self.chosen.setText("Automatic" if number is None else f"Frame {number + 1:,}")
        self.auto.setEnabled(number is not None)

    def edit_scene(self, pos, show=True):
        idx = self.indices[pos]
        fields = self.cfg["clips"].get(menu.clip_key(self.data, idx), {})
        self.name.setText(fields.get("title", ""))
        number = self.data["scene_labels"][idx][1] if self.groups else idx
        self.name.setPlaceholderText(f"Clip {number + 1:02}")
        self.date.setText(fields.get("date", ""))
        self.thumbnail_status()
        if show:
            if self.playing is not None:
                self.review_scene()
            else:
                self.open_page(f"page{pos // menu.PER_PAGE + 1}", f"clip{pos + 1}", focus=False)

    def update_scene(self):
        pos = self.scene.currentIndex()
        key = menu.clip_key(self.data, self.indices[pos])
        self.cfg["clips"].setdefault(key, {}).update(
            title=self.name.text().strip(), date=self.date.text().strip()
        )
        self.scene.setItemText(pos, self.scene_label(pos))
        self.thumbnail_status()
        if self.playing is None:
            self.open_page(f"page{pos // menu.PER_PAGE + 1}", f"clip{pos + 1}", focus=False)
            self.delay.start()

    def suggest_titles(self):
        from title_dialog import TitleDialog

        if self.playing is not None and not self.reviewing:
            self.pause()
        dialog = TitleDialog(self)
        if dialog.exec():
            for pos, name in dialog.selections().items():
                key = menu.clip_key(self.data, self.indices[pos])
                self.cfg["clips"].setdefault(key, {})["title"] = name
                self.scene.setItemText(pos, self.scene_label(pos))
            pos = self.scene.currentIndex()
            self.edit_scene(pos, show=self.playing is None)
            self.refresh()
        dialog.deleteLater()

    def save(self):
        try:
            if self.groups:
                self.folder.mkdir(exist_ok=True, parents=True)
            engine.save_json(self.folder / menu.SETTINGS, self.cfg)
        except OSError as exc:
            QMessageBox.warning(self, "Could not save the menu", str(exc))
            return
        self.accept()

    def show_selection(self):
        if self.pages and self.playing is None:
            self.canvas.display(self.pages[self.current], self.focus_id)
            self.info.setText(
                "Click a button or use the arrow keys and Enter. Backspace goes back. M opens the top menu."
            )

    def select(self, key):
        if key != self.focus_id:
            self.focus_id = key
            self.show_selection()

    def sync_scene(self):
        if self.focus_id.startswith("clip"):
            pos = int(self.focus_id[4:]) - 1
            self.scene.blockSignals(True)
            self.scene.setCurrentIndex(pos)
            self.scene.blockSignals(False)
            self.edit_scene(pos, show=False)

    def open_page(self, name, key=None, focus=True):
        was_playing = self.playing is not None
        self.stop_playback()
        self.current = name
        self.focus_id = key or ("all" if name == "home" else self.pages[name].buttons[0].id)
        if was_playing:
            self.refresh()
        else:
            self.show_selection()
        if focus:
            self.sync_scene()
            self.canvas.setFocus()

    def move_selection(self, direction):
        if self.pages and self.playing is None:
            self.select(self.pages[self.current].moves[self.focus_id][direction])
            self.sync_scene()
            self.canvas.setFocus()

    def activate(self, key=None):
        if not self.pages or self.playing is not None:
            return
        key = key or self.focus_id
        self.focus_id = key
        self.sync_scene()
        action = next(b.action for b in self.pages[self.current].buttons if b.id == key)
        kind, _, target = action.partition(":")
        if kind == "menu":
            self.open_page(target)
        elif kind == "playall" or (kind == "title" and not self.groups):
            self.play_until = len(self.indices)
            self.play(0)
        elif kind == "title":
            start, count, _ = self.groups[int(target[4:]) - 1]
            self.play_until = start + count
            self.play(start)
        else:
            self.play_until = 0
            self.play(int(target[5:]) - 1)

    def review_scene(self):
        pos = self.scene.currentIndex()
        self.current, self.focus_id = f"page{pos // menu.PER_PAGE + 1}", f"clip{pos + 1}"
        self.play_until = 0
        self.play(pos, review=True)

    def play(self, pos, review=False):
        self.delay.stop()
        self.stop_playback()
        self.scene.blockSignals(True)
        self.scene.setCurrentIndex(pos)
        self.scene.blockSignals(False)
        self.edit_scene(pos, show=False)
        self.advancing = False
        self.started = False
        self.track = self.tracks[pos]
        self.timeline.setRange(0, self.track.count - 1)
        self.zoom.setVisible(self.track.count > self.track.rate * 10)
        self.playing = pos
        self.timeline.setPageStep(max(1, round(self.track.rate * 10)))
        self.source.setEnabled(False)
        self.review.setText("Show current thumbnail")
        index = self.data["scene_labels"][pos][1] if self.groups else self.indices[pos]
        self.heading.setText(f"Scene {pos + 1:02} of {len(self.indices)}   ·   Clip {index + 1:02}")
        for w in [*self.arrows, self.enter_button]:
            w.hide()
        for w in [
            self.pause_button,
            self.timeline,
            self.strip,
            self.prev_frame,
            self.next_frame,
            self.pick,
        ]:
            w.show()
        chosen = self.track.saved(self.fields(pos))
        if chosen is None:
            chosen = self.track.automatic(self.lengths[pos])
        self.loader.begin(self.track, chosen, self.thumbs[pos])
        if self.zoom.currentData():
            self.zoom_around(chosen if review else 0)
        self.still.display(None)
        if review:
            self.seek(chosen)
            self.timeline.setFocus()
        else:
            self.loader.pump()
            self.play_from(0)

    def change_zoom(self):
        if self.playing is not None:
            self.zoom_around(self.timeline.value())
            self.loader.pump()
            self.timeline.setFocus()

    def zoom_around(self, number):
        span = round(self.zoom.currentData() * self.track.rate) or self.track.count
        span = min(span, self.track.count)
        first = min(max(0, number - span // 2), self.track.count - span)
        last = first + span - 1
        self.timeline.blockSignals(True)
        self.timeline.setRange(first, last)
        self.timeline.blockSignals(False)
        self.loader.window(first, last)

    def set_position(self, number):
        if not self.timeline.minimum() <= number <= self.timeline.maximum():
            self.zoom_around(number)
            self.loader.pump()
        self.timeline.blockSignals(True)
        self.timeline.setValue(number)
        self.timeline.blockSignals(False)
        self.prev_frame.setEnabled(number > 0)
        self.next_frame.setEnabled(number < self.track.count - 1)
        ms = round(number * 1000 / self.track.rate)
        total = round(self.track.count * 1000 / self.track.rate)
        tape = round(self.ranges[self.playing][0] * 1000) + ms
        self.info.setText(
            f"{timecode(ms)} / {timecode(total)}    ·    Frame {number + 1:,} of {self.track.count:,}"
            f"    ·    Tape {timecode(tape)}" + ("    ·    Restored still" if self.reviewing else "")
        )

    def step(self, delta):
        number = self.timeline.value() if self.reviewing else self.playing_frame()
        self.seek(max(0, min(self.track.count - 1, number + delta)))
        self.timeline.setFocus()

    def seek(self, number, reset=False):
        if self.playing is None:
            return
        self.advancing = False
        self.started = False
        self.reviewing = True
        if self.player and self.player.isPlaying():
            self.player.pause()
        self.stack.setCurrentWidget(self.still)
        self.pause_button.setText("Play")
        self.pick.setText("Use this frame")
        self.pick.setEnabled(False)
        self.displayed = None
        self.reset_pending = reset
        self.save_button.setEnabled(bool(self.pages) and not reset)
        self.set_position(number)
        self.loader.request(number)

    def frame_ready(self, number, image, error):
        if not self.reviewing:
            return
        self.still.display(image)
        if number != self.timeline.value():
            return
        if error:
            self.save_button.setEnabled(bool(self.pages))
            self.info.setText(error)
            return
        self.displayed = image
        self.pick.setEnabled(True)
        if self.reset_pending:
            self.use_frame(automatic=True)

    def reset_thumbnail(self):
        pos = self.scene.currentIndex()
        if self.playing is None:
            self.review_scene()
        self.seek(self.track.automatic(self.lengths[pos]), reset=True)

    def use_frame(self, automatic=False):
        if not self.reviewing:
            self.pause()
            return
        if self.displayed is None:
            return
        pos = self.playing
        key = menu.clip_key(self.data, self.indices[pos])
        fields = self.cfg["clips"].setdefault(key, {})
        if automatic:
            fields.pop("thumbnail_frame", None)
            fields.pop("thumbnail_rate", None)
        else:
            fields.update(thumbnail_frame=self.timeline.value(), thumbnail_rate=str(self.track.rate))
        self.thumbs[pos] = self.displayed
        self.thumbnail_status()
        self.pick.setText("Automatic" if automatic else "Selected ✓")
        self.pick.setEnabled(False)
        self.reset_pending = False
        self.save_button.setEnabled(True)

    def play_from(self, number):
        self.reviewing = False
        self.save_button.setEnabled(bool(self.pages))
        self.loader.pending = None
        self.set_position(number)
        self.pick.setText("Freeze frame")
        self.pick.setEnabled(True)
        if self.player is None:
            self.player = QMediaPlayer(self)
            self.audio = QAudioOutput(self)
            self.player.setAudioOutput(self.audio)
            self.video = QVideoWidget()
            self.stack.addWidget(self.video)
            self.player.setVideoOutput(self.video)
            self.player.mediaStatusChanged.connect(self.media_status)
            self.player.errorOccurred.connect(self.media_error)
            self.player.positionChanged.connect(self.position_changed)
        pos = self.playing
        original = self.source.currentData()
        path = self.originals[pos] if original else self.paths[pos]
        a, b = self.ranges[pos]
        self.start_ms, self.end_ms = (round(a * 1000), round(b * 1000)) if original else (0, None)
        self.seek_ms = self.start_ms + round(number * 1000 / self.track.rate)
        self.stack.setCurrentWidget(self.video)
        self.video.setFocus()
        self.pause_button.setText("Pause")
        url = QUrl.fromLocalFile(str(path.resolve()))
        if self.player.source() == url and self.player.isSeekable():
            self.start_media()
        else:
            self.player.setSource(url)

    def start_media(self):
        self.player.setPosition(self.seek_ms)
        self.started = True
        self.player.play()

    def media_status(self, status):
        if self.playing is None or self.reviewing:
            return
        if status == QMediaPlayer.LoadedMedia and not self.started:
            self.start_media()
        elif status == QMediaPlayer.EndOfMedia and self.started:
            self.advance()

    def position_changed(self, pos):
        if self.playing is None or not self.started:
            return
        if self.end_ms and pos >= self.end_ms:
            self.advance()
        else:
            self.set_position(self.track.index((pos - self.start_ms) / 1000))

    def advance(self):
        if self.advancing:
            return
        self.advancing = True
        pos = self.playing
        QTimer.singleShot(0, lambda: self.next_clip(pos))

    def next_clip(self, pos):
        if self.playing != pos or self.stop.is_set() or not self.advancing:
            return
        if pos + 1 < self.play_until:
            self.play(pos + 1)
        elif self.play_until:
            self.open_page("home")
        else:
            self.back()

    def media_error(self, error, reason):
        if self.playing is not None and not self.reviewing:
            self.open_page(self.current)
            self.info.setText(f"Cannot preview this video. {reason}")

    def playing_frame(self):
        # The player clock may be a few frames ahead of the displayed picture.
        frame = self.video.videoSink().videoFrame()
        ms = (
            frame.startTime() / 1000
            if frame.isValid() and frame.startTime() >= 0
            else self.player.position()
        )
        return self.track.index((ms - self.start_ms) / 1000) if self.started else self.timeline.value()

    def pause(self):
        if self.playing is None:
            return
        if self.reviewing:
            self.play_from(self.timeline.value())
        else:
            self.seek(self.playing_frame())
            self.timeline.setFocus()

    def stop_playback(self):
        if self.playing is not None:
            self.playing = None
            self.reviewing = False
            self.loader.clear()
            if self.player:
                self.player.stop()
                self.player.setSource(QUrl())
            self.stack.setCurrentWidget(self.canvas)
            self.heading.setText("Menu preview")
            self.zoom.hide()
            self.review.setText("Review && choose thumbnail")
            for w in [
                self.pause_button,
                self.timeline,
                self.strip,
                self.prev_frame,
                self.next_frame,
                self.pick,
            ]:
                w.hide()
            self.source.setEnabled(True)
            for w in [*self.arrows, self.enter_button]:
                w.show()

    def back(self):
        if self.playing is not None and self.current != "home":
            self.open_page(self.current, self.focus_id)
        else:
            self.open_page("home")

    def cleanup(self):
        self.stop.set()
        self.delay.stop()
        self.stop_playback()

    def keyPressEvent(self, event):
        key = event.key()
        directions = {Qt.Key_Left: "left", Qt.Key_Right: "right", Qt.Key_Down: "down", Qt.Key_Up: "up"}
        if self.playing is not None and key in (Qt.Key_Left, Qt.Key_Right):
            self.step(-1 if key == Qt.Key_Left else 1)
        elif key in directions:
            self.move_selection(directions[key])
        elif key in (Qt.Key_Return, Qt.Key_Enter):
            if isinstance(self.focusWidget(), QLineEdit):
                (self.canvas if self.playing is None else self.timeline).setFocus()
            else:
                self.activate()
        elif key == Qt.Key_M:
            self.open_page("home")
        elif key in (Qt.Key_Backspace, Qt.Key_Back, Qt.Key_Escape):
            if key == Qt.Key_Escape and self.current == "home" and self.playing is None:
                self.reject()
            else:
                self.back()
        elif key == Qt.Key_Space and self.playing is not None:
            self.pause()
        else:
            super().keyPressEvent(event)
