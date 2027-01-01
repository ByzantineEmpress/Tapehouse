"""Review local title suggestions before applying any to the menu."""

import threading

from PySide6.QtCore import QObject, QSettings, Qt, QThreadPool, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

import b70
import engine
import title_ai


def open_settings():
    ini = engine.portable_settings_path()
    if ini is not None:
        return QSettings(str(ini), QSettings.IniFormat)
    return QSettings("Tapehouse", "Recorder")


class Events(QObject):
    progress = Signal(str)
    suggestion = Signal(int, object)
    done = Signal(str)


class TitleDialog(QDialog):
    def __init__(self, editor):
        super().__init__(editor)
        self.setWindowTitle("Suggest scene titles")
        self.resize(880, 585)
        self.tracks = editor.tracks
        self.results = editor.suggestions
        self.failures = {}
        self.context = "\n".join(str(editor.data.get(k) or "") for k in ("title", "notes")).strip()
        self.titles = [editor.fields(i).get("title", "") for i in range(len(self.tracks))]
        self.stop = None
        self.closing = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)

        def label(text, style):
            widget = QLabel(text)
            widget.setWordWrap(True)
            widget.setTextFormat(Qt.PlainText)
            widget.setObjectName(style)
            layout.addWidget(widget)
            return widget

        label("Suggest scene titles", "heading")
        self.prefs = open_settings()
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.source = QComboBox()
        self.source.addItem("This PC · pictures")
        if b70.HOST:
            self.source.addItem("SSH worker · pictures and speech")
            self.source.setCurrentIndex(int(self.prefs.value("title_source", "ssh") == "ssh"))
        controls.addWidget(self.source)
        self.port = QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setPrefix("Port ")
        self.port.setValue(int(self.prefs.value("title_port", 8080)))
        self.port.setAccessibleName("Local vision server port")
        self.model = QLineEdit(self.prefs.value("title_model", ""))
        self.model.setPlaceholderText("Model ID · blank uses first available")
        self.model.setAccessibleName("Local vision model ID")
        controls.addWidget(self.port)
        controls.addWidget(self.model, 1)
        self.help_text = label("", "caption")
        self.source.currentIndexChanged.connect(self.update_source)
        self.update_source()
        self.notes = QCheckBox("Include the tape title and notes as context")
        self.notes.setEnabled(bool(self.context))
        layout.addWidget(self.notes)
        self.table = QTableWidget(len(self.tracks), 4)
        self.table.setHorizontalHeaderLabels(["Scene", "Current title", "Suggested title", "Use"])
        self.table.setObjectName("titles")
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(47)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setColumnWidth(0, 90)
        self.table.setColumnWidth(1, 215)
        self.table.setColumnWidth(3, 62)
        self.edits, self.checks = [], []
        layout.addWidget(self.table, 1)
        for i, title in enumerate(self.titles):
            self.table.setItem(i, 0, QTableWidgetItem(f"  {i + 1:02}"))
            self.table.setItem(i, 1, QTableWidgetItem(title or f"Clip {editor.indices[i] + 1:02}"))
            edit = QLineEdit()
            edit.setPlaceholderText("Awaiting analysis")
            edit.setMaxLength(60)
            edit.setAccessibleName(f"Suggested title for scene {i + 1}")
            edit.textEdited.connect(lambda value, row=i: self.edited(row, value))
            self.edits.append(edit)
            self.table.setCellWidget(i, 2, edit)
            check = QCheckBox()
            check.setAccessibleName(f"Use suggestion for scene {i + 1}")
            check.setEnabled(False)
            check.stateChanged.connect(self.update_apply)
            self.checks.append(check)
            self.table.setCellWidget(i, 3, check)
        self.reason = label("", "caption")
        self.reason.setMinimumHeight(46)
        self.status = label(
            "Analyze one scene or all included scenes. Existing titles start unchecked.", "hint"
        )
        actions = QHBoxLayout()
        layout.addLayout(actions)

        def button(text, action, style=""):
            widget = QPushButton(text)
            widget.setAutoDefault(False)
            widget.setObjectName(style)
            widget.setCursor(Qt.PointingHandCursor)
            widget.clicked.connect(action)
            actions.addWidget(widget)
            return widget

        self.one = button("Analyze scene", lambda: self.start([self.table.currentRow()]))
        self.all = button("Analyze all", lambda: self.start(list(range(len(self.tracks)))))
        self.cancel = button("Stop", self.cancel_analysis)
        self.cancel.hide()
        actions.addStretch()
        button("Cancel", self.reject, "plain")
        self.apply = button("Use checked titles", self.accept, "main")
        self.table.currentCellChanged.connect(self.describe)
        self.table.selectRow(editor.scene.currentIndex())
        for row, result in self.results.items():
            self.show_result(row, result)
        self.update_apply()

    def update_source(self):
        local = self.source.currentIndex() == 0
        self.port.setVisible(local)
        self.model.setVisible(local)
        self.help_text.setText(
            "Start an OpenAI-compatible vision server on this PC. Only sampled pictures and any "
            "context you select go to 127.0.0.1 on the port above."
            if local
            else "The SSH worker receives sampled pictures, scene audio and any context you select."
        )

    def edited(self, row, text):
        self.table.selectRow(row)
        empty_before = not self.checks[row].isEnabled()
        self.checks[row].setEnabled(bool(text.strip()))
        if not text.strip() or empty_before:
            self.checks[row].setChecked(bool(text.strip()) and not self.titles[row])
        self.update_apply()

    def describe(self):
        row = self.table.currentRow()
        self.one.setText(f"Analyze scene {row + 1:02}")
        result = self.results.get(row)
        if row in self.failures:
            self.reason.setText(self.failures[row])
        elif result:
            speech = (
                "Pictures only"
                if result.get("pictures_only")
                else ("Speech detected" if result["speech"] else "No clear speech")
            )
            if warning := result.get("audio_warning"):
                speech = f"{speech}  ·  {warning}"
            self.reason.setText(f"{result['frames']} pictures  ·  {speech}  ·  {result['reason']}")
        else:
            self.reason.setText("Select a scene to see what the AI noticed.")

    def update_apply(self):
        self.apply.setEnabled(self.stop is None and any(c.isChecked() for c in self.checks))

    def show_result(self, row, result):
        edit = self.edits[row]
        if result.get("retryable"):
            # Keep a previous suggestion, manual edits and the user's checkbox.
            self.failures[row] = result["reason"]
            edit.setPlaceholderText("No usable reply · try again")
            edit.setToolTip(result["reason"])
            self.describe()
            return
        self.failures.pop(row, None)
        edit.setToolTip("")
        self.results[row] = result
        edit.setText(result["title"])
        edit.setPlaceholderText("Not enough evidence")
        self.checks[row].setEnabled(bool(result["title"]))
        self.checks[row].setChecked(bool(result["title"]) and not self.titles[row])
        self.describe()

    def selections(self):
        return {
            i: self.edits[i].text().strip()
            for i, check in enumerate(self.checks)
            if check.isChecked() and self.edits[i].text().strip()
        }

    def start(self, rows):
        if self.stop or not rows or min(rows) < 0:
            return
        self.stop = stop = threading.Event()
        self.events = events = Events()
        events.progress.connect(self.status.setText)
        events.suggestion.connect(self.show_result)
        events.done.connect(self.finished_work)
        self.set_running(True)
        context = self.context if self.notes.isChecked() else ""
        local = self.source.currentIndex() == 0
        self.prefs.setValue("title_source", "local" if local else "ssh")
        self.prefs.setValue("title_port", self.port.value())
        self.prefs.setValue("title_model", self.model.text().strip())
        port = self.port.value() if local else None
        model = self.model.text().strip()
        tracks = self.tracks

        def work():
            failed = []
            for n, row in enumerate(rows, 1):
                prefix = f"Scene {row + 1:02}  ·  {n} of {len(rows)}  ·  "
                try:
                    result = title_ai.analyze(
                        tracks[row],
                        context,
                        stop,
                        lambda text, p=prefix: events.progress.emit(p + text),
                        local_port=port,
                        model=model,
                    )
                    if local:
                        result["pictures_only"] = True
                except InterruptedError:
                    events.done.emit("Stopped. Completed suggestions are available for review.")
                    return
                except (ValueError, OSError, RuntimeError, TypeError, AttributeError) as exc:
                    events.done.emit(prefix + str(exc))
                    return
                if result.get("retryable"):
                    failed.append(f"{row + 1:02}")
                events.suggestion.emit(row, result)
            if failed:
                label = "scene" if len(failed) == 1 else "scenes"
                scenes = ", ".join(failed[:10])
                if len(failed) > 10:
                    scenes += f" and {len(failed) - 10} more"
                events.done.emit(f"No usable reply for {label} {scenes}. Select a scene to retry it.")
            else:
                events.done.emit("Review the checked titles. Save menu in the editor to keep your changes.")

        QThreadPool.globalInstance().start(work)

    def set_running(self, running):
        for widget in (self.one, self.all, self.notes, self.source, self.port, self.model):
            widget.setDisabled(running or (widget is self.notes and not self.context))
        self.cancel.setVisible(running)
        self.cancel.setEnabled(running)
        for edit in self.edits:
            edit.setReadOnly(running)
        self.update_apply()

    def cancel_analysis(self):
        if self.stop:
            self.stop.set()
            self.cancel.setEnabled(False)
            self.status.setText("Stopping analysis…")

    def reject(self):
        if self.stop:
            self.closing = True
            self.cancel_analysis()
        else:
            super().reject()

    def finished_work(self, message):
        self.stop = None
        self.set_running(False)
        self.status.setText(message)
        if self.closing:
            super().reject()
