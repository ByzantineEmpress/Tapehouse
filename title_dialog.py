"""Review local title suggestions before applying any to the menu."""

import threading

from PySide6.QtCore import QObject, Qt, QThreadPool, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

import title_ai


class Events(QObject):
    progress = Signal(str)
    suggestion = Signal(int, object)
    done = Signal(str)


class TitleDialog(QDialog):
    def __init__(self, editor):
        super().__init__(editor)
        self.setWindowTitle("Suggest scene titles · B70")
        self.resize(880, 585)
        self.tracks = editor.tracks
        self.results = editor.suggestions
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
        label(
            "The B70 VM reviews sampled pictures and transcribes the restored audio locally. "
            "Edit any suggestion, then check the titles you want to use.",
            "caption",
        )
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
        if result:
            speech = "Speech detected" if result["speech"] else "No clear speech"
            self.reason.setText(f"{result['frames']} pictures  ·  {speech}  ·  {result['reason']}")
        else:
            self.reason.setText("Select a scene to see what the AI noticed.")

    def update_apply(self):
        self.apply.setEnabled(self.stop is None and any(c.isChecked() for c in self.checks))

    def show_result(self, row, result):
        self.results[row] = result
        edit = self.edits[row]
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
        tracks = self.tracks

        def work():
            for n, row in enumerate(rows, 1):
                prefix = f"Scene {row + 1:02}  ·  {n} of {len(rows)}  ·  "
                try:
                    result = title_ai.analyze(
                        tracks[row],
                        context,
                        stop,
                        lambda text, p=prefix: events.progress.emit(p + text),
                    )
                except InterruptedError:
                    events.done.emit("Stopped. Completed suggestions are available for review.")
                    return
                except (ValueError, OSError, RuntimeError, TypeError, AttributeError) as exc:
                    events.done.emit(prefix + str(exc))
                    return
                events.suggestion.emit(row, result)
            events.done.emit("Review the checked titles. Save menu in the editor to keep your changes.")

        QThreadPool.globalInstance().start(work)

    def set_running(self, running):
        for widget in (self.one, self.all, self.notes):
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
