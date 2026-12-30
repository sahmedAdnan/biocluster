"""The "Check names" window of the desktop app.

Shows the user's names beside the Tree of Life and GBIF. Only the ticked names
are used, and only after "Use the ticked names" (see annotation/name_check.py).
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

from biocluster.app import theme as T

COLUMNS = ("Use", "Your name", "Tree of Life", "GBIF", "Why")


class NameCheckDialog(QDialog):
    def __init__(self, check: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Check names")
        self.resize(900, 560)
        self.suggestions = check["suggestions"]
        self.changes = None          # label -> new parts, set when the user decides

        lay = QVBoxLayout(self)
        lay.setSpacing(10)
        lay.addWidget(self._text(check["summary"]))
        if check["gbif_failed"]:
            lay.addWidget(self._text("GBIF could not be reached for some names, "
                                     "so older names may be missing here."))

        self.table = QTableWidget(len(self.suggestions), len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        for row, s in enumerate(self.suggestions):
            tick = QTableWidgetItem()
            tick.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            tick.setCheckState(Qt.Checked if s["sure"] else Qt.Unchecked)
            self.table.setItem(row, 0, tick)
            for col, text in enumerate((s["yours"], s["tree_of_life"], s["gbif"] or "\u2013", s["why"]), 1):
                self.table.setItem(row, col, QTableWidgetItem(text))
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setStretchLastSection(True)
        header.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.table.setVisible(bool(self.suggestions))
        lay.addWidget(self.table, 1)

        left = check["not_found"]
        if left:
            label = self._text(f"{len(left)} names without a suggestion stay as they are "
                               "(rest the mouse here to see them).", small=True)
            label.setToolTip("\n".join(f"{n['label']}: {n['why']}" for n in left[:40])
                             + ("\n..." if len(left) > 40 else ""))
            lay.addWidget(label)
        lay.addWidget(self._text(check["note"], small=True))

        buttons = QHBoxLayout()
        self.btn_all = QPushButton("Tick all")
        self.btn_all.clicked.connect(self.tick_all)
        self.btn_keep = QPushButton("Keep my names")
        self.btn_keep.clicked.connect(lambda: self._decide({}))
        self.btn_use = QPushButton("Use the ticked names")
        self.btn_use.clicked.connect(lambda: self._decide(self.ticked()))
        self.btn_use.setDefault(True)
        buttons.addWidget(self.btn_all)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_keep)
        buttons.addWidget(self.btn_use)
        for b in (self.btn_all, self.btn_use):
            b.setVisible(bool(self.suggestions))
        lay.addLayout(buttons)

    @staticmethod
    def _text(text, small=False):
        label = QLabel(text)
        label.setWordWrap(True)
        if small:
            label.setStyleSheet(T.caption_qss())
        return label

    def tick_all(self):
        for row in range(self.table.rowCount()):
            self.table.item(row, 0).setCheckState(Qt.Checked)

    def ticked(self) -> dict:
        return {s["label"]: s["new"] for row, s in enumerate(self.suggestions)
                if self.table.item(row, 0).checkState() == Qt.Checked}

    def _decide(self, changes):
        self.changes = changes
        self.accept()
