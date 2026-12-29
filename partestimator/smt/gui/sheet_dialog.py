"""The title block questions asked before writing a setup sheet."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)

from .setup_sheet import SheetInfo


class SetupSheetDialog(QDialog):
    """Part number, revision, description and quantity for the title block.
    Material, thickness, grain and the blank size come from the part."""

    def __init__(self, info: SheetInfo, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Setup sheet")
        self._source = info.source
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.part_no = QLineEdit(info.part_no)
        self.rev = QLineEdit(info.rev)
        self.rev.setMaximumWidth(80)
        self.description = QLineEdit(info.description)
        self.qty = QLineEdit(info.qty)
        self.qty.setMaximumWidth(120)
        form.addRow("Part no:", self.part_no)
        form.addRow("Rev:", self.rev)
        form.addRow("Description:", self.description)
        form.addRow("Quantity:", self.qty)
        lay.addLayout(form)
        note = QLabel(
            "Material, thickness, grain and the blank size come from the part. "
            "Anything left blank is left blank on the sheet.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#555;")
        lay.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.resize(460, self.sizeHint().height())

    def info(self) -> SheetInfo:
        return SheetInfo(
            part_no=self.part_no.text().strip(), rev=self.rev.text().strip(),
            description=self.description.text().strip(), qty=self.qty.text().strip(),
            source=self._source)
