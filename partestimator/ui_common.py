"""Small Qt helpers shared by both tools (imported lazily; Qt required).

  NestedPicker        one dropdown you can type in; its arrow opens a menu of
                      groups, each with its items in a submenu (materials,
                      extrusion profiles)
  material_picker()   a NestedPicker filled from the material library
  guard_wheel()       stop the mouse wheel changing inputs as you scroll past
                      (any input in the application, windows made later too)
  make_copyable()     a table whose selected cells copy out as a spreadsheet
                      range (Ctrl+C, or right-click > Copy)
"""
from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, QObject, QPoint, QStringListModel, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QKeySequence
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QCompleter,
    QHBoxLayout,
    QMenu,
    QSlider,
    QTabBar,
    QTableWidget,
    QWidget,
)
from shiboken6 import isValid

#: (value, label shown in the item list)
Item = tuple[str, str]


class _MenuCombo(QComboBox):
    """An editable combo whose arrow opens the owner's nested menu in place
    of the usual flat list."""

    def __init__(self, owner: NestedPicker):
        super().__init__(owner)
        self._owner = owner

    def showPopup(self) -> None:  # noqa: N802 -- Qt override
        self._owner.show_menu()


class NestedPicker(QWidget):
    """One dropdown for a two-level list, such as material family -> alloy.

    Type in it to search everything ("7075", "stainless 304"): matches drop
    down below as you type, and Enter takes the first. Click the arrow for a
    menu of groups, each opening a submenu of its items. Typing while that
    menu is open goes straight to the search.

    Offers the same `currentText()`, `setCurrentText()` and
    `currentTextChanged(str)` as a QComboBox, in full values (e.g.
    "Aluminum 6061-T6"). The signal fires only when a value is picked, never
    on a half-typed search.

    `display` turns a value into the words shown for it in the box and the
    search results, for values that are keys rather than names; each must
    give a different text.
    """

    currentTextChanged = Signal(str)

    MAX_MATCHES = 40

    def __init__(self, groups: list[tuple[str, list[Item]]],
                 matcher: Callable[[str, str], bool],
                 search_text: Callable[[str], str] | None = None,
                 placeholder: str = "Type to search, or pick from the list",
                 display: Callable[[str], str] | None = None,
                 parent=None):
        super().__init__(parent)
        self._matcher = matcher
        self._search_text = search_text or (lambda v: v)
        self._display = display or (lambda v: v)
        self._value_of: dict[str, str] = {}     # shown text -> value
        self._groups: list[tuple[str, list[Item]]] = []
        self._group_of: dict[str, str] = {}
        self._value = ""
        self.menu: QMenu | None = None

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        self.combo = _MenuCombo(self)
        self.combo.setEditable(True)
        self.combo.setInsertPolicy(QComboBox.NoInsert)
        self.combo.setMinimumContentsLength(18)
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        lay.addWidget(self.combo)

        self.line = self.combo.lineEdit()
        self.line.setPlaceholderText(placeholder)
        self._matches = QStringListModel(self)
        self._completer = QCompleter(self._matches, self)
        self._completer.setCompletionMode(QCompleter.UnfilteredPopupCompletion)
        self._completer.setCaseSensitivity(Qt.CaseInsensitive)
        self._completer.setMaxVisibleItems(15)
        self._completer.popup().setObjectName("completerPopup")
        # On the line edit itself: QComboBox.setCompleter would also tie the
        # completer to the combo's own (empty) item list.
        self.line.setCompleter(self._completer)
        self.line.textEdited.connect(self._on_search_edited)
        self.line.returnPressed.connect(self._on_return)
        self.line.editingFinished.connect(self._restore_text)
        self._completer.activated[str].connect(self._on_completion)
        self.line.installEventFilter(self)

        self.set_groups(groups)

    # -- combo-like API --------------------------------------------------

    def currentText(self) -> str:  # noqa: N802 -- Qt naming, drop-in for QComboBox
        return self._value

    def setCurrentText(self, value: str) -> None:  # noqa: N802
        if value in self._group_of:
            self.commit(value)

    def setToolTip(self, text: str) -> None:  # noqa: N802
        super().setToolTip(text)
        self.combo.setToolTip(text)

    def set_groups(self, groups: list[tuple[str, list[Item]]]) -> None:
        """Replace everything on offer, keeping the current value when it is
        still there. When it is gone, the first item is taken, and
        `currentTextChanged` says so."""
        self._groups = [(g, list(items)) for g, items in groups if items]
        self._group_of = {v: g for g, items in self._groups for v, _ in items}
        self._value_of = {self._display(v): v for v in self._group_of}
        values = self.values()
        if self._value not in self._group_of and values:
            self.commit(values[0])
        else:
            self._restore_text()

    def values(self) -> list[str]:
        return [v for _, items in self._groups for v, _ in items]

    def matches(self, query: str) -> list[str]:
        return [v for v in self.values() if self._matcher(query, self._search_text(v))]

    def group_of(self, value: str) -> str | None:
        return self._group_of.get(value)

    def display_text(self, value: str) -> str:
        return self._display(value) if value else ""

    def commit(self, value: str) -> None:
        """Make `value` the current one, if it is on offer."""
        if value not in self._group_of:
            self._restore_text()
            return
        changed = value != self._value
        self._value = value
        self._matches.setStringList([])
        self._completer.popup().hide()
        self._restore_text()
        if changed:
            self.currentTextChanged.emit(value)

    # -- the nested menu -------------------------------------------------

    def build_menu(self) -> QMenu:
        """Groups, each a submenu of its items; the current item is ticked
        and its group shown in bold."""
        menu = QMenu(self)
        menu.setMinimumWidth(self.combo.width())
        current_group = self._group_of.get(self._value)
        for group, items in self._groups:
            if len(items) == 1 and items[0][1] == group:
                parent = menu                   # e.g. "Other": no submenu of one
            else:
                parent = menu.addMenu(group)
                parent.setToolTipsVisible(True)
                if group == current_group:
                    f = QFont(parent.menuAction().font())
                    f.setBold(True)
                    parent.menuAction().setFont(f)
            for value, label in items:
                act = parent.addAction(label)
                act.setCheckable(True)
                act.setChecked(value == self._value)
                if label != self._display(value):
                    act.setToolTip(self._display(value))
                act.triggered.connect(lambda _=False, v=value: self.commit(v))
        menu.installEventFilter(self)
        return menu

    def show_menu(self) -> None:
        if self.menu is not None:
            self.menu.close()
        self.menu = self.build_menu()
        self.menu.aboutToHide.connect(self._menu_closed)
        self.menu.popup(self.combo.mapToGlobal(QPoint(0, self.combo.height())))

    def _menu_closed(self) -> None:
        menu, self.menu = self.menu, None
        if menu is not None:
            menu.deleteLater()

    # -- typing ----------------------------------------------------------

    def eventFilter(self, obj, event):  # noqa: N802 -- Qt override
        et = event.type()
        if isinstance(obj, QMenu) and et == QEvent.KeyPress:
            # A letter or digit typed into the open menu starts a search.
            text = event.text()
            if text and text.isprintable() and not text.isspace():
                obj.close()
                self.line.setFocus(Qt.PopupFocusReason)
                self.line.setText(text)
                self._on_search_edited(text)
                return True
        elif obj is self.line and et == QEvent.FocusIn:
            # Typing replaces what is there rather than adding to it.
            QTimer.singleShot(0, self.line.selectAll)
        elif obj is self.line and et == QEvent.KeyPress and event.key() == Qt.Key_Escape:
            self._matches.setStringList([])
            self._completer.popup().hide()
            self._restore_text()
            self.line.selectAll()
            return True
        return super().eventFilter(obj, event)

    def _on_search_edited(self, text: str) -> None:
        query = text.strip()
        found = self.matches(query)[: self.MAX_MATCHES] if query else []
        self._matches.setStringList([self._display(v) for v in found])
        if found:
            self._completer.setCompletionPrefix("")
            self._completer.complete()
        else:
            self._completer.popup().hide()

    def _on_completion(self, shown: str) -> None:
        self.commit(self._value_of.get(shown, shown))

    def _on_return(self) -> None:
        text = self.line.text().strip()
        if text in self._value_of:
            self.commit(self._value_of[text])
            return
        found = self.matches(text) if text else []
        self.commit(found[0] if found else self._value)

    def _restore_text(self) -> None:
        """Show the current value again, dropping any unfinished search."""
        # editingFinished can arrive while the window is being torn down.
        if not (isValid(self.line) and isValid(self._completer)):
            return
        if self._completer.popup().isVisible():
            return
        shown = self.display_text(self._value)
        if self.line.text() != shown:
            self.line.setText(shown)
        self.line.setCursorPosition(0)


def material_picker(names: list[str], extra: list[str] | None = None) -> NestedPicker:
    """One dropdown: type to search ("7075", "stainless 304", "inconel", or
    an old short key such as "CRS"), or open it for family -> alloy menus."""
    from . import materials_db as db

    order = db.families()
    by_family: dict[str, list[Item]] = {f: [] for f in order}
    for n in names:
        rec = db.get(n)
        fam = rec.family if rec else "Other"
        label = n
        if label.lower().startswith(fam.lower() + " "):
            label = label[len(fam) + 1:]        # "Aluminum 6061-T6" -> "6061-T6"
        by_family.setdefault(fam, []).append((n, label))
    for n in extra or []:
        by_family.setdefault("Other", []).append((n, n))
    groups = [(f, by_family[f]) for f in by_family if by_family[f]]
    return NestedPicker(groups, db.token_match, db.search_text,
                        placeholder="Type a material, e.g. 7075 or stainless 304")


# ---------------------------------------------------------------------------
# mouse wheel
# ---------------------------------------------------------------------------


class _WheelGuard(QObject):
    """Turns a wheel event over an input into a scroll of the panel it sits in.

    Without this, scrolling down a long settings panel changes whatever
    dropdown or number happens to pass under the pointer -- a quiet way to
    enter a wrong value. Inputs still change by clicking, typing and the
    arrow keys.

    Installed on the application, so it covers every window and dialog and
    every input made after the window was built (table cells, rows added
    later, the tuning window), not only the ones there when it was set up.
    """

    def eventFilter(self, obj, event):  # noqa: N802 -- Qt override
        et = event.type()
        if et == QEvent.Polish:
            # An input made after guard_wheel ran: the wheel must not give
            # it focus either (Qt does that before any filter sees the wheel).
            if isinstance(obj, GUARDED) and obj.focusPolicy() == Qt.WheelFocus:
                obj.setFocusPolicy(Qt.StrongFocus)
            return False
        if et != QEvent.Wheel or not isinstance(obj, QWidget):
            return False
        guarded = guarded_input(obj)
        if guarded is None:
            return False
        bar = _scroll_bar_for(guarded)
        if bar is not None:
            QApplication.sendEvent(bar, event)
        return True


def _scroll_bar_for(w: QWidget):
    """The vertical scroll bar of the nearest panel round `w` that can
    scroll, within its window; None when nothing round it scrolls."""
    w = w.parentWidget()
    while w is not None:
        if isinstance(w, QAbstractScrollArea):
            bar = w.verticalScrollBar()
            if bar is not None and bar.isVisible() and bar.maximum() > bar.minimum():
                return bar
        if w.isWindow():
            return None
        w = w.parentWidget()
    return None


#: Inputs the wheel must not change. A tab bar is here too: the wheel over
#: it flips between tabs.
GUARDED = (QComboBox, QAbstractSpinBox, QSlider, QTabBar)


def guarded_input(w: QWidget) -> QWidget | None:
    """The input `w` is, or is part of (a spin box's text, an editable
    dropdown's text), within its own window; None for anything else. A
    dropdown's open list is a window of its own, so it still scrolls."""
    while w is not None:
        if isinstance(w, GUARDED):
            return w
        if w.isWindow():
            return None
        w = w.parentWidget()
    return None


def install_wheel_guard(app: QApplication | None = None) -> QObject | None:
    """Guard every input in the application against the wheel (once)."""
    app = app or QApplication.instance()
    if app is None:
        return None
    guard = getattr(app, "_pe_wheel_guard", None)
    if guard is None or not isValid(guard):
        guard = _WheelGuard(app)
        app.installEventFilter(guard)
        app._pe_wheel_guard = guard
    return guard


def guard_wheel(root: QWidget) -> int:
    """Stop the wheel changing any dropdown, number box, slider or tab under
    `root` -- and, through the application-wide guard, any input anywhere,
    made now or later. Returns how many inputs under `root` there are now."""
    install_wheel_guard()
    n = 0
    for w in root.findChildren(QWidget):
        if isinstance(w, GUARDED):
            # Wheel no longer gives focus either; a click or Tab does.
            if w.focusPolicy() == Qt.WheelFocus:
                w.setFocusPolicy(Qt.StrongFocus)
            n += 1
    return n


# ---------------------------------------------------------------------------
# copying table cells out to a spreadsheet
# ---------------------------------------------------------------------------

def cell_text(table: QTableWidget, row: int, col: int) -> str:
    """What a cell shows: a dropdown's text, a tick as yes/no, else the item's
    text."""
    w = table.cellWidget(row, col)
    if w is not None:
        if isinstance(w, QComboBox):
            return w.currentText()
        text = getattr(w, "text", None)
        return text() if callable(text) else ""
    item = table.item(row, col)
    if item is None:
        return ""
    text = item.text()
    if not text and item.flags() & Qt.ItemIsUserCheckable:
        return "yes" if item.checkState() == Qt.Checked else "no"
    return text.strip()


def selection_tsv(table: QTableWidget, headers: bool = False) -> str:
    """The selected cells as tab-separated rows, the way a spreadsheet pastes
    them: the rectangle round the selection, unselected cells left blank,
    hidden rows and columns left out."""
    indexes = table.selectedIndexes()
    if not indexes:
        return ""
    picked = {(i.row(), i.column()) for i in indexes}
    rows = sorted({r for r, _c in picked if not table.isRowHidden(r)})
    cols = sorted({c for _r, c in picked if not table.isColumnHidden(c)})
    if not rows or not cols:
        return ""
    rows = [r for r in range(rows[0], rows[-1] + 1) if not table.isRowHidden(r)]
    cols = [c for c in range(cols[0], cols[-1] + 1) if not table.isColumnHidden(c)]
    lines = []
    if headers:
        lines.append("\t".join(
            (table.horizontalHeaderItem(c).text() if table.horizontalHeaderItem(c) else "")
            for c in cols))
    for r in rows:
        lines.append("\t".join(
            _clean(cell_text(table, r, c)) if (r, c) in picked else "" for c in cols))
    return "\n".join(lines)


def _clean(text: str) -> str:
    # A tab or newline inside a cell would split it in the spreadsheet.
    return " ".join(text.split())


class _TableCopy(QObject):
    """Ctrl+C on a table copies the whole selection, not just the current
    cell (and wins over a table that starts editing on any key)."""

    def __init__(self, table: QTableWidget):
        super().__init__(table)
        self.table = table

    def eventFilter(self, obj, event):  # noqa: N802 -- Qt override
        kind = event.type()
        if kind in (QEvent.ShortcutOverride, QEvent.KeyPress) and \
                event.matches(QKeySequence.Copy):
            if kind == QEvent.KeyPress:
                copy_selection(self.table)
            event.accept()
            return True
        return False


def copy_selection(table: QTableWidget, headers: bool = False) -> str:
    text = selection_tsv(table, headers)
    if text:
        QApplication.clipboard().setText(text)
    return text


def make_copyable(table: QTableWidget) -> QTableWidget:
    """Let any block of cells be selected (click-drag, Shift and Ctrl
    clicks, a column header for a whole column) and copied out with Ctrl+C or
    right-click > Copy, pasting into Excel as the same block."""
    from PySide6.QtWidgets import QAbstractItemView

    table.setSelectionMode(QAbstractItemView.ExtendedSelection)
    table.setSelectionBehavior(QAbstractItemView.SelectItems)
    table.installEventFilter(_TableCopy(table))
    table.setContextMenuPolicy(Qt.CustomContextMenu)

    def menu(pos):
        m = QMenu(table)
        has = bool(table.selectedIndexes())
        a = m.addAction("Copy", lambda: copy_selection(table))
        a.setShortcut(QKeySequence.Copy)
        a.setEnabled(has)
        m.addAction("Copy with headers", lambda: copy_selection(table, True)).setEnabled(has)
        m.addSeparator()
        m.addAction("Select all", table.selectAll)
        m.exec(table.viewport().mapToGlobal(pos))

    table.customContextMenuRequested.connect(menu)
    return table


# ---------------------------------------------------------------------------
# mesh units
# ---------------------------------------------------------------------------

def mesh_units_needed(path) -> tuple[bool, object]:
    """(True, extents in file units) when `path` is a mesh that carries no
    units, (False, None) otherwise (exact files, 3MF and glTF say their own;
    an unreadable file is left for the analysis to report)."""
    import numpy as np

    from . import cadio
    from .cadio import meshfiles

    if cadio.kind_of(path) != cadio.MESH:
        return False, None
    try:
        pts, _t, declared = meshfiles.read_raw(path)
    except Exception:  # noqa: BLE001
        return False, None
    if declared is not None or not len(pts):
        return False, None
    finite = pts[np.isfinite(pts).all(axis=1)]
    return True, (np.ptp(finite, axis=0) if len(finite) else np.zeros(3))


def ask_mesh_units(parent, path, settings=None) -> tuple[bool, str | None]:
    """How to read the numbers in `path`: (go ahead, units or None for the
    file's own). Asks only for a mesh with no units, and only when Settings
    says to ask; "Always" saves the answer to Settings."""
    from pathlib import Path

    from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QDialog, QDialogButtonBox,
                                   QLabel, QRadioButton, QVBoxLayout)

    from .cadio import UNIT_NAMES, UNITS, guess_units
    from .settings import Settings

    needed, ext = mesh_units_needed(path)
    if not needed:
        return True, None
    settings = settings or Settings.load()
    if settings.mesh_units != "ask":
        return True, settings.mesh_units

    dlg = QDialog(parent)
    dlg.setWindowTitle("Mesh units")
    lay = QVBoxLayout(dlg)
    name = Path(path).name
    lay.addWidget(QLabel(f"<b>{name}</b> carries no units. How should its numbers be read?"))
    group = QButtonGroup(dlg)
    guess = guess_units(ext)
    buttons = {}
    for u in ("mm", "in", "cm", "m"):
        mm = [float(v) * UNITS[u] for v in ext]
        size = " x ".join(f"{v:.4g}" for v in ext)
        b = QRadioButton(f"{UNIT_NAMES[u].capitalize()}: {size} {u}  "
                         f"(= {mm[0] / 25.4:.3g} x {mm[1] / 25.4:.3g} x {mm[2] / 25.4:.3g} in)")
        group.addButton(b)
        lay.addWidget(b)
        buttons[u] = b
    buttons[guess].setChecked(True)
    always = QCheckBox("Always read these files this way (change in Settings)")
    lay.addWidget(always)
    box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    box.accepted.connect(dlg.accept)
    box.rejected.connect(dlg.reject)
    lay.addWidget(box)
    dlg._buttons = buttons                # for tests
    dlg._always = always
    if dlg.exec() != QDialog.Accepted:
        return False, None
    units = next(u for u, b in buttons.items() if b.isChecked())
    if always.isChecked():
        settings.mesh_units = units
        try:
            settings.save()
        except OSError:
            pass
    return True, units
