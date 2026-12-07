"""A 3D look at every body of a multi-body file, before any is analysed.

The body dialog lists the bodies by name and size; this shows them where
the file places them, so the part can be told from the bolts and fixtures
round it by eye. Turn the view by dragging, zoom with the wheel, and click a
body to choose it. The chosen body is drawn solid blue and the rest as
faint glass; with "All bodies" each body gets a colour of its own, matching
the swatch beside its name in the list.

The meshes are light (cadio.bodies.list_bodies(preview=True)): made in the
worker process while the file is read, so opening the dialog costs nothing
more than drawing them. Qt and PyVista are required.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

#: One colour per body when they are all shown (repeats past ten).
PALETTE = ("#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2", "#edc948",
           "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac")
CHOSEN = "#1d4ed8"
OTHERS = "#9ca3af"
OTHERS_OPACITY = 0.18
CLICK_TOLERANCE_PX = 4


def has_preview(bodies: list[dict]) -> bool:
    return any(len(b.get("preview_triangles", ())) for b in bodies)


def body_colour(index: int) -> str:
    return PALETTE[index % len(PALETTE)]


def swatch(colour: str, size: int = 12) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(QColor(colour))
    return QIcon(pix)


def _key(actor) -> str:
    """The same key for an actor however VTK hands it back."""
    try:
        return actor.GetAddressAsString("vtkActor")
    except Exception:  # noqa: BLE001
        return str(id(actor))


class BodyPreview(QWidget):
    """Every body of a file in one 3D view; `bodyClicked(index)` when one is
    clicked."""

    bodyClicked = Signal(int)

    def __init__(self, bodies: list[dict], parent=None):
        super().__init__(parent)
        import pyvista as pv
        from pyvistaqt import QtInteractor

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(self)
        self.plotter.set_background("white")
        self.plotter.enable_parallel_projection()
        lay.addWidget(self.plotter, 1)
        hint = QLabel("Drag to turn, wheel to zoom, click a body to choose it.")
        hint.setStyleSheet("color:#6b7280;")
        lay.addWidget(hint)

        self.meshes: list = []
        for b in bodies:
            p = np.asarray(b.get("preview_points", np.zeros((0, 3))), dtype=float)
            t = np.asarray(b.get("preview_triangles", np.zeros((0, 3))), dtype=np.int64)
            if len(t):
                faces = np.hstack([np.full((len(t), 1), 3, dtype=np.int64), t]).ravel()
                self.meshes.append(pv.PolyData(p, faces))
            else:
                self.meshes.append(None)
        self._actors: list = []
        self._actor_body: dict = {}
        self.selected: int | None = None
        self._framed = False
        self._press = None
        try:
            self.plotter.iren.add_observer("LeftButtonPressEvent", self._on_press)
            self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._on_release)
        except Exception:  # noqa: BLE001 -- no interactor (a test stub)
            pass
        self.set_selected(None)

    # -- drawing ---------------------------------------------------------------
    def set_selected(self, index: int | None) -> None:
        """Show body `index` chosen (None: all of them, each in its colour)."""
        self.selected = index
        for actor in self._actors:
            self.plotter.remove_actor(actor)
        self._actors, self._actor_body = [], {}
        for i, mesh in enumerate(self.meshes):
            if mesh is None:
                continue
            if index is None:
                kw = {"color": body_colour(i), "opacity": 1.0}
            elif i == index:
                kw = {"color": CHOSEN, "opacity": 1.0}
            else:
                kw = {"color": OTHERS, "opacity": OTHERS_OPACITY}
            actor = self.plotter.add_mesh(mesh, show_edges=False, smooth_shading=False,
                                          ambient=0.3, **kw)
            self._actors.append(actor)
            self._actor_body[_key(actor)] = i
        if not self._framed and self._actors:
            self.plotter.view_isometric()
            self.plotter.reset_camera()
            self._framed = True
        self.plotter.render()

    # -- picking -----------------------------------------------------------------
    def _on_press(self, *_args) -> None:
        try:
            self._press = tuple(self.plotter.iren.get_event_position())
        except Exception:  # noqa: BLE001
            self._press = None

    def _on_release(self, *_args) -> None:
        press, self._press = self._press, None
        if press is None:
            return
        try:
            x, y = self.plotter.iren.get_event_position()
        except Exception:  # noqa: BLE001
            return
        if abs(x - press[0]) > CLICK_TOLERANCE_PX or abs(y - press[1]) > CLICK_TOLERANCE_PX:
            return            # a drag to turn the view, not a click
        hit = self.pick(x, y)
        if hit is not None:
            self.bodyClicked.emit(hit)

    def pick(self, x, y) -> int | None:
        """The body under display point (x, y), or None."""
        import vtk

        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.0005)
        if not picker.Pick(x, y, 0, self.plotter.renderer):
            return None
        actor = picker.GetActor()
        return self._actor_body.get(_key(actor)) if actor is not None else None

    def body_at_centre(self) -> int | None:
        """The body in the middle of the view (for tests and checks)."""
        w, h = self.plotter.renderer.GetSize()
        return self.pick(w // 2, h // 2)

    def close_view(self) -> None:
        """Release the render window (the dialog calls this as it closes)."""
        try:
            self.plotter.close()
        except Exception:  # noqa: BLE001
            pass
