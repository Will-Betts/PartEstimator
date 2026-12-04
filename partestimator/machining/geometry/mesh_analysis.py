"""The analysis for a mesh (STL, OBJ, ...): the same result dict as
pipeline.compute_analysis, from triangles alone.

What a mesh gives exactly: size, volume, area, the bounding boxes and
cylinder, the stock, the extrusion fit and tabbed fixturing -- they were
all computed from the triangles anyway. What needs faces is recovered
approximately by mesh_features: flat faces, sharp edges, holes (through,
blind, counterbored, countersunk), fillets, and the turned and faced area
for the lathe estimate. What needs the exact solid is not done: the hole
tool-access probe, the thin-wall scan and the edge-convexity metric.

No CAD kernel: numpy and scipy only.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import bounding_box, derived, stock as stock_mod
from .properties import ShapeProperties


def mass_properties(points: np.ndarray, triangles: np.ndarray) -> tuple[ShapeProperties, dict]:
    """Volume, area, centroid and the geometric inertia tensor (unit
    density, about the centroid) of a closed triangle mesh, from signed
    tetrahedra to the origin. Also {"watertight", "open_edges",
    "flipped"}: on an open or badly oriented mesh the volume is a guess.
    """
    p = np.asarray(points, dtype=np.float64)
    t = np.asarray(triangles, dtype=np.int64)
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    cross = np.cross(b - a, c - a)
    area = 0.5 * float(np.linalg.norm(cross, axis=1).sum())
    # Shift to near the middle first: the sums are differences of big
    # numbers otherwise.
    o = p.mean(axis=0) if len(p) else np.zeros(3)
    a, b, c = a - o, b - o, c - o
    det = np.einsum("ij,ij->i", a, np.cross(b, c))          # 6 x signed volume
    vol = float(det.sum() / 6.0)
    flipped = vol < 0
    if flipped:
        det, vol = -det, -vol
    s = a + b + c
    centroid_rel = (det[:, None] * s).sum(axis=0) / 24.0 / vol if vol > 0 else np.zeros(3)
    # Second moment: sum over tets of det/120 * (a a^T + b b^T + c c^T + s s^T).
    def outer_sum(v):
        return np.einsum("i,ij,ik->jk", det, v, v)
    second = (outer_sum(a) + outer_sum(b) + outer_sum(c) + outer_sum(s)) / 120.0
    second_c = second - vol * np.outer(centroid_rel, centroid_rel)
    inertia = np.trace(second_c) * np.eye(3) - second_c
    # Every edge shared by exactly two triangles, once each way, when the
    # mesh is closed and consistently oriented.
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    key = np.sort(e, axis=1)
    _u, counts = np.unique(key, axis=0, return_counts=True)
    open_edges = int((counts == 1).sum())
    bad = int((counts > 2).sum())
    props = ShapeProperties(volume_mm3=vol, surface_area_mm2=area, total_edge_length_mm=0.0,
                            centroid_mm=centroid_rel + o, inertia_tensor_about_centroid=inertia)
    return props, {"watertight": open_edges == 0 and bad == 0, "open_edges": open_edges,
                   "nonmanifold_edges": bad, "flipped": bool(flipped)}


def compute_mesh_analysis(path: str, mesh, options: dict, progress=None,
                          notes=None, timings=None) -> dict:
    """The result dict for `mesh` (a cadio Mesh, mm) opened from `path`."""
    timings = {} if timings is None else timings
    opt = dict(options)

    def emit(msg):
        if progress is not None:
            progress(msg)

    @contextmanager
    def stage(label, message):
        emit(message)
        t0 = time.perf_counter()
        yield
        timings[label] = time.perf_counter() - t0

    pts = np.asarray(mesh.points, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    notes = list(notes or []) + list(mesh.notes)

    with stage("Mass props", "Computing mass properties…"):
        shape_props, health = mass_properties(pts, tris)
        if not health["watertight"]:
            notes.append(f"The mesh is not closed ({health['open_edges']:,} open edges, "
                         f"{health['nonmanifold_edges']:,} shared by more than two "
                         f"triangles): its volume is approximate.")
        moi = float(np.trace(shape_props.inertia_tensor_about_centroid) / 2.0)
        gyration = (float(np.sqrt(moi / shape_props.volume_mm3))
                    if shape_props.volume_mm3 > 0 and moi > 0 else 0.0)

    diagonal = float(np.linalg.norm(np.ptp(pts, axis=0))) if len(pts) else 0.0

    with stage("Convex hull", "Building convex hull…"):
        hull_data = bounding_box.prepare_hull(pts)

    from . import mesh_features

    with stage("Mesh features", "Finding flat faces, edges and holes…"):
        feats = mesh_features.analyze(pts, tris, edges=opt.get("edges", True))

    with stage("Bounding boxes", "Fitting bounding boxes…"):
        rect_box = None
        if opt.get("oriented_box", True) and opt.get("face_aligned_box", False):
            rect_box = bounding_box.face_aligned_box(
                pts, feats.planes, shape_props.surface_area_mm2, hull_data)
        if rect_box is None and opt.get("oriented_box", True):
            rect_box = bounding_box.minimum_oriented_box(pts, hull_data)
        elif rect_box is None:
            rect_box = bounding_box.axis_aligned_box(pts)
        cyl = (bounding_box.minimum_enclosing_cylinder(pts, hull_data)
               if opt.get("cylinder", True) else None)
        primary = "rectilinear" if cyl is None else bounding_box.select_primary(rect_box, cyl)
        stock = stock_mod.compute_stock(primary, rect_box, cyl)

    with stage("Extrusion fit", "Fitting extrusion profiles…"):
        extrusion = None
        if opt.get("extrusion_fit", True):
            from .pipeline import fit_extrusion

            try:
                extrusion = fit_extrusion(primary, rect_box, cyl, stock, pts, tris,
                                          shape_props.volume_mm3 / stock_mod.MM_PER_INCH ** 3)
            except Exception as exc:  # noqa: BLE001 -- plate stock is a fine fallback
                emit(f"Extrusion fit skipped: {type(exc).__name__}")

    from . import features as features_mod
    from . import holes as holes_mod
    from . import turning

    holes = feats.holes
    with stage("Turning", "Measuring the turned profile…"):
        try:
            turning_geo = turning.analyze_turning(None, cyl, pts, tris, holes,
                                                  surfaces=feats.surfaces)
        except Exception as exc:  # noqa: BLE001 -- turning is optional context
            emit(f"Turning analysis skipped: {type(exc).__name__}")
            turning_geo = None
    result = {
        "path": path,
        "model_kind": "mesh",
        "model_notes": notes,
        "mesh_health": health,
        "deflection_mm": 0.0,
        "diagonal_mm": diagonal,
        "timings": timings,
        "options": opt,
        "render_points": pts,
        "render_triangles": tris,
        "edge_polylines": feats.edges,
        "outline_edges": [],
        "shape_props": shape_props,
        "rect_box": rect_box,
        "cylinder": cyl,
        "primary": primary,
        "stock": stock,
        "extrusion": extrusion,
        "moi_value_mm5": moi,
        "gyration_mm": gyration,
        "holes": holes,
        "rejected_hole_count": 0,
        # Not ray-probed for tool access: there is no exact solid to cast at.
        "holes_unprobed": len(holes),
        "probe_timed_out": False,
        "fillets": feats.fillets,
        "hole_groups": holes_mod.group_holes_by_diameter(holes),
        "deep_holes": features_mod.flag_deep_holes(holes),
        "smallest_fillet_radii_mm": features_mod.smallest_fillet_radii_mm(feats.fillets),
        "surface_split": feats.surface_split,
        "undercut": features_mod.UndercutResult(),
        "face_count": feats.region_count,
        "cones": feats.cones,
        "planes": feats.planes,
        "edge_convexity": None,
        "hull_volume_mm3": hull_data.hull_volume_mm3,
        "hull_is_approximate": hull_data.hull_is_approximate,
        "thin_wall": None,
        "turning": turning_geo,
        # The faces found, for measuring the turned profile about another axis.
        "mesh_surfaces": feats.surfaces,
    }
    with stage("Derived features", "Deriving features…"):
        result["derived"] = derived.compute_derived_features(result)
    result["timings"] = timings
    emit(f"{Path(path).name}: mesh, {len(tris):,} triangles")
    return result
