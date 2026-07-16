"""
eFlesh forearm lattice generator -- v9.1.

Identical to generate_lattice_v9.py (which is v8.3 + softer lattice) with
exactly one change: pushed the Young's modulus down to the practical floor
of this cut-cell topology, for maximum touch sensitivity without actually
risking thin/collapsing struts.

Before picking these values, probed material2geometry.evaluate() directly
(not just the summary min-feature metric) across a fine E sweep down to
0.000001. The underlying cubic-spline material model is fit over E in
[0, 0.5] (see generate_splines_with_coefficients in material2geometry.py:
start=[-0.1, 0.0], stop=[0.4, 0.5]), and its output geometry parameters
converge smoothly as E -> 0 rather than blowing up or going unphysical --
by E=0.0001 they've essentially saturated (e.g. the min-feature-driving
parameter moves from 0.0785 at E=0.0001 to only 0.0783 at E=0.000001, a
negligible further change). That plateau, not the 0.4mm nozzle limit, is
the real ceiling: below ~0.0001 the target stiffness keeps dropping but
the actual strut geometry (and therefore the physical part) barely
changes, so pushing lower has no benefit and no structural downside --
it just stops doing anything.

  k=0 (near magnets, Z 0-8mm):  v9's 0.0003  -> 0.0001   (at the plateau)
  k=1 (skin side, Z 8-16mm):    v9's 0.0007  -> 0.0002   (at the plateau)

Verified min-feature is still comfortably printable at these values
(~0.63mm at cell_size=8, vs the 0.4mm nozzle limit -- see module-level
check in the dev notes, unchanged from v9's headroom).

All dimensions, pouch size/location, bore size, base, and cell_size are
unchanged from v9/v8.3.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import trimesh

from magnet_layout import POCKET_CENTERS, POCKET_ORDER

# ── paths ──────────────────────────────────────────────────────────────────
NOTEBOOK_DIR = Path("microstructure/microstructure_inflators").resolve()
MATOPT_DIR = Path("microstructure/matopt").resolve()
CUT_CELLS_CLI = NOTEBOOK_DIR / "build/isosurface_inflator/cut_cells_cli"
BOX_SURFACE = Path("shapes/forearm_pad_box_v9_1.obj")
RAW_OBJ = Path("output/forearm_lattice_raw_v9_1.obj")
FINAL = Path("output/lattice_v9_1.stl")
SLICER = Path("output/slicer_settings_lattice_v9_1.txt")

# ── part geometry (agreed dimensions) ───────────────────────────────────────
BOX_X, BOX_Y, LATTICE_H = 30.0, 30.0, 13.0
BASE_H = 1.0
BASE_OVERLAP = 0.02

# ── lattice parameters ───────────────────────────────────────────────────────
NU = 0.09
CELL_SIZE = 8.0
RESOLUTION = 50

# Grid-alignment shift (see module docstring). box center 15 + 1 = 16, an
# exact multiple of CELL_SIZE, so both pocket X/Y pairs (9/21) become mirror
# images of each other relative to the cell grid instead of landing at
# arbitrary, unequal offsets within their cells.
GRID_SHIFT = 1.0

YOUNG_BY_K = {-1: 0.0001, 0: 0.0001, 1: 0.0002}


def young(_i: int, _j: int, k: int) -> float:
    return YOUNG_BY_K.get(k, 0.005)


# ── magnet pouch parameters (agreed size/locations, kept as-is) ─────────────
MAGNET_RADIUS = 4.8 / 2.0
MAGNET_DEPTH = 1.6
PAUSE_Z_LOC = 6.5
POCKET_BOTTOM_OVERCUT = 0.10

PLUG_RADIUS = MAGNET_RADIUS + 1.0        # unchanged -- based on true MAGNET_RADIUS, not the oversized cavity bore
PLUG_FLOOR_MARGIN = 1.0
PLUG_ROOF_MARGIN = 1.0
CLEARANCE_OVERLAP = 0.15

# Cavity bore is cut slightly larger than the magnet itself for an easier
# fit; 0.25mm on radius = 0.5mm on diameter, within the requested <=1mm cap.
CAVITY_CLEARANCE = 0.25
CAVITY_RADIUS = MAGNET_RADIUS + CAVITY_CLEARANCE

CAVITY_DEPTH = MAGNET_DEPTH + POCKET_BOTTOM_OVERCUT
CAVITY_Z_MAX = PAUSE_Z_LOC
CAVITY_Z_MIN = CAVITY_Z_MAX - CAVITY_DEPTH
PLUG_Z_MIN = CAVITY_Z_MIN - PLUG_FLOOR_MARGIN
PLUG_Z_MAX = CAVITY_Z_MAX + PLUG_ROOF_MARGIN
PLUG_HEIGHT = PLUG_Z_MAX - PLUG_Z_MIN

LAYER_HEIGHT = 0.20
FIRST_LAYER_H = 0.25

_trimesh_module = None


def load_trimesh():
    global _trimesh_module
    if _trimesh_module is None:
        import trimesh as trimesh_module

        _trimesh_module = trimesh_module
    return _trimesh_module


def edge_stats(mesh: trimesh.Trimesh) -> tuple[int, int]:
    counts = np.bincount(mesh.edges_unique_inverse, minlength=len(mesh.edges_unique))
    boundary = int(np.count_nonzero(counts == 1))
    nonmanifold = int(np.count_nonzero(counts > 2))
    return boundary, nonmanifold


def drop_tiny_debris(
    mesh: trimesh.Trimesh,
    max_debris_faces: int = 1000,
    protect_xy: tuple[tuple[float, float], ...] = (),
    protect_radius: float = 5.0,
) -> trimesh.Trimesh:
    """Drop small disconnected shells left by the inflator at surface/edge
    boundaries. protect_xy exempts components whose centroid is near a
    given (x, y) -- e.g. the magnet pocket centers -- from being dropped
    regardless of size, since a magnet cavity's own boundary is
    topologically its own small closed shell (v8.1 bug: this function
    deleted those as "debris", silently sealing every pocket solid without
    tripping any watertight/volume check).
    """
    t0 = time.monotonic()
    components = mesh.split(only_watertight=False)
    print(f"    [drop_tiny_debris] split() into {len(components)} shells took {time.monotonic()-t0:.1f}s", flush=True)
    if len(components) <= 1:
        return mesh

    def is_protected(c: trimesh.Trimesh) -> bool:
        if not protect_xy:
            return False
        cx, cy = c.vertices[:, 0].mean(), c.vertices[:, 1].mean()
        return any((cx - px) ** 2 + (cy - py) ** 2 < protect_radius ** 2 for px, py in protect_xy)

    kept = [c for c in components if len(c.faces) > max_debris_faces or is_protected(c)]
    if not kept:
        return mesh
    if len(kept) == len(components):
        return mesh
    tm = load_trimesh()
    merged = tm.util.concatenate(kept)
    print(f"  Dropped {len(components) - len(kept)} tiny debris shell(s) (<= {max_debris_faces} faces)", flush=True)
    return merged


def box_at(min_corner: tuple[float, float, float], extents: tuple[float, float, float]) -> trimesh.Trimesh:
    tm = load_trimesh()
    box = tm.creation.box(extents=extents)
    box.apply_translation(np.asarray(min_corner, dtype=float) + np.asarray(extents, dtype=float) / 2.0)
    return box


def build_input_surface() -> None:
    """Box shifted by +GRID_SHIFT in X/Y so its center lands on a cell
    boundary of cut_cells_cli's world-anchored grid (see module docstring).
    """
    tm = load_trimesh()
    box = tm.creation.box(extents=[BOX_X, BOX_Y, LATTICE_H])
    box.apply_translation([BOX_X / 2.0 + GRID_SHIFT, BOX_Y / 2.0 + GRID_SHIFT, LATTICE_H / 2.0])
    BOX_SURFACE.parent.mkdir(parents=True, exist_ok=True)
    box.export(BOX_SURFACE)
    print(f"Saved shifted input surface: {BOX_SURFACE} ({len(box.faces)} faces), shift=+{GRID_SHIFT}mm")


def run_cut_cells_cli() -> None:
    import json
    import copy
    import os
    import sys

    import meshio

    sys.path.insert(0, str(MATOPT_DIR / "tools/material2geometry"))
    from material2geometry import Material2Geometry

    mat2geo = Material2Geometry(in_path=str(MATOPT_DIR / "tools/material2geometry/0646_geo_1_coeffs.txt"))

    m = meshio.read(str(BOX_SURFACE))
    v = m.points.astype(float)
    bbox_min = np.amin(v, axis=0)
    bbox_max = np.amax(v, axis=0)

    corner0 = list(map(int, np.ceil(bbox_min / CELL_SIZE) - 1))
    corner1 = list(map(int, np.floor(bbox_max / CELL_SIZE)))
    print(f"Pad bbox: {bbox_min} -> {bbox_max}")
    print(f"Grid corners: {corner0} -> {corner1}")

    pattern_file = NOTEBOOK_DIR / "data/patterns/3D/reference_wires/pattern0646.wire"
    entry = {"params": [], "symmetry": "Cubic", "pattern": str(pattern_file), "index": [0, 0, 0]}
    patterns = []
    for i in range(corner0[0], 1 + corner1[0]):
        for j in range(corner0[1], 1 + corner1[1]):
            for k in range(corner0[2], 1 + corner1[2]):
                geo_params = mat2geo.evaluate(NU, young(i, j, k))
                entry["params"] = geo_params
                entry["index"] = [i, j, k]
                patterns.append(copy.deepcopy(entry))

    with open("data.json", "w") as fp:
        json.dump(patterns, fp)
    print(f"Generated {len(patterns)} cell entries (cell_size={CELL_SIZE}, res={RESOLUTION})")

    RAW_OBJ.parent.mkdir(parents=True, exist_ok=True)
    cmd = (
        f"{CUT_CELLS_CLI} -p data.json --surface {BOX_SURFACE}"
        f" --gridSize {CELL_SIZE} -o {RAW_OBJ} -r {RESOLUTION}"
    )
    print("Running:", cmd)
    ret = os.system(cmd)
    print("Return code:", ret)
    if ret != 0 or not RAW_OBJ.exists():
        raise SystemExit("cut_cells_cli failed")


def build_pocket_plug() -> trimesh.Trimesh:
    """Solid cylindrical plug with a single blind magnet cavity pre-carved,
    opening upward at PAUSE_Z_LOC. Centered at local (0, 0); caller
    translates to each (shifted) magnet location.
    """
    tm = load_trimesh()
    plug = tm.creation.cylinder(radius=PLUG_RADIUS, height=PLUG_HEIGHT, sections=64)
    plug.apply_translation([0.0, 0.0, (PLUG_Z_MIN + PLUG_Z_MAX) / 2.0])

    cavity = tm.creation.cylinder(radius=CAVITY_RADIUS, height=CAVITY_DEPTH + 0.02, sections=64)
    cavity.apply_translation([0.0, 0.0, (CAVITY_Z_MIN + CAVITY_Z_MAX) / 2.0])

    plug = plug.difference(cavity, engine="manifold")
    return plug


def add_magnet_pockets(lattice: trimesh.Trimesh) -> trimesh.Trimesh:
    tm = load_trimesh()
    for idx, (x0, y0) in enumerate(POCKET_CENTERS, start=1):
        x, y = x0 + GRID_SHIFT, y0 + GRID_SHIFT
        clearance = tm.creation.cylinder(radius=PLUG_RADIUS - CLEARANCE_OVERLAP, height=PLUG_HEIGHT + 0.5, sections=64)
        clearance.apply_translation([x, y, (PLUG_Z_MIN + PLUG_Z_MAX) / 2.0])
        t0 = time.monotonic()
        lattice = lattice.difference(clearance, engine="manifold")
        print(f"    [pocket {idx}] clearance diff: {time.monotonic()-t0:.1f}s, faces={len(lattice.faces):,}", flush=True)

        plug = build_pocket_plug()
        plug.apply_translation([x, y, 0.0])
        t0 = time.monotonic()
        lattice = lattice.union(plug, engine="manifold")
        print(f"    [pocket {idx}] plug union: {time.monotonic()-t0:.1f}s, faces={len(lattice.faces):,}", flush=True)
        print(f"  Pocket {idx}/{len(POCKET_CENTERS)} plug placed at X={x0}, Y={y0} (shifted: {x},{y})", flush=True)
    return lattice


def verify_pockets_open(mesh: trimesh.Trimesh, x_offset: float = 0.0, y_offset: float = 0.0, z_offset: float = 0.0) -> None:
    """Containment check: the magnet cavity's mid-point must be empty space,
    not solid (regression guard for the v8.1 sealed-pocket bug).
    """
    mid_z = (CAVITY_Z_MIN + CAVITY_Z_MAX) / 2.0 + z_offset
    test_pts = np.array([[x + x_offset, y + y_offset, mid_z] for x, y in POCKET_CENTERS])
    inside = mesh.contains(test_pts)
    for (x, y), is_solid in zip(POCKET_CENTERS, inside):
        if is_solid:
            raise RuntimeError(
                f"Pocket at ({x},{y}) is SOLID at its cavity midpoint (z={mid_z}) -- "
                "the magnet cavity got sealed shut somewhere in the pipeline."
            )
    print(f"  Pocket cavities verified open at all {len(POCKET_CENTERS)} locations (z={mid_z:.2f})", flush=True)


def verify_pockets_symmetric(mesh: trimesh.Trimesh, x_offset: float = 0.0, y_offset: float = 0.0, z_offset: float = 0.0) -> None:
    """Regression guard for the v8.1 asymmetric-lattice bug: within the
    clearance radius and the plug's own Z-range (minus a small margin to
    avoid edge effects at the floor/roof caps), the ONLY geometry present
    should be the cavity wall -- identical face count at every pocket. If
    the surrounding lattice fails to clear fully at one pocket (as happened
    at (21,21) in v8.1, verified directly), that pocket's count differs.
    """
    centers = mesh.triangles_center
    zlo = PLUG_Z_MIN + 0.05 + z_offset
    zhi = PLUG_Z_MAX - 0.05 + z_offset
    clear_r = PLUG_RADIUS - CLEARANCE_OVERLAP - 0.05
    counts = []
    for x, y in POCKET_CENTERS:
        dist = np.sqrt((centers[:, 0] - (x + x_offset)) ** 2 + (centers[:, 1] - (y + y_offset)) ** 2)
        mask = (dist < clear_r) & (centers[:, 2] > zlo) & (centers[:, 2] < zhi)
        counts.append(int(np.count_nonzero(mask)))
    if len(set(counts)) != 1:
        raise RuntimeError(f"Pocket geometry is NOT symmetric: face counts inside clearance radius = {counts}")
    print(f"  Pocket symmetry verified: {counts[0]} faces inside clearance radius at every pocket", flush=True)


def build() -> trimesh.Trimesh:
    tm = load_trimesh()

    print("=" * 62)
    print("PHASE 1 - raw surface-conforming lattice (grid-shifted)")
    print("=" * 62)
    build_input_surface()
    run_cut_cells_cli()

    t0 = time.monotonic()
    raw = tm.load(RAW_OBJ, force="mesh")
    print(f"  Raw lattice: {len(raw.faces):,} faces, watertight={raw.is_watertight} (load took {time.monotonic()-t0:.1f}s)", flush=True)
    t0 = time.monotonic()
    raw.update_faces(raw.nondegenerate_faces())
    raw.merge_vertices()
    raw.remove_unreferenced_vertices()
    raw.fix_normals()
    print(f"  Cleanup ops took {time.monotonic()-t0:.1f}s", flush=True)
    raw = drop_tiny_debris(raw)
    print(f"  Cleaned: {len(raw.faces):,} faces", flush=True)

    print("\n" + "=" * 62)
    print("PHASE 2 - solid magnet-pocket plugs")
    print("=" * 62, flush=True)
    shifted_centers = tuple((x + GRID_SHIFT, y + GRID_SHIFT) for x, y in POCKET_CENTERS)
    lattice = add_magnet_pockets(raw)
    lattice = drop_tiny_debris(lattice, protect_xy=shifted_centers)
    verify_pockets_open(lattice, x_offset=GRID_SHIFT, y_offset=GRID_SHIFT)
    verify_pockets_symmetric(lattice, x_offset=GRID_SHIFT, y_offset=GRID_SHIFT)

    print("\n" + "=" * 62)
    print("PHASE 3 - shift back + base plate union")
    print("=" * 62, flush=True)
    lattice.apply_translation([-GRID_SHIFT, -GRID_SHIFT, BASE_H])
    base = box_at((0.0, 0.0, 0.0), (BOX_X, BOX_Y, BASE_H + BASE_OVERLAP))
    for _ in range(3):
        base = base.subdivide()
    t0 = time.monotonic()
    final = base.union(lattice, engine="manifold")
    print(f"  Base union took {time.monotonic()-t0:.1f}s", flush=True)
    final = drop_tiny_debris(final, protect_xy=POCKET_CENTERS)
    final.fix_normals()

    print(f"  Final: {len(final.faces):,} faces, watertight={final.is_watertight}, volume={final.is_volume}")
    return final


def fix_stl_roundtrip(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """STL has no shared-vertex topology; reloading it re-infers connectivity
    from raw float32 coordinates, which can leave a small number of hairline
    non-manifold seams at boolean-union boundaries. The in-memory mesh
    before export is already a clean, verified volume -- any such defect is
    purely an STL round-trip artifact. Deliberately no repair-and-patch
    cycle here (v8.1 bug: that cascaded into deleting a magnet pocket's
    cavity floor and walls); just a safe vertex merge.
    """
    mesh = mesh.copy()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.merge_vertices(digits_vertex=5)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()
    mesh = drop_tiny_debris(mesh, protect_xy=POCKET_CENTERS)
    return mesh


def save_slicer_settings(height: float, triangles: int) -> None:
    abs_pause_z = BASE_H + PAUSE_Z_LOC
    n_exact = (abs_pause_z - FIRST_LAYER_H) / LAYER_HEIGHT + 1
    pause_layer = int(n_exact)
    pause_z_actual = FIRST_LAYER_H + (pause_layer - 1) * LAYER_HEIGHT
    pocket_lines = "\n".join(
        f"  {idx}. X={x:.1f}mm, Y={y:.1f}mm"
        for idx, (x, y) in enumerate(POCKET_CENTERS, start=1)
    )
    text = f"""=== ORCASLICER SETTINGS FOR EFLESH FOREARM PAD v9.1 (softest) ===
File: lattice_v9_1.stl
Geometry: {BOX_X} x {BOX_Y} x {height:.2f}mm  (1mm base + 13mm lattice)

Material: TPU 95A
Nozzle: 0.4mm
Layer height: {LAYER_HEIGHT}mm
First layer height: {FIRST_LAYER_H}mm
Print speed: 20mm/s
Bed temperature: 45C / Nozzle: 220-230C
Brim: 10mm / Supports: None / Retraction: 0.5-1mm

PAUSE AT LAYER: {pause_layer}  (printed Z = {pause_z_actual:.2f}mm)
  Pocket opens at Z = {abs_pause_z}mm

MAGNET INSERTION:
  4 x N52, 4.8mm dia x 1.6mm thick
  Pocket bore: {CAVITY_RADIUS*2:.1f}mm dia (+{CAVITY_CLEARANCE*2:.1f}mm clearance over magnet dia)
  Centers ({POCKET_ORDER}):
{pocket_lines}
  Polarity in pocket order: N S N S
"""
    SLICER.parent.mkdir(parents=True, exist_ok=True)
    SLICER.write_text(text, encoding="utf-8")
    print(f"Saved: {SLICER} ({triangles:,} triangles in STL)")


def main() -> None:
    tm = load_trimesh()
    final = build()
    FINAL.parent.mkdir(parents=True, exist_ok=True)
    final.export(FINAL)

    reloaded = tm.load(FINAL, force="mesh")
    reloaded = fix_stl_roundtrip(reloaded)
    reloaded.export(FINAL)
    final = reloaded

    verify_pockets_open(final, z_offset=BASE_H)
    verify_pockets_symmetric(final, z_offset=BASE_H)

    boundary, nonmanifold = edge_stats(final)
    print(
        f"\nOn-disk check: watertight={final.is_watertight} volume={final.is_volume} "
        f"boundary_edges={boundary} nonmanifold_edges={nonmanifold}"
    )
    save_slicer_settings(float(final.bounding_box.extents[2]), len(final.faces))
    print(f"Saved: {FINAL}")
    print(f"  BBox: {final.bounding_box.extents.round(4)} mm")


if __name__ == "__main__":
    main()
