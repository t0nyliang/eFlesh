"""
eFlesh forearm lattice generator -- v10.1.

v10 printed badly: user reported thin/missing struts and magnet pockets
that came out non-hollow with debris/residue inside. Root cause is the
same lever v10 used to fix stiffness -- CELL_SIZE dropped from 8.0 (v9.1,
known printable) to 6.5 -- which shrank absolute strut thickness by ~19%
(min feature 0.628mm -> 0.510mm, verified directly via
mat2geo.evaluate(nu, E) at both cell sizes) *and* made struts more
numerous. That's within the 0.4mm nozzle floor on paper, but flexible
TPU printed at 20mm/s has much less margin for thin/bridging features
than a rigid filament: struts under-extrude, sag, or snap, and the
resulting debris can end up inside a magnet cavity that's sitting open
at the print-pause layer. This isn't a guess -- it's what "thin/weak
structure" + "non-hollow pockets with residue" together point to, and it
reproduces exactly why softening CELL_SIZE further makes both symptoms
worse at once.

Re-shrinking cell size is the wrong lever to retry, so v10.1 goes back to
v9.1's CELL_SIZE = 8.0 (the last config known to print cleanly) and fixes
the *actual* root cause a different way.

Recap of that root cause (see generate_lattice_v10.py docstring / project
memory for the full derivation): the cut-cell grid is anchored at the
input surface's own bounding box, and for CELL_SIZE=8 / LATTICE_H=13, one
of the two Z layers is always a truncated partial cell (13/8 = 1.625).
v9.1 anchored the box at Z=0..13, which put the FULL clean layer at the
bottom (near the magnets, Z 0-8) and the TRUNCATED layer at the top --
directly under the touch surface, i.e. exactly where a finger presses.
v10 "fixed" that by shrinking the cell so *both* layers became full and
clean (13 = 6.5*2) -- correct in principle, but it also shrank every
strut in the part, which is what broke printing.

v10.1's fix: keep CELL_SIZE=8.0 (same strut thickness as the
known-printable v9.1) but shift *where* the truncation falls. The input
box is built Z-translated by Z_GRID_SHIFT=3.0 before being handed to
cut_cells_cli, so its top face (local Z=13, shifted to world Z=16) lands
exactly on a cell boundary (16 = 8*2) instead of mid-cell. The raw
lattice is then translated back by -Z_GRID_SHIFT immediately after
loading, before any magnet-pocket work, so every downstream Z constant
(PAUSE_Z_LOC, CAVITY_Z_*, etc.) is untouched and still means what it
always meant in the part's real 0-13mm frame.

The net effect: the truncated cell now falls at real Z 0-5mm (bottom,
near the magnets -- already dominated by the solid pocket plugs, so a
partial cell there barely matters), and the full, clean, maximally
compliant 8mm cell now covers real Z 5-13mm, which includes the entire
touch surface. Same YOUNG_BY_K values as v9.1 (0.0001 near the magnets,
0.0002 at the skin -- that lever was already near its saturation floor,
see v9.1/v10 docstrings), same GRID_SHIFT=1.0 X/Y alignment, same strut
thickness/printability margin as v9.1. The only thing that changed is
*which* Z layer is the clean one -- a real, targeted fix to the same bug
v10 tried to fix, without touching the lever (cell size) that broke the
print.

Everything else -- BOX_X/BOX_Y/LATTICE_H, BASE_H, magnet pocket size,
depth, bore, plug geometry, pause Z, RESOLUTION, NU -- is unchanged from
v9/v9.1/v10.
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
BOX_SURFACE = Path("shapes/forearm_pad_box_v10_1.obj")
RAW_OBJ = Path("output/forearm_lattice_raw_v10_1.obj")
FINAL = Path("output/lattice_v10_1.stl")
SLICER = Path("output/slicer_settings_lattice_v10_1.txt")

# ── part geometry (agreed dimensions, unchanged from v9/v9.1/v10) ──────────
BOX_X, BOX_Y, LATTICE_H = 30.0, 30.0, 13.0
BASE_H = 1.0
# v9.1/v10 used 0.02 here safely because their bottom Z boundary (Z=0) landed
# exactly on a cut_cells_cli grid line, so the raw lattice's true bottom face
# came out flush with Z=0 (verified: -1e-7mm). v10.1's bottom boundary
# (shifted-frame Z=3, deliberately NOT a grid line -- see Z_GRID_SHIFT above)
# is a genuine mid-cell cut, which the inflator does not render perfectly
# flush: the raw lattice's real bottom lands ~0.02mm above nominal (verified
# directly: 3.0136 vs nominal 3.0 in the shifted frame). At BASE_OVERLAP=0.02
# that ate the entire overlap margin, left ~0mm actual base/lattice overlap,
# and the boolean union failed to fuse them -- the base plate then got
# silently deleted by drop_tiny_debris as an unprotected small disconnected
# shell (reproduced and confirmed directly: final part's Z range started at
# 1.02mm instead of 0mm, i.e. missing the whole base plate). 0.3mm clears
# that gap with a comfortable margin.
BASE_OVERLAP = 0.3

# ── lattice parameters ───────────────────────────────────────────────────────
NU = 0.09
CELL_SIZE = 8.0
RESOLUTION = 50

# Grid-alignment shift (see module docstring). box center 15 + 1 = 16, an
# exact multiple of CELL_SIZE, so both pocket X/Y pairs (9/21) become mirror
# images of each other relative to the cell grid instead of landing at
# arbitrary, unequal offsets within their cells. Unchanged from v9/v9.1
# since CELL_SIZE is back to 8.0.
GRID_SHIFT = 1.0

# Z-axis analog of GRID_SHIFT (see module docstring): moves the truncated
# cut-cell layer from the touch surface (v9.1) to the magnet/base side.
# 13 (LATTICE_H) + 3 = 16 = CELL_SIZE * 2, an exact multiple, so the box's
# TOP face lands on a clean cell boundary instead of its bottom face.
Z_GRID_SHIFT = 3.0

YOUNG_BY_K = {0: 0.0001, 1: 0.0002}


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
    """Box shifted by +GRID_SHIFT in X/Y (cell-grid alignment for pocket
    symmetry) and +Z_GRID_SHIFT in Z (moves the truncated cut-cell layer
    off the touch surface) -- see module docstring.
    """
    tm = load_trimesh()
    box = tm.creation.box(extents=[BOX_X, BOX_Y, LATTICE_H])
    box.apply_translation([BOX_X / 2.0 + GRID_SHIFT, BOX_Y / 2.0 + GRID_SHIFT, LATTICE_H / 2.0 + Z_GRID_SHIFT])
    BOX_SURFACE.parent.mkdir(parents=True, exist_ok=True)
    box.export(BOX_SURFACE)
    print(f"Saved shifted input surface: {BOX_SURFACE} ({len(box.faces)} faces), shift=+{GRID_SHIFT}mm XY, +{Z_GRID_SHIFT}mm Z")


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

    # Undo the Z_GRID_SHIFT now that cut_cells_cli has done its grid-aligned
    # work -- everything downstream (pocket Z placement, base union) assumes
    # the lattice occupies its real local frame, Z 0..LATTICE_H.
    raw.apply_translation([0.0, 0.0, -Z_GRID_SHIFT])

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
    text = f"""=== ORCASLICER SETTINGS FOR EFLESH FOREARM PAD v10.1 (v9.1 strut thickness, clean touch-layer cell) ===
File: lattice_v10_1.stl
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
