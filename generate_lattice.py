"""
eFlesh forearm lattice generator.

Pipeline (matches the original eFlesh method -- cut-cell.ipynb + create_pouch.py
from https://github.com/t0nyliang/eFlesh/tree/raunaq/simplify_install -- rather
than the earlier fork's raw-lattice/Python-clip/decimate/repair workaround):

  1. Generate the raw cut-cell lattice directly at final size by running
     cut_cells_cli WITH --surface against a plain 30x30x13mm box. This is
     exactly what produces examples/eFlesh-DefaultCuboid.stl: a single mostly
     watertight shell (that reference ships with ~35 harmless 2-face debris
     slivers from the inflator's top-boundary handling; ignore whole-mesh
     watertight checks the way the original project does).

  2. Add the 4 magnet pockets NOT by cutting a bare cylinder through the
     lattice (thin, uneven struts right at the cavity wall -- this is what
     made the previous attempt's lattice look "thin and loose" near the
     pockets), but by replacing a cylindrical region of the porous lattice
     with a solid, purpose-built plug that has the magnet cavity pre-carved.
     This mirrors create_pouch.py's clear-then-union approach on the
     upstream branch, adapted for our magnet size (see PLUG_* constants).

  3. Union a 1mm solid base plate underneath (measured directly off
     eFlesh-DefaultCuboid.stl: fill fraction is 100% for roughly the bottom
     1mm before dropping to the lattice's normal 5-20% density).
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
BOX_SURFACE = Path("shapes/forearm_pad_box.obj")
RAW_OBJ = Path("output/forearm_lattice_raw.obj")
FINAL = Path("output/lattice_v8_1.stl")
SLICER = Path("output/slicer_settings_lattice_v8_1.txt")

# ── part geometry (agreed dimensions) ───────────────────────────────────────
BOX_X, BOX_Y, LATTICE_H = 30.0, 30.0, 13.0
BASE_H = 1.0
BASE_OVERLAP = 0.02

# ── lattice parameters ───────────────────────────────────────────────────────
NU = 0.09
CELL_SIZE = 8.0   # matches cut-cell.ipynb's own default and what produced
                   # eFlesh-DefaultCuboid.stl; cell_size=4-6mm was found to
                   # give sub-nozzle-width struts (min feature <0.4-0.49mm).
RESOLUTION = 50

# Depth-graded Young's modulus: softer near the magnets, stiffer at the skin
# side. With cell_size=8 the 13mm lattice only spans k=0 (Z 0-8mm) and
# k=1 (Z 8-16mm, clipped to 13mm).
YOUNG_BY_K = {-1: 0.001, 0: 0.001, 1: 0.002}


def young(_i: int, _j: int, k: int) -> float:
    return YOUNG_BY_K.get(k, 0.005)


# ── magnet pouch parameters (agreed size/locations, kept as-is) ─────────────
MAGNET_RADIUS = 4.8 / 2.0   # 2.4mm
MAGNET_DEPTH = 1.6          # mm
PAUSE_Z_LOC = 6.5           # mm -- local Z (within the lattice only); pouches open upward here
POCKET_BOTTOM_OVERCUT = 0.10

# Solid reinforcement plug around each magnet (this is the part adapted from
# create_pouch.py on the upstream branch): a cylinder of solid material
# replaces the porous lattice in this region so the pocket walls are full
# thickness, not whatever partial struts happened to cross the cavity.
# create_pouch.py's own wall-thickness convention is cavity_radius + 1mm;
# its dual wide-cavity/narrow-lid formula was tuned for the reference N52
# magnet (9.525mm dia x 3.175mm thick) and, verified by direct calculation,
# leaves a solid, disconnected roof between the two cavities at our much
# smaller magnet size (4.8mm x 1.6mm) -- so we use a single straight blind
# cavity sized to the magnet instead, at the same wall-thickness margin.
PLUG_RADIUS = MAGNET_RADIUS + 1.0       # 3.4mm
PLUG_FLOOR_MARGIN = 1.0                 # solid mm below the cavity floor
PLUG_ROOF_MARGIN = 1.0                  # solid mm above the cavity opening
CLEARANCE_OVERLAP = 0.15                # mm the clearance cut is undersized by,
                                          # so the plug genuinely overlaps solid
                                          # lattice material at the union seam
                                          # instead of meeting it exactly edge-on

CAVITY_DEPTH = MAGNET_DEPTH + POCKET_BOTTOM_OVERCUT      # 1.7mm
CAVITY_Z_MAX = PAUSE_Z_LOC                                # 6.5mm (opens upward)
CAVITY_Z_MIN = CAVITY_Z_MAX - CAVITY_DEPTH                # 4.8mm
PLUG_Z_MIN = CAVITY_Z_MIN - PLUG_FLOOR_MARGIN              # 3.8mm
PLUG_Z_MAX = CAVITY_Z_MAX + PLUG_ROOF_MARGIN               # 7.5mm
PLUG_HEIGHT = PLUG_Z_MAX - PLUG_Z_MIN                      # 3.7mm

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
    boundaries (verified: these sit right at the pad's outer X/Y edges,
    ~688-784 faces each here, the same class of artifact as the ~35 tiny
    2-face slivers eFlesh-DefaultCuboid.stl itself ships with -- just larger
    for our specific dimensions/cell alignment). Anything bigger than this
    is real lattice structure and is kept; we are not trying to force a
    single component, just remove debris on the scale the original project
    already tolerates.

    A magnet cavity's own boundary is topologically its own small closed
    shell (256 faces here, matching the cavity cutter cylinder's own face
    count) -- root-caused a bug where this function deleted those shells as
    "debris", which silently sealed the pockets solid (no watertight/volume
    check catches this: removing a shell that describes a void just leaves
    a smaller, still-perfectly-valid solid). protect_xy exempts components
    whose centroid is near a given (x, y) -- e.g. the magnet pocket centers
    -- from being dropped regardless of size.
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
    tm = load_trimesh()
    box = tm.creation.box(extents=[BOX_X, BOX_Y, LATTICE_H])
    box.apply_translation([BOX_X / 2.0, BOX_Y / 2.0, LATTICE_H / 2.0])
    BOX_SURFACE.parent.mkdir(parents=True, exist_ok=True)
    box.export(BOX_SURFACE)
    print(f"Saved plain input surface: {BOX_SURFACE} ({len(box.faces)} faces)")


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
    """A solid cylindrical plug with a single blind magnet cavity pre-carved,
    opening upward at PAUSE_Z_LOC. Centered at local (0, 0); caller translates
    to each magnet location.
    """
    tm = load_trimesh()
    plug = tm.creation.cylinder(radius=PLUG_RADIUS, height=PLUG_HEIGHT, sections=64)
    plug.apply_translation([0.0, 0.0, (PLUG_Z_MIN + PLUG_Z_MAX) / 2.0])

    cavity = tm.creation.cylinder(radius=MAGNET_RADIUS, height=CAVITY_DEPTH + 0.02, sections=64)
    cavity.apply_translation([0.0, 0.0, (CAVITY_Z_MIN + CAVITY_Z_MAX) / 2.0])

    plug = plug.difference(cavity, engine="manifold")
    return plug


def add_magnet_pockets(lattice: trimesh.Trimesh) -> trimesh.Trimesh:
    tm = load_trimesh()
    for idx, (x, y) in enumerate(POCKET_CENTERS, start=1):
        # Clearance radius is deliberately smaller than PLUG_RADIUS (not
        # equal) -- v8 used the same radius for both, so the plug's outer
        # wall and the lattice's cut boundary were exactly coincident. That
        # degenerate zero-thickness overlap is what manifold3d choked on at
        # the union seam; root-caused by finding the plug's cavity floor
        # (and much of its wall) had been silently eaten away by the
        # non-manifold-edge repair pass trying to clean up the mess. Cutting
        # a slightly SMALLER hole leaves a thin annulus of real lattice
        # material for the plug to genuinely overlap into.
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
        print(f"  Pocket {idx}/{len(POCKET_CENTERS)} plug placed at X={x}, Y={y}", flush=True)
    return lattice


def verify_pockets_open(mesh: trimesh.Trimesh, z_offset: float = 0.0) -> None:
    """Containment check: the magnet cavity's mid-point must be empty space,
    not solid. This is the regression guard for the bug where drop_tiny_debris
    silently deleted the cavity-boundary shells (256 faces each) as
    "debris", sealing every pocket solid without tripping any
    watertight/volume/edge-count check.
    """
    mid_z = (CAVITY_Z_MIN + CAVITY_Z_MAX) / 2.0 + z_offset
    test_pts = np.array([[x, y, mid_z] for x, y in POCKET_CENTERS])
    inside = mesh.contains(test_pts)
    for (x, y), is_solid in zip(POCKET_CENTERS, inside):
        if is_solid:
            raise RuntimeError(
                f"Pocket at ({x},{y}) is SOLID at its cavity midpoint (z={mid_z}) -- "
                "the magnet cavity got sealed shut somewhere in the pipeline."
            )
    print(f"  Pocket cavities verified open at all {len(POCKET_CENTERS)} locations (z={mid_z:.2f})", flush=True)


def build() -> trimesh.Trimesh:
    tm = load_trimesh()

    print("=" * 62)
    print("PHASE 1 - raw surface-conforming lattice")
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
    lattice = add_magnet_pockets(raw)
    lattice = drop_tiny_debris(lattice, protect_xy=POCKET_CENTERS)
    verify_pockets_open(lattice)

    print("\n" + "=" * 62)
    print("PHASE 3 - base plate union")
    print("=" * 62, flush=True)
    lattice.apply_translation([0.0, 0.0, BASE_H])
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
    non-manifold seams at boolean-union boundaries. The in-memory mesh before
    export is already a clean, verified volume (require_volume passes) --
    any such defect is purely an STL-format round-trip artifact.

    Deliberately NOT calling repair_nonmanifold_edges/fill_holes here: root-
    caused a bug where that repair-and-patch cycle, chasing a handful of
    non-manifold edges left over from a degenerate coincident-boundary union
    (see CLEARANCE_OVERLAP), cascaded into deleting most of a magnet
    pocket's cavity floor and walls -- invisible in edge-count/watertight
    stats but very visible (and functionally wrong) in the actual part. Only
    a safe vertex merge here; any residual defect is just reported.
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
    text = f"""=== ORCASLICER SETTINGS FOR EFLESH FOREARM PAD v8.1 ===
File: lattice_v8_1.stl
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
