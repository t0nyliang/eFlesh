"""Generate or repair the production eFlesh forearm lattice v8 STL.

Primary path:
  output/forearm_lattice.stl -> closed boolean Z bands -> manifold union
  -> base-plate union -> output/forearm_lattice_v8.stl

Fallback path:
  If the raw cut-cell intermediate is unavailable, repair the current v8 STL
  by voxel remeshing it into one watertight volume, then recut the four magnet
  pockets to the production dimensions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

SRC = Path("output/forearm_lattice.stl")
RAW = Path("output/lattice_raw_v8.stl")
DEC = Path("output/lattice_decimated_v8.stl")
FINAL = Path("output/forearm_lattice_v8.stl")
SLICER = Path("output/slicer_settings_v8.txt")

BOX_X = 30.0
BOX_Y = 30.0
LATTICE_H = 13.0
BASE_H = 1.0
TOTAL_H = BASE_H + LATTICE_H
BASE_OVERLAP = 0.02

PAUSE_Z_LOC = 6.5
ABS_PAUSE_Z = BASE_H + PAUSE_Z_LOC
MAGNET_DEPTH = 1.6
MAGNET_RADIUS = 4.8 / 2.0
POCKET_X = [6.0, 12.0, 18.0, 24.0]
POCKET_Y = 15.0
POCKET_BOTTOM_OVERCUT = 0.10

LAYER_HEIGHT = 0.20
FIRST_LAYER_H = 0.25

TARGET_BOT = 80_000
TARGET_POUCH = 120_000
TARGET_TOP = 80_000

VOXEL_REPAIR_PITCH = 0.35
VOXEL_REPAIR_TARGET_FACES = 390_000


def clean_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Remove mechanical cruft without changing the intended shape."""
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.merge_vertices()
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()
    return mesh


def edge_stats(mesh: trimesh.Trimesh) -> tuple[int, int]:
    counts = np.bincount(mesh.edges_unique_inverse, minlength=len(mesh.edges_unique))
    boundary = int(np.count_nonzero(counts == 1))
    nonmanifold = int(np.count_nonzero(counts > 2))
    return boundary, nonmanifold


def require_volume(mesh: trimesh.Trimesh, label: str) -> None:
    boundary, nonmanifold = edge_stats(mesh)
    if not mesh.is_watertight or not mesh.is_volume or boundary or nonmanifold:
        raise RuntimeError(
            f"{label} is not a clean volume "
            f"(watertight={mesh.is_watertight}, volume={mesh.is_volume}, "
            f"boundary_edges={boundary}, nonmanifold_edges={nonmanifold})"
        )


def box_at(min_corner: tuple[float, float, float], extents: tuple[float, float, float]) -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=extents)
    box.apply_translation(np.asarray(min_corner, dtype=float) + np.asarray(extents, dtype=float) / 2.0)
    return box


def boolean_union(meshes: list[trimesh.Trimesh], label: str) -> trimesh.Trimesh:
    if not meshes:
        raise ValueError(f"{label}: no meshes to union")
    result = meshes[0]
    for idx, mesh in enumerate(meshes[1:], start=2):
        result = result.union(mesh, engine="manifold")
        result = clean_mesh(result)
        require_volume(result, f"{label} union step {idx}")
    return result


def maybe_decimate(mesh: trimesh.Trimesh, target_faces: int, label: str) -> trimesh.Trimesh:
    if len(mesh.faces) <= target_faces:
        print(f"  {label}: {len(mesh.faces):,} faces (under target, kept)")
        return mesh

    decimated = mesh.simplify_quadric_decimation(face_count=target_faces)
    decimated = clean_mesh(decimated)
    require_volume(decimated, f"{label} after decimation")
    print(f"  {label}: {len(mesh.faces):,} -> {len(decimated.faces):,} faces")
    return decimated


def make_band(mesh: trimesh.Trimesh, z_min: float, z_max: float, label: str) -> trimesh.Trimesh:
    band_box = box_at((-2.0, -2.0, z_min), (BOX_X + 4.0, BOX_Y + 4.0, z_max - z_min))
    band = mesh.intersection(band_box, engine="manifold")
    band = clean_mesh(band)
    require_volume(band, label)
    return band


def make_pocket_cutters() -> list[trimesh.Trimesh]:
    cutters = []
    z_min = ABS_PAUSE_Z - MAGNET_DEPTH - POCKET_BOTTOM_OVERCUT
    z_max = ABS_PAUSE_Z
    for x in POCKET_X:
        cutter = trimesh.creation.cylinder(
            radius=MAGNET_RADIUS,
            height=z_max - z_min,
            sections=96,
        )
        cutter.apply_translation([x, POCKET_Y, (z_min + z_max) / 2.0])
        cutters.append(cutter)
    return cutters


def recut_magnet_pockets(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    cutters = boolean_union(make_pocket_cutters(), "magnet pocket cutters")
    result = mesh.difference(cutters, engine="manifold")
    result = clean_mesh(result)
    require_volume(result, "mesh after magnet pocket recut")
    return result


def save_slicer_settings(height: float, triangles: int) -> None:
    n_exact = (ABS_PAUSE_Z - FIRST_LAYER_H) / LAYER_HEIGHT + 1
    pause_layer = int(n_exact)
    pause_z_actual = FIRST_LAYER_H + (pause_layer - 1) * LAYER_HEIGHT
    text = f"""=== ORCASTLICER SETTINGS FOR EFLESH FOREARM PAD v8 ===
File: forearm_lattice_v8.stl
Geometry: {BOX_X} x {BOX_Y} x {height:.2f}mm  (1mm base + 13mm lattice)

Material: TPU 95A
Nozzle: 0.4mm
Layer height: {LAYER_HEIGHT}mm
First layer height: {FIRST_LAYER_H}mm
Print speed: 20mm/s
Bed temperature: 45C / Nozzle: 220-230C
Brim: 10mm / Supports: None / Retraction: 0.5-1mm

PAUSE AT LAYER: {pause_layer}  (printed Z = {pause_z_actual:.2f}mm)
  Pocket opens at Z = {ABS_PAUSE_Z}mm

MAGNET INSERTION:
  4 x N52, 4.8mm dia x 1.6mm thick
  X = {POCKET_X}mm, Y = {POCKET_Y}mm
  Polarity L-R: N S N S
"""
    SLICER.parent.mkdir(parents=True, exist_ok=True)
    SLICER.write_text(text, encoding="utf-8")
    print(f"Saved: {SLICER} ({triangles:,} triangles in STL)")


def build_from_raw_cutcell() -> trimesh.Trimesh:
    print("=" * 62)
    print("PHASE 1 - closed clip of raw cut-cell lattice")
    print("=" * 62)

    source = trimesh.load(SRC, force="mesh")
    source = clean_mesh(source)
    print(
        f"[1] Source: extents={source.bounding_box.extents.round(4)} "
        f"faces={len(source.faces):,} watertight={source.is_watertight}"
    )
    require_volume(source, str(SRC))

    clip = box_at((-2.0, -2.0, 1.0), (BOX_X + 4.0, BOX_Y + 4.0, LATTICE_H))
    lattice = source.intersection(clip, engine="manifold")
    lattice = clean_mesh(lattice)
    require_volume(lattice, "clipped raw lattice")

    min_z = float(lattice.bounds[0, 2])
    lattice.apply_translation([0.0, 0.0, -min_z])
    RAW.parent.mkdir(parents=True, exist_ok=True)
    lattice.export(RAW)
    print(f"[2] Saved closed raw lattice: {RAW} ({len(lattice.faces):,} faces)")

    print("\n" + "=" * 62)
    print("PHASE 2 - closed overlapping Z-band decimation")
    print("=" * 62)

    bands = [
        ("bottom", -0.05, 5.65, TARGET_BOT),
        ("pouch", 5.35, 8.65, TARGET_POUCH),
        ("top", 8.35, LATTICE_H + 0.05, TARGET_TOP),
    ]
    parts: list[trimesh.Trimesh] = []
    for label, z_min, z_max, target in bands:
        band = make_band(lattice, z_min, z_max, label)
        parts.append(maybe_decimate(band, target, label))

    lattice = boolean_union(parts, "Z bands")
    DEC.parent.mkdir(parents=True, exist_ok=True)
    lattice.export(DEC)
    print(f"[3] Saved decimated closed lattice: {DEC} ({len(lattice.faces):,} faces)")

    print("\n" + "=" * 62)
    print("PHASE 3 - manifold base union")
    print("=" * 62)

    lattice.apply_translation([0.0, 0.0, BASE_H])
    base = box_at((0.0, 0.0, 0.0), (BOX_X, BOX_Y, BASE_H + BASE_OVERLAP))
    final = boolean_union([base, lattice], "base+lattice")
    return final


def repair_existing_final() -> trimesh.Trimesh:
    print("=" * 62)
    print("REPAIR FALLBACK - voxel remesh current v8 STL and recut pockets")
    print("=" * 62)
    print(f"Raw cut-cell source is missing: {SRC}")
    print("Run run_cutcell.py after building cut_cells_cli for exact regeneration.")
    print("Checking whether the existing v8 STL is already print-ready.")

    mesh = trimesh.load(FINAL, force="mesh")
    print(
        f"[1] Existing final: faces={len(mesh.faces):,} "
        f"watertight={mesh.is_watertight} volume={mesh.is_volume}"
    )
    from validate_v8_hardware import validate_file

    if validate_file(FINAL):
        print("[2] Existing final passes strict validation; repair is not needed.")
        return mesh

    print("[2] Existing final failed validation; repairing it instead.")

    voxels = mesh.voxelized(VOXEL_REPAIR_PITCH).fill()
    repaired = voxels.marching_cubes
    repaired.apply_transform(voxels.transform)
    repaired = clean_mesh(repaired)
    require_volume(repaired, "voxel repaired mesh")
    print(f"[3] Voxel repair: {len(repaired.faces):,} faces")

    if len(repaired.faces) > VOXEL_REPAIR_TARGET_FACES:
        repaired = repaired.simplify_quadric_decimation(face_count=VOXEL_REPAIR_TARGET_FACES)
        repaired = clean_mesh(repaired)
        require_volume(repaired, "voxel repaired mesh after decimation")
        print(f"[4] Decimated repair: {len(repaired.faces):,} faces")
    else:
        print(f"[4] Decimation skipped: {len(repaired.faces):,} faces already under target")

    bounds = repaired.bounds
    center = (bounds[0] + bounds[1]) / 2.0
    repaired.apply_translation([BOX_X / 2.0 - center[0], BOX_Y / 2.0 - center[1], -bounds[0, 2]])

    repaired = recut_magnet_pockets(repaired)
    print(f"[5] Recut 4 magnet pockets: {len(repaired.faces):,} faces")
    return repaired


def generate() -> trimesh.Trimesh:
    if SRC.exists():
        final = build_from_raw_cutcell()
    elif FINAL.exists():
        final = repair_existing_final()
    else:
        raise SystemExit(
            f"Cannot generate v8 hardware: neither {SRC} nor {FINAL} exists. "
            "Build microstructure/microstructure_inflators and run run_cutcell.py first."
        )

    final = clean_mesh(final)
    require_volume(final, "final v8 hardware")
    FINAL.parent.mkdir(parents=True, exist_ok=True)
    final.export(FINAL)
    save_slicer_settings(float(final.bounding_box.extents[2]), len(final.faces))
    return final


def main() -> None:
    final = generate()
    print("\n" + "=" * 62)
    print("PHASE 4 - strict validation")
    print("=" * 62)
    from validate_v8_hardware import validate_file

    ok = validate_file(FINAL)
    if not ok:
        raise SystemExit("DO NOT PRINT - v8 hardware validation failed.")
    print("\nREADY TO PRINT")
    print(f"  {FINAL} ({len(final.faces):,} triangles)")
    print(f"  BBox: {final.bounding_box.extents.round(4)} mm")


if __name__ == "__main__":
    main()
