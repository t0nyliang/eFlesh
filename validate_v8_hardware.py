"""Strict validation for the production eFlesh forearm lattice v8 STL."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

from magnet_layout import POCKET_CENTERS

FINAL = Path("output/forearm_lattice_v8.stl")

BOX_X = 30.0
BOX_Y = 30.0
MIN_HEIGHT = 13.5
MAX_HEIGHT = 14.6
MAX_TRIANGLES = 400_000

ABS_PAUSE_Z = 7.5
MAGNET_RADIUS = 4.8 / 2.0


def span(values: np.ndarray) -> float:
    return float(np.ptp(values)) if len(values) else 0.0


def edge_stats(mesh: trimesh.Trimesh) -> tuple[int, int, int]:
    counts = np.bincount(mesh.edges_unique_inverse, minlength=len(mesh.edges_unique))
    boundary = int(np.count_nonzero(counts == 1))
    nonmanifold = int(np.count_nonzero(counts > 2))
    max_use = int(counts.max()) if len(counts) else 0
    return boundary, nonmanifold, max_use


def component_count(mesh: trimesh.Trimesh) -> int:
    return len(mesh.split(only_watertight=False))


def ok_line(label: str, ok: bool, detail: str) -> bool:
    print(f"{'OK' if ok else 'FAIL'} {label}: {detail}")
    return ok


def validate_pockets(mesh: trimesh.Trimesh) -> bool:
    centers = mesh.triangles_center
    normals = mesh.face_normals
    all_ok = True

    print("\nMagnet pocket checks:")
    for idx, (x, y) in enumerate(POCKET_CENTERS, start=1):
        dist = np.sqrt((centers[:, 0] - x) ** 2 + (centers[:, 1] - y) ** 2)
        caps = centers[
            (normals[:, 2] < -0.70)
            & (dist < MAGNET_RADIUS + 0.45)
            & (centers[:, 2] > ABS_PAUSE_Z - 0.15)
            & (centers[:, 2] < ABS_PAUSE_Z + 0.75)
        ]
        sidewalls = centers[
            (np.abs(normals[:, 2]) < 0.55)
            & (np.abs(dist - MAGNET_RADIUS) < 0.45)
            & (centers[:, 2] > ABS_PAUSE_Z - 2.1)
            & (centers[:, 2] < ABS_PAUSE_Z + 0.65)
        ]

        center_ok = False
        if len(sidewalls):
            center = sidewalls[:, :2].mean(axis=0)
            center_ok = abs(center[0] - x) < 0.75 and abs(center[1] - y) < 0.75
            center_text = f"center=({center[0]:.2f},{center[1]:.2f})"
        else:
            center_text = "center=missing"

        cap_ok = len(caps) >= 20
        side_ok = len(sidewalls) >= 80
        pocket_ok = cap_ok and side_ok and center_ok
        all_ok &= pocket_ok

        if len(caps):
            cap_span = f"cap_span={span(caps[:, 0]):.2f}x{span(caps[:, 1]):.2f}mm"
            cap_z = f"cap_z={caps[:, 2].mean():.2f}mm"
        else:
            cap_span = "cap_span=missing"
            cap_z = "cap_z=missing"

        print(
            f"{'OK' if pocket_ok else 'FAIL'} Pocket {idx}: "
            f"expected=({x:.1f},{y:.1f}), "
            f"cap_faces={len(caps)}, sidewall_faces={len(sidewalls)}, "
            f"{center_text}, {cap_span}, {cap_z}"
        )

    return all_ok


def validate_z_coverage(mesh: trimesh.Trimesh) -> bool:
    centers = mesh.triangles_center
    zmin = float(mesh.bounds[0, 2])
    all_ok = True

    print("\nZ coverage check:")
    for z in np.arange(1.5, 14.0, 1.0):
        band = centers[np.abs((centers[:, 2] - zmin) - z) < 0.4]
        if not len(band):
            print(f"FAIL Z~{z:.1f}mm: EMPTY")
            all_ok = False
            continue
        coverage = span(band[:, 0]) * span(band[:, 1]) / (BOX_X * BOX_Y) * 100.0
        ok = coverage >= 80.0
        all_ok &= ok
        print(f"{'OK' if ok else 'FAIL'} Z~{z:.1f}mm: coverage={coverage:.0f}% faces={len(band)}")

    return all_ok


def validate_file(path: str | Path = FINAL) -> bool:
    path = Path(path)
    if not path.exists():
        print(f"FAIL File missing: {path}")
        return False

    mesh = trimesh.load(path, force="mesh")
    areas = np.asarray(mesh.area_faces)
    degenerate = int(np.count_nonzero(areas < 1e-10))
    boundary, nonmanifold, max_edge_use = edge_stats(mesh)
    components = component_count(mesh)
    bounds = mesh.bounds
    extents = mesh.bounding_box.extents
    centers = mesh.triangles_center
    normals = mesh.face_normals

    print("=" * 62)
    print("eFlesh forearm lattice v8 hardware validation")
    print("=" * 62)
    print(f"File: {path}")
    print(f"Bounds min={bounds[0].round(4).tolist()} max={bounds[1].round(4).tolist()}")

    checks = [
        ok_line("Triangle count", len(mesh.faces) < MAX_TRIANGLES, f"{len(mesh.faces):,} < {MAX_TRIANGLES:,}"),
        ok_line("Watertight", bool(mesh.is_watertight), str(mesh.is_watertight)),
        ok_line("Volume/manifold orientation", bool(mesh.is_volume), str(mesh.is_volume)),
        ok_line("Connected component count", components == 1, str(components)),
        ok_line("Degenerate faces", degenerate == 0, str(degenerate)),
        ok_line("Boundary edges", boundary == 0, str(boundary)),
        ok_line("Non-manifold edges", nonmanifold == 0, f"{nonmanifold}, max_edge_use={max_edge_use}"),
        ok_line("XY size", abs(extents[0] - BOX_X) < 0.55 and abs(extents[1] - BOX_Y) < 0.55, f"{extents[0]:.3f} x {extents[1]:.3f}mm"),
        ok_line("Height", MIN_HEIGHT <= extents[2] <= MAX_HEIGHT, f"{extents[2]:.3f}mm"),
        ok_line("Z starts at 0", abs(bounds[0, 2]) < 0.01, f"{bounds[0, 2]:.4f}mm"),
    ]

    down = centers[normals[:, 2] < -0.85]
    bottom = down[np.abs(down[:, 2] - bounds[0, 2]) < 0.08] if len(down) else np.empty((0, 3))
    if len(bottom):
        base_span_x = span(bottom[:, 0])
        base_span_y = span(bottom[:, 1])
        base_ok = base_span_x > 25.0 and base_span_y > 25.0
        checks.append(ok_line("Base bottom face", base_ok, f"{base_span_x:.1f} x {base_span_y:.1f}mm faces={len(bottom)}"))
    else:
        checks.append(ok_line("Base bottom face", False, "missing"))

    checks.append(validate_pockets(mesh))
    checks.append(validate_z_coverage(mesh))

    all_ok = all(checks)
    print("\nSUMMARY")
    print("OK - print-ready v8 hardware" if all_ok else "FAIL - do not print this v8 hardware")
    return all_ok


def main() -> None:
    if not validate_file(FINAL):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
