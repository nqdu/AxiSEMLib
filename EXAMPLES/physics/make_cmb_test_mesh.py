"""Create a small geocentric physics mesh for a CMB coupling smoke test."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


NGLL = 5
NGLLSF = NGLL**2
NGLLEM = NGLL**3
SIDE_FACE_NODES = np.array([
    radial_level * NGLLSF + north_index * NGLL + (NGLL - 1)
    for radial_level in range(NGLL)
    for north_index in range(NGLL)
], dtype=np.int32)


def _local_basis(latitude_deg: float, longitude_deg: float):
    latitude = np.deg2rad(latitude_deg)
    longitude = np.deg2rad(longitude_deg)
    radial = np.array([
        np.cos(latitude) * np.cos(longitude),
        np.cos(latitude) * np.sin(longitude),
        np.sin(latitude),
    ])
    east = np.array([-np.sin(longitude), np.cos(longitude), 0.0])
    north = np.array([
        -np.sin(latitude) * np.cos(longitude),
        -np.sin(latitude) * np.sin(longitude),
        np.cos(latitude),
    ])
    return radial, east, north


def _angular_patch(radius_m: float, radial: np.ndarray, east: np.ndarray,
                   north: np.ndarray, half_width_m: float,
                   center_east_m: float = 0.0,
                   center_north_m: float = 0.0) -> np.ndarray:
    offsets = np.linspace(-half_width_m, half_width_m, NGLL)
    points = []
    for north_offset in offsets:
        for east_offset in offsets:
            direction = (radius_m * radial
                         + (center_east_m + east_offset) * east
                         + (center_north_m + north_offset) * north)
            points.append(radius_m * direction / np.linalg.norm(direction))
    return np.asarray(points)


def _patch_centers(count: int, half_width_m: float) -> list[tuple[float, float]]:
    """Place nonoverlapping face patches on a compact, centered grid."""
    columns = int(np.ceil(np.sqrt(count)))
    rows = int(np.ceil(count / columns))
    spacing = 2.5 * half_width_m
    centers = []
    for row in range(rows):
        for column in range(columns):
            centers.append((
                (column - (columns - 1) / 2.0) * spacing,
                (row - (rows - 1) / 2.0) * spacing,
            ))
    return centers[:count]


def _element(surface: np.ndarray, surface_radius_m: float,
             interior_radius_m: float) -> np.ndarray:
    """Return a radially extruded 125-node element."""
    levels = np.linspace(surface_radius_m, interior_radius_m, NGLL)
    directions = surface / np.linalg.norm(surface, axis=1, keepdims=True)
    return np.concatenate([radius * directions for radius in levels])


def _side_face_normals(face: np.ndarray, east: np.ndarray) -> np.ndarray:
    """Return consistently eastward normals for a radial side face."""
    grid = face.reshape(NGLL, NGLL, 3)
    radial_tangent = np.gradient(grid, axis=0)
    north_tangent = np.gradient(grid, axis=1)
    normals = np.cross(north_tangent, radial_tangent)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    if np.mean(normals @ east) < 0.0:
        normals *= -1.0
    return normals.reshape(NGLLSF, 3)


def create_mesh(output: str | Path, cmb_radius_m: float = 3_482_000.0,
                latitude_deg: float = -13.3098,
                longitude_deg: float = -66.88,
                half_width_m: float = 50_000.0,
                element_thickness_m: float = 100_000.0,
                faces_per_side: int = 2,
                nprocs: int = 2) -> Path:
    """Write radial acoustic and elastic faces that meet at the CMB."""
    if cmb_radius_m <= 0 or half_width_m <= 0 or element_thickness_m <= 0:
        raise ValueError("radius, half width, and element thickness must be positive")
    if faces_per_side < 2:
        raise ValueError("faces_per_side must be at least 2")
    if nprocs < 1:
        raise ValueError("nprocs must be positive")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    radial, east, north = _local_basis(latitude_deg, longitude_deg)
    total_faces_per_side = nprocs * faces_per_side
    surfaces = np.stack([
        _angular_patch(
            cmb_radius_m, radial, east, north, half_width_m,
            center_east, center_north)
        for center_east, center_north in _patch_centers(
            total_faces_per_side, half_width_m)
    ])
    elements_per_rank = 2 * faces_per_side
    nodes_per_rank = elements_per_rank * NGLLEM
    rank_elements = []
    rank_normals = []
    for rank in range(nprocs):
        first = rank * faces_per_side
        last = first + faces_per_side
        rank_surfaces = surfaces[first:last]
        acoustic = np.stack([
            _element(surface, cmb_radius_m, cmb_radius_m - element_thickness_m)
            for surface in rank_surfaces
        ])
        elastic = np.stack([
            _element(surface, cmb_radius_m, cmb_radius_m + element_thickness_m)
            for surface in rank_surfaces
        ])
        rank_elements.append(np.concatenate((acoustic, elastic)))
        acoustic_normals = np.stack([
            _side_face_normals(element[SIDE_FACE_NODES], east)
            for element in acoustic
        ])
        elastic_normals = np.stack([
            _side_face_normals(element[SIDE_FACE_NODES], east)
            for element in elastic
        ])
        rank_normals.append(np.concatenate((acoustic_normals, elastic_normals)))

    # Float64 keeps an exact interface from straddling the CMB through
    # float32 quantization at geocentric radii.
    coordinates = np.concatenate(rank_elements).reshape(-1, 3).astype("f8")
    rank_connectivity = np.arange(
        nodes_per_rank, dtype=np.int32).reshape(elements_per_rank, NGLLEM)
    connectivity = np.tile(rank_connectivity, (nprocs, 1))
    normals = np.concatenate(rank_normals).astype("f4")
    material_types = np.tile(np.concatenate((
        np.zeros(faces_per_side, dtype=np.int32),
        np.ones(faces_per_side, dtype=np.int32),
    )), nprocs)
    face_ptr = np.tile(np.array([
        0, faces_per_side, elements_per_rank, elements_per_rank, elements_per_rank,
    ], dtype=np.int32), nprocs)

    with h5py.File(output, "w") as mesh:
        mesh.attrs["nprocs"] = np.array([nprocs], dtype=np.int32)
        mesh.attrs["is_spherical"] = np.array([1], dtype=np.int32)
        mesh.attrs["SCALE_LENGTH"] = np.array([1.0])
        mesh.attrs["cmb_radius_m"] = cmb_radius_m
        mesh.attrs["faces_per_side"] = faces_per_side
        mesh.create_dataset(
            "nelmnts", data=np.full(nprocs, elements_per_rank, dtype=np.int32))
        mesh.create_dataset(
            "ndof", data=np.full(nprocs, nodes_per_rank, dtype=np.int32))
        mesh.create_dataset("connectivity", data=connectivity)
        mesh.create_dataset("globcoord", data=coordinates)
        mesh.create_dataset("elem_mat_type", data=material_types)

        surface_group = mesh.create_group("boundary_surfaces/discontinuity")
        surface_group.create_dataset(
            "nfaces", data=np.full(nprocs, elements_per_rank, dtype=np.int32))
        # Per-rank CSR: acoustic faces first, then elastic; no poroelastic/gravity.
        surface_group.create_dataset("face_ptr", data=face_ptr)
        surface_group.create_dataset(
            "face_ielem",
            data=np.tile(np.arange(elements_per_rank, dtype=np.int32), nprocs),
        )
        surface_group.create_dataset(
            "gll_nodes",
            data=np.tile(SIDE_FACE_NODES, (nprocs * elements_per_rank, 1)),
        )
        surface_group.create_dataset("norm", data=normals)
        surface_group.create_dataset(
            "jacoSFw",
            data=np.ones((nprocs * elements_per_rank, NGLLSF), dtype="f4"),
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cmb-radius-m", type=float, default=3_482_000.0,
                        help="defaults to the CMB in ak135.smooth.bm")
    # Ten degrees north of the example source avoids the degenerate source axis.
    parser.add_argument("--latitude", type=float, default=-13.3098)
    parser.add_argument("--longitude", type=float, default=-66.88)
    parser.add_argument("--half-width-m", type=float, default=50_000.0)
    parser.add_argument("--element-thickness-m", type=float, default=100_000.0)
    parser.add_argument("--faces-per-side", type=int, default=2,
                        help="acoustic and elastic faces on each target rank")
    parser.add_argument("--nprocs", type=int, default=2,
                        help="number of target mesh ranks")
    args = parser.parse_args()
    path = create_mesh(
        args.output, args.cmb_radius_m, args.latitude, args.longitude,
        args.half_width_m, args.element_thickness_m, args.faces_per_side,
        args.nprocs)
    print(
        f"{path}: {args.nprocs} ranks, {args.faces_per_side} acoustic and "
        f"{args.faces_per_side} elastic radial faces per rank meeting the CMB at "
        f"{args.cmb_radius_m:.3f} m")


if __name__ == "__main__":
    main()
