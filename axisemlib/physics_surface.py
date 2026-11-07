"""Read physics-partitioned boundary surfaces from a WaveSem3D mesh."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


NGLLSF = 25
PHYSICS_SUFFIX = ("ac", "el", "poro", "gr")
PHYSICS_INDEX = {name: index for index, name in enumerate(PHYSICS_SUFFIX)}


@dataclass(frozen=True)
class PhysicsFaceBlock:
    """One target rank's full surface or compact block for one physics."""

    rank: int
    physics: str | None
    face_indices: np.ndarray
    coordinates: np.ndarray
    normals: np.ndarray

    @property
    def nfaces(self) -> int:
        return int(len(self.face_indices))


class PhysicsBoundaryMesh:
    """Access ``boundary_surfaces/<name>`` in a partitioned mesh HDF5 file."""

    def __init__(self, filename: str | Path, surface: str = "discontinuity") -> None:
        self.filename = Path(filename)
        self.surface = surface
        self._file: h5py.File | None = None

    def __enter__(self) -> "PhysicsBoundaryMesh":
        self._file = h5py.File(self.filename, "r")
        self._load_metadata()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    @property
    def file(self) -> h5py.File:
        if self._file is None:
            raise RuntimeError("PhysicsBoundaryMesh must be used as a context manager")
        return self._file

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def _load_metadata(self) -> None:
        root = self.file
        group_name = f"boundary_surfaces/{self.surface}"
        if group_name not in root:
            available = sorted(root.get("boundary_surfaces", {}).keys())
            raise KeyError(
                f"boundary surface {self.surface!r} not found in {self.filename}; "
                f"available: {available}"
            )
        self.group = root[group_name]

        nprocs_value = np.asarray(root.attrs.get("nprocs", [])).reshape(-1)
        if len(nprocs_value) != 1 or int(nprocs_value[0]) <= 0:
            raise ValueError(f"{self.filename}: invalid or missing nprocs attribute")
        self.nprocs = int(nprocs_value[0])
        self.nfaces = np.asarray(self.group["nfaces"][:], dtype=np.int64)
        if self.nfaces.shape != (self.nprocs,) or np.any(self.nfaces < 0):
            raise ValueError(f"{group_name}/nfaces must have shape ({self.nprocs},)")

        raw_ptr = np.asarray(self.group["face_ptr"][:], dtype=np.int64)
        expected = self.nprocs * (len(PHYSICS_SUFFIX) + 1)
        if raw_ptr.size != expected:
            raise ValueError(
                f"{group_name}/face_ptr has {raw_ptr.size} values; expected {expected}"
            )
        self.face_ptr = raw_ptr.reshape(self.nprocs, len(PHYSICS_SUFFIX) + 1)
        for rank, row in enumerate(self.face_ptr):
            if row[0] != 0 or row[-1] != self.nfaces[rank] or np.any(np.diff(row) < 0):
                raise ValueError(f"{group_name}/face_ptr is invalid for rank {rank}")

        self.face_offsets = np.concatenate(([0], np.cumsum(self.nfaces)))
        total_faces = int(self.face_offsets[-1])
        required_shapes = {
            "face_ielem": (total_faces,),
            "gll_nodes": (total_faces, NGLLSF),
            "norm": (total_faces, NGLLSF, 3),
        }
        for name, shape in required_shapes.items():
            if self.group[name].shape != shape:
                raise ValueError(f"{group_name}/{name} has shape {self.group[name].shape}; expected {shape}")

        self.nelmnts = np.asarray(root["nelmnts"][:], dtype=np.int64)
        self.ndof = np.asarray(root["ndof"][:], dtype=np.int64)
        if self.nelmnts.shape != (self.nprocs,) or self.ndof.shape != (self.nprocs,):
            raise ValueError("nelmnts and ndof must contain one value per rank")
        self.element_offsets = np.concatenate(([0], np.cumsum(self.nelmnts)))
        self.node_offsets = np.concatenate(([0], np.cumsum(self.ndof)))

    def face_count(self, rank: int, physics: str) -> int:
        index = self._physics_index(rank, physics)
        return int(self.face_ptr[rank, index + 1] - self.face_ptr[rank, index])

    def _physics_index(self, rank: int, physics: str) -> int:
        if not 0 <= rank < self.nprocs:
            raise IndexError(f"rank must be between 0 and {self.nprocs - 1}")
        try:
            return PHYSICS_INDEX[physics]
        except KeyError as exc:
            raise ValueError(f"unknown physics {physics!r}; expected one of {PHYSICS_SUFFIX}") from exc

    def read_block(self, rank: int, physics: str | None = None) -> PhysicsFaceBlock:
        """Read a rank or one physics range in its original face/GLL order."""
        if not 0 <= rank < self.nprocs:
            raise IndexError(f"rank must be between 0 and {self.nprocs - 1}")
        rank_start = int(self.face_offsets[rank])
        if physics is None:
            first = rank_start
            last = int(self.face_offsets[rank + 1])
        else:
            physics_index = self._physics_index(rank, physics)
            first = rank_start + int(self.face_ptr[rank, physics_index])
            last = rank_start + int(self.face_ptr[rank, physics_index + 1])
        face_indices = np.arange(first, last, dtype=np.int64)

        local_elements = np.asarray(self.group["face_ielem"][first:last], dtype=np.int64)
        gll_nodes = np.asarray(self.group["gll_nodes"][first:last], dtype=np.int64)
        normals = np.asarray(self.group["norm"][first:last], dtype=float)
        if np.any(local_elements < 0) or np.any(local_elements >= self.nelmnts[rank]):
            raise ValueError(f"surface {self.surface!r} has an invalid element on rank {rank}")
        if np.any(gll_nodes < 0) or np.any(gll_nodes >= self.file["connectivity"].shape[1]):
            raise ValueError(f"surface {self.surface!r} has an invalid GLL node on rank {rank}")

        element_first = int(self.element_offsets[rank])
        element_last = int(self.element_offsets[rank + 1])
        node_first = int(self.node_offsets[rank])
        node_last = int(self.node_offsets[rank + 1])
        rank_connectivity = np.asarray(
            self.file["connectivity"][element_first:element_last], dtype=np.int64)
        rank_coordinates = np.asarray(
            self.file["globcoord"][node_first:node_last], dtype=float)
        connectivity = rank_connectivity[local_elements]
        if len(face_indices):
            local_nodes = connectivity[np.arange(len(face_indices))[:, None], gll_nodes]
            if np.any(local_nodes < 0) or np.any(local_nodes >= self.ndof[rank]):
                raise ValueError(f"surface {self.surface!r} has an invalid node on rank {rank}")
            coordinates = rank_coordinates[local_nodes]
        else:
            coordinates = np.empty((0, NGLLSF, 3), dtype=float)

        if not np.isfinite(coordinates).all() or not np.isfinite(normals).all():
            raise ValueError(f"surface {self.surface!r} contains nonfinite geometry")
        return PhysicsFaceBlock(
            rank=rank,
            physics=physics,
            face_indices=face_indices,
            coordinates=coordinates,
            normals=normals,
        )

    def iter_blocks(self, physics=("ac", "el")):
        """Yield blocks in the same rank/physics order used for AxiSEM faces."""
        for rank in range(self.nprocs):
            for name in physics:
                yield self.read_block(rank, name)


def resolve_physics_mesh(path: str | Path) -> Path:
    """Accept either ``mesh.h5`` itself or the directory containing it."""
    candidate = Path(path).expanduser()
    if candidate.is_dir():
        candidate = candidate / "mesh.h5"
    return candidate.resolve()
