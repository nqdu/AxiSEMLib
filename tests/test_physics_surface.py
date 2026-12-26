from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np

from axisemlib.driver import _physics_boundary_face_map, _write_physics_boundary_file
from axisemlib.physics_surface import PhysicsBoundaryMesh
from axisemlib.run_coupling import _validate_config
from axisemlib.surface_merge import EARTH_RADIUS_M, merge_surfaces


CMB_RADIUS_M = EARTH_RADIUS_M - 2_891_000.0
EXAMPLE_CMB_RADIUS_M = 3_482_000.0


def test_cmb_example_has_radial_faces_on_both_sides_of_cmb(tmp_path):
    mesh_file = tmp_path / "mesh.h5"
    generator = (
        Path(__file__).parents[1] / "EXAMPLES/physics/make_cmb_test_mesh.py")
    subprocess.run(
        [sys.executable, str(generator), str(mesh_file), "--faces-per-side", "3"],
        check=True,
    )

    with h5py.File(mesh_file, "r") as mesh:
        group = mesh["boundary_surfaces/discontinuity"]
        np.testing.assert_array_equal(group["nfaces"][:], [6, 6])
        np.testing.assert_array_equal(
            group["face_ptr"][:], [0, 3, 6, 6, 6, 0, 3, 6, 6, 6])

        elements = mesh["globcoord"][:].reshape(12, 125, 3)
        radii = np.linalg.norm(elements, axis=-1)
        material_types = mesh["elem_mat_type"][:]
        acoustic_radii = radii[material_types == 0]
        elastic_radii = radii[material_types == 1]
        assert np.all(acoustic_radii <= EXAMPLE_CMB_RADIUS_M + 0.5)
        assert np.min(acoustic_radii) < EXAMPLE_CMB_RADIUS_M - 99_000.0
        assert np.all(elastic_radii >= EXAMPLE_CMB_RADIUS_M - 0.5)
        assert np.max(elastic_radii) > EXAMPLE_CMB_RADIUS_M + 99_000.0

    cmb_depth_km = (EARTH_RADIUS_M - EXAMPLE_CMB_RADIUS_M) / 1000.0
    with PhysicsBoundaryMesh(mesh_file) as mesh:
        for rank in range(mesh.nprocs):
            acoustic = mesh.read_block(rank, "ac")
            elastic = mesh.read_block(rank, "el")
            acoustic_depth = (
                EARTH_RADIUS_M - np.linalg.norm(acoustic.coordinates, axis=-1)
            ) / 1000.0
            elastic_depth = (
                EARTH_RADIUS_M - np.linalg.norm(elastic.coordinates, axis=-1)
            ) / 1000.0
            assert np.all(acoustic_depth >= cmb_depth_km - 5e-4)
            assert np.all(elastic_depth <= cmb_depth_km + 5e-4)
            np.testing.assert_array_equal(
                np.sum(np.isclose(acoustic_depth, cmb_depth_km, atol=5e-4), axis=1),
                np.full(3, 5),
            )
            np.testing.assert_array_equal(
                np.sum(np.isclose(elastic_depth, cmb_depth_km, atol=5e-4), axis=1),
                np.full(3, 5),
            )
            assert np.all(acoustic_depth[:, 12] > cmb_depth_km + 49.0)
            assert np.all(elastic_depth[:, 12] < cmb_depth_km - 49.0)
            assert not np.allclose(acoustic.coordinates, elastic.coordinates)
            np.testing.assert_allclose(
                np.linalg.norm(acoustic.normals, axis=-1), 1.0, atol=1e-6)
            np.testing.assert_allclose(
                np.linalg.norm(elastic.normals, axis=-1), 1.0, atol=1e-6)

    output = tmp_path / "boundary_faces.dat"
    sources = merge_surfaces(mesh_file, output, "cube2sph", h5=True)
    assert sources == [
        (rank, local_face) for rank in range(2) for local_face in range(6)]
    rows = np.loadtxt(output)
    assert rows.shape == (12 * 25, 3)
    face_depth = rows[:, 2].reshape(12, 25)
    for rank in range(2):
        first = rank * 6
        assert np.all(face_depth[first:first + 3] >= cmb_depth_km - 5e-4)
        assert np.all(face_depth[first + 3:first + 6] <= cmb_depth_km + 5e-4)


def _face_points(radius: float, patch: int) -> np.ndarray:
    grid = np.linspace(-2_000.0, 2_000.0, 5)
    y, z = np.meshgrid(grid + patch * 8_000.0, grid, indexing="ij")
    points = np.column_stack((np.full(25, radius), y.ravel(), z.ravel()))
    return points * (radius / np.linalg.norm(points, axis=1))[:, None]


def _element(points: np.ndarray, interior_radius: float) -> np.ndarray:
    result = np.empty((125, 3), dtype=np.float32)
    result[:25] = points
    repeated = np.tile(points, (4, 1))
    repeated *= (interior_radius / np.linalg.norm(repeated, axis=1))[:, None]
    result[25:] = repeated
    return result


def _write_mesh(path: Path) -> None:
    rank0_ac = _element(_face_points(CMB_RADIUS_M, 0), CMB_RADIUS_M - 1000.0)
    rank0_el = _element(_face_points(CMB_RADIUS_M, 1), CMB_RADIUS_M + 1000.0)
    rank1_ac = _element(_face_points(CMB_RADIUS_M, 2), CMB_RADIUS_M - 1000.0)
    coordinates = np.concatenate((rank0_ac, rank0_el, rank1_ac))
    connectivity = np.concatenate((
        np.arange(250, dtype=np.int32).reshape(2, 125),
        np.arange(125, dtype=np.int32).reshape(1, 125),
    ))
    face_coordinates = np.stack((rank0_ac[:25], rank0_el[:25], rank1_ac[:25]))
    normals = face_coordinates / np.linalg.norm(face_coordinates, axis=-1, keepdims=True)

    with h5py.File(path, "w") as mesh:
        mesh.attrs["nprocs"] = [2]
        mesh.create_dataset("nelmnts", data=np.array([2, 1], dtype=np.int32))
        mesh.create_dataset("ndof", data=np.array([250, 125], dtype=np.int32))
        mesh.create_dataset("connectivity", data=connectivity)
        mesh.create_dataset("globcoord", data=coordinates)
        group = mesh.create_group("boundary_surfaces/discontinuity")
        group.create_dataset("nfaces", data=np.array([2, 1], dtype=np.int32))
        group.create_dataset(
            "face_ptr",
            data=np.array([0, 1, 2, 2, 2, 0, 1, 1, 1, 1], dtype=np.int32),
        )
        group.create_dataset("face_ielem", data=np.array([0, 1, 0], dtype=np.int32))
        group.create_dataset("gll_nodes", data=np.tile(np.arange(25), (3, 1)))
        group.create_dataset("norm", data=normals.astype(np.float32))
        group.create_dataset("jacoSFw", data=np.ones((3, 25), dtype=np.float32))


def test_face_ptr_splits_rank_physics(tmp_path):
    mesh_file = tmp_path / "mesh.h5"
    _write_mesh(mesh_file)

    with PhysicsBoundaryMesh(mesh_file) as mesh:
        assert mesh.face_count(0, "ac") == 1
        assert mesh.face_count(0, "el") == 1
        assert mesh.face_count(1, "ac") == 1
        assert mesh.face_count(1, "el") == 0

        acoustic = mesh.read_block(0, "ac")
        elastic = mesh.read_block(0, "el")
        assert acoustic.coordinates.shape == (1, 25, 3)
        assert elastic.coordinates.shape == (1, 25, 3)

    axisem_dir = tmp_path / "axisem_run"
    axisem_dir.mkdir()
    config = {
        "AXISEM_DIR": str(axisem_dir),
        "SPECFEM_DB": str(mesh_file),
        "SPECFEM_SYSTEM": "physics",
        "OUTPUT_DIR": str(tmp_path / "output"),
        "coupling_method": "wd",
        "t0": 0.0,
        "dt": 0.1,
        "nt": 3,
    }
    _validate_config(config)


def test_merge_cube2sph_h5_writes_rank_and_local_face_order(tmp_path):
    mesh_file = tmp_path / "mesh.h5"
    output = tmp_path / "boundary_faces.dat"
    _write_mesh(mesh_file)

    sources = merge_surfaces(
        mesh_file, output, "cube2sph", h5=True, surface="discontinuity")
    rows = np.loadtxt(output)
    assert sources == [(0, 0), (0, 1), (1, 0)]
    assert rows.shape == (75, 3)

    radius = EARTH_RADIUS_M - rows[:, 2] * 1000.0
    np.testing.assert_allclose(radius, CMB_RADIUS_M, atol=0.5)

    class BoundaryMetadata:
        face_phase = np.array([1, 0, 1], dtype=np.int32)

    with PhysicsBoundaryMesh(mesh_file) as mesh:
        mapping = _physics_boundary_face_map(BoundaryMetadata(), mesh)
    np.testing.assert_array_equal(mapping[(0, "ac")], [0])
    np.testing.assert_array_equal(mapping[(0, "el")], [1])
    np.testing.assert_array_equal(mapping[(1, "ac")], [2])


class _FakeBoundaryDB:
    def __init__(self, phase: int):
        self.face_phase = np.array([phase])
        self.sample_time = np.linspace(0.0, 1.0, 11)
        self.dominant_T0 = 10.0

    def syn_surface_wavefield(self, iface, comp="enz", cmtfile=None,
                              print_output=True):
        time = self.sample_time
        if self.face_phase[iface] == 1:
            return np.stack([row + time for row in range(25)])
        result = np.empty((25, 3, len(time)))
        for row in range(25):
            for component in range(3):
                result[row, component] = 10 * row + component + time
        return result

    def syn_surface_derived_fields(self, iface, cmtfile=None, forcevec=None,
                                   print_output=True):
        if self.face_phase[iface] == 1:
            result = np.zeros((25, 3, len(self.sample_time)))
            result[:, 0] = 2.0
            result[:, 1] = 3.0
            result[:, 2] = 4.0
            return result
        result = np.zeros((25, 6, len(self.sample_time)))
        result[:, 0] = 5.0
        result[:, 1] = 6.0
        result[:, 2] = 7.0
        return result


def _single_face_block(mesh_file: Path, physics: str):
    with PhysicsBoundaryMesh(mesh_file) as mesh:
        return mesh.read_block(0, physics)


def test_raw_acoustic_and_elastic_file_layout(tmp_path):
    mesh_file = tmp_path / "mesh.h5"
    _write_mesh(mesh_file)
    target_time = np.linspace(0.0, 1.0, 21)

    acoustic_file = tmp_path / "discontinuity_ac.bin.rank.00000"
    acoustic_block = _single_face_block(mesh_file, "ac")
    _write_physics_boundary_file(
        _FakeBoundaryDB(1), acoustic_block, np.array([0]),
        "CMTSOLUTION", acoustic_file, target_time)
    acoustic = np.fromfile(acoustic_file, dtype="f4").reshape(21, 3, 1, 25)
    np.testing.assert_allclose(acoustic[:, 0, 0, 3], 3.0 + target_time, atol=1e-5)
    expected_un = acoustic_block.normals[0] @ np.array([2.0, 3.0, 4.0])
    np.testing.assert_allclose(
        acoustic[:, 2, 0], np.broadcast_to(expected_un, (21, 25)), atol=1e-5)

    elastic_file = tmp_path / "discontinuity_el.bin.rank.00000"
    _write_physics_boundary_file(
        _FakeBoundaryDB(0), _single_face_block(mesh_file, "el"), np.array([0]),
        "CMTSOLUTION", elastic_file, target_time)
    elastic = np.fromfile(elastic_file, dtype="f4").reshape(21, 3, 1, 25, 3)
    np.testing.assert_allclose(elastic[:, 0, 0, 4, 2], 42.0 + target_time, atol=1e-5)
    # The synthetic face normal is almost +X, so sigma.n is almost [5, 0, 0].
    np.testing.assert_allclose(elastic[:, 2, 0, :, 0], 5.0, atol=2e-2)

