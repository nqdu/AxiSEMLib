"""Merge SPECFEM boundary faces into AxiSEM's boundary_faces.dat format."""

from pathlib import Path
from argparse import ArgumentParser
import re

import numpy as np

from .utils import cart2sph, geodetic_to_geocentric


EARTH_RADIUS_M = 6371000.0
DEPTH_TOLERANCE_KM = 1e-6
POINTS_PER_FACE = 25
INPUT_PATTERNS = {
    'cube2sph': re.compile(r'proc(\d+)_wavefield_discontinuity_faces'),
    'cart': re.compile(r'proc(\d+)_normal\.txt'),
}


def _processor_files(input_dir, system):
    """Find input files in numeric processor order, including empty files."""
    pattern = INPUT_PATTERNS[system]
    files = []
    for path in Path(input_dir).iterdir():
        match = pattern.fullmatch(path.name)
        if match:
            files.append((int(match.group(1)), path))
    if not files:
        raise FileNotFoundError(f'No {system} boundary files in {input_dir}')
    return sorted(files)


def _read_points(path, skip_header):
    """Read the first three coordinates in their original face order."""
    if path.stat().st_size == 0:
        return np.empty((0, 3), dtype=float)

    try:
        points = np.loadtxt(path, usecols=(0, 1, 2),
                            skiprows=int(skip_header), ndmin=2)
    except ValueError as exc:
        raise ValueError(f'{path}: invalid coordinate') from exc
    if len(points) == 0:
        return np.empty((0, 3), dtype=float)
    if len(points) % POINTS_PER_FACE:
        raise ValueError(f'{path}: {len(points)} points is not a multiple of {POINTS_PER_FACE}')
    if not np.isfinite(points).all():
        raise ValueError(f'{path}: nonfinite coordinate')
    return points


def merge_surfaces(input_path, output_file, system, utm_zone=None, *,
                   h5=False, surface="discontinuity"):
    """Write lon/lat/depth faces and return ``(proc, local_face)`` per iface.

    The 0-based iface increases by counting complete 25-row faces in ascending
    processor order. Normal and physics columns are omitted from the output.
    With ``h5=True``, ``input_path`` is a partitioned mesh HDF5 file and faces
    are read from ``boundary_surfaces/<surface>`` in the same rank/local-face
    order.
    """
    if system not in INPUT_PATTERNS:
        raise ValueError(f"system must be one of {tuple(INPUT_PATTERNS)}")
    if h5 and system != 'cube2sph':
        raise ValueError('HDF5 input applies only to cube2sph')
    if system == 'cart':
        from pyproj import Proj

        if utm_zone is None or not 1 <= int(utm_zone) <= 60:
            raise ValueError('cart requires a UTM zone from 1 to 60')
        projection = Proj(proj='utm',zone=int(utm_zone),ellps='WGS84')
    elif utm_zone is not None:
        raise ValueError('UTM zone applies only to cart input')

    converted = []
    face_sources = []
    if h5:
        from .physics_surface import PhysicsBoundaryMesh, resolve_physics_mesh

        mesh_path = resolve_physics_mesh(input_path)
        with PhysicsBoundaryMesh(mesh_path, surface) as mesh:
            source_blocks = []
            for rank in range(mesh.nprocs):
                block = mesh.read_block(rank)
                local_faces = block.face_indices - mesh.face_offsets[rank]
                source_blocks.append(
                    (rank, local_faces, block.coordinates.reshape(-1, 3)))
    else:
        source_blocks = [
            (proc, None, _read_points(path, skip_header=(system == 'cart')))
            for proc, path in _processor_files(input_path, system)
        ]

    for proc, face_ids, points in source_blocks:
        if len(points):
            if system == 'cube2sph':
                radius, latitude, longitude = cart2sph(*points[:, :3].T)
                depth_km = (EARTH_RADIUS_M - radius) / 1000.0
            else:
                longitude, geographic_latitude = projection(
                    points[:, 0], points[:, 1], inverse=True)
                latitude = geodetic_to_geocentric(geographic_latitude)
                depth_km = -points[:, 2] / 1000.0

            if not (np.isfinite(longitude).all() and np.isfinite(latitude).all()
                    and np.isfinite(depth_km).all()
                    and np.all((-90 <= latitude) & (latitude <= 90))
                    and np.all((-DEPTH_TOLERANCE_KM <= depth_km)
                               & (depth_km <= EARTH_RADIUS_M/1000 + DEPTH_TOLERANCE_KM))):
                raise ValueError(
                    f'{input_path} rank {proc}: invalid converted longitude, latitude, or depth')
            depth_km = np.clip(depth_km, 0.0, EARTH_RADIUS_M/1000)
            rows = np.column_stack((longitude, latitude, depth_km))
        else:
            rows = np.empty((0, 3))

        converted.append(rows)
        if face_ids is None:
            face_sources.extend((proc, local_face)
                                for local_face in range(len(rows) // POINTS_PER_FACE))
        else:
            face_sources.extend((proc, int(face)) for face in face_ids)

    if not face_sources:
        raise ValueError(f'No boundary faces in {input_path}')

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open('w') as stream:
        for rows in converted:
            np.savetxt(stream, rows, fmt='%.12g')
    return face_sources


def main(argv=None):
    """Run the standalone boundary-face merge command."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=('cube2sph', 'cart'))
    parser.add_argument('input_path', help='SPECFEM directory or mesh.h5')
    parser.add_argument('output_file', help='AxiSEM boundary_faces.dat path')
    parser.add_argument('--utm-zone', type=int, help='required for cart input')
    parser.add_argument('--h5', action='store_true',
                        help='read cube2sph faces from a mesh HDF5 file')
    parser.add_argument('--surface', default='discontinuity',
                        help='HDF5 boundary surface name')
    args = parser.parse_args(argv)
    if args.system == 'cart' and args.utm_zone is None:
        parser.error('--utm-zone is required for cart input')
    if args.system != 'cart' and args.utm_zone is not None:
        parser.error('--utm-zone applies only to cart input')
    if args.h5 and args.system != 'cube2sph':
        parser.error('--h5 applies only to cube2sph input')
    sources = merge_surfaces(
        args.input_path, args.output_file, args.system, args.utm_zone,
        h5=args.h5, surface=args.surface)
    print(f'Wrote {len(sources)} faces to {args.output_file}')


if __name__ == '__main__':
    main()
