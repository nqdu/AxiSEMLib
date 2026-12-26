# Command-line reference

Follow the [installation guide](installation.md) to clone the solver and
install the package. The default installation includes NumPy, SciPy, Numba,
h5py, pyproj, mpi4py, PyYAML, tqdm, and Matplotlib, covering every runtime
module. Use an environment whose MPI library matches the job launcher. The
package contains no compiled Python extension; Numba compiles numerical
kernels when first called. The AxiSEM solver is built from its separate
repository.

## `axisemlib merge`

```bash
axisemlib merge cube2sph SPECFEM_DB ../axisem/SOLVER/boundary_faces.dat
axisemlib merge cart SPECFEM_DB ../axisem/SOLVER/boundary_faces.dat --utm-zone 10
axisemlib merge cube2sph mesh.h5 ../axisem/SOLVER/boundary_faces.dat \
    --h5 --surface discontinuity
```

The command reads processor files in numeric order and writes 25 rows per
face as `longitude latitude depth_km`. The `cart` input uses UTM coordinates
and requires a zone. See [the workflow guide](workflow.md#run-axisem-simulation)
for input filenames and coordinate conventions.
For a partitioned `mesh.h5`, add `--h5`. The selected HDF5 boundary surface
uses geocentric XYZ coordinates and follows the same conversion and
rank/local-face ordering as ordinary Cube2sph input. The output remains the
three-column `longitude latitude depth_km` format, so acoustic and elastic
faces must be geometrically distinct and each face center must lie in its own
material. `--surface` defaults to `discontinuity`.

## `axisemlib seismogram`

```bash
axisemlib seismogram AXISEM_RUN --output-dir SEISMOGRAMS
```

For a four-part moment run, it reads each part's `Data/axisem_output.nc4`
and the run's `CMTSOLUTION`. For a single-source run, it reads the run's own
NetCDF file. It sums and rotates recorded receiver traces to North, East, and
vertical. The default output directory is `./SEISMOGRAMS`; files are named
`NETWORK.STATION.BXN.dat`, `.BXE.dat`, and `.BXZ.dat`.

## `axisemlib coupling`

```bash
mpirun -n 8 axisemlib coupling param.yaml
```

The YAML file supplies the AxiSEM run, SPECFEM database, output directory,
time window, coordinate system, and coupling method. Example configurations
are in `EXAMPLES/cube2sph`, `EXAMPLES/specfem3d_cart`, and
`EXAMPLES/physics`. See
[the workflow guide](workflow.md#getting-started-with-examples) for the file
formats and output quantities.

## `axisemlib transpose`

```bash
mpirun -n 8 axisemlib transpose 2.0 AXISEM_RUN [ANOTHER_RUN ...]
```

The first argument is the read buffer size in GiB per rank. The command writes
element-major boundary fields or standard DOF fields as binary files, removes
the converted fields from NetCDF, then uses `h5repack` on `PATH` to repack the
files.

## `axisemlib smooth`

Generate a smoothed PREM or ak135 model for the AxiSEM mesher:

```bash
axisemlib smooth --model ak135 --sigma-km 5 --output-dir ../axisem/MESHER
```

The default model is PREM. The command writes `<model>.smooth.bm` for
`EXT_MODEL`, `<model>.txt` as a radial depth profile, and `smooth.jpg`.
Use `--ngll`, `--element-size-km`, or `--no-plot` to change the smoothing
grid or outputs. The default grid spacing is 1 km.

Add `--with-attenuation` (or `--with-att`) to include native `qka` and `qmu`
while preserving their original discontinuities:

```bash
axisemlib smooth --model ak135 --with-att --output-dir ../axisem/MESHER
```

At each mantle Q jump, both output files contain two rows at the same depth,
one for each side of the interface. Velocity and density remain smoothed and
have identical values on those two rows. Core Q remains native, including its
discontinuities. The `.txt` profile columns become
`negative_depth_km vp vs rho qka qmu`; without the flag they remain
`negative_depth_km vp vs rho`, and both Q columns in `.smooth.bm` remain `9999`.

Use `--smooth-att` to include attenuation and optionally smooth mantle `1/qka`
and `1/qmu`, then convert back to Q. It implies `--with-att` and uses the same
grid and `--sigma-km` as velocity and density. Core Q remains unsmoothed.

The plot shows original and smoothed Vs, plus native Qmu when attenuation is
included. With `--smooth-att`, the Qmu panel also shows the smoothed profile.
The Python API accepts `generate_model(..., with_attenuation=True)` for native
Q or `generate_model(..., smooth_attenuation=True)` for inverse-Q smoothing.

## `axisemlib fit-attenuation`

Fit a Q-independent generalized standard-linear-solid model and optionally
write the coefficient file consumed by AxiSEM:

```bash
axisemlib fit-attenuation --fmin 0.001 --fmax 1 --fref 1 --N 5 --Q 100 \
  --seed 1 --sls-out external_sls_coefs.dat --show
```

The command writes the diagnostic plot to `sls_fit.png` by default. Add
`--show` to display it interactively, and use `--out PATH` to change the image
filename. The target
`--Q` controls the fit evaluation, while the exported basic coefficients are
rescaled to Q=1 so AxiSEM and AxiBasicDB can apply the local `Qmu` and `Qkappa`.
After installation, the equivalent standalone command is `fit-attenuation`
with the same arguments. The former `fit-sls` command name remains available
as a compatibility alias.

## `axisemlib prepare`

`axisemlib prepare` creates one event's `CMTSOLUTION`, `STATIONS`, and
parameter files; see [the preparation guide](prepare_axisem_injection.md).

Use the commands above or import the Python API from `axisemlib`.
