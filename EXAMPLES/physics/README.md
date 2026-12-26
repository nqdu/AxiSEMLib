# CMB physics-coupling example

This example builds a small target `mesh.h5` whose `discontinuity` surface
straddles the core-mantle boundary. By default it contains two target ranks,
each with two acoustic faces and two elastic faces. Every face is radial: one
five-node edge lies on the 3482 km CMB radius, while the rest extends into
either the outer core or mantle. The two physics sides are therefore
geometrically distinct without an explicit phase identifier.

From this directory, generate the target mesh and the AxiSEM boundary input:

```bash
python make_cmb_test_mesh.py mesh.h5
axisemlib merge cube2sph mesh.h5 boundary_faces.dat --h5
```

The default CMB radius is 3482 km, matching
`../../../axisem/MESHER/ak135.smooth.bm`. Each face is 100 km wide in the
local tangent-plane construction and extends 100 km radially; use
`--half-width-m` or `--element-thickness-m` to change those dimensions.

The generated `boundary_faces.dat` contains eight faces, or 200 rows, with
three columns: longitude, latitude, and depth in km. Acoustic depths are at
least 2889 km and elastic depths are at most 2889 km for a 6371 km Earth;
exactly five nodes per face lie at 2889 km. To select another target-rank count
or a different number of patches per side on every rank, use `--nprocs R` and
`--faces-per-side N`, where `N` must be at least two.

Copy the boundary input to the sibling AxiSEM solver:

```bash
cp boundary_faces.dat ../../../axisem/SOLVER/boundary_faces.dat
```

In `../../../axisem/SOLVER/inparam_basic`, use the `ak135.30` mesh and enable
attenuation if desired:

```text
MESHNAME       ak135.30
ATTENUATION    true
```

In `inparam_advanced`, enable boundary output and begin dumping early enough
to include the requested coupling window:

```text
USE_NETCDF        true
KERNEL_WAVEFIELDS true
SAVE_BDRY_FACES   true
BDRY_FACES_FILE   boundary_faces.dat
DUMP_T0           0.0
```

The supplied coupling window spans 200–499.75 seconds, so set
`SEISMOGRAM_LENGTH` to at least 500 seconds; 600 seconds is sufficient for the
smoke test.

Then run AxiSEM from its `SOLVER` directory:

```bash
./submit.csh cmb_physics_example_v2
```

After all four moment-source runs finish, return here and transpose their
boundary fields:

```bash
mpirun -n 4 axisemlib transpose 0.1 \
  ../../../axisem/SOLVER/cmb_physics_example_v2
```

Then synthesize the physics-separated files:

```bash
mpirun -n 2 axisemlib coupling param.yaml
```

Each target rank produces `discontinuity_ac.bin.rank.?????` with
`[chi, ddchi, u_n]` and `discontinuity_el.bin.rank.?????` with
`[u, a, traction]`. With the defaults, the two MPI workers can own one target
rank's files each.
