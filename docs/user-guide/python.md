# Python Package

Install, configure and run Atomiverse from Python: `pip install atomiverse`
for the pure-Python shell, then a native build from a source checkout. The
C++ toolchain, CMake flags and first C++ run are a separate page —
[Getting started](getting-started.md) — and the Driver / Component / Frame
vocabulary these bindings mirror is in [Core concepts](concepts.md).

## Installation

Atomiverse uses a **two-phase** Python install: a pure-Python package from
PyPI, then a native extension you build for your machine. Both phases go
through pip, so `pip uninstall atomiverse` removes everything and a new
release replaces everything.

### Phase 1 — pure Python package

```bash
pip install atomiverse
```

This installs the Python API shell and CLI only — **no C++ compile**, no
prebuilt `_atomiverse` binary. Requires Python ≥ 3.12, NumPy, and
`molcrafts-molpy`, which supplies the Frame type.

```bash
python -m atomiverse            # version + install guidance
python -m atomiverse status     # extension: not installed
```

Importing compute symbols (`atomiverse.md.MD`, …) without a native extension
raises `ImportError` pointing at phase 2.

### Phase 2 — native build from a checkout

The extension is compiled from the **source tag matching the installed
version**, together with a local molpy checkout, using the toolchain described in
[Getting started](getting-started.md) — a C++20 compiler, CMake, BLAS/LAPACK,
a Rust toolchain for molpy's native core, and FFTW3 for `pw` / `kspace`.

```bash
V=$(python -m atomiverse --version)
git clone --recursive --branch v$V https://github.com/MolCrafts/Atomiverse
export ATV_MOLPY_PATH=/absolute/path/to/merged/molpy
pip install 'atomiverse[native]'        # build-time: scikit-build-core, nanobind, maturin

# 1) config   resolve modules → CMake defines, record the build
python -m atomiverse config md pw --mpi --src Atomiverse

# 2) compile  pip wheel → scikit-build-core → CMake, and molpy from the local checkout
python -m atomiverse compile -j 8

# 3) install  pip install of both wheels over the pure package
python -m atomiverse install

python -m atomiverse status
python -m atomiverse run Atomiverse/examples/python/md_lj_argon.py
```

`compile` builds in `<src>/build-python` (override with `config
--build-dir`); a repeat `compile` reuses that CMake tree and only rebuilds
what changed. It builds two wheels into `<build-dir>/dist/`: the extension,
and molpy from `<ATV_MOLPY_PATH>/molpy` (cargo output kept in
`<build-dir>/molpy-target`, so that rebuild is incremental too). `install`
hands both to `pip install --force-reinstall --no-deps` — the extension and
its `_build_info.json` (the defines it was compiled with, which `status`
prints) are ordinary files of the installed distribution.

**Why molpy is rebuilt:** its Python extension and Atomiverse's `molcxx`
bridge exchange a shared native Frame handle. They must use the same local
source tree and compatible ABI. `install` replaces the installed molpy wheel
with the one built from that checkout.

**Modules** are positional on `config` only: `md`, `minimize`, `mc`, `evaluate`,
`vib`, `fem`, `path`, `hf`, `pw`, `gpw`, `am1` (all semiempirical methods),
`cuda`, `hip`, `kspace`, `class2`, `potentials`, `neighbor`. The wheel contains **exactly** the modules listed (plus their
closure) — every other product module is set OFF. Enabling `md` / `mc` /
`minimize` auto-enables `potentials` + `neighbor`; `path` pulls in
`minimize`; `kspace` and `class2` pull in `potentials`.

**Global options** (on `config`, never under a module name):

| Flag | CMake |
|------|--------|
| `--mpi` / `--no-mpi` | `ATV_USE_MPI` |
| `--cuda`, `--hip`, `--hf` | the module of the same name |
| `--real-storage {float,double}` | `ATV_REAL_STORAGE` |
| `--real-work {float,double}` | `ATV_REAL_WORK` |
| `--id-size {bigbig,smallbig}` | `ATV_ID_SIZE` |
| `-D KEY=VALUE` | unbound defines only (e.g. `-D BLA_VENDOR=OpenBLAS`) |

TOML recipe (XOR with positional modules; globals in `[global]` only):

```bash
python -m atomiverse config --config atomiverse-build.toml --src Atomiverse
```

```toml
[modules]
md = true
pw = true

[global]
mpi = true
real_storage = "double"
```

**Which source a build came from:** `atomiverse.__git_commit__` is the
commit the extension was compiled from and `atomiverse.__git_dirty__`
whether tracked files differed from it, read at every build of the tree. A
copy without `.git` (rsync, `git archive`) carries them in a one-line file
`.atv-source-commit` at its root, `<40-hex commit> clean|dirty`, written by
whoever made the copy:

```bash
printf '%s %s\n' "$(git rev-parse HEAD)" \
  "$(git status --porcelain --untracked-files=no | grep -q . \
     && echo dirty || echo clean)" > /path/to/copy/.atv-source-commit
```

Without either the commit is `"unknown"` and `__git_dirty__` is `None`; a
malformed file fails the build.

**Version lock:** the checkout's `__version__` must equal the installed
package version — `config` refuses otherwise, so a native build never
silently swaps the release you installed for a different tree.

**Dry-run** prints the resolved defines and the exact pip commands:

```bash
python -m atomiverse config md --mpi --src Atomiverse --dry-run
python -m atomiverse compile --dry-run
python -m atomiverse install --dry-run
```

**Developing Atomiverse itself:** `pip install -e 'python/[dev,native]'`
installs the source tree editable; the same `config` / `compile` /
`install` stages then build the extension against it.

## What this package exposes (and what it doesn't)

Atomiverse has **no Frame type of its own**. Simulation state crosses the boundary as a **`molpy.Frame`**:
each `run()` borrows the frame, advances a transient execution frame in C++,
and writes positions / velocities / forces / energy back into the same
`molpy.Frame`.

Each category is one module, and a class has one name, `atv.<category>.<name>`:

| Module | What it holds | Build module |
|---|---|---|
| `md` | the `MD` driver, integrators, thermostats, barostats, constraints and fixes | `md` |
| `potentials` | pair, bond, angle, dihedral, improper and many-body terms, implicit solvent | `potentials` |
| `longrange` | Ewald and mesh sums, long-range dispersion | `potentials`, mesh sums `kspace` |
| `neighbor` | the neighbor list | `potentials` |
| `recorder` | trajectory and thermo output | `md` |
| `minimizer` | geometry and cell optimization | `minimize` |
| `path` | reaction paths, replicas and ring polymers | `path` |
| `sampling`, `perturbation` | endpoint work, soft-core energy differences, [switching work](../tutorial/sampling.md#measure-switching-work) and [TI window records](../tutorial/sampling.md#thermodynamic-integration-across-windows) | `evaluate`, plus `potentials` and `neighbor` for soft-core terms |
| `bias` | collective variables and bias potentials | `path` |
| `montecarlo` | Monte Carlo and kinetic Monte Carlo | `mc` |
| `vibration` | Hessian, normal modes, thermochemistry, phonons | `vib` |
| `scf` | Gaussian-basis mean field, correlation, excited states | `hf` |
| `semiempirical` | NDDO, DFTB and xTB methods, atomic charges | `am1` |
| `pw`, `gpw` | periodic density functional theory | `pw`, `gpw` |
| `finite_element` | static [finite elements](finite-elements.md) | `fem` |
| `multiscale` | elastic meshes coupled to atoms | `fem` and `md` |
| `forcefield` | molpy force fields to potentials | `potentials` |

`atv.Evaluate` and `atv.single_point` sit at the top level. A module that the
extension was built without raises an error that names the missing build flag.
`help(atomiverse)` prints the module list.

The backend is a `device=` argument, never a namespace: `atv.md.MD(dt=0.001)`
runs on the CPU, and `device="cuda"` selects the CUDA driver on an extension
built with CUDA and raises `ValueError` otherwise. The setter tables below say
which components the CUDA driver binds.

Periodic image flags are the optional `ix`, `iy`, `iz` columns of the `atoms`
block, dtype `int32` (molpy's dtype for them). A run reads them, counts every
wrap of an atom back into the cell, and writes them back, so
\(x + H\,(ix, iy, iz)\) is the unwrapped position on both backends. A 64-bit
column is rejected, not narrowed: insert `np.int32` values.

## Quickstart: Argon MD

```python
import numpy as np
import molpy
import atomiverse as atv

# 1. Build an FCC lattice of 500 Ar atoms as a molpy.Frame
n_cells = 5
a0 = 5.26  # lattice constant [Å]
basis = [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]
positions = [
    ((ix + bx) * a0, (iy + by) * a0, (iz + bz) * a0)
    for ix in range(n_cells)
    for iy in range(n_cells)
    for iz in range(n_cells)
    for bx, by, bz in basis
]
n = len(positions)
xs, ys, zs = (np.array(c, dtype=np.float64) for c in zip(*positions))

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("x", xs)
atoms.insert("y", ys)
atoms.insert("z", zs)
atoms.insert("mass", np.full(n, 39.948))  # Ar [amu]
atoms.insert("atomic_number", np.full(n, 18, dtype=np.uint32))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(n_cells * a0)

# 2. Configure the MD driver (categorical setters — same as C++)
epsilon, sigma, cutoff = 0.0104, 3.4, 8.5  # LJ-Ar [eV, Å, Å]

sim = atv.md.MD(units="metal")  # Å, eV, ps, g/mol, K
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))  # timestep [ps] (1 fs)
sim.set_observer(atv.md.InitVelocity(temperature=10.0, seed=42))
sim.set_neighbor(atv.neighbor.NeighborList(cutoff))
sim.set_evaluator(atv.potentials.pair.LJCut(epsilon, sigma, cutoff))
sim.set_thermo(100)

# 3. Run (build() is called automatically)
sim.run(frame, 1000)

# 4. Read results back from the SAME molpy.Frame
x = np.asarray(frame["atoms"]["x"])
pe = frame.meta["energy"]  # float [eV]
ke = frame.meta["kinetic"]  # float [eV]
print(f"PE = {pe:.4f} eV,  KE = {ke:.4f} eV,  x[0] = {x[0]:.3f} Å")
```

### Continue a velocity Verlet trajectory

Keep the same driver and Frame for successive calls. A fresh `run(frame, 0)`
evaluates the initial force and potential energy without advancing time.
You can also start with a positive step count. The first kick then uses the
initial force automatically.

This periodic pair uses reduced Lennard-Jones units. The first atom crosses
the positive x face. Wrapping can wait for the neighbor list to rebuild,
so use the image counter to read its continuous position.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(10.0)
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.array([1, 2], dtype=np.uint32))
atoms.insert("mass", np.array([1.0, 2.0]))
for axis, pos, vel in zip(
    "xyz", [(9.995, 1.21), (2.0, 2.23), (3.0, 3.17)], [(1.85, 0.67), (-0.18, 0.22), (0.11, -0.12)]
):
    atoms.insert(axis, np.array(pos))
    atoms.insert("v" + axis, np.array(vel))
    atoms.insert("i" + axis, np.zeros(2, dtype=np.int32))
frame["atoms"] = atoms

sim = atv.md.MD(device="cpu", units="lj")
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.005))
sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
sim.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5, energy_shift=True))
sim.run(frame, 0)
print(frame.meta["energy"])
sim.run(frame, 7)
sim.run(frame, 13)
atoms = frame["atoms"]
print(atoms["x"] + 10.0 * atoms["ix"])
print(frame.meta["energy"] + frame.meta["kinetic"])
```

## Mixing cutoff Lennard-Jones pairs

Supply one diagonal row per interacting type using the frame's `type_id`.
For unlisted pairs, `LJCut` and `LJCutCoulLong` apply the chosen distance
rule separately to the two sizes and the two LJ cutoffs. With
$G=\sqrt{\epsilon_i\epsilon_j}$ the choices are

| `mix` | Distance for inputs $a,b$ | Well depth |
| --- | --- | --- |
| `"arithmetic"` (default, Lorentz–Berthelot) | $(a+b)/2$ | $G$ |
| `"geometric"` | $\sqrt{ab}$ | $G$ |
| `"sixthpower"` (Waldman–Hagler) | $[(a^6+b^6)/2]^{1/6}$ | $2G\sigma_i^3\sigma_j^3/(\sigma_i^6+\sigma_j^6)$ |

An explicit cross row overrides all three mixed values in either order.
Omitting the cutoff on any row selects the global cutoff. The last row
wins, including rows added with `set_type_coeff`. An unlisted pair with
a missing diagonal has no LJ interaction. The neighbor list must cover
the largest cutoff. Energy shifts use each pair's own LJ cutoff.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(10.0)
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.array([1, 2], dtype=np.uint64))
atoms.insert("mass", np.ones(2))
atoms.insert("charge", np.array([0.25, -0.25]))
atoms.insert("x", np.array([2.0, 3.2]))
atoms.insert("y", np.ones(2))
atoms.insert("z", np.ones(2))
frame["atoms"] = atoms

pair = atv.potentials.pair
rows = [pair.LJTypeCoeff(1, 1, 0.8, 0.95, 2.5), pair.LJTypeCoeff(2, 2, 1.2, 1.05)]
for term in (pair.LJCut(rows, 2.75, mix="geometric"), pair.LJCutCoulLong(rows, 0.55, 2.75, mix="sixthpower")):
    sim = atv.Evaluate(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(2.75, 0.3))
    sim.set_evaluator(term)
    if isinstance(term, pair.LJCutCoulLong):
        sim.set_evaluator(atv.longrange.KSpaceEwald(0.55, 1e-10))
    sim.run(frame)
    print(term.mix, frame.meta["energy"])
```

The fused evaluator uses the global cutoff for real-space Coulomb.
Give it charges and a reciprocal solver with the same Ewald splitting
parameter. The read-only `mix` property reports the LJ rule.

## Cubic Lennard-Jones pairs

Use `atv.potentials.pair.LJCubic(epsilon, sigma)` for one well or pass
`LJTypeCoeff` rows for consecutive type IDs starting at zero or one. Give
each type a diagonal with nonnegative well depth (energy) and positive
zero crossing (length). A zero depth disables that pair. An explicit
cross row overrides geometric mixing of both parameters in either order.
Leave all row cutoffs unset.

The read-only properties `pair.epsilon` and `pair.sigma` give the uniform
well parameters. Both are `None` when you pass rows, even a single row.
`pair.coeffs` lists the input rows in order, before mixing or deriving
cutoffs. A uniform well appears as one `(0, 0)` row. Read the bonded
weights from `pair.special`.

The [Holian–Ravelo potential](https://doi.org/10.1103/PhysRevB.51.11275)
follows unshifted 12–6 LJ to its inflection point
$r_s = (26/7)^{1/6} \sigma$. A cubic matches the energy, slope and
curvature there and takes energy and force to zero at $r_c = 67r_s/48$.
There is no additional shift or long-range correction. Use the largest
radius, `pair.cutoff`, for the neighbor list in Evaluate or local MD.
The optional `special=(1, 1, 1)` gives weights in [0, 1] for 1–2, 1–3 and
1–4 neighbors.

This dimer samples the cubic tail of a mixed pair in reduced units.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
atoms.insert("mass", np.ones(2))
atoms.insert("x", np.array([4.0, 5.5]))
atoms.insert("y", np.full(2, 4.0))
atoms.insert("z", np.full(2, 4.0))
frame["atoms"] = atoms

row = atv.potentials.pair.LJTypeCoeff
pair = atv.potentials.pair.LJCubic([row(0, 0, 0.8, 0.8), row(1, 1, 1.2, 1.25)])
print(pair.coeffs[1].sigma, pair.special)
sim = atv.Evaluate(device="cpu", units="lj")
sim.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3))
sim.set_evaluator(pair)
sim.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"])
```

## Expanded Lennard-Jones pairs

Use `atv.potentials.pair.LJExpand(epsilon, sigma, delta, cutoff, energy_shift=True)`
for one set of coefficients shared by all pairs. Use finite run units, with
positive `epsilon` in energy units and positive `sigma` and `cutoff` in
length units. The signed length `delta` moves the core and the physical
cutoff together. Set the neighbor radius to at least `cutoff + delta`,
which must be positive.

For example, this dimer has physical separation 1.25 and effective
separation 1.0 in reduced units.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("mass", np.ones(2))
atoms.insert("x", np.array([4.0, 5.25]))
atoms.insert("y", np.full(2, 4.0))
atoms.insert("z", np.full(2, 4.0))
frame["atoms"] = atoms

sim = atv.Evaluate(device="cpu", units="lj")
sim.set_neighbor(atv.neighbor.NeighborList(2.75, 0.3))
sim.set_evaluator(atv.potentials.pair.LJExpand(1.0, 1.0, delta=0.25, cutoff=2.5))
sim.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"])
```

The interaction vanishes at and beyond the physical cutoff. Inside it,
the LJ distance is `r - delta`. Negative distances retain their sign in
the force. Coincident atoms and `r == delta` raise an error.

The default matches LAMMPS 22 July 2025 with `pair_modify shift yes`.
It subtracts ordinary LJ at `cutoff + delta`, so the energy can jump at
the cutoff when `delta` is nonzero. Set `energy_shift=False` for the
unshifted energy. Both choices give the same forces. The local evaluator
uses unit pair weights without type mixing or tail corrections.

## Force-smoothed Lennard-Jones pairs

Use `atv.potentials.pair.LJSmooth(epsilon, sigma, inner, cutoff, energy_shift=False)`
to bring the radial force and its slope to zero at the cutoff. Below
`inner` the force is ordinary 12-6 Lennard-Jones. Inside the shell a
cubic replaces that force, matching its value and derivative at `inner`.
The energy follows by integrating the cubic. At and beyond `cutoff`
both the energy and force are zero.

The default leaves the core energy unchanged, so the energy can jump at
the cutoff. Set `energy_shift=True` to subtract the limiting energy at
the cutoff from every interacting pair. This makes the energy continuous
without changing forces or virials. Equal radii give truncated LJ with
the same shift option and generally a force jump.

Use finite run units with `epsilon >= 0` in energy units, `sigma > 0`
and `0 < inner <= cutoff` in length units. The neighbor list must cover
`cutoff`. All pairs share one set of coefficients and have unit weights.
There is no type mixing or tail correction. Coincident interacting sites
raise an error.

This periodic dimer is two reduced length units apart, in the smoothing shell.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("mass", np.ones(2))
atoms.insert("x", np.array([0.25, 10.25]))
atoms.insert("y", np.full(2, 3.25))
atoms.insert("z", np.full(2, 4.5))
frame["atoms"] = atoms

sim = atv.Evaluate(units="lj")
sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
sim.set_evaluator(atv.potentials.pair.LJSmooth(1.25, 0.9375, 1.5, 2.5, energy_shift=True))
sim.run(frame)
print(frame.meta["energy_pair"], frame["atoms"]["fx"])
```

## Brownian diffusion and drift

Use `atv.md.integrator.Brownian(dt, D, temperature=300, seed=1)` for
overdamped motion on the CPU.
Each coordinate moves by `D F dt / (k_B T)` plus independent Gaussian noise
with standard deviation `sqrt(2 D dt)`. Read positions to measure diffusion.
The integrator leaves velocities unchanged. Use it without a thermostat.

Save this example as `diffusion.py` and run `mpiexec -n 2 atomiverse diffusion.py`
with an MPI launcher build. The two unit charges start on opposite sides of
the domain boundary. The zero-strength pair and its neighbor list let them
diffuse independently in a uniform field. After 100 steps the expected
x displacement is 0.05 and the variance of each coordinate is 0.25.
Individual displacements fluctuate around the mean.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(20)
atoms = molpy.Block()
x0 = np.array([10.01, 9.99])
atoms.insert("x", x0.copy())
atoms.insert("y", np.array([6.0, 14.0]))
atoms.insert("z", np.full(2, 10.0))
for axis in "xyz":
    atoms.insert("v" + axis, np.zeros(2))
atoms.insert("tag", np.array([19, 7], dtype=np.int32))
atoms.insert("type_id", np.ones(2, dtype=np.uint32))
atoms.insert("mass", np.ones(2))
atoms.insert("charge", np.ones(2))
frame["atoms"] = atoms

sim = atv.md.MD(device="cpu", units="lj")
sim.set_integrator(atv.md.integrator.Brownian(dt=0.01, D=0.125, temperature=1.25, seed=271828))
sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.1))
sim.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.5))
sim.set_evaluator(atv.md.FixEfield(0.5, 0.0, 0.0))
sim.run(frame, 100)
result = frame["atoms"]
print(result["x"] + 20 * result["ix"] - x0)
```

Supply positive masses and distinct, stable tags. The 64-bit seed, tag and
absolute step determine each noise draw, so atoms keep their streams when
they cross rank boundaries. The launcher returns the atoms in input order.
Submit the entire trajectory in one `run(frame, n_steps)` call. Each launcher
call starts a fresh driver and restarts the noise sequence. Local runs on
the same unedited frame continue the step counter.

Use positive `dt`, `D` and temperature in the run's time, length²/time and
temperature units. For example, `metal` uses ps, Å²/ps and K. The read-only
`dt` and `D` properties retain those units.

## Reactive hydrocarbon bonds

Use `atv.potentials.REBO()` for the fixed second-generation C/H parameter
set (3 July 2018) in metal units. The evaluator reads `atomic_number`
(6 for C, 1 for H) and stable tags. It determines bonds from the current
positions, so no bond topology is needed. Supply a neighbour list with
at least 2 Å of interaction coverage, excluding the skin.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
xyz = np.array([[9.31, 10.0, 10.0], [10.69, 10.0, 10.0], [8.75, 10.9, 10.0], [11.25, 9.1, 10.2]])
for axis, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(axis, column.copy())
atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
atoms.insert("atomic_number", np.array([6, 6, 1, 1], dtype=np.uint64))
atoms.insert("type_id", np.array([0, 0, 1, 1], dtype=np.uint64))
frame["atoms"] = atoms

term = atv.potentials.REBO()
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
driver.set_evaluator(term).run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"], frame.meta["stress"])
```

The term adds its full energy to both `energy` and `energy_pair` (eV).
Forces are in eV/Å and `stress` holds the extensive virial in eV in
xx, yy, zz, xy, xz, yz order. The
[bond order](../tutorial/ch16-many-body-potentials.md#reactive-hydrocarbon-bonds)
includes conjugation and an internal C–C dihedral. There is no independent
torsion or dispersion energy. See the
[force-field roadmap](../roadmap/force-fields.md) for backend coverage.

For dynamics, use the same neighbour and evaluator setters on `atv.md.MD`
with metal units, masses, velocities and an integrator. Run REBO dynamics
locally because the MPI task launcher cannot send this evaluator to workers.

## Nanotube axial stretch

Use `atv.potentials.bond.NanotubeStretch` for the axial elasticity of a
coarse-grained carbon nanotube. Each bond connects two beads. Supply a row
for each raw `bonds.type_id`, starting at zero. For one-based types, include
a valid unused row at index zero. A missing coefficient row raises
`ValueError` during evaluation.

- A carbon row `(n, m, r0)` takes two nonnegative integer chiral indices,
  conventionally $n \ge m \ge 0$, with at least one nonzero. The run must
  have a physical unit scale.
- A custom row `(K, r0)` takes the harmonic coefficient in run energy per
  length squared. Custom rows alone also work in reduced units.
- Use finite, positive values for $K$ and for the rest length $r_0$ in run
  length units. You can mix both kinds of row in one table.

For both `bond.NanotubeStretch` and `bond.Harmonic`, supply a flat
`bonds` block with one row per bond. Frame conversion counts the rows
owned by each `atomi` to populate the native `num_bond` field. On each
topology rebuild, the evaluator raises `RuntimeError` if an owned atom's
count is negative or exceeds `bond_per_atom`, the number of slots per atom.

The carbon model uses the radius $R$ in Å and axial rigidity $A$ in eV/Å
from the [mesoscopic nanotube model](https://doi.org/10.1103/PhysRevB.71.165417).

$$
R = \frac{1.421\sqrt{3(n^2+nm+m^2)}}{2\pi}, \qquad
A = 86.64 + 100.56 R.
$$

At setup the evaluator converts $A$ to the run's force unit and sets
$K=A/(2r_0)$. The energy is $K(r-r_0)^2$ using the closest periodic
image. The radial force $-2K(r-r_0)$ pushes the beads apart in compression,
vanishes at equilibrium and pulls them together in tension. At exact
overlap the force is zero and the energy is $Kr_0^2$. This term has no
buckling or fracture transition.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(80.0)
atoms = molpy.Block()
atoms.insert("mass", np.full(2, 3000.0))
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("x", np.array([4.0, 18.5]))
for axis in "yz":
    atoms.insert(axis, np.full(2, 4.0))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
    bonds.insert(key, np.array([value], dtype=np.uint64))
frame["bonds"] = bonds

driver = atv.Evaluate(device="cpu", units="metal")
driver.set_evaluator(atv.potentials.bond.NanotubeStretch([(10, 10, 14.0)]))
driver.run(frame)
print(frame.meta["energy_bond"], frame["atoms"]["fx"])
```

For dynamics, pass the same kind of evaluator to `atv.md.MD.set_evaluator`
and set an integrator. The example reports eV and eV/Å. See the
[force-field roadmap](../roadmap/force-fields.md#1-bonded) for backend coverage.

## Generalized FENE bonds

Use `atv.potentials.bond.FeneNM` for a finitely extensible spring with
a short-range core whose exponents you choose. Each argument is a table
indexed by the zero-based bond `type_id`. Supply one edge per bond.
In run units, `K` is a positive energy per length squared, `R0` and `r0`
are positive lengths and `E0` is a nonnegative energy. All parameters
must be finite. The dimensionless exponents `n` and `m` can be distinct
positive real numbers in either order.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("x", np.array([3.0, 3.9375]))
atoms.insert("y", np.full(2, 4.0))
atoms.insert("z", np.full(2, 5.0))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
    bonds.insert(key, np.array([value], dtype=np.uint64))
frame["bonds"] = bonds

term = atv.potentials.bond.FeneNM(K=[30], R0=[1.5], E0=[1], r0=[1], n=[14], m=[7])
sim = atv.Evaluate(device="cpu", units="lj")
sim.set_evaluator(term)
sim.run(frame)
print(frame.meta["energy_bond"])  # 16.043242298164717 in reduced LJ units
```

For minimum-image distance $r$, the spring contributes
$-K R_0^2 \log(q)/2$ with $q=1-r^2/R_0^2$. Below $r_0$, the bond
also contributes $E_0(m x^n-n x^m)/(n-m)$ with $x=r_0/r$.
The core force approaches zero at $r_0$. Its energy jumps from
$-E_0$ to zero there because the core is unshifted. Set `E0` to zero to
omit it. Both contributions count toward `energy_bond`.

At $q < 0.02$ the evaluator warns and uses 0.02 for both spring energy
and force. In this region the force no longer follows the derivative
of the clamped energy. Coincident endpoints, nonfinite distances and
$q \le -0.21$ raise an error. Avoid crossing the energy jump or entering
the clamp when testing energy conservation.

For local dynamics pass the term to `atv.md.MD.set_evaluator`. Pair
interactions are independent. To exclude only directly bonded pairs,
register `atv.neighbor.NeighborList(2.5, 0.3)` with `set_neighbor` and
`atv.potentials.pair.LJCut(1, 1, 2.5, s12=0, s13=1, s14=1, energy_shift=False)`
with `set_evaluator` before running. See the
[force-field roadmap](../roadmap/force-fields.md#1-bonded) for backend coverage.

## Expanded FENE bonds

Use `atv.potentials.bond.Fene(K, R0, epsilon, sigma)` for a FENE spring
with a Weeks–Chandler–Andersen (WCA) core on each bond. Both contributions
go into `energy_bond`. This constructs `FeneExpand` at zero offset using the
minimum-image distance `s = r`. For a signed offset, use
`atv.potentials.bond.FeneExpand(K, R0, epsilon, sigma, delta)` to evaluate
both terms at `s = r - delta`.

With only two arguments, `Fene(K, R0)` is a pure spring that raises
`RuntimeError` at `r >= R0`. The stretch limits below apply to the forms
with a bonded core, including when `epsilon` is zero.

Supply one value per zero-based bond type in each vector. In the run's
units, `K` is a positive energy per length squared, `R0` and `sigma` are
positive lengths, `epsilon` is a nonnegative energy and `delta` is a signed
length. All coefficients must be finite.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("x", np.array([4.0, 5.0]))
for axis in "yz":
    atoms.insert(axis, np.full(2, 4.0))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
    bonds.insert(key, np.array([value], dtype=np.uint64))
frame["bonds"] = bonds

sim = atv.Evaluate(device="cpu", units="lj")
sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
sim.set_evaluator(atv.potentials.bond.Fene(K=[30], R0=[1.5], epsilon=[1], sigma=[1]))
sim.set_evaluator(atv.potentials.pair.LJCut(0.35, 1.1, 2 ** (1 / 6) * 1.1, s12=0, s13=1, s14=1, energy_shift=True))
sim.run(frame)
print(frame.meta["energy_bond"], frame.meta["energy_pair"], frame["atoms"]["fx"])
```

The shifted pair term is optional. Here `s12=0` excludes the dimer from that
term, so `energy_pair` is zero. In a chain, `s13=1` and `s14=1` keep the next
two shells at full strength. These weights belong to the pair term and stay
in effect even if you set a bond type’s `epsilon` to zero. The bonded core
vanishes for `abs(s) >= 2**(1/6) * sigma`. For example, passing `delta=[0.25]`
to `FeneExpand` moves the core cutoff to `r = 0.25 + 2**(1/6) * sigma`
on the positive branch.

Use the same bonded core in local `atv.md.MD.set_evaluator`. The MPI launcher
carries only the two-argument spring. See the [force-field roadmap](../roadmap/force-fields.md#1-bonded)
for backend coverage.

For `q = 1 - (s/R0)**2` below 0.1 the component warns and uses 0.1 for
both spring energy and force. The evaluator rejects `abs(s) >= 2 * R0`
before clamping, including equality at either limit.
Coincident atoms, nonfinite distances and `r = delta` also raise errors.
The virial uses the full minimum-image displacement.

## Charged systems: Coulomb and PME

Charges are **Frame data**: add a per-atom `charge` column [e] to the
`atoms` block, the same way you added `x`, `mass` and `atomic_number`. On an
existing frame the block is a live view, so this writes through:

```python
frame["atoms"].insert("charge", np.array([0.5, -0.5]))  # [e], one per atom
```

A run that registers a Coulomb evaluator on a frame without that column
raises instead of reading every charge as zero. That asymmetry is
deliberate: a forgotten charge column and an intentionally neutral system
look identical once the frame reaches C++, and the forgotten one produces
finite, plausible, silently wrong numbers. If you really do mean zero,
insert an explicit zero column and the check passes.

**Damped electrostatics.** Choose one standalone model for a local
`Evaluate`, `MD` or `Minimize` run. DSF uses polynomial screening and shifts
the potential and force toward zero at the cutoff. Wolf shifts the
energy and force independently. Both include self energy for every charge,
even an isolated one. Neither takes a reciprocal solver.

To use `device="cuda"` in either example below, build the Python extension
with `ATV_BUILD_CUDA=ON` and `ATV_BUILD_MD=ON`. The CUDA `Evaluate` and
`MD` drivers share the neighbor and damped Coulomb bindings.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(16)
atoms = molpy.Block()
for key, values in zip("xyz", ([2.0, 3.25], [4.0, 4.5], [4.0, 4.75])):
    atoms.insert(key, np.array(values))
atoms.insert("mass", np.ones(2))
atoms.insert("charge", np.array([0.75, -0.5]))
frame["atoms"] = atoms

device = "cpu"  # Set to "cuda" for a GPU run.
for pair in (atv.potentials.pair.CoulDSF, atv.potentials.pair.CoulWolf):
    sim = atv.Evaluate(device=device, units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(7, 0.5))
    sim.set_evaluator(pair(alpha=0.32, cutoff=7))
    sim.run(frame)
    print(pair.__name__, frame.meta["energy"], frame.meta["stress"])
```

For a zero-step force evaluation with the same Frame, use

```python
import os

md = atv.md.MD(device=device, units="lj")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
md.set_neighbor(atv.neighbor.NeighborList(7, 0.5))
md.set_evaluator(atv.potentials.pair.CoulWolf(0.32, 7))
if device == "cuda":
    # Request the virial without keeping a pressure file.
    md.set_pressure_series(os.devnull, every=1, epsilon_ev=1.0, direction=0)
md.run(frame, 0)
print(frame.meta["energy"], frame["atoms"]["fx"], frame.meta["stress"])
```

Use finite `alpha >= 0` in inverse run length and a finite positive
`cutoff` in run length. The list must cover that cutoff. At and beyond it
the pair term vanishes. Each of `s12`, `s13` and `s14` defaults to 1 and
must lie in [0, 1]. For bonded shells a zero weight removes the bare Coulomb
term and can leave a screened remainder. On repeated calls with a bonded
Frame, keep bond endpoints aligned with the current rows using atom tags
if the neighbor list reordered the atoms. See the
[edited charge replay](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/forcefield/damped-coulomb/replay.py).
Use `coulomb=None` for the run constant or pass a finite positive value in
energy × length / charge² including any dielectric divisor.

**Slater charges.** Use a finite charge distribution when two sites can
overlap. All types share a positive decay length and a hard cutoff, both in
run lengths. Each shell weight in [0, 1] scales the entire pair term. A zero
weight excludes that shell. With the charged Frame above, evaluate the
energy, forces and virial as follows.

```python
sim = atv.Evaluate(units="lj")
sim.set_neighbor(atv.neighbor.NeighborList(7, 0.5))
pair = atv.potentials.pair.CoulSlaterCut(decay_length=1.2, cutoff=7)
print(pair.special_bonds, pair.coulomb)  # (1.0, 1.0, 1.0) None
sim.set_evaluator(pair)
sim.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"], frame.meta["stress"])
```

The read-only `special_bonds` tuple contains the 1–2, 1–3 and 1–4 weights,
in order. The read-only `coulomb` property keeps the explicit override or
`None` even after a run.

The same evaluator works with local MD. Supply a neighbor list covering the
cutoff and an explicit `charge` column. Use `coulomb=None` for the run
constant or pass the constant divided by the dielectric. Coincident sites
have finite energy and zero force. The energy and force drop to zero at the
cutoff without a shift, so crossing it can change the total energy abruptly.

**Truncation and Ewald.** Choose one of the following instead of a damped model.

```python
cutoff = 5.0

# 1. Truncated Coulomb — self-contained, no reciprocal partner.
truncated = atv.Evaluate(units="metal")
truncated.set_neighbor(atv.neighbor.NeighborList(cutoff))
truncated.set_evaluator(atv.potentials.pair.CoulCut(cutoff))

# 2. Ewald/PME split — BOTH halves, at the SAME alpha.
alpha = 3.5 / cutoff  # [1/Å]; see below
split = atv.Evaluate(units="metal")
split.set_neighbor(atv.neighbor.NeighborList(cutoff))
split.set_evaluator(atv.longrange.CoulLong(alpha, cutoff))
split.set_evaluator(atv.longrange.KSpacePME(alpha, grid_spacing=0.5, order=6))
```

Both models read the neighbor list. A list with a cutoff below the Coulomb
cutoff raises at `build()`.

**Why a split at all.** In a periodic cell the plain `q_i q_j / r` sum
converges only conditionally: `1/r` decays too slowly to truncate. An
*Ewald split* rewrites it as a screened short-range part,
`erfc(alpha·r) q_i q_j / r`, which *does* decay fast enough to cut off, plus
a smooth remainder that converges in a few Fourier components. `alpha`
[1/Å] sets where that boundary falls: larger `alpha` screens the real-space
term harder and moves work into the reciprocal sum. The rule of
thumb `alpha = 3.5 / cutoff` puts the screened pair term at
`erfc(3.5) ≈ 7e-7` of the bare one by the time it reaches the cutoff.

The split is a matched pair: the driver requires exactly one real-space and
one reciprocal-space participant, so installing `CoulLong` or `KSpacePME`
alone raises at `build()`. On the reciprocal side, `KSpacePME` is *smooth
Particle-Mesh Ewald* — charges are spread onto a mesh, the mesh is
Fourier-transformed, multiplied by a kernel fixed by the cell, `alpha` and
`order`, and transformed back. `grid_spacing` [Å] sets how fine that
mesh is (smaller = more accurate and costlier) and `order` is the B-spline
interpolation order — the width in mesh points of the stencil each charge
is spread over (≥ 3, default 6).

**How this is checked.** `python/tests/test_md.py` builds a rock-salt NaCl
cell (64 ions, `charge` = ±1 e, nearest-neighbour spacing d = 2.8201 Å,
cutoff 5.0 Å) and compares the PME energy against the analytic *Madelung*
lattice energy — the exact electrostatic energy of an infinite ionic
lattice, `E = −½·N·M·k_e/d`, where `N` is the ion count, `M = 1.7475646` is
the rock-salt Madelung constant (a purely geometric lattice sum),
`k_e = 14.399645 eV·Å/e²` is the Coulomb constant in these units, and `d` is
the nearest-neighbour spacing. The tolerance is 5e-4 relative, which is the
PME discretization budget at 0.5 Å / order 6.

### Conducting periodic multipoles

Use `PeriodicFMM` once for all Coulomb interactions in a neutral, fully
periodic orthorhombic box. The longest side may be at most 1.5 times
the shortest. Use one rank and keep the cell, atom count and topology
fixed. The evaluator bins its own particles. Omit the neighbor list
unless another interaction needs one. Omit all other Coulomb terms.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(2.0)
atoms = molpy.Block()
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("mass", np.ones(2))
atoms.insert("charge", np.array([1.0, -1.0]))
for axis in "xyz":
    atoms.insert(axis, np.array([0.25, 1.25]))
frame["atoms"] = atoms
sim = atv.Evaluate(units="lj")
sim.set_evaluator(atv.longrange.PeriodicFMM(order=32, shells=4, leaf_capacity=96))
sim.run(frame)
print(frame.meta["energy"])  # CsCl Madelung energy, about -1.01768
```

The same evaluator works with `MD.set_evaluator`. Supply unique tags and
bonds for `special=[s12, s13, s14]` to scale the nearest bonded image
(defaults are all one). Other images retain their full interaction.
`order` (8–36) limits total harmonic degree. `shells` (2–6) counts
direct layers of leaf boxes per axis. Increase them independently to
check convergence. Smaller positive `leaf_capacity` reduces mean
occupancy and increases storage for translations. The power-of-two
grid controls mean occupancy, so individual boxes can hold more atoms.

### Per-atom direct Ewald results

In a fully periodic local 3D cell, pass `per_atom=True` to
`sim.set_evaluator(atv.longrange.KSpaceEwald(alpha, accuracy), per_atom=True)`.
Also install `CoulLong` with the same `alpha` and a covering neighbor list.
See the [worked example](../tutorial/methods/longrange-ewald-pme.md#per-atom-energy-and-virial).

After `sim.run(frame)`, read `frame["atoms"]["ewald_energy"]` and
`ewald_virial_xx`, `ewald_virial_yy`, `ewald_virial_zz`, `ewald_virial_xy`,
`ewald_virial_xz`, `ewald_virial_yz` from the same block in input tag order.
All seven columns use the Frame's energy unit and exclude real-space pairs.
For example, `Evaluate(units="metal")` writes kcal/mol to a `real` Frame.
To convert a `metal` result to kcal/mol while keeping the original in eV,
use `converted = atv.units.convert(frame, "real")`.
Energy includes self and background contributions. The raw reciprocal
virial has the sign of pressure times volume and excludes the diagonal
background term included in `frame.meta["stress"]`.
Save the columns before reusing the frame. Each Evaluate call clears
them before validation, even when site output is disabled.

### Energy and net force between two groups

Use `Evaluate.set_observer` with `atv.longrange.EwaldGroupGroup` to measure
the electrostatic interaction of two selections in a conducting, fully
periodic 3D cell. Set `atoms.group_mask` to a `uint64` column with values
up to \(2^{31}-1\). The two lowest bits select A and B. Use 0 for neither,
1 for A, 2 for B and 3 for both. Higher bits are ignored.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(24.0)
atoms = molpy.Block()
atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
atoms.insert("mass", np.ones(3))
atoms.insert("charge", np.array([1.0, -0.5, -0.5]))
atoms.insert("group_mask", np.array([1, 3, 2], dtype=np.uint64))
atoms.insert("x", np.array([0.8, 4.0, 23.1]))
atoms.insert("y", np.array([2.0, 3.3, 4.1]))
atoms.insert("z", np.array([3.0, 2.4, 5.6]))
frame["atoms"] = atoms

sim = atv.Evaluate(units="lj")
sim.set_neighbor(atv.neighbor.NeighborList(10.0, 0.5))
sim.set_observer(atv.longrange.EwaldGroupGroup(0.3, 10.0, accuracy=1e-8))
sim.run(frame)
print(frame.meta["ewald_group_energy"])
print(frame.meta["ewald_group_force"])  # x, y, z on A from B
```

Each `Evaluate` driver accepts one `EwaldGroupGroup` observer. With the
observer installed, `run(frame)` clears both results from `frame.meta`
before validating the input. If validation fails, both keys remain
absent. Save any values you need before running the driver again.

The observer uses one split `alpha` (inverse length) for real pairs inside
`cutoff` (length) and the direct reciprocal sum. The latter keeps modes
with Gaussian weight at least `accuracy` (default `1e-5`). The default
`screening="exact"` uses analytic erfc. Choose `screening="as26"` for
Abramowitz–Stegun 7.1.26 with the rounded force coefficient 1.12837917.
All pairs have unit weight, including bonded pairs. Use one rank and a
half neighbor list covering the cutoff. Slab corrections are unavailable.

The outputs use the run's units of energy and force. Swapping A and B
reverses the force. A pair shared by both groups contributes once to
energy and zero net force. Identical selections give their subsystem
energy, including periodic images and the self correction. An empty
selection gives zero. Set `boundary=False` to omit only the uniform
background energy. The observer adds nothing to the system energy,
atomic forces or stress. To compute these too, mount physical evaluators
on the same driver. Use a separate pass for charge equilibration.

### Multilevel summation for an isolated salt droplet

Use `atv.longrange.MultilevelSummation(cutoff, mesh, order=10)` with the
`kspace` module for a single-frame evaluation of neutral point ions.
The evaluator includes the pair correction and the smooth Coulomb sum.
Install it once and give the neighbor list at least the same cutoff.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(32.0, pbc=[False] * 3)
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("mass", np.array([22.99, 35.45]))
atoms.insert("charge", np.array([1.0, -1.0]))
atoms.insert("x", np.array([12.25, 18.75]))
atoms.insert("y", np.array([16.0, 16.0]))
atoms.insert("z", np.array([16.0, 16.0]))
frame["atoms"] = atoms

sim = atv.Evaluate(device="cpu", units="metal")
sim.set_neighbor(atv.neighbor.NeighborList(10.0, 1.0))
sim.set_evaluator(atv.longrange.MultilevelSummation(10.0, (16, 16, 16), order=6))
sim.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"], frame.meta["stress"])
```

The example gives about −2.21531 eV. Forces are in eV/Å and `stress` is the
extensive virial in eV, ordered xx, yy, zz, xy, xz, yz. Both parts contribute
to `energy_pair`. All pairs have unit weight, including bonded neighbors.
Use a complete frame on one process, with finite charges summing to within
$10^{-5}$ elementary charges of zero. There is no neutralizing background.

Set all faces open and keep coordinates in $[0,L)$ on each axis of a
zero-origin orthorhombic cell. The three mesh entries count intervals along
each edge and must be powers of two. Choose order 4, 6, 8 or 10. The cutoff
and order fix the polynomial that smooths the interaction inside the cutoff.
The mesh extends past the faces to hold the full interpolation stencil.
It stays anchored to the box, so translating the ions can change the
discretization error. Refine the mesh at fixed cutoff to check convergence.

### A slab periodic in x and y

Use `atv.longrange.Ewald2D` once for the complete Coulomb interaction of a neutral
orthorhombic slab. Omit `CoulLong` and all reciprocal partners. The local
driver needs a neighbor list covering the real cutoff (half list on CPU,
cluster tiles on CUDA). The cutoff must be
less than half each planar period. There are no bonded exclusions or
neutralizing background.

```python
import os

import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.from_lengths_tilts([12, 10, 92], [0, 0, 0])
atoms = molpy.Block()
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("mass", np.ones(2))
atoms.insert("charge", np.array([1.0, -1.0]))
atoms.insert("x", np.array([2.0, 2.0]))
atoms.insert("y", np.array([2.0, 2.0]))
atoms.insert("z", np.array([1.0, 91.0]))
frame["atoms"] = atoms

device = "cpu"  # Set to "cuda" for a single GPU.
sim = atv.Evaluate(units="lj", device=device)
sim.set_neighbor(atv.neighbor.NeighborList(4.7, 0.2))
sim.set_evaluator(atv.longrange.Ewald2D(alpha=1.35, cutoff=4.7, device=device))
sim.run(frame)
print(frame.meta["energy"])  # about 4.35828

md = atv.md.MD(units="lj", device=device)
md.set_neighbor(atv.neighbor.NeighborList(4.7, 0.2))
md.set_evaluator(atv.longrange.Ewald2D(1.35, 4.7, device=device))
md.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
md.set_thermo(1)
if device == "cuda":
    # Request the virial without keeping a pressure file.
    md.set_pressure_series(os.devnull, every=1, epsilon_ev=1.0, direction=0)
md.run(frame, 1)
print(frame.meta["stress"])  # xx, yy, zz, xy, xz, yz (extensive virial)
```

Keep the storage box periodic on all axes. Only x and y have electrostatic
images, so the ions are 90 lengths apart along z even though the wrapped
distance is 2. The dimensionless `accuracy`
(default `1e-16`) controls the reciprocal tail. Choose `alpha` in inverse
run lengths and `cutoff` in run lengths to suppress the real-space tail
separately. For fixed-cell `MD` use the same registration with
`VelocityVerlet`. Keep charges fixed and preserve the image column `iz`
so the physical height remains `z + Lz * iz`. Rebuild before the occupied
height range grows by more than `1 / alpha` from its initial value.

### Fixed Gaussian charges

Use `atv.potentials.pair.GaussianCoul` with
`Evaluate` to compute the real-space energy and forces for fixed charges.
Select the device on `Evaluate`. To run the example on one GPU, change
`device="cpu"` to `device="cuda"` and keep the same potential and neighbor list.
In this example type 0 is a point ion and type 1 has inverse width
0.8 Å⁻¹. The hard cutoff excludes pairs at or beyond 3 Å.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(12)
atoms = molpy.Block()
atoms.insert("x", np.array([1.75, 1.0]))
atoms.insert("y", np.array([1.50, 1.0]))
atoms.insert("z", np.array([1.25, 1.0]))
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.array([1, 0], dtype=np.uint32))
atoms.insert("charge", np.array([0.75, -0.5]))
frame["atoms"] = atoms

driver = atv.Evaluate(device="cpu", units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))
driver.set_evaluator(atv.potentials.pair.GaussianCoul(3.0, eta_by_type=[0.0, 0.8]))
driver.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"])
```

Supply both `charge` (in elementary charges here) and `type_id`. Each
nonpositive entry denotes a point charge. A nonempty table must cover
every type, even isolated sites. Pass `[]` for all points. By default the
Gaussian self energy contributes to `energy` and `energy_pair` (eV), with
zero force and virial. Set `include_self=False` to omit it. This evaluator
leaves charges fixed and performs no reciprocal sum. Each driver copies
the parameters at registration, so you can reuse the same
`potentials.pair.GaussianCoul` object across drivers.

On CUDA, each positive inverse width in `eta_by_type` must remain finite
and nonzero when converted to the force precision (`float` in mixed and
single builds). Otherwise, `set_evaluator` raises `ValueError` at registration.

### Permanent dipole angle

Use `atv.potentials.angle.Dipole(K, gamma0)` to restrain a moment relative
to another site. Each angle lists three distinct **atom rows** in order.
The first carries the moment, the second is the reference and the third
is a dummy whose position has no effect. The angle type indexes both
tables directly. Supply `K` in energy units and `gamma0` in radians.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12)
atoms = molpy.Block()
atoms.insert("type_id", np.ones(3, dtype=np.uint64))
atoms.insert("mass", np.ones(3))
atoms.insert("x", np.array([1.0, 2.0, 3.0]))
atoms.insert("muy", np.array([1.0, 0.0, 0.0]))
for key in ("y", "z", "mux", "muz", "vx", "vy", "vz"):
    atoms.insert(key, np.zeros(3))
frame["atoms"] = atoms
angles = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("atomk", 2), ("type_id", 1)):
    angles.insert(key, np.array([value], dtype=np.uint64))
frame["angles"] = angles

driver = atv.Evaluate(units="lj")
driver.set_evaluator(atv.potentials.angle.Dipole([0.0, 2.1], [0.0, np.deg2rad(63)]))
driver.run(frame)
print(frame.meta["energy_angle"], frame["atoms"]["tqz"])

md = atv.md.MD(dt=0.001, units="lj")
md.set_evaluator(atv.potentials.angle.Dipole([0.0, 2.1], [0.0, np.deg2rad(63)]))
md.run(frame, 1)
```

The Orsi–Ding energy is \(K(\cos\gamma-\cos\gamma_0)^2\), where
\(\gamma\) is the angle between the first site's finite nonzero moment
and the minimum-image vector \(d\) from it to the reference. Supply all
three moment columns in charge times length. Other sites may have zero moments.
No charges or neighbor list are needed for this term alone.

The first site receives torque \(\tau\) in energy units. The reference
receives force \(d\times\tau/|d|^2\) and the first site receives its opposite.
By convention the angle adds zero to all six virial components. A separation
below \(10^{-100}\) skips the term. When \(|d\times\tau|<10^{-100}\)
the torque is retained but the force and energy are omitted, even for
a collinear moment away from its preferred angle.

Use local Evaluate or velocity Verlet MD. Moments stay fixed in the laboratory
frame and the driver reports torques without integrating rotations. This
restraint does not support rRESPA.

### Cutoff permanent dipoles with Lennard-Jones sites

Use `LJDipoleCut` for sites with both charge and a fixed electric moment.
Supply `type_id`, `charge` and all three floating-point columns `mux`, `muy`,
`muz` in charge times length. An uncharged or nonpolar site takes explicit
zeros. Local `MD` translates the sites and keeps the moments fixed in the
laboratory frame during each run. You can edit existing `mux`, `muy` or `muz`
values on the same frame between calls. The next `MD.run` refreshes forces
and torques before the first kick. Use `driver.run(frame, 0)` on an MD
driver to inspect them without advancing time. The evaluator reports torque
without integrating rotations. Distributed task replay is unavailable.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12)
atoms = molpy.Block()
atoms.insert("type_id", np.ones(2, dtype=np.uint64))
atoms.insert("mass", np.ones(2))
atoms.insert("x", np.array([1.0, 3.0]))
atoms.insert("charge", np.array([1.0, -1.0]))
atoms.insert("muy", np.array([0.0, 1.0]))
for key in ("y", "z", "mux", "muz"):
    atoms.insert(key, np.zeros(2))
frame["atoms"] = atoms

pair = atv.potentials.pair
term = pair.LJDipoleCut([pair.LJTypeCoeff(1, 1, 0.36, 1.05)], cut_lj=2.5, cut_coul=3.4)
driver = atv.Evaluate(units="lj")
driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
driver.set_evaluator(term)
driver.run(frame)
print(frame.meta["energy_pair"], frame["atoms"]["tqz"])  # second torque is -0.25
```

The electrostatic cutoff defaults to `cut_lj`. Each interaction vanishes
at and beyond its cutoff. Explicit LJ rows override geometric mixing of
well depths and arithmetic mixing of diameters and LJ cutoffs. Before
registration, use `term.set_energy_shift(True)` to subtract only the LJ
energy at its cutoff. Use `term.set_special_bonds(lj12, lj13, lj14, c12, c13, c14)`
to scale the first three bonded shells independently for LJ and electrostatics.
Read the six weights in that order from `term.special_bonds`. All default
to zero. Other pairs have unit weight. Both setters raise `RuntimeError`
while a driver holds the built evaluator. Release the driver before
reconfiguring the term.

With rRESPA, the torque and energy breakdown come from the last evaluation
on the pair level. Do not combine `LJDipoleCut` with `QmmmOniom` in
`Evaluate`. Even with ONIOM Coulomb disabled, both would compute LJ.

Read the torque components `tqx`, `tqy`, `tqz` in run energy units.
The metadata `energy_point_lj`, `energy_point_qq`, `energy_point_qmu` and
`energy_point_mumu` give this term's LJ, charge–charge, charge–dipole
(both directions) and dipole–dipole contributions to `energy_pair`.
For noncentral forces, `stress` reports the extensive upper triangle of
the displacement–force outer product in xx, yy, zz, xy, xz, yz order.
For example, xy uses the x displacement times the y force without averaging
with yx.

### Force-shifted permanent dipoles

Use `LJSFDipoleSF` when the energy, force and torque must approach zero
continuously at each cutoff. With the same two-site frame as above, run

```python
term = pair.LJSFDipoleSF([pair.LJTypeCoeff(1, 1, 0.36, 1.05)], 2.5, 3.0, scale=0.81)
term.set_electrostatics(1, 1, 0.5, 2.8)
term.set_electrostatics(1, 1, 0.75)
assert term.electrostatics(1, 1) == (0.75, 2.8)
driver = atv.Evaluate(units="lj")
driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
driver.set_evaluator(term)
driver.run(frame)
print(frame.meta["energy_pair"], frame["atoms"]["tqz"])
```

The frame columns, units, energy breakdown, bonded weights and restrictions
on local MD, rotations and ONIOM are the same as for `LJDipoleCut`.
A single radius sets both cutoffs. An explicit `LJTypeCoeff` cutoff also
sets both radii for that pair. Missing cross rows mix both radii and
diameters arithmetically and well depths geometrically. The dimensionless
`scale` (default 1) multiplies all electrostatic terms. Before registration,
`term.set_electrostatics(i, j, scale, cut_coul=None)` overrides the scale
for both type orders and optionally replaces the electrostatic radius.
Omit the radius to keep an explicit cutoff or continue mixing the diagonal
cutoffs. Read the effective `(scale, cut_coul)` tuple in either order with
`term.electrostatics(i, j)`. The properties `term.scale` and `term.cut_coul`
always give the constructor defaults.

For the LJ cutoff $L$, subtract the tangent in squared distance,
$U(L)+U'(L)(r^2-L^2)/(2L)$. For each multipole interaction proportional
to $r^{-n}$ at fixed orientation, multiply the energy by
$1-(n+1)t^n+nt^{n+1}$ with $t=r/C$ and electrostatic cutoff $C$.
The exponents are 1 for two charges, 2 for a charge and dipole and 3 for
two dipoles. Differentiation includes the direction of the separation.
There is no tail correction.

### Implicit TIP4P water with cutoff electrostatics

Give each oxygen tag `t` and its hydrogens tags `t+1` and `t+2`. Put
the negative charge on the oxygen row. The pair places that charge on
the bisector at the M site and returns its force to the three atoms.
Supply the equilibrium O–H length and H–O–H angle (in radians).
Lengths, charges and energies follow the run style.

This single point uses two waters in real units. The bond endpoints
are zero-based rows. The bonds establish connected shells and add no
spring energy. The three special weights apply to both LJ and Coulomb.

```python
import math

import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(30)
frame.meta["units_style"] = "real"
atoms = molpy.Block()
atoms.insert("tag", np.arange(1, 7, dtype=np.int32))
atoms.insert("type_id", np.array([1, 2, 2] * 2, dtype=np.uint64))
atoms.insert("mass", np.array([15.9994, 1.008, 1.008] * 2))
atoms.insert("charge", np.array([-1.04, 0.52, 0.52] * 2))
atoms.insert("x", np.array([1, 1.59, 1.59, 4, 4.59, 4.59]))
atoms.insert("y", np.array([2, 2.76, 1.24] * 2))
atoms.insert("z", np.ones(6))
frame["atoms"] = atoms
bonds = molpy.Block()
bonds.insert("atomi", np.array([0, 0, 3, 3], dtype=np.uint64))
bonds.insert("atomj", np.array([1, 2, 4, 5], dtype=np.uint64))
bonds.insert("type_id", np.zeros(4, dtype=np.uint64))
frame["bonds"] = bonds

pair = atv.potentials.pair.LJCutTip4pCut(1, 2, 0.15, 0.9572, math.radians(104.52), 0.155, 3.15365, 9.0)
pair.set_special_bonds(0, 0, 0)
sim = atv.Evaluate(device="cpu", units="real")
sim.set_neighbor(atv.neighbor.NeighborList(pair.neighbor_cutoff(), 1.0))
sim.set_evaluator(pair)
sim.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"], frame.meta["stress"])
```

The optional `cut_coul` defaults to the LJ cutoff. This local `Evaluate`
pair uses shifted O–O LJ and unshifted cutoff electrostatics. Pass
`neighbor_cutoff()` to the neighbor list before adding the skin.

The pair does not constrain the water geometry. Its cutoff screening
assumes that each instantaneous O–M distance stays at or below `qdist`,
the equilibrium displacement. If a distortion moves M farther from O,
the pair can miss an interaction between charge sites inside `cut_coul`.
For example, it skips the M–M interaction when the O–O distance is at
least `cut_coul + 2 * qdist` (9.30 Å here). Increasing the neighbor skin
cannot change this internal check.

### Implicit TIP4P with periodic PPPM

Reuse the two-water frame above, including its bonds. Install both terms
on a fresh local evaluator. The mesh copies the equilibrium geometry,
type IDs and Ewald splitting from the pair. The driver checks that both
terms use the same charge positions and splitting.

```python
from atomiverse import longrange

pair = atv.potentials.pair.LJCutTip4pLong(
    1,
    2,
    0.15,
    0.9572,
    math.radians(104.52),
    0.155,
    3.15365,
    cut_lj=9,
    cut_coul=10,
    g=0.4,
    shift=True,
    lj_weights=(0, 0, 0),
    coul_weights=(0, 0, 0),
)
sim = atv.Evaluate(device="cpu", units="real")
sim.set_neighbor(atv.neighbor.NeighborList(pair.neighbor_cutoff(), 1.0))
sim.set_evaluator(pair)
sim.set_evaluator(longrange.KSpacePPPMTip4p(pair, (32, 32, 32), order=5))
sim.run(frame)
print(frame.meta["energy"], pair.lj_energy, pair.coul_energy)
```

For local MD, replace the `atv.Evaluate` line with
`sim = atv.md.MD(dt=1.0, device="cpu", units="real")` and call
`sim.run(frame, 0)` for the initial forces. Keep both registrations and
the same neighbor list. For positive step counts, supply the bonded
forces or constraints needed to maintain the water geometry.

By default the box is fully periodic and may be tilted. Supply the splitting
`g` in inverse run lengths and the mesh in grid points. The LJ shift
defaults to true. Each weight tuple defaults to three ones and controls
1–2, 1–3 and 1–4 interactions separately. A zero Coulomb weight keeps the
correction for the mesh interaction. The same equilibrium reach assumption
as for cutoff water applies. Each oxygen keeps its charge column and its
two consecutive hydrogen tags. No massless atom is added. For diagnostics
only, set `isolated=True` on the pair and register just the pair or just
the mesh to obtain that part's energy, forces and virial.

## Coordination-dependent D3 dispersion

Use `atv.potentials.DispersionD3` for the two-body dispersion contribution
to a PBE model. The term reads `atomic_number` for each atom (H through Pu).
Atoms can share a force-field type and still have different D3 coefficients.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(28)
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("atomic_number", np.array([6, 8], dtype=np.uint64))
for axis, values in zip("xyz", ([1.0, 2.4], [2.0, 2.0], [3.0, 3.0])):
    atoms.insert(axis, np.array(values))
frame["atoms"] = atoms

term = atv.potentials.DispersionD3(damping="bj", functional="pbe", cutoff=12.0, cn_cutoff=6.0)
sim = atv.Evaluate(units="metal")
sim.set_neighbor(atv.neighbor.NeighborList(term.cutoff, 0.5))
sim.set_evaluator(term)
sim.run(frame)
print(frame.meta["energy_pair"], frame["atoms"]["fx"], frame.meta["stress"])
```

Choose `"bj"` for Becke–Johnson damping, `"zero"` for zero damping,
or `"bjm"` and `"zerom"` for the corresponding modified fits.
Use one rank and metal units. Both cutoffs are in Å and must satisfy
`0 < cn_cutoff <= cutoff`. A pair exactly at `cn_cutoff` counts toward
the coordination numbers that set the dispersion coefficients, but its
coordination derivative is zero. The neighbor list excludes its own
outer boundary. If the two cutoffs coincide, use a positive skin or
set the list cutoff above `cn_cutoff` (for example, `NeighborList(2.5, 0.0)`
for two 2 Å cutoffs).

The dispersion energy includes pairs strictly inside `cutoff`.
Both the explicit radial force
and the coordination response contribute to the forces (eV/Å) and
virial (`stress`, eV). The term uses unit weights for all listed pairs
and hard cutoffs, with no switching, tail correction or three-body term.

For local dynamics, pass the same term to `atv.md.MD.set_evaluator` with a
covering neighbor list. Include the other forces of your model before
integrating. D3 supplies only the dispersion correction.

### Neutral TIP4P films

For a water film, keep the physical cell orthorhombic, periodic in x and y
and open in z. Reuse the bonded frame and screened pair above. This example
triples the reciprocal period to 90 Å while keeping the physical height
at 30 Å and the grid spacing unchanged.

```python
frame.box = molpy.Box.cube(30, pbc=[True, True, False])
film = atv.Evaluate(device="cpu", units="real")
film.set_neighbor(atv.neighbor.NeighborList(pair.neighbor_cutoff(), 1.0))
film.set_evaluator(pair)
mesh = atv.longrange.KSpacePPPMTip4p(pair, (32, 32, 96), order=5, slab_factor=3.0)
film.set_evaluator(mesh)
film.run(frame)
print(mesh.slab_factor, frame.meta["energy"], frame["atoms"]["fz"])
```

The read-only `slab_factor` is dimensionless and must be finite and greater
than one. Omit it for 3D periodicity. Increase the z mesh with the padding
and check convergence for your film. Real-space neighbors and O–H images
use the physical box. The film must be neutral. The Yeh–Berkowitz energy
$2\pi k (\sum_i q_i z_i)^2/(L_x L_y L_z f)$ uses the charge positions
M, H and H and the run's Coulomb constant $k$. The normal force on M
is shared by the oxygen and both hydrogens. Energies and forces here
are in kcal/mol and kcal/(mol Å). The same mesh option works for local
fixed-cell MD. Open z adds no confining force. The reported mesh virial
omits the slab correction, so do not use it for slab stress or pressure.

### Local-density embedding

Use `atv.potentials.pair.LocalDensity(windows)` to assign each selected
atom an energy that depends on the weighted number of neighbors of
specified types. For example, this window counts type 1 neighbors of
type 0 centers in a periodic cell.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(16.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
atoms.insert("mass", np.full(2, 39.948))
atoms.insert("x", np.array([4.0, 7.0]))
atoms.insert("y", np.array([4.0, 4.0]))
atoms.insert("z", np.array([4.0, 4.0]))
frame["atoms"] = atoms

windows = [(1.2, 4.6, [0], [1], 0, 4, [0.03, -0.20, 0.17, 0.09, 0.34])]
term = atv.potentials.pair.LocalDensity(windows)
run = atv.Evaluate(device="cpu", units="metal")
run.set_neighbor(atv.neighbor.NeighborList(term.cutoff, 0.3))
run.set_evaluator(term)
run.run(frame)
print(frame.meta["energy_pair"], term.channel_energies, frame["atoms"]["fx"])
```

Each tuple contains `(inner, outer, center_types, neighbor_types,
rho_min, rho_max, energies)`. Give radii in run lengths with
$0 \le R_{in} < R_{out}$, and at least two energies in run units on a
uniform dimensionless grid including both bounds. The spacing is
$(\rho_{max}-\rho_{min})/(M-1)$ for $M$ samples. Each type list contains
distinct nonnegative `atoms.type_id` values. The two lists can overlap.
Unlisted types are spectators. Any positive number of windows is valid.
A warning flags a count different from the square of the number of
participating types.

For each window, $\rho_i=\sum_{j\in B} w(r_{ij}^2)$ counts neighbors
of types $B$ using the registered half list and its periodic images.
The weight is one inside the inner radius and zero beyond the outer
radius. In the shell, $t=(r^2-R_{in}^2)/(R_{out}^2-R_{in}^2)$ and
$w=1-3t^2+2t^3$. Special-bond weights do not scale these counts.

The [Sanyal–Shell model](https://doi.org/10.1063/1.4958629) adds
$\sum_{i\in A} F(\rho_i)$ for center types $A$, including isolated
centers. The clamped cubic spline $F$ has zero endpoint slopes and
constant extensions. In the shell each allowed direction contributes
$12 t(1-t) F'(\rho_i)/(R_{out}^2-R_{in}^2)$ to the force multiplier
on $\mathbf r_i-\mathbf r_j$. The two directions contribute to one
pair virial. Read `term.windows` for the inputs and `term.channel_energies`
for the latest sums in input order.

Each rank needs a complete Frame. The driver rejects spatial decomposition
before partitioning the atoms, leaving the input rows intact. The list must cover
`term.cutoff`, the largest outer radius, before skin. For initial MD
forces use `atv.md.MD(dt=0.005, device="cpu", units="metal")` with the
same registrations and call `run.run(frame, 0)`.

### E3B water correction

E3B adds a short-range oxygen repulsion and three hydrogen-bond terms
to a water model. To inspect the correction alone, use a local driver
with one evaluator. Each oxygen with tag $t$ owns hydrogens with tags
$t+1,t+2$. Rows may be in any order. The two hydrogens use their nearest
images relative to their oxygen. No charge, virtual site or bond table
is needed for the correction.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "real"
atoms = molpy.Block()
atoms.insert("tag", np.arange(1, 10, dtype=np.int32))
atoms.insert("type_id", np.array([1, 2, 2] * 3, dtype=np.uint64))
atoms.insert("mass", np.array([15.9994, 1.008, 1.008] * 3))
xyz = np.array(
    [
        [19.65, 7, 8],
        [0.6072, 7, 8],
        [19.41, 7.9266, 8],
        [2.5372, 7.37, 7.741],
        [2.5372, 7.37, 8.6982],
        [1.6106, 7.37, 7.501],
        [1.14, 9.43, 8.71],
        [1.14, 8.4728, 8.71],
        [1.14, 9.67, 7.7834],
    ]
)
for key, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(key, column.copy())
frame["atoms"] = atoms

term = atv.potentials.pair.E3B(1, 2, preset=2015)
sim = atv.Evaluate(units="real")
sim.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff(), 1.2))
sim.set_evaluator(term)
sim.run(frame)
print(term.type_O, term.type_H, term.preset, term.ea, term.bond_bound)
print(frame.meta["energy"], frame["atoms"]["fx"], frame.meta["stress"])
print(term.two_body_energy, term.donor_energy, term.chain_energy, term.acceptor_energy)
```

For a complete model register the base evaluator, for example
`LJCutTip4pCut`, on the same driver before running. Supply its required
columns and use the larger of the two neighbor cutoffs. To get initial
forces with local MD use `atv.md.MD(dt=1.0, units="real", device="cpu")`
and `sim.run(frame, 0)`. Maintain water geometry with the base model or
constraints during dynamics. The correction rejects O–H bonds longer
than the specified bound. Increasing the neighbor skin cannot raise it.

The [2011](https://doi.org/10.1063/1.3587053) and
[2015](https://doi.org/10.1021/acs.jctc.5b00117) sets use
$(E_a,E_b,E_c,E_2)$ of $(1745.7,-4565,7606.8,2349000)$ and
$(150,-1005,1880,453000)$ kJ/mol respectively. The driver converts
these energies to kcal/mol in `real` and eV in `metal` using
4.184 kJ/kcal and approximately 96.48533212 kJ/mol per eV.
Both use $K_3=1.907$ and $K_2=4.872$ in inverse Å,
$R_s=5$ Å, $R_{c3}=R_{c2}=5.2$ Å and a 0.966772 Å bond bound.
For other parameters or units supply
`E3B(type_O, type_H, ea, eb, ec, e2, k3, k2, rs, rc3, rc2, bond_bound)`
in run energies, inverse lengths and lengths. Each argument has a
read-only property of the same name. For a preset, `preset` gives the
year and the coefficients retain their published units (kJ/mol, inverse
Å and Å) even after a run. For explicit inputs, `preset` is `None` and
the coefficients retain the supplied run units. The required list radius
before skin is $\max(R_{c2},R_{c3}+\mathrm{bond\_bound})$.

Each oxygen pair at $r<R_{c2}$ contributes $E_2\exp(-K_2r)$ with a
sharp, unshifted cutoff. An oxygen accepting from a hydrogen at distance
$q$ contributes a contact weight $w=\exp(-K_3q)S(q)$. The switch is
one below $R_s$, zero above $R_{c3}$ and $(1-u)^2(1+2u)$ between them,
where $u=(q-R_s)/(R_{c3}-R_s)$. Sum products of two contacts on three
distinct waters once per product. The coefficients are $E_a$ for two
donations from different hydrogens of one water, $E_b$ for a chain
through one water and $E_c$ for two donations to the same oxygen.
An isolated dimer contributes only the oxygen pair term. In a small
periodic cell, two different images of one partner can both contribute
contacts, so the second image can supply the third water.
Forces include the switch derivative. The six extensive virial entries follow
`xx, yy, zz, xy, xz, yz` in run energy units.

## Periodic Lennard-Jones dispersion

Use `atv.longrange.PairLJPME` with the `kspace` module for unshifted 12–6 Lennard-Jones
interactions with long-range dispersion. The default `LJPart.full` includes
both the real and mesh terms. No charge column is needed.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.from_lengths_tilts([12, 13, 14], [1.5, -0.8, 0.6])
atoms = molpy.Block()
for axis, end in zip("xyz", [3.4, 2.2, 2.1]):
    atoms.insert(axis, np.array([2.0, end]))
    atoms.insert("v" + axis, np.zeros(2))
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
frame["atoms"] = atoms

rows = [atv.potentials.pair.LJTypeCoeff(0, 0, 0.7, 1.1), atv.potentials.pair.LJTypeCoeff(1, 1, 1.3, 0.95)]
pair = atv.longrange.PairLJPME(rows, cutoff=4, alpha=0.67, mesh=(24, 24, 24), mix=atv.longrange.LJMix.arithmetic)
device = "cpu"
driver = atv.Evaluate(device=device, units="lj")
driver.set_neighbor(atv.neighbor.NeighborList(4, 0.3)).set_evaluator(pair)
driver.run(frame)
print(frame.meta["energy"], frame.meta["stress"])

md = atv.md.MD(device=device, units="lj", dt=1e-5)
md.set_neighbor(atv.neighbor.NeighborList(4, 0.3)).set_evaluator(pair)
md.set_thermo(1, keywords=["pe", "press"]).run(frame, 1)
```

Supply one diagonal row per zero-based type, with epsilon in energy units
and sigma in length units. Epsilon mixes geometrically. Sigma uses the
geometric mean by default or the arithmetic mean above. An explicit
cross row such as `atv.potentials.pair.LJTypeCoeff(0, 1, 1.6, 1.05)` overrides both means.
For a fully periodic box, use a cutoff below half the smallest face height
and positive `alpha` in inverse length units. In a tilted box, measure the
height perpendicular to each pair of opposite faces. A long lattice vector
can still give a short height. Each mesh dimension must cover the spline
order (3–7, default 5). The box may change shape or volume as long as the
face heights stay above twice the cutoff. Keep the mesh, atom population,
types and topology fixed. Check mesh convergence for the most distorted
cell in a run.

Keep every bonded pair with a nonunit weight inside the real-space cutoff.
Only pairs inside that cutoff receive a special-bond correction. The
reciprocal contribution stays unchanged. Within the cutoff,
`special=(0, 0, 0.5)` excludes 1–2 and 1–3 interactions and halves 1–4
interactions. All three weights default to one and must lie in [0, 1].

To inspect the split, run separate evaluations with
`part=atv.longrange.LJPart.real` and `part=atv.longrange.LJPart.reciprocal`. The latter includes
the self and zero-mode terms. Their energies, forces and extensive virials
sum to the full result. Use the same pair and neighbor settings with local
single-rank `MD.set_evaluator` and `MD.set_neighbor`. Each driver owns its
FFT plans. Request `press` to compute the virial on output steps. The MPI
launcher cannot serialize this evaluator or custom thermo columns.

## Molecular Poisson–Boltzmann energy

Use `atv.potentials.PbMolecular` to calculate the polar part of the
solvation energy of one isolated molecule. Give each atom a charge and a
zero-based type that indexes the intrinsic radii. Here two ions have
overlapping solvent exclusion spheres. The lengths are in Å and the
answer is in kcal/mol under the `real` unit style.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "real"
atoms = molpy.Block()
atoms.insert("x", np.array([-1.5, 1.5]))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.zeros(2))
atoms.insert("charge", np.array([1.0, -1.0]))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
frame["atoms"] = atoms

PB = atv.potentials.PbMolecular
pb = PB(
    [1.5, 1.8],
    shape=[63, 63, 63],
    origin=[-16.0] * 3,
    spacing=0.5,
    solute_dielectric=2.0,
    solvent_dielectric=78.5,
    solvent_probe=1.4,
    ion_probe=2.0,
    kappa=0.125,
    boundary=PB.Boundary.Screened,
)
pb.calc_energy(frame)
print(frame.meta["energy"], pb.iterations, pb.residual)
```

`atv.single_point(frame, pb)` performs the same calculation. The method
leaves forces unchanged. It excludes direct Coulomb interactions, surface
energy and dispersion. It supports a single fixed grid and linear screening.
Use a complete molecule without ghost atoms. Image flags restore unwrapped
positions. No periodic copies enter the field.

For `calc_energy` and `atv.single_point`, supply `radii`, `solvent_probe`,
`ion_probe`, `origin` and `spacing` in the frame's length unit and `kappa`
in its inverse. With `Evaluate`, use the driver's length unit and its
inverse instead. The driver converts the frame data but leaves the PB
parameters unchanged. For example, `Evaluate(units="nano")` expects
lengths in nm and `kappa` in nm⁻¹ even when the frame uses `real`.

To add the reaction energy to other terms at the same geometry, register
the method with `Evaluate`. To reuse the same `pb` instance, match the
driver's unit style to the frame's.

```python
evaluation = atv.Evaluate(units=frame.meta["units_style"]).set_evaluator(pb)
evaluation.run(frame)
print(frame.meta["energy"], pb.spacing, pb.radii)
```

The driver clears forces and stress at the start of each pass. Only other
terms contribute to those quantities. Use the combined energy for fixed
geometries only, since it lacks the polar gradient.

Each constructor argument is a read-only property with the same name.
The radii, shape and origin are returned as copies. The method reuses grid
storage across calls. Use separate instances for concurrent calculations.
An overlapping solve or diagnostic read on a busy instance raises
`RuntimeError`. Read `iterations` and `residual` after the solve returns.

The lower halo corner is `origin`. Along each axis the interior nodes
are $o+ih$ for $i=1,\ldots,n$, where $h$ is `spacing`. Both dielectric
constants are relative. The solute is the union of balls of radius
$R_a+\text{solvent_probe}$. Ions are excluded from the union for
$R_a+\text{ion_probe}$. Both unions include nodes on their surfaces,
within floating-point roundoff in grid units. The ion probe must be at
least the solvent probe. Leave the outermost interior nodes outside
both unions. Refine the mesh at fixed physical size and enlarge the box
at fixed spacing separately to check the two sources of error.

Trilinear deposition gives nodal charges $Q_i$. With ion accessibility
$\chi_i$ and harmonic edge permittivities the six-neighbor equation is

$$
\sum_{j\sim i} \epsilon_{ij}(u_i-u_j)
+\epsilon_{\rm out}(\kappa h)^2\chi_i u_i = 4\pi Q_i/h .
$$

The default `Boundary.Grounded` sets halo potentials to zero.
`Boundary.Screened` sums $q_a\exp(-\kappa r_a)/(\epsilon_{\rm out}r_a)$
at each exterior face node. This voltage uses physical distances. When
comparing with grid potentials that scale the boundary voltage by the
numerical spacing, subtract the grounded result, divide the difference
by that spacing and add back the grounded result. This works because
the field is linear in the imposed voltage.

The homogeneous reference uses the same
boundary rule and lattice with the solute dielectric throughout and
$\kappa=0$. Subtracting before reporting $K\sum_i Q_i(u_i-u_i^0)/2$
cancels the common grid self energy. $K$ is the frame Coulomb constant.

The symmetric multigrid preconditioner uses weighted Jacobi smoothing,
trilinear transfer and volume-averaged material coefficients. Each
conjugate-gradient iteration costs linear work and storage in the number
of nodes. Screened boundary setup also scales with the number of charged
atoms times the face area in nodes. The reported iteration count and
recomputed relative L1 residual are the larger values across both solves.
The default limit is 500 iterations per solve and the tolerance is
$10^{-12}$. Set `max_iterations` and `tolerance` at construction to
change the limit or tighten the tolerance. Failure raises an exception
and leaves the frame energy unchanged.

## Solvation in a fixed sphere

Use `PbSphere` for the electrostatic reaction of an isolated spherical
dielectric boundary with a linearized Poisson–Boltzmann exterior. It includes
each charge's own reaction field. Add direct Coulomb interactions separately
if needed. There is no nonpolar energy or molecular surface calculation.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(30)
atoms = molpy.Block()
atoms.insert("tag", np.array([1], dtype=np.int32))
atoms.insert("charge", np.array([1.0]))
for axis, value in zip("xyz", [11.0, 7.0, 11.0]):
    atoms.insert(axis, np.array([value]))
frame["atoms"] = atoms
pb = atv.potentials.PbSphere(
    center=[8, 9, 10], radius=10, solute_dielectric=2, solvent_dielectric=78.5, kappa=0.125, order=48
)
atv.Evaluate(units="metal").set_evaluator(pb).run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"])
```

Alternatively call `atv.single_point(frame, pb)`. The center and radius use
run lengths (Å here), and `kappa` is the exterior inverse Debye length
(Å⁻¹ here). Zero selects an unscreened solvent. Use positive relative
permittivities and leave the global dielectric at one. All finite charges
must be on one rank and strictly inside the sphere at every evaluation.

`PbSphere` uses the coordinates it receives without adding periodic images.
When you add a neighbor list for direct Coulomb interactions, the driver
wraps charges into the primary cell before evaluation. The cavity center
stays fixed. Translate the center and all charges together so the charges
remain in the same primary image as the center throughout the run. Placing
the entire sphere inside the cell ensures this.

Increase the maximum degree `order` until energy and forces stabilize,
especially near the boundary. Order zero keeps only the monopole.

The fixed cavity can absorb momentum, so forces need not sum to zero.
The extensive virial in `frame.meta["stress"]` uses displacements from
the center, deforming the charge coordinates while keeping the center
and radius fixed.

## GB-Neck2 implicit solvent

Use `atv.potentials.GbN2` for the zero-salt solvent contribution on a
single rank. It computes the polar reaction energy and, by default, the
ACE surface energy. Add vacuum interactions separately. Bonded and
uncharged atoms contribute to screening.

Supply five tables indexed by the zero-based `type_id`. Assign the
intrinsic radii and coefficients before evaluation. For a biomolecule,
use mbondi3 radii and distinguish protein and nucleic acid types even
when the elements match. Radii must be between 1 and 2 Å inclusive.
Screening scales can be negative. The three dimensionless coefficients
enter the Born radius through
$\tanh(\alpha\psi-\beta\psi^2+\gamma\psi^3)$.
Set `ace=False` to omit the surface term.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "real"
frame.box = molpy.Box.cube(30, pbc=[False] * 3)
atoms = molpy.Block()
atoms.insert("tag", np.array([12, 7], dtype=np.int32))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
atoms.insert("charge", np.array([0.4, -0.4]))
atoms.insert("x", np.array([10.0, 13.0]))
for axis in "yz":
    atoms.insert(axis, np.array([10.0, 10.0]))
frame["atoms"] = atoms

gb = atv.potentials.GbN2(
    radii=[1.17, 1.775],
    scales=[1.425952, 1.058554],
    alpha=[0.788440, 0.733756],
    beta=[0.798699, 0.506378],
    gamma=[0.437334, 0.205844],
)
driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(6, 0))
driver.set_evaluator(gb).run(frame)
print(gb.radii, gb.cutoff, gb.ace)
print(gb.polar_energy, gb.ace_energy, frame["atoms"]["fx"])
print(dict(zip(gb.radius_tags, gb.born_radii)))
```

Here energies are in kcal/mol, forces in kcal/mol/Å and radii in Å.
`solute` and `solvent` are relative permittivities, defaulting to 1 and
78.5. The polar term uses the run’s Coulomb constant and dielectric.
Every constructor argument has a read-only property of the same name.
The five type tables return copies. For example, `radii` gives the
intrinsic radii by type, while `born_radii` gives the effective radii
by atom after evaluation. The cutoff is `None` in `NoCutoff` mode.

Keep distinct positions inside the open box. The default
`NoCutoff` mode requires a neighbor list spanning every pair in the
solute, so choose a reach larger than its diameter.

For a periodic cell pass `mode=atv.potentials.GbN2.Mode.CutoffPeriodic`
and a positive `cutoff` in run lengths. Each cell face height must be
at least twice the cutoff. Use `CutoffNonPeriodic` for a finite cutoff
on the whole, unwrapped solute. Both modes require a neighbor cutoff
at least as large as the interaction cutoff, excluding skin. Pairs at
or beyond the cutoff contribute neither screening nor energy. The
energy shift applies only to the polar pair term.

## OBC-I and OBC-II implicit solvent

Use `GbObc1` (Amber `igb=2`) or `GbObc2` with `Evaluate`
for the solvent contribution to energy and
forces. Each atom needs a charge (zero is valid) and a zero-based
`type_id` indexing both the intrinsic radii and dimensionless screening
scales. Neutral and bonded atoms also screen their neighbors.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "real"
frame.box = molpy.Box.cube(30)
atoms = molpy.Block()
atoms.insert("tag", np.array([12, 7], dtype=np.int32))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
atoms.insert("charge", np.array([0.4, -0.4]))
atoms.insert("x", np.array([10.0, 13.0]))
for axis in "yz":
    atoms.insert(axis, np.array([10.0, 10.0]))
frame["atoms"] = atoms

gb = atv.potentials.GbObc1(
    [1.5, 1.7],
    [0.8, 0.9],
    atv.potentials.GbObc1.Mode.CutoffPeriodic,
    10.0,
    solute=1.0,
    solvent=78.3,
    kappa=0.125,  # inverse Å, equivalent to 1.25 inverse nm
)
driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(10.0, 0.5))
driver.set_evaluator(gb).run(frame)
print(frame.meta["energy"], gb.polar_energy, gb.ace_energy)
print(dict(zip(gb.radius_tags, gb.born_radii)))
```

For a zero-salt calculation on a single CUDA device, reuse the frame above with a solvent from
`atomiverse.potentials.cuda`. Mount it on an `Evaluate` driver with the
same device. Both models share the CPU mode enum and constructor units.

```python
from atomiverse.potentials import cuda

gb = cuda.GbObc1([1.5, 1.7], [0.8, 0.9], cuda.GbObc1.Mode.CutoffPeriodic, 10.0)
driver = atv.Evaluate(device="cuda", units="real")
driver.set_neighbor(atv.neighbor.NeighborList(10.0, 0.5)).set_evaluator(gb).run(frame)
print(frame.meta["energy"], dict(zip(gb.radius_tags, gb.born_radii)))
```

The default `Mode.NoCutoff` uses unwrapped separations. On CPU, register a
half list with `Evaluate.set_neighbor` in every mode. For `NoCutoff`, leave
the solvent cutoff at zero and choose a list cutoff larger than the greatest
unwrapped separation, including neutral atoms. An incomplete list raises an
error. For the two atoms above the following list covers the entire solute.

```python
gb = atv.potentials.GbObc2([1.5, 1.7], [0.8, 0.9], kappa=0.125)
driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(4.0, 0.5))
driver.set_evaluator(gb).run(frame)
```

`single_point` cannot register a neighbor list. Both `Mode.CutoffNonPeriodic` and `Mode.CutoffPeriodic`
need a positive cutoff and a neighbor list whose interaction cutoff is at least
the solvent cutoff. The Verlet skin does not count toward this minimum.
OBC-I excludes pairs exactly at the cutoff, so equal cutoffs work with
zero skin. For OBC-II, replace both occurrences of `GbObc1`
with `GbObc2` in the example. OBC-II includes pairs
exactly at the cutoff. If the list cutoff equals the OBC-II cutoff, use
a positive skin as above. With zero skin, set the list cutoff higher.
Only the periodic mode uses minimum images. Supply unique tags and a cell
at least twice the cutoff wide in every direction. Keep nonperiodic coordinates inside
the box and use distinct positions.

Radii and cutoff use run lengths (Å here). Intrinsic radii must exceed
0.009 nm. The relative permittivities default to `solute=1` and
`solvent=78.3`. The ACE surface coefficient `gamma` always uses
kJ/mol/nm². It defaults to 28.3919551 divided by 4π for OBC-I and
2.25936 for OBC-II. Set it to zero for polar energy alone. Both models
require a single rank.

The read-only `kappa` is a finite, nonnegative inverse run length.
Zero (the default) disables salt screening. Salt changes the polar energy
and its forces while leaving the Born radii and ACE energy unchanged.
With Coulomb constant $K$ and relative permittivities $\epsilon_{in}$
and $\epsilon_{out}$, each polar term is

$$
E(x) = K Q \left(\frac{e^{-\kappa x}}{\epsilon_{out}}
                 - \frac{1}{\epsilon_{in}}\right) (1/x - c).
$$

For a self term, $x=B_i$, $Q=q_i^2/2$ and $c=0$. For a pair,
$x^2=r^2+B_i B_j \exp[-r^2/(4B_i B_j)]$, $Q=q_i q_j$, and $c$ is
the inverse solvent cutoff or zero without a cutoff. The force differentiates
the entire product, including the salt dependence of the shifted term and
the dependence of both Born radii on all screening neighbors. The solvent
energy excludes direct vacuum Coulomb interactions.

Read the energies in run units (kcal/mol here) after a successful run.
The next evaluation replaces the results. Each read of `born_radii` and
`radius_tags` gives an independent NumPy copy. Use the paired tags to look up
radii because the neighbor list can sort atoms internally. `Evaluate.run`
writes forces and charges back in the original molpy row order. You can
edit charges and run again on the same frame without moving types, species,
masses or topology endpoints.

## HCT implicit solvent

`GbHct` adds the zero-salt Hawkins–Cramer–Truhlar solvent energy and
forces on a single rank. It includes the polar self and pair terms and
an optional ACE surface term. Add direct solute interactions separately.
Supply intrinsic radii and positive dimensionless screening factors in
zero-based `type_id` order. The example uses Å, elementary charges and kcal/mol.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "real"
frame.box = molpy.Box.cube(40)
atoms = molpy.Block()
atoms.insert("tag", np.array([42, 7, 11], dtype=np.int32))
atoms.insert("type_id", np.arange(3, dtype=np.uint64))
atoms.insert("charge", np.array([0.37, -0.52, 0.0]))
atoms.insert("x", np.array([10.0, 13.0, 11.17]))
atoms.insert("y", np.array([10.0, 10.0, 8.44]))
atoms.insert("z", np.array([10.0, 10.0, 10.76]))
frame["atoms"] = atoms

gb = atv.potentials.GbHct([1.0, 2.0, 1.637], [1.0, 1.0, 0.73])
driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(12.0, 0.5))
driver.set_evaluator(gb).run(frame)
print(frame.meta["energy"], gb.polar_energy, gb.ace_energy)
print(dict(zip(gb.radius_tags, gb.born_radii)))
print(gb.mode, gb.cutoff, gb.solute, gb.solvent, gb.gamma)
```

All constructor inputs are read-only properties. `gb.radii` and `gb.scales`
return copies in type order. `gb.born_radii` gives one result
per atom in `gb.radius_tags` order.

The radius offset is 0.009 nm. For each atom, HCT subtracts the directed
screening sum from the reciprocal offset radius and inverts the result.
Each radius must exceed the offset and the resulting inverse Born radius
must stay positive. Neutral and bonded atoms also screen their neighbors.
Use distinct positions. The reported radii are in run lengths, paired with
atom tags because the list can reorder atoms.

The default relative permittivities are `solute=1` and `solvent=78.3`.
The ACE coefficient `gamma` defaults to $28.3919551/(4\pi)$ kJ/mol/nm²
with a 0.14 nm probe. Set `gamma=0` for polar energy alone.

Register a half list in all modes. For the default `GbHct.Mode.NoCutoff`,
omit `cutoff` or pass `None` and cover the entire unwrapped solute.
The read-only `gb.cutoff` then returns `None`. Zero is invalid in every mode.

Both cutoff modes require a finite positive `cutoff` in run lengths.
Use `GbHct.Mode.CutoffNonPeriodic` for whole solute coordinates or
`GbHct.Mode.CutoffPeriodic` for minimum images.
The latter requires three periodic axes with cell heights at least twice
the cutoff. The list cutoff must cover the solvent cutoff before adding
skin. Both finite modes omit pairs at and beyond the boundary from every
pass and shift only the polar pair term by replacing $1/f$ with $1/f-1/c$,
where $f$ is the Still pair distance and $c$ is the cutoff.

## GBn implicit solvent

`GbN` evaluates the original [GB-neck model](https://doi.org/10.1021/ct600085e)
(`igb=7`) at zero salt on a single rank. It adds solvent energy and forces.
Use the GBn screening factors for your atom types. The numbers here illustrate
two types with opposite charges.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "real"
frame.box = molpy.Box.cube(30)
atoms = molpy.Block()
atoms.insert("tag", np.array([12, 7], dtype=np.int32))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
atoms.insert("charge", np.array([0.4, -0.4]))
atoms.insert("x", np.array([10.0, 13.0]))
for axis in "yz":
    atoms.insert(axis, np.array([10.0, 10.0]))
frame["atoms"] = atoms

gb = atv.potentials.GbN(
    [1.5, 1.7],
    [0.8, 0.9],
    atv.potentials.GbN.Mode.CutoffPeriodic,
    10.0,
    solute=1.0,
    solvent=78.3,
)
driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(10.0, 0.5))
driver.set_evaluator(gb).run(frame)
print(frame.meta["energy"], gb.polar_energy, gb.ace_energy)
print(dict(zip(gb.radius_tags, gb.born_radii)))
```

Each zero-based `type_id` indexes an intrinsic radius from 1 to 2 Å
inclusive and a positive dimensionless screening factor. Supply radii and
cutoffs in run lengths. Each atom screens its neighbors, including neutral
atoms and bonded pairs. The neck correction interpolates the 0.05 Å grid
in both radii, with the screening atom along rows and the screened atom
along columns. Reversing a pair can change the correction.

Mount a half neighbor list in every mode. For the default `Mode.NoCutoff`,
leave the solvent cutoff at zero and choose a list reach greater than the
largest separation in the unwrapped solute. For `Mode.CutoffNonPeriodic`
or `Mode.CutoffPeriodic`, the list cutoff must cover the solvent cutoff
before adding skin. Both modes omit pairs at and beyond the cutoff from
screening and energy. Only the polar pair energy is shifted. Periodic mode
uses minimum images and requires cell widths at least twice the cutoff.

Use distinct positions, unique tags and finite charges in elementary
charge units. Relative permittivities default to the values shown.
The ACE coefficient `gamma` defaults to 28.3919551/(4π) kJ/mol/nm².
Set `gamma=0` for polar solvation alone. Energies and Born radii use
run units. Match radii to atoms by tag after each evaluation.

## Force fields from molpy

molpy composes a force field from LAMMPS-standard styles
(`ff.def_style(category, name, params)` plus that style's types) and types a
molecule against it — GAFF / GAFF2, OPLS-AA, MMFF or a hand-built one.
`atomiverse.forcefield.compile(forcefield, frame)` translates it **style by
style, one molpy style to one Atomiverse evaluator**, with no knowledge of
which force field it is reading:

| molpy style | Atomiverse evaluator |
|---|---|
| `pair lj/cut` | `atv.potentials.pair.LJCut([LJTypeCoeff, ...], cutoff)` — per-type rows, cross pairs by the style's `mixing` (arithmetic / geometric / sixthpower), LJ weights from `ff.special_bonds`, the style's `cutoff` and `shift` |
| `pair coul/cut` | `potentials.pair.CoulCut` — Coulomb weights, the style's `cutoff`, its `coulomb` constant over `dielectric` |
| `pair lj/class2` with `coul/long/pme` | `potentials.pair.LJClass2CoulLong` and `longrange.KSpacePPPM`, sharing one Ewald `alpha`; pass `kspace_accuracy` and `kspace_order` |
| `bond harmonic`, `angle harmonic` | `atv.potentials.bond.Harmonic`, `potentials.angle.Harmonic` |
| `dihedral opls` / `multi/harmonic` | `potentials.dihedral.MultiHarmonic` (molpy converts OPLS exactly to a cosine polynomial) |
| `dihedral periodic` / `charmm` | Single-style blocks use `potentials.dihedral.Charmm` (one row per nonzero periodic term). Mixed blocks use a live Fourier evaluator that sums the terms on each geometry. |
| `improper cvff` / `periodic` / `harmonic` | `potentials.improper.Cvff` (periodic converted exactly by molpy) / `potentials.improper.Harmonic` |
| `bond`, `angle`, `dihedral`, `improper` `class2` | the `Class2` term of the same category (needs the `class2` build module) |

Parameters convert by the dimensions molpy's style registry declares
(`E`, `L`, `Q`, `A`) from the force field's `units` to the run style given by
`units=` (default: the session style, `"lj"` unless changed). Any other style, including a
Coulomb mesh style without `lj/class2`, is refused by name, never approximated.
The result is a `Compiled(frame, evaluators, cutoff, units)`: the frame the
driver runs on (the force-field atom type as integer `atoms.type_id`), the
evaluators in style order, the largest pair cutoff for the `NeighborList`, and
the unit style to give the driver.

### Mixing bonded styles

A bond, angle, dihedral or improper block can use several styles.
Give each used type exactly one definition. For example, these two bonds
share a central atom and use different stretch laws. The Class2 term
requires the `class2` module.

```python
import atomiverse as atv
import molpy
import numpy as np

ff = molpy.ff.forcefield.ForceField(units="real")
a = ff.def_style("atom", "full").def_type("A", mass=12.0)
ff.def_style("bond", "harmonic").def_type("short", a, a, k=42.0, r0=1.19)
ff.def_style("bond", "class2").def_type("long", a, a, lammps_type_id=17, r0=1.34, k2=32.0, k3=-2.0, k4=1.5)

frame = molpy.Frame()
frame.box = molpy.Box.cube(16.0)
frame.meta["units_style"] = "real"
atoms = molpy.Block()
atoms.insert("type", np.array(["A", "A", "A"]))
atoms.insert("x", np.array([1.0, 2.2, 3.6]))
for axis in ("y", "z"):
    atoms.insert(axis, np.ones(3))
frame["atoms"] = atoms
bonds = molpy.Block()
bonds.insert("atomi", np.array([0, 1], dtype=np.uint64))
bonds.insert("atomj", np.array([1, 2], dtype=np.uint64))
bonds.insert("type", np.array(["short", "long"]))
frame["bonds"] = bonds

system = atv.forcefield.compile(ff, frame, units="real")
driver = atv.Evaluate(units=system.units)
for term in system.evaluators:
    driver.set_evaluator(term)
driver.run(system.frame)
print(system.frame.meta["energy_bond"])  # 0.11898744 kcal/mol
```

Use string `type` labels, integer `type_id` values, or both. Numeric-only
rows match the definition's explicit `lammps_type_id`. Definition order
has no role in that lookup. Labels and IDs must agree when both are
present. The compiler preserves supplied IDs, assigns unused IDs to
label-only types and rejects missing, ambiguous or null keys. IDs must
lie between 0 and 2147483647. Unused types contribute nothing.

Each mixed block keeps its row and endpoint order, even for two rows with
the same endpoints. The compiler returns live components for mixed blocks.
Run them locally, as in the example above. The MPI launcher can transport
single-style CHARMM parameters but cannot send these live components to
other ranks.

For each `periodic` dihedral type, supply the first amplitude `k1`.
Use `k1=0` to keep a type whose first term contributes no energy or force.
A zero amplitude needs no periodicity. For each nonzero amplitude, supply
a positive integer periodicity, for example `k2=1.5, periodicity2=3`.
The phase defaults to zero. A shorter series can omit higher terms entirely.
Supplying `phase2` or `periodicity2` without `k2` raises `ForceFieldError`,
even when another type supplies `k2`.

For CVFF impropers, set `sign` to −1 or +1 and `periodicity` to an
integer from 0 through 6. The compiler raises `ForceFieldError` for
fractional or out-of-range values, including in mixed blocks.

CHARMM dihedrals require zero 1–4 weight. Supply
pair weights separately with `ff.set_special_bonds`. An unstyled bond
graph can still define pair exclusions. Assignments are static, so
recompile after changing definitions or adding a new type.

For fixed type assignments the energy is
$U = \sum_s \sum_{r:\,s(r)=s} U_s(r)$. The forces and strain virial
use that same partition. Each style resolves its tuples on a topology
rebuild, with constant-time lookup for contiguous zero-based IDs and
binary search for sparse IDs. Storage scales with the number of types
and tuples. Subsequent force evaluations use the resolved tuples.

### Isolated molecules

There is no vacuum mode: a gas-phase calculation of one molecule is
composition. Set the pair styles' cutoff beyond the molecule and make the box
large enough that no periodic image comes within it — every pair is then
counted once with bare Coulomb, the Amber `ntb=0, cut=999` model:

```python
import numpy as np
import molpy as mp
import atomiverse as atv
from atomiverse import forcefield as avff

mol = mp.io.smiles.read_smiles("C[N+](C)(C)CCBr").to_atomistic()
mol, _ = mp.conformer.Conformer(seed=1).generate(mol)
typed = mp.ff.typifier.AtdTypifier(parameter_set="gaff2").typify(mol)
gaff = mp.ff.typifier.Gaff2Typifier(missing=mp.ff.typifier.Parmchk())
typed = gaff.typify(typed)
ff = gaff.forcefield()  # pair lj/cut + pair coul/cut, ...

frame = typed.to_frame()
frame.meta["units_style"] = "metal"  # coordinates in Å, charges in e
charges = atv.semiempirical.AM1BCCCharges(method=atv.semiempirical.AM1(charge=1)).assign(mol)
frame["atoms"].insert("charge", charges)

xyz = np.stack([np.asarray(frame["atoms"][k]) for k in "xyz"], axis=1)
diameter = max(np.linalg.norm(xyz - p, axis=1).max() for p in xyz)
rc, skin = diameter + 5.0, 2.0
for name in ("lj/cut", "coul/cut"):
    ff.get_style("pair", name).set(cutoff=rc)
box = diameter + rc + 2 * skin
for i, k in enumerate("xyz"):
    frame["atoms"][k] = xyz[:, i] - xyz[:, i].mean() + box / 2
frame.box = mp.Box.cube(box)

system = avff.compile(ff, frame, units="metal")
opt = atv.minimizer.Minimize(units=system.units)
opt.set_optimizer(atv.minimizer.LBFGS())
opt.add_criterion(atv.minimizer.ForceConverged(ftol=1e-4))
opt.set_neighbor(atv.neighbor.NeighborList(system.cutoff, skin))
for term in system.evaluators:
    opt.set_evaluator(term)
opt.run(system.frame, 2000)
```

To write Gasteiger–Marsili charges into a molecular Frame, run a separate
evaluation before assigning force-field parameters.

```python
device = "cpu"  # Use "cuda" for GPU assignment.
frame = mol.to_frame()
model = atv.semiempirical.GasteigerCharges(charge=1, device=device)
atv.Evaluate(device=device, units="metal").set_evaluator(model).run(frame)
charges = frame["atoms"]["charge"]  # elementary charges, in atom order
```

The calculation uses explicit bonds and leaves existing atom types and other
columns untouched. An annotated Frame receives charges in its declared units.
For an owned array directly from the graph, use
`charges = atv.semiempirical.GasteigerCharges(charge=1).assign(mol)` at the charge assignment
step above. Supply one connected `molpy.Atomistic` graph with explicit
hydrogens. GAS typing uses the connectivity and ignores existing GAFF labels.
The result is an owned float64 array in elementary charges, in graph order.
The graph stays unchanged. If you omit `charge`, the model sums the graph's
formal charges, counting missing values as zero. An unsupported GAS type or
a disagreement with the requested total raises an error.

For a periodic system keep the force field's own cutoffs (GAFF: 10 Å) — or,
for Ewald electrostatics, replace its `coul/cut` style and compose `CoulLong` +
`KSpacePME` / `KSpacePPPM` yourself; that is a different model, not a
translation. `compile` refuses a frame without a box, a type a style leaves
unparameterized, or a style parameter the kernel cannot honour (LJ exponents
other than 12-6, a Coulomb `delta`, a CHARMM dihedral weight `w`). The frame's
atom kind is the force-field type, so the XYZ recorder, which spells a kind as
an element, does not apply to it; write structures with molpy's writers from
the typed frame.

## Martini 3 beads

Use `atv.forcefield.compile(frame, pairs=..., bonds=..., angles=...)` for
Martini 3. Passing `pairs` selects `atv.forcefield.compile_martini3`, so
both calls accept the same bead tables and keyword options. Omit the molpy force field and all `kspace_*` settings.
Supply `bonds` and `angles` only for topology present in the Frame.

The compiler translates explicit bead parameters into a
shifted 12–6 and reaction-field pair evaluator, harmonic stretches and
squared-cosine bends. Supply a fully periodic box wider than twice the cutoff
in each direction, positions, masses, fixed charges (including zeros), and
either `type` labels or nonnegative integer `type_id` values. Only the
`atoms`, `bonds` and `angles` blocks may contain rows. Within each block
that supplies both columns, each label must map to exactly one ID and each
ID to exactly one label. Use the labels as parameter keys in that case.
The compiler renumbers active types on a copy and preserves atom tags and order.

Here are two W beads from the [Martini 3.0.0 tables](https://github.com/marrink-lab/martini-forcefields/tree/main/martini_forcefields/regular/v3.0.0/gmx_files).

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "real"
frame.box = molpy.Box.cube(32.0)
atoms = molpy.Block()
atoms["type"] = np.array(["W", "W"])
atoms["mass"] = np.array([72.0, 72.0])
atoms["charge"] = np.zeros(2)
atoms["x"] = np.array([1.0, 6.0])
atoms["y"] = np.zeros(2)
atoms["z"] = np.zeros(2)
frame["atoms"] = atoms

model = atv.forcefield.compile(frame, pairs={("W", "W"): (0.47, 4.65)})
driver = atv.Evaluate(units=model.units)
driver.set_neighbor(atv.neighbor.NeighborList(model.cutoff, 2.75))
for term in model.evaluators:
    driver.set_evaluator(term)
driver.run(model.frame)
print(model.frame.meta["energy"], model.frame["atoms"]["fx"])
```

Pass every unordered pair as `(sigma_nm, epsilon_kJ_mol)`, including unlike
pairs. For example, Q5–C1 uses 0.620 nm. Supply `bonds` and `angles` mappings
keyed by the topology types. Bond rows give equilibrium length in nm and
stiffness in kJ/mol/nm². Angle rows give degrees and stiffness in kJ/mol.
Bonds contribute $k(r-r_0)^2/2$ and angles contribute
$k(\cos\theta-\cos\theta_0)^2/2$. Endpoints `atomi`, `atomj`, and `atomk`
index zero-based rows. Only direct bonds are excluded (`nrexcl=1`).
Independent exclusions, constraints and torsions are unsupported.

Both pair terms vanish at `cutoff_nm=1.1`. The 12–6 energy shift leaves
forces unchanged. With $D = \epsilon_{\rm out}/\epsilon_{\rm in}$, the electrostatic
energy for charges in elementary charge units and distances in nm is

$$
\frac{138.93545764438198\,q_i q_j}{\epsilon_{\rm in}}
\left(\frac{1}{r} + \frac{(D-1)r^2}{(2D+1)r_c^3}
- \frac{3D}{(2D+1)r_c}\right)\quad\text{kJ/mol}.
$$

The defaults are `dielectric_in=15` and a conducting exterior
(`dielectric_out=math.inf`). There is no self energy, switching or tail
correction. One neighbor walk adds both terms to `energy_pair`. The default
`units="real"` converts nm to Å and divides kJ/mol by 4.184. Other run
styles use the same scales as `atv.units.convert`. Recompile after changing
bead types, topology or parameters. Run `python examples/python/martini3.py`
from the repository root for a complete DPPC and water example based on
[Souza et al. (2021)](https://doi.org/10.1038/s41592-021-01098-3).

## AM1 semiempirical single point, forces and BOMD

The examples below use CPU AM1, which defaults to a singlet. For an isolated
open shell, set the spin multiplicity $2S+1$ and call `calc_energy(frame)` or
`calc_forces(frame)` on the standalone method. For example, use
`atv.semiempirical.AM1(multiplicity=2)` for a doublet or
`atv.semiempirical.AM1(multiplicity=3)` for a triplet. CPU AM1 also accepts charged open shells when the electron count
allows the requested spin.

For the native CUDA method, use `atv.semiempirical.AM1(multiplicity=2, device="cuda")`.
Open shells on CUDA require FP64 and a neutral, isolated molecule containing
only H, C, N or O with at most 32 valence orbitals. Keep AM1 mounted in
Evaluate, MD or Minimize workflows closed shell. See the
[runnable hydrogen radical example](../tutorial/ch17-semiempirical-am1.md#backend-and-method-boundaries).

**AM1** — *Austin Model 1* — is a **semiempirical** electronic-structure
method: it solves an approximate quantum model of the valence electrons in
which most of the expensive electron-electron integrals are dropped (the NDDO
approximation, *neglect of diatomic differential overlap*) and the survivors
are replaced by numbers fitted once per chemical element. It costs far less
than the Gaussian-basis Hartree-Fock of the next section and far more than a
classical force field, and it is only as good as its fit.

`AM1` computes energy [eV], Mulliken charges [e] — per-atom partial
charges obtained by splitting each electron's population among the orbitals it
occupies — and nuclear forces [eV/Å]. The `atomic_number` column carries the
atomic number Z, which is how the method knows which element parameters to
use:

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()  # one water molecule
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("x", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("y", np.zeros(3))
atoms.insert("z", np.array([0.0, 0.5865, 0.5865]))
frame["atoms"] = atoms

am1 = atv.semiempirical.AM1(charge=0)
atv.single_point(frame, am1)  # energy and charges, no forces
q = np.asarray(frame["atoms"]["charge"])  # Mulliken charges [e]
print(am1.last_heat_of_formation(), am1.last_scc_iterations())  # [eV] for this frame
```

`calc_forces(frame)` runs the same solve and *returns* the forces (negative energy
gradient) as an
`(n_atoms, 3)` array [eV/Å], writing the same numbers into the frame's
fx/fy/fz columns:

```python
f = am1.calc_forces(frame)  # (n_atoms, 3) [eV/Å]
print(f.sum(axis=0))  # near 0 from equal-and-opposite pair contributions
```

CPU AM1 and RM1 compute **analytic forces** by propagating three Cartesian
derivatives through each pair's one-electron, two-electron and core-repulsion
expressions, then contracting with the converged density. No displaced
geometries are needed for forces; the model parameters are unchanged.

The SCF solve must satisfy both `density_tol` and `energy_tol`. At electronic
stationarity the density-response term vanishes, and the NDDO orthonormal
basis has no overlap Pulay term. Incomplete SCF convergence still limits force
accuracy. Equal-and-opposite pair contributions make the net force vanish to
round-off; this alone does not validate individual force components.
See the [semiempirical roadmap](../roadmap/semiempirical.md) for the element
and backend limits.

Before the SCF, CPU AM1/RM1/MNDO/PM3 (and `AM1BCCCharges`) refuse a geometry
in which two atoms are closer than 0.6 × the sum of their covalent radii
(C–C 0.912 Å, C–H 0.642 Å, H–H 0.372 Å; the shortest real bonds sit near 0.77
of the sum). The `ValueError` gives the number of offending pairs and the
closest ones by 0-based atom index, element, distance and limit. An SCF that
exhausts `max_iter` raises `RuntimeError` with the iteration count, the last
density and energy changes, and both tolerances.

### Born-Oppenheimer MD

The same evaluator in the MD evaluator slot makes the run **BOMD** —
Born-Oppenheimer molecular dynamics: the electrons are re-converged at every
geometry the nuclei reach, one AM1 SCF solve per step, and the nuclei are
integrated on the forces from it. No `NeighborList` is involved — AM1 is
molecular, not a pair style. The frame needs one column the single point above
did not: a per-atom `mass` [amu], which the integrator divides by.

```python
# one f64 mass per atom [amu]
frame["atoms"].insert("mass", np.array([15.999, 1.008, 1.008]))

sim = atv.md.MD(units="metal")  # Å, eV, ps, g/mol, K
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.00025))  # [ps] (0.25 fs) — light atoms
sim.set_observer(atv.md.InitVelocity(300.0, 42))  # [K], seed
sim.set_evaluator(atv.semiempirical.AM1(charge=0))
sim.run(frame, 100)

print(frame.meta["energy"], frame.meta["kinetic"])  # [eV]
```

The Python driver constructs its own method from the supplied parameters.
It retains that method's SCF workspace and accepted density during the run;
initial-force preparation and trial evaluations do not advance the accepted
electronic guess. The `last_*()` results of a standalone `am1` are not updated by
`sim.run()`; per-step energy, charges and forces land on the Frame. This
Python ownership rule does not apply to a C++ `.add_ref(method)` mount.

## Gaussian SCF single point and forces

**SCF** stands for *self-consistent field*, and it names the loop these
methods run. Each is a **mean-field** model of the electrons: instead of
tracking every electron's repulsion of every other one, each electron is
taken to move in the *averaged* field of all the rest. That averaged field
is built from the orbitals it determines, so the equations cannot be solved
in one shot — you guess, build the field, diagonalize, rebuild, and repeat
until the energy stops moving. The orbitals themselves are expanded in a
fixed set of Gaussian functions, the **basis set**; a larger basis is more
accurate and more expensive.

Choose a concrete method by how it treats exchange and correlation and how
it assigns electrons to orbitals. Hartree–Fock (`HF`) treats exchange exactly
and omits correlation. Kohn–Sham DFT (`KS`) uses the exchange-correlation
functional you select with `xc`.

- `RHF` and `RKS` pair the electrons in doubly occupied spatial orbitals.
- `UHF` and `UKS` give the α and β electrons independent spatial orbitals.
- `ROKS` (restricted open-shell Kohn–Sham) shares one set of spatial orbitals
  between spins. Each β electron pairs with an α electron, and the remaining
  α electrons occupy separate orbitals.

```python
import numpy as np
import atomiverse as atv

# `frame` is the water molecule of the AM1 section.
rhf = atv.scf.RHF(basis="STO-3G", charge=0, tol=1e-9, max_iter=100)
rhf.calc_energy(frame)  # frame.meta["energy"] is eV
print(rhf.energy(), rhf.converged(), rhf.iterations())  # Hartree / flag / count

forces = rhf.calc_forces(frame)  # (N, 3) numpy array [eV/Å]
fz = np.asarray(frame["atoms"]["fz"])  # same values written back to the frame
```

Set `tol` and `max_iter` when you construct the method. Both properties are
read-only. Use `set_convergence(tol, residual=...)` and `set_max_iter(n)`
to change the stopping criteria before another calculation.

| Method | Signature |
| --- | --- |
| `RHF` | `RHF(basis, charge=0, tol=1e-9, max_iter=100, x2c=False)` |
| `UHF` | `UHF(basis, n_alpha, n_beta, charge=0, tol=1e-8, max_iter=100, x2c=False)` |
| `RKS` | `RKS(basis, xc, charge=0, tol=1e-9, max_iter=100)` |
| `UKS` | `UKS(basis, n_alpha, n_beta, xc="LSDA", charge=0, tol=1e-8, max_iter=100)` |
| `ROKS` | `ROKS(basis, n_alpha, n_beta, xc="LSDA", charge=0, tol=1e-8, max_iter=100)` |

For scalar relativity in RHF or UHF, pass `x2c=True` and read the choice
from the method's `x2c` property. The [water cation example](../tutorial/ch04-basis-sets.md#open-shell-x2c)
uses the contracted, spin-free one-electron Hamiltonian for energy and
analytic forces. Use an all-electron basis. For RHF, `atv.scf.RHFHessian(rhf).run(frame)`
uses that same core and includes orbital relaxation. It returns a float64
`(3N, 3N)` matrix in eV/Å² with atom-major xyz order and writes the energy
in Frame units. See the [HCl example](../tutorial/ch04-basis-sets.md#practice).
The Hessian requires occupied and virtual orbitals and excludes density
fitting. UHF Hessians and ECP centers remain incompatible with X2C.

Examples of `basis` names include `STO-3G`, `6-31G`, `6-31G*`, `6-31+G*`,
`def2-SVP`, `def2-mTZVP`, `def2-TZVP` and `aug-cc-pVDZ`.

For example, `atv.scf.RKS("def2-mTZVP", "PBE")` uses spherical orbitals
with PBE. The [water example](../tutorial/ch04-basis-sets.md#def2-mtzvp-orbitals)
shows the Frame and convergence settings. H–Kr retain all electrons.
Rb–La and Hf–Rn use def2-ECP, Ce–Yb and Th–Lr use Stuttgart RSC 1997
with 28 and 60 core electrons respectively. Lu and Fr–Ac are unavailable.

The `ROKS`, `RKS` and `UKS` constructors accept these `xc` names.
`LSDA`, `PZ81`, `PBE`, `PBEsol`, `RevPBE`, `RPBE`, `BLYP`, `OptB88VdW`,
`B3LYP`, `PBE0`, `B2PLYP`, `CAMB3LYP` and `PADE`. Only `RKS` and `UKS` also
accept `PW86PBE`, `WB97X` and `WB97M`. All three integrate on the `Fine` grid unless
`set_grid` selects `SG0` or `SG1`. An unsupported basis or functional name raises
`ValueError` with the list of accepted names.

For original PW86 exchange with PBE correlation, select
`RKS("STO-3G", xc="PW86PBE")` or, for triplet oxygen,
`UKS("STO-3G", n_alpha=9, n_beta=7, xc="PW86PBE")`.
See the [molecular example](../tutorial/methods/scf-rks.md#molecular-pw86pbe)
for the grid and analytic forces.

**Units.** `charge` [e], `tol` [Hartree]. `energy()` is Hartree — the atomic
unit of energy the solver works in, 1 Ha = 27.211386 eV — while
`frame.meta["energy"]` is the same number in eV (the public Frame currency);
`calc_forces()` is eV/Å and also writes `fx`/`fy`/`fz` back to the frame, the same
write-back contract as MD. `calc_energy()` computes **no** forces: after it, a
frame's `fx`/`fy`/`fz` are whatever they were on the way in (zeros for a
fresh frame), so call `calc_forces()` when you want them.

**Choosing an initial density.**

Use `set_init_guess` on a fresh method to compare cold starts. The read-only
`init_guess` property reports the choice. RHF defaults to `"minao"` and UHF
to `"hcore"`. A compatible density from a converged call takes precedence.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms

for guess in ("huckel", "sap"):
    method = atv.scf.RHF("6-31G", max_iter=200)
    method.set_init_guess(guess)
    method.set_convergence(1e-11, residual=1e-8)
    method.set_diis(8, start=1)
    method.set_damping(0.0)
    density, overlap = method.initial_density(frame, with_overlap=True)
    result = method.calc_energy(frame)
    assert result.converged
    print(method.init_guess, np.trace(density @ overlap), result.energy_ha)
```

Both starts give ten electrons and about −75.98397447 Ha for this water geometry.
`"huckel"` uses full-basis extended Hückel parameters for H through Ar and
s, p and d functions. `"sap"` uses the superposition of atomic potentials
on the Fine grid by default. The molecular grid covers Z up to 86, subject
to orbital basis availability. For a uniform SAP grid, call
`method.set_grid(150, 770)` before inspecting the density. In Kohn–Sham
calculations this also changes the exchange–correlation grid.
Both guesses exclude ghosts and effective core potentials. GHF accepts
only `"hcore"`.

**Closed-shell B2PLYP energy.** Call `b2plyp(frame)` directly. It solves
the hybrid KS reference once, then computes all-electron canonical MP2 on
those orbitals. A different functional or an unconverged reference raises
`ValueError`. Ordinary `calc_energy(frame)` and `energy()` give the KS reference alone.

```python
import molpy
import numpy as np
from atomiverse import scf

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
xyz = np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]])
for axis, column in zip("xyz", xyz.T):
    atoms.insert(axis, column.copy())
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)
rks = scf.RKS("STO-3G", xc="B2PLYP", tol=1e-12)
result = rks.b2plyp(frame)
print(rks.energy(), result.e_corr, result.e_tot)  # Hartree
print(frame.meta["energy"])  # correlated total in eV
```

The returned `MP2Result` reports unscaled `e_corr_os` and `e_corr_ss` in
Hartree. Their sum times 0.27 gives `e_corr`, already included in `e_tot`.
This correction is energy-only. KS forces omit it.

**When is it converged?** `tol` is the threshold on |ΔE|, the change in total
energy between two successive iterations. `converged()` is `True` only when
that *and* a second measure are met: the Frobenius norm of the DIIS error
matrix below √`tol`. DIIS — *direct inversion of the iterative subspace* — is
the standard accelerator for this loop, and its error matrix is the natural
residual: it measures how far the current electron density is from being
self-consistent with the field it generates. Hitting `max_iter` first ends
the loop with `converged()` `False` rather than raising, so check the flag
before trusting the energy.

**Analytic RHF and UHF Hessians.** Each driver keeps its reference alive.
Each call runs a fresh SCF and solves the coupled-perturbed Hartree–Fock
equations for nuclear displacements. The result is an independent float64
array in eV/Å². Entry `[3*a+i, 3*b+j]` couples axis `i` of atom `a` to
axis `j` of atom `b`, counting from zero in xyz order.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("x", np.array([0.05, 0.03, -0.06]))
atoms.insert("y", np.array([0.02, 0.80, -0.72]))
atoms.insert("z", np.array([0.11, -0.47, -0.51]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

water = atv.scf.RHF("def2-SVP", max_iter=200)
ion = atv.scf.UHF("def2-SVP", 5, 4, charge=1, max_iter=200)
for reference in (water, ion):
    reference.set_convergence(1e-11, 1e-8)
    reference.set_init_guess("minao")
neutral_h = atv.scf.RHFHessian(water).run(frame)
ion_h = atv.scf.UHFHessian(ion).run(frame)
print(neutral_h.shape, ion_h.shape, frame.meta["energy"])  # (9, 9) twice, then ion energy in eV
```

Only the last reference energy is written back in the Frame's units. Force
columns stay unchanged. Use an isolated all-electron molecule with occupied
and virtual orbitals. Both analytic Hessians exclude density fitting.
For contracted spin-free X2C-1e, pass `x2c=True` to `atv.scf.RHF`.
The UHF Hessian rejects X2C and requires at least one occupied and one
virtual orbital in each spin channel. A failed SCF raises an exception.
The basis selects Cartesian or real spherical atomic orbitals.
Nuclear coordinates remain Cartesian in both cases. This matrix is unweighted
and includes translations and rotations.
Frequency analysis is a separate operation.

For a triplet with eight electrons, fix the spin populations at five and three.
For example, the following computes the unprojected Hessian of neutral methylene.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([6, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([12.011, 1.008, 1.008]))
atoms.insert("x", np.array([0.0, 1.0, -1.0]))
atoms.insert("y", np.zeros(3))
atoms.insert("z", np.array([0.0, 0.4, 0.4]))
frame["atoms"] = atoms

triplet = atv.scf.UHF("STO-3G", 5, 3, max_iter=200)
triplet.set_init_guess("minao")
triplet.set_convergence(1e-12, 1e-10)
triplet.set_diis(8, 1)
triplet.set_damping(0.0)
h = atv.scf.UHFHessian(triplet).run(frame)
print(h.shape, triplet.spin_square())  # (9, 9), about 2.02
```

The driver keeps the reference alive and returns a separate array on each
call. Check the energy and spin to identify the electronic state. A converged
state can be a saddle point. For each nuclear coordinate, the coupled alpha
and beta equations must have a finite residual norm at most
`1e-12 * max(1, norm(rhs))`. The driver raises `RuntimeError` on a failed SCF
or response solve, nonfinite curvature, or a difference above 1e-6 Ha/Bohr²
between transposed entries before symmetrization.

**Infrared intensities from the same RHF response.** The keyword-only
`return_dipole_derivatives` defaults to `False`. Set it to `True` to obtain
both the Cartesian Hessian and the atomic polar tensor in one solve.
The homonuclear stretch of H₂ is infrared inactive.

```python
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.74]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)
rhf = atv.scf.RHF("STO-3G", tol=1e-12)
h, d = atv.scf.RHFHessian(rhf).run(frame, return_dipole_derivatives=True)
modes = atv.vibration.Hessian().run_from_cartesian(frame, h)
strengths = atv.vibration.ir_intensities(frame, modes.normal_modes, d)
print(modes.frequencies, strengths)  # cm⁻¹, km/mol
```

Both returned arrays own independent data. In the (3N, 3) tensor,
`d[3*A+j, a]` is the derivative of dipole component `a` with respect to
coordinate `j` of atom `A`, in elementary charges (e). The projection also
accepts supplied tensors and orthonormal mass-weighted modes shaped (3N, p).
Keep the frame's atom order and Cartesian axes for both arrays.
Convert strided inputs with `np.ascontiguousarray(values, dtype=np.float64)`.
The [vibrations tutorial](../tutorial/ch14-vibrations.md#harmonic-infrared-intensities)
explains the mass convention and interpretation.

**Kohn–Sham Cartesian Hessians.** Call `scf.Hessian(ks).run(frame)` with an
[RKS](../tutorial/methods/scf-rks.md#rks-hessian-h2o-sto3g) or
[UKS](../tutorial/methods/scf-uks.md#uks-hessian-o2-sto3g) to get an
independent symmetric float64 array in eV/Å². Index `3*a + i` selects
atom `a` and Cartesian axis `i`, both zero-based. Pure UKS LSDA in vacuum
with Cartesian all-electron functions and direct Coulomb uses one SCF
and analytic orbital and grid response. For this case,
`scf.Hessian(ks, grid_response=False).run(frame)` holds the integration
points and weights fixed while relaxing the orbitals. Use stationary integer occupations
and no additional Hamiltonian terms. A failed response raises an error.
Other supported cases use analytic forces at 6N displaced geometries
and restore the reference energy. All solves use `ks.max_memory_mb`.
Call `ks.set_max_memory_mb(0)` to disable the ERI cache throughout the calculation.
The frame's positions and forces stay unchanged. Use an
exact-integral method with analytic forces. A failed SCF raises
`RuntimeError`. This calculation does not produce frequencies or modes.

**Open shells.** Pass `n_alpha` and `n_beta` to `UHF`, `UKS` or `ROKS`.
Their sum must equal the total nuclear charge minus `charge`. For `ROKS`,
`n_alpha >= n_beta`. For example, neutral triplet O₂ has 16 electrons and
two unpaired α electrons, so use `atv.scf.ROKS("STO-3G", n_alpha=9, n_beta=7)`.

After `calc_energy(frame)` or `calc_forces(frame)` converges, `ROKS.spin_contamination()`
returns ⟨S²⟩ − S(S + 1), where S = (`n_alpha` − `n_beta`) / 2. For a pure
triplet, ⟨S²⟩ is 2 and the deviation should be near zero. Calling the
diagnostic before convergence raises `RuntimeError`. The
[triplet oxygen example](../tutorial/methods/scf-roks.md#triplet-oxygen-in-python)
uses the same class through `atomiverse.scf.ROKS` and prints the energy,
forces and spin deviation.

These methods drive their own SCF loop, so they are used directly;
`atv.single_point(frame, rhf)` accepts them and calls `calc_energy`.

**Vertical excitations.** Call
`uhf.delta_scf(frame, from_mo, to_mo, style="imom", lowdin=True)`
with zero-based occupied and virtual alpha indices.
`"imom"` freezes the reference orbitals and `"mom"` updates them.
The returned `atomiverse.scf.DeltaScfResult` gives `e_ground` and
`e_excited` in Hartree, `delta_e_ev` in eV, and `iterations` and
`converged` for the excited solve. The frame receives the excited energy.
Invalid promotions raise `ValueError`. Unconverged solves and nonpositive
gaps raise `RuntimeError`. These failures leave the input frame unchanged.

The optional analysis uses the selected excited occupations. It adds
overlap diagonalization and density transformations without another SCF.
`lowdin_charge` (frame charge units) and `lowdin_spin` (alpha minus beta
electron counts) are independent NumPy arrays in atom order. Both are
`None` by default. See the [water promotion example](../tutorial/methods/scf-uhf.md#excited-state-lowdin-populations-in-python).

**Worked example — water, RHF/STO-3G.**

```python
import math
import numpy as np
import molpy
import atomiverse as atv

r_oh, half = 0.95, 0.5 * math.radians(104.5)  # Å, half of ∠HOH
hx, hz = r_oh * math.sin(half), r_oh * math.cos(half)

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("x", np.array([0.0, hx, -hx]))
atoms.insert("y", np.zeros(3))
atoms.insert("z", np.array([0.0, hz, hz]))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)  # gas phase

rhf = atv.scf.RHF("STO-3G")
rhf.set_init_guess("hcore")
rhf.set_damping(0.4)
rhf.set_diis(8, start=5)
rhf.calc_energy(frame)
assert rhf.converged()
print(rhf.energy())  # total energy [Hartree]
```

Here `set_damping(0.4)` retains 40% of the previous density after each
diagonalization until DIIS has two vectors. The default is zero. A
nonfinite value or one outside `[0, 1)` raises `ValueError` and leaves the
last setting intact. A fraction of one would freeze the density.

The printed energy reproduces **−74.961754 Ha**, the reference value at this
geometry (LibreTexts *Live Textbook of Physical Chemistry* §28.2,
cross-checked against PySCF 2.13), within 1 × 10⁻³ Ha.

### Four-component forces on point nuclei

Use `atv.scf.DHF` with an all-electron basis containing only s and p
shells. This example computes the force on each atom of hydrogen fluoride.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([9, 1], dtype=np.uint32))
for axis, x in zip("xyz", (0.31, -0.42, 0.79)):
    atoms.insert(axis, np.array([0.0, x]))
frame["atoms"] = atoms

dhf = atv.scf.DHF("STO-3G", max_iter=200)
dhf.set_convergence(1e-11, residual=1e-8)
forces = dhf.calc_forces(frame)
print(frame.meta["energy"], forces)  # eV and eV/Å
```

The returned array has one row per atom. Its columns also appear as
`fx`, `fy` and `fz` in the Frame, in the Frame's units. A subsequent
`calc_energy(frame)` preserves them. Both calls run locally on the calling
rank and require the full molecule. A nonempty `nuclear_exponents` map
selects the Gaussian-nucleus energy model, which rejects force requests.
Keep the [Gaunt interaction](../tutorial/ch03-open-shell.md#magnetic-interaction)
disabled and retain `with_ssss=True` for analytic forces.
See the [Dirac–Coulomb derivative](../tutorial/ch03-open-shell.md#point-nucleus-forces)
for the Hamiltonian and convergence conditions.

### Python exchange-correlation callbacks

Pass an `atv.scf.XcFunctional` as `xc` to `RKS` or `UKS`. This example uses
Slater exchange for the hydrogen molecule and its cation.

```python
import atomiverse as atv
import molpy
import numpy as np


def exchange(a, b):
    va = -np.cbrt((6 / np.pi) * a)
    vb = -np.cbrt((6 / np.pi) * b)
    return 0.75 * (a * va + b * vb), va, vb


frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("mass", np.full(2, 1.008))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.74]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)


def evaluate(frame):
    xc = atv.scf.XcFunctional(exchange)
    neutral = atv.scf.RKS("STO-3G", xc=xc)
    cation = atv.scf.UKS("STO-3G", 1, 0, xc=xc, charge=1)
    print(neutral.calc_energy(frame).energy_ha)
    print(cation.calc_forces(frame))  # eV/Å


evaluate(frame)
```

Each call covers a batch of grid points. The batch length can vary.
Use the following argument and return order.

| `ingredients` | Callback | Return tuple |
| --- | --- | --- |
| `"rho"` (default) | `callback(a, b)` | `(f, va, vb)` |
| `"rho_sigma"` | `callback(a, b, aa, ab, bb)` | `(f, va, vb, vaa, vab, vbb)` |

The spin densities `a` and `b` are in Bohr⁻³. Each is half the total density
in RKS. The gradient products `aa`, `ab`, `bb` are in Bohr⁻⁸, with
`ab` equal to the dot product of the two gradients. The squared gradient of
the total density is `aa + 2*ab + bb`.

Return the energy **per volume** `f` (Ha/Bohr³) and its first partial
derivatives with respect to the inputs, in order. Density derivatives have
units of Ha and gradient-product derivatives have units of Ha Bohr⁵.
For example, a term depending only on `aa + 2*ab + bb` contributes twice
as much to `vab` as to `vaa`. Supply first derivatives even for
`calc_energy` because the SCF potential needs them.

RKS uses one potential for both spins. At equal spin densities and
gradients, the callback must return `va == vb` and, for `"rho_sigma"`,
`vaa == vbb` at every point. RKS raises `ValueError` if either equality
fails. UKS uses both derivatives independently, even when the spin
densities coincide.

Inputs are independent NumPy vectors that can be retained. Each output
must be a finite, contiguous one-dimensional NumPy `float64` array of
the same length. Each method retains the provider and its callable.
The read-only `method.xc` returns that provider or the built-in name.
On a provider, `xc.callback` and `xc.ingredients` are read-only and return
the original callable and the selected ingredient string.
Use a deterministic, thread-safe callback since grid workers can evaluate
batches in any order. Callback exceptions propagate to the caller.

This interface covers semilocal energies and analytic forces. It supplies
no exact exchange, kinetic energy density, Laplacian or response kernel.
See the [DFT roadmap](../roadmap/dft.md) for backend support.

### Mulliken charges and spin populations

After a converged molecular `RHF` or `UHF` calculation, call `mulliken()`
without passing the frame again. For example, continue the water example
above with neutral water and its doublet cation.

```python
q, spin = rhf.mulliken()
print(q, spin)  # O, H, H in frame order. RHF spin is exactly zero.

cation = atv.scf.UHF("STO-3G", 5, 4, charge=1)
cation.calc_energy(frame)
q, spin = cation.mulliken()
print(q.sum(), spin.sum())  # approximately 1 e and 1 unpaired electron
```

Each call computes two independent NumPy arrays from the current determinant.
Methods that run HF for you also refresh the reference. For example, after
`scf.MP2(rhf).calc_energy(frame)`, `rhf.mulliken()` uses the RHF determinant for
that frame, even if you never called `rhf.calc_energy(frame)` separately. The same
applies to MP3, FCI, CASCI, CASSCF, NEVPT2, SelectedCI, CC2, CCSD, RTTDHF,
MP2 Hessians, RHF and UHF polarizability, and UHF with UCCSD.
If the run fails, `mulliken()` raises `RuntimeError` until a successful solve.
The arrays you saved for water stay unchanged.

For the water cation above, `cation.polarizability(frame)` runs one SCF and
returns an independent 3 × 3 array in atomic units. Entry `[p, q]` is the
derivative of dipole component `p` with respect to field component `q`.
The call preserves forces and publishes the energy only on success.
See the [UHF example and restrictions](../tutorial/methods/scf-uhf.md#static-dipole-polarizability).

A positive charge means an electron deficit. A negative spin population
means more beta than alpha
electrons on that atom. Mulliken populations depend on the basis set, so
compare results at the same basis and geometry.

### Density-fitted open-shell correlation

Set `mf.set_density_fitting("JK", aux_basis="def2-universal-jkfit")` on
an `atv.scf.UHF` reference before calling `atv.scf.UCCSD(mf).calc_energy(frame)`.
Each call recomputes the reference and the fit for the current geometry.
Read the selected mode and basis from `mf.density_fitting` and `mf.aux_basis`.
Use `mf.set_density_fitting("none")` to return to exact integrals.
Changing the fit invalidates the UHF reference. Run `mf.calc_energy(frame)`
again before calling `atv.scf.UHFStability(mf).run()` with exact integrals.
The [triplet oxygen example](../api/electronic.md#uccsd-ground-state-energy)
shows the convergence settings and the total and correlation energies in Hartree.

### Reading excitation amplitudes

After a spin-conserving `TDA`, `RKSTDA`, `UHFTDA`, `UKSTDA`, `TDHF` or
`TDDFT` solve, unpack `xa, xb = roots.x` and `ya, yb = roots.y` as in the
[oxygen example](../api/electronic.md#spin-conserving-uhf-excitations).
Each read gives fresh C-contiguous float64 arrays in α, β order. Index
`xa[state, i, a]` with zero-based indices into the roots, occupied orbitals
and virtual orbitals of that spin. The two spins can have different shapes.
CVS and REW retain the full shape with excluded transitions set to zero.

The amplitudes are dimensionless and [jointly normalized](../tutorial/electronic-excitations.md).
TDA returns zero arrays for Y. Both properties are `None` when a producer
does not supply spin-conserving amplitudes.

### Hirshfeld charges

With a sampled electron density, use
`atv.scf.hirshfeld_charge(frame, rho, origin, lengths, beta)` to obtain
one net charge per atom without an SCF solve. The charges preserve the
electron count on the supplied grid, including any loss from truncating
the density. See the [Gaussian proatom example](../tutorial/ch20-hf-properties-environment.md#hirshfeld-charges-from-a-density-grid)
for the array layout, grid units and species exponents.

### Spin-conserving UHF excitations

After `mf.calc_energy(frame)` converges a UHF reference, call
`response = atv.scf.UHFTDA(mf)` and `roots = response.solve(n_states=3)`.
The [triplet oxygen example](../api/electronic.md#spin-conserving-uhf-excitations)
shows how to read the energies in eV, dimensionless oscillator strengths
and transition dipoles in atomic units. You can request a different number
of roots from the same reference. Each result owns its arrays.

The dense solver accepts up to 512 singles across both spins and returns
only roots above 0.001 Ha. The `channel` field is a placeholder for an
unrestricted reference. It does not indicate spin purity.

### Spin-flip UHF excitations

Use the converged high-spin determinant in the
[oxygen example](../api/electronic.md#spin-conserving-uhf-excitations).
Both solvers retain `mf` and require integer occupations. A flip moves a
majority-spin electron to a minority-spin virtual orbital. Alpha is the
starting spin on ties.

```python
signed = atv.scf.SfTDA(mf).solve(n_states=5)
poles = atv.scf.SfTDHF(mf).solve(n_states=5)
print(signed.energy_ev, poles.energy_ev)
print(poles.residual_norm_ha)
```

`SfTDA` keeps negative and near-zero roots. `SfTDHF` couples the reverse
amplitudes and returns positive real poles of positive norm above
1e-8 Hartree. The spin rotation at zero drops out, so a given index can
refer to a different state. Both spectra are sorted in eV. The
`ExcitationChannel.triplet` tag indicates zero dipoles and oscillator
strengths. It says nothing about spin purity or the flip direction.

Above 512 forward pairs for TDA or 256 for TDHF, both methods use block
Davidson. They can also iterate below those sizes when dense storage is
unavailable. Request just the roots you need. A complete spectrum can
require a full basis. Each `residual_norm_ha` entry must be below 1e-9
Hartree. Counts outside the forward space raise `ValueError`. An
unconverged reference, too few physical poles or a failed residual check
raises `RuntimeError`.

### Spin-conserving UKS excitations

To compute the lowest five Tamm–Dancoff excitations of triplet oxygen, use
the LSDA functional and set the quadrature before running the reference.
Keep the same grid for the response.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(50.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 8], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 15.999]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 1.2075]))
frame["atoms"] = atoms

mf = atv.scf.UKS("STO-3G", 9, 7, xc="LSDA", charge=0, tol=1e-12)
mf.set_grid("Fine")
mf.calc_energy(frame)
if not mf.converged():
    raise RuntimeError("UKS did not converge")
spectrum = atv.scf.UKSTDA(mf).solve(n_states=5)
print(spectrum.energy_ev, spectrum.oscillator_strength)
print(spectrum.transition_dipole_au)
```

Both spins must have occupied orbitals. With *N* basis functions and
spin populations *a* and *b*, the dense solver requires
`1 <= n_states <= a*(N-a) + b*(N-b) <= 512`. It returns the lowest roots
in ascending order, including degeneracies and any low or negative modes.
There is no spin-flip or singlet/triplet selector. The shared result keeps
`spectrum.channel` at `atv.scf.ExcitationChannel.singlet` as a placeholder. For
unrestricted references this value says nothing about the spin purity of
the roots. GGA and hybrid references raise an error.

### Checking spin in an unrestricted calculation

`UHF.spin_square()` and `UKS.spin_square()` return one dimensionless float,
the determinant expectation ⟨S²⟩ in units of ℏ². A pure spin state has
⟨S²⟩ = S(S + 1). For a doublet the target is 0.75. A larger value
indicates higher-spin admixture. Both methods expose `spin_contamination()`,
which returns ⟨S²⟩ − S(S + 1) with S = |Nα − Nβ|/2. Swapping the spin
channels leaves this value unchanged. For UKS this describes the auxiliary
Kohn–Sham determinant.

For example, compute the spin of the OH radical at 0.96966 Å.

```python
import molpy
import numpy as np
from atomiverse.scf import UHF

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.96966]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

oh = UHF("STO-3G", n_alpha=5, n_beta=4, tol=1e-12)
oh.set_init_guess("minao")
oh.calc_energy(frame)
print(oh.spin_square())  # about 0.753255
print(oh.spin_contamination())  # about 0.003255
```

You can read both values repeatedly after `calc_energy(frame)` or `calc_forces(frame)`.
For UKS, a successful `scf.Hessian(ks).run(frame)` also makes both values
available for the restored reference geometry.
Before the first converged calculation and after a failed or unconverged
attempt, either call raises `RuntimeError`. Each new attempt invalidates the
previous result, even if the Hessian call fails while reading the frame.

### Closed-shell excitation spectra

Run RKS first, then use Tamm–Dancoff or full linear response to compute vertical
excitations at that geometry. This example uses H₂ at 0.74 Å and requests
the only occupied-to-virtual transition in STO-3G.

```python
import molpy
import numpy as np
from atomiverse.scf import ExcitationChannel, RKS, TDA, TDDFT

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.74]))
frame["atoms"] = atoms

mf = RKS("STO-3G", "PBE", tol=1e-12)
mf.set_grid("Fine")
mf.calc_energy(frame)
tda = TDA(mf)
print(tda.solve(1).energy_ev, tda.solve(1, ExcitationChannel.triplet).energy_ev)
td = TDDFT(mf)
result = td.solve(1)
print(result.energy_ev, result.oscillator_strength, result.transition_dipole_au)
print(td.solve(1, ExcitationChannel.triplet).energy_ev)
```

On RKS, `TDA(mf)` selects `RKSTDA` and solves the excitation block alone (`tda=True`). Full `TDDFT` also
includes de-excitations. Both retain the reference and raise `RuntimeError`
if its latest RKS run has yet to converge. For RHF references use `TDA(rhf)`.
Use a stable closed shell and a supported local, GGA or global hybrid
functional such as LSDA, PBE or B3LYP. TDA also accepts CAM-B3LYP in both
spin channels. Full TDDFT rejects range-separated hybrids. Both methods
raise `ValueError` for custom providers without a response kernel.

Using the hydrogen frame above, request the lowest CAM-B3LYP singlet
and triplet with short- and long-range exchange included.

```python
cam = RKS("STO-3G", "CAMB3LYP", tol=1e-10)
cam.set_grid("Fine")
cam.calc_energy(frame)
response = TDA(cam)
print(response.solve(1).energy_ev)
print(response.solve(1, ExcitationChannel.triplet).energy_ev)
```

Request from one through the number of occupied orbitals times the number
of virtual orbitals. Counts outside this interval raise `ValueError`.
The default channel is `ExcitationChannel.singlet`.
The returned `ExcitedStatesResult` contains independent arrays of ascending
energies in eV, dimensionless oscillator strengths and length-gauge dipoles
in e·Bohr with shape `(n_states, 3)`. A dipole's sign depends on the state
phase. Triplet dipoles and strengths are zero. The result records the
`channel`, `tda` (false for full response) and `alda` (true for LSDA).

**Open-shell TDDFT.** For triplet oxygen, use a converged UKS reference
with LSDA. `scf.UKSTDDFT(mf)` accepts only UKS references and gives the
same spectrum as `scf.TDDFT(mf)`. The response conserves spin projection. Both spin blocks enter
one spectrum, so the solver ignores the channel argument and reports
`ExcitationChannel.singlet` as a placeholder. The dense solver accepts up to
512 occupied–virtual pairs in total and requires occupied orbitals of both
spins. Here the 9 alpha and 7 beta electrons give 9 × 1 + 7 × 3 = 30 pairs.
Request between 1 and 30 roots for this example.

```python
import molpy
import numpy as np
from atomiverse import scf
from atomiverse.scf import UKS

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 8], dtype=np.uint32))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 1.2075]))
frame["atoms"] = atoms

mf = UKS("STO-3G", 9, 7, "LSDA", tol=1e-12, max_iter=200)
mf.set_init_guess("minao")
mf.set_grid("Fine")
mf.calc_energy(frame)
assert mf.converged()
result = scf.UKSTDDFT(mf).solve(5)
print(result.energy_ev)  # approximately 7.621, 7.642, 7.642, 8.386, 8.386 eV
```

For a converged, integer-occupied LSDA reference, both
`atv.scf.TDDFT(mf)` and `atv.scf.UKSTDDFT(mf)` can
[select a smaller response space](../tutorial/methods/scf-tddft.md#select-core-excitations-or-an-orbital-energy-window).

- `td.cvs(n_states, n_core)` retains all virtual partners of the
  lowest `n_core` occupied orbitals **in each spin**. Ties follow orbital
  index. Use `1 <= n_core <= min(n_alpha, n_beta)`.
- `td.rew(n_states, min_ev, max_ev)` retains pairs with orbital gaps
  inside the inclusive finite bounds in eV. One spin may contribute zero
  pairs. The excitation energies can lie outside the window.

The combined retained count must be between `n_states` and 512, with
at least one requested root. Invalid counts, empty windows and reversed
bounds raise `ValueError`. A failed or unconverged latest solve raises
`RuntimeError`, as do nonpositive gaps and unstable or zero modes.
The channel argument is ignored. Each call uses the original reference
and leaves `solve` and `calc_forces` in the full space. These selections
apply only to full response, and provide no projected forces.

### Total forces on an excited radical

Use `calc_forces` to differentiate the sum of the ground energy and one
spin-conserving excitation. The water radical cation has five alpha and
four beta electrons. State zero selects its lowest excitation.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
xyz = np.array([[0.05, 0.02, 0.11], [0.03, 0.80, -0.47], [-0.06, -0.72, -0.51]])
for key, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(key, column.copy())
frame["atoms"] = atoms

mf = atv.scf.UKS("STO-3G", 5, 4, "LSDA", charge=1, max_iter=200)
mf.set_init_guess("minao")
mf.set_convergence(1e-11, 1e-9)
mf.set_grid(99, 770)
td = atv.scf.TDDFT(mf)
forces = td.calc_forces(frame, state=0)
print(forces)  # eV/Å
```

The call solves a fresh UKS reference at the supplied geometry. The Frame
and any earlier solution of `mf` stay intact. You can also use
`atv.scf.UKSTDDFT(mf)`. The returned NumPy array has shape `(N, 3)` and
uses Frame force units (Ha/bohr for `electron`). To get a spectrum, run
`mf.calc_energy(frame)` before `td.solve(n_states)`.

`set_grid(n_radial, n_angular)` selects an unpruned SG0 grid with
`n_radial` radial shells per atom and `n_angular` Lebedev points per shell.
The radial count must be positive. The supported angular counts are 6, 38, 50, 86, 110, 194,
266, 302, 350, 434, 590, 770 and 1454. Invalid counts raise `ValueError` and
leave the grid and reference intact. The grid uses Treutler radial scaling
and the original Becke adjustment on Bragg radii. The default is `"Fine"`.

After changing the grid, run `mf.calc_energy(frame)` again before calling
`UKSTDA.solve` or `TDDFT.solve`. Calling `td.calc_forces(frame)` still
solves its own reference. See the [response tutorial](../tutorial/methods/scf-tddft.md#isolated-uks-forces)
for the isolation criterion and restrictions.

**Molecular ωB97X.** Select the original 2008 range-separated hybrid with
`xc="WB97X"` for RKS or UKS. Dispersion-corrected variants and VV10
are outside this model. For an open-shell OH radical, specify the two
electron counts and use a metal-unit frame with coordinates in Å.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
xyz = np.array([[0, 0, 0], [1, 0, 1.5373860933415524]]) / 1.8897261245650618
for axis, column in zip("xyz", xyz.T):
    atoms.insert(axis, column.copy())
atoms.insert("atomic_number", np.array([8, 1], dtype=np.uint32))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)
mf = atv.scf.UKS("def2-SVP", 5, 4, xc="WB97X", max_iter=200)
mf.set_grid("Fine")
mf.set_init_guess("minao")
mf.set_damping(0)
mf.set_diis(8)
mf.set_convergence(1e-11, residual=1e-8)
print(mf.calc_energy(frame).energy_ha)
print(mf.calc_forces(frame))  # eV/Å, including grid response
```

For closed-shell water, use `atv.scf.RKS("def2-SVP", xc="WB97X")`
with the water frame. To check the angular convergence of forces, use
`mf.set_grid(99, 1454)` for an unpruned SG0 grid with 99 radial shells
and 1454 Lebedev points per shell. Choose at least one radial shell and
an angular count of 6, 38, 50, 86, 110, 194, 266, 302, 350, 434, 590,
770 or 1454. Other counts raise `ValueError` and leave the previous grid
unchanged. Read the SG0 counts with `mf.n_radial` and `mf.n_angular`.

The point call
`atv.xc.evaluate_xc("WB97X", 0.7, 0.12, 0.14, -0.02, 0.059)` gives
the semilocal energy per volume and its derivatives in atomic units.
The molecular methods add orbital-dependent exchange.

**Semilocal ωB97M at points.** Use `atv.xc.evaluate_xc` to inspect the local
energy density and its first derivatives without exact exchange or VV10.
For spin pairs `aa`, `ab`, `bb`, supply the dot products of density gradients
in Bohr⁻⁸. Use the mixed product once. Densities are in Bohr⁻³. Both
kinetic energy densities `tau_a` and `tau_b` (Bohr⁻⁵) are required as
keywords for a scalar call. Omitting either raises `ValueError`. Zero is
a supplied value. Only WB97M accepts these keywords and it uses the native
endpoint.

```python
import atomiverse as atv
import numpy as np

point = (0.375, 0.125, 0.08203125, -0.0234375, 0.03515625)
result = atv.xc.evaluate_xc("WB97M", *point, tau_a=0.25, tau_b=0.09375)
f, va, vb, v_aa, v_ab, v_bb, vt_a, vt_b = result
print(f)  # approximately -0.21702519242548646 Ha/Bohr³

grid = np.array([*point, 0.25, 0.09375], dtype=np.float64).reshape(7, 1)
values = atv.xc.evaluate_xc("WB97M", grid)
np.testing.assert_allclose(values[:, 0], result, atol=1e-12, rtol=0)
```

For a grid, pass a C-contiguous `float64` array of shape `(7, N)` with
one or more columns. The rows are the two densities, three gradient
products and two kinetic energy densities in the order above. The new
`(8, N)` array holds the same eight quantities as the tuple. The seven
derivatives of `f` follow the input order, with units Ha, Ha Bohr⁵
and Ha Bohr² for the three groups. Other point functionals keep their
six-value results.

For either call, a total density below 10⁻¹³ Bohr⁻³ gives eight zeros.
Otherwise WB97M floors each spin density at 10⁻¹³ Bohr⁻³ and each kinetic
energy density at 10⁻²⁰ Bohr⁻⁵, then bounds the gradient products.
The energy per volume uses the original total density. The partials are
evaluated at the [screened point](../tutorial/methods/scf-rks.md#semilocal-wb97m-spin-derivatives)
without differentiating the screening, so even a zero `tau_a` can give
a nonzero `vt_a`.

**Molecular ωB97M.** Use `xc="WB97M"` for the range-separated hybrid
meta-GGA without VV10 or a dispersion correction. The names `WB97M-V`
and `WB97M_D3BJ` raise `ValueError`. To add two-body dispersion, mount
`atv.scf.D3BJ(1.0, 0.3908, 0.5660, 3.1280)` after the ωB97M method on
`atv.Evaluate`. See [standalone and combined D3(BJ) calculations](../tutorial/methods/scf-dispersion.md#composing-molecular-d3bj).
Use `set_vv10` below for VV10. This example
computes neutral water and its doublet cation on the same grid. Each
`calc_forces()` call solves for the energy as well.

```python
import molpy
import numpy as np
from atomiverse.scf import RKS, UKS

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
xyz = np.array([[0, 0, 0], [1.41, 1.09, -0.22], [-1.28, 1.13, 0.62]]) / 1.8897261245650618
for axis, column in zip("xyz", xyz.T):
    atoms.insert(axis, column.copy())
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)

for method in (
    RKS("def2-TZVPPD", xc="WB97M", tol=1e-12, max_iter=200),
    UKS("def2-TZVPPD", 5, 4, xc="WB97M", charge=1, tol=1e-12, max_iter=200),
):
    method.set_grid("Fine")
    method.set_init_guess("minao")
    method.set_damping(0.0)
    method.set_convergence(method.tol, residual=1e-8)
    method.set_diis(8, start=1)
    forces = method.calc_forces(frame)
    assert method.converged()
    print(method.xc, method.energy(), forces)  # Ha and eV/Å
```

**Self-consistent ωB97M-V.** `set_vv10(True)` adds the VV10 nonlocal
correlation to `xc="WB97M"`. This example reuses the water frame above.
Both spins see the potential of the total density, and the term uses the
grid of the functional.

```python
for mf in (
    RKS("def2-TZVPPD", xc="WB97M", tol=1e-12, max_iter=200),
    UKS("def2-TZVPPD", 5, 4, xc="WB97M", charge=1, tol=1e-12, max_iter=200),
):
    mf.set_grid("Fine")
    mf.set_vv10(True)
    mf.set_convergence(mf.tol, residual=1e-8)
    mf.calc_energy(frame)
    print(mf.energy(), mf.nonlocal_energy())  # Hartree, the total includes VV10
```

VV10 gives ground-state energies only. Forces, Hessians, excited states,
drivers, D4, solvents, SOSCF and MOM raise `ValueError`, and so does another
functional. `nonlocal_energy()` needs a converged result and is zero without
VV10. The RKS `grid_xc_energy()` never contains VV10.

## CPU geometry minimization

Minimize uses the same typed component composition as C++. The optimizer and
termination policy are separate objects; state stays in one `molpy.Frame` and
the return value carries only loop control metadata. Here two argon atoms
start 4.2 Å apart:

```python
import atomiverse as atv
import molpy
import numpy as np

epsilon, sigma, cutoff = 0.0104, 3.4, 8.5  # [eV, Å, Å]

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
atoms.insert("x", np.array([10.0, 14.2]))
atoms.insert("y", np.full(2, 10.0))
atoms.insert("z", np.full(2, 10.0))
atoms.insert("mass", np.full(2, 39.948))
atoms.insert("atomic_number", np.full(2, 18, dtype=np.uint32))
frame["atoms"] = atoms

opt = atv.minimizer.Minimize(units="metal")
opt.add_criterion(atv.minimizer.ForceConverged(ftol=0.05, rms_ftol=0.03))
opt.set_optimizer(atv.minimizer.LBFGS(memory=5, alpha0=0.01, max_ls=10))
opt.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
opt.set_evaluator(atv.potentials.pair.LJCut(epsilon, sigma, cutoff))

result = opt.run(frame, max_iter=100)
print(result.iterations, result.converged, result.stop_reason)
```

Configuration is one-shot, exactly as for `MD`: the plan is compiled once, so
every setter raises `RuntimeError` after the first completed `run()`. Calling
`run()` again is still legal and re-optimizes from the frame's current state,
which is how you interleave analysis with chunks of optimization.

### Holding a bend while the bonds relax

Use `ProjectedGradient` to hold selected Frame angles at their targets while
the two leg lengths relax independently. In metal units this example leaves
the right angle strained by 0.25 rad. Its harmonic energy is 1/16 eV even
after the two bonds reach 1 and 2 Å.

```python
import math

import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(32)
atoms = molpy.Block()
atoms.insert("x", np.array([1.12, 1.0, 2.8]))
atoms.insert("y", np.array([2.15, 1.0, 1.0]))
atoms.insert("z", np.ones(3))
atoms.insert("mass", np.full(3, 12.0))
frame["atoms"] = atoms
bonds = molpy.Block()
bonds.insert("atomi", np.array([0, 1], dtype=np.uint32))
bonds.insert("atomj", np.array([1, 2], dtype=np.uint32))
bonds.insert("type_id", np.array([1, 2], dtype=np.uint32))
frame["bonds"] = bonds
angles = molpy.Block()
for name, value in [("atomi", 0), ("atomj", 1), ("atomk", 2), ("type_id", 1)]:
    angles.insert(name, np.array([value], dtype=np.uint32))
frame["angles"] = angles

right = math.pi / 2
opt = atv.minimizer.Minimize(units="metal", device="cpu")
step = atv.minimizer.ProjectedGradient(angle_targets={1: right})
stop = atv.minimizer.DistanceConverged(force=1e-10, tolerance=step.tolerance)
assert step.angle_targets[1] == right
opt.set_optimizer(step)
opt.add_criterion(stop)
opt.set_evaluator(atv.potentials.bond.Harmonic([0, 2, 2], [0, 1, 2]))
opt.set_evaluator(atv.potentials.angle.Harmonic([0, 1], [0, right - 0.25]))
result = opt.run(frame, 500)
assert result.converged
assert math.isclose(frame.meta["energy"], 1 / 16, rel_tol=1e-8)
```

Both objects expose their constructor arguments as read-only properties.
For example, inspect `step.max_step` for the displacement limit before
projection and `stop.force` for the projected force threshold. The
`targets` and `angle_targets` dictionaries are copies.

To hold the second bond too, pass `targets={2: 2.0}` alongside
`angle_targets`. Each key selects all rows of that topology type. Supply
at least one target and use radians strictly between zero and π.
`DistanceConverged` checks the maximum mobile projected force norm and
the larger of the fractional length error and absolute angle error in
radians. The optimizer's `tolerance` controls the same geometry errors
during projection. Even `run(frame, 0)` projects the initial geometry.
The returned physical forces in `fx`, `fy` and `fz` can remain nonzero.

Keep a fixed cell and unchanged topology on one rank. Choose unambiguous
minimum images, noncollinear legs and independent constraints. Each
connected component containing a bend can have up to 24 active rows.
Use `atoms.fixed` for whole-atom anchors. A fully anchored bend must
already satisfy its target. Partial axis locks are unsupported.

### Choosing an optimizer

Choose one fixed-cell optimizer.

| Optimizer | Shape | Use it when |
| --- | --- | --- |
| `LBFGS(memory, alpha0, max_ls)` | quasi-Newton with a line search | the default; fastest near a minimum |
| `CG(alpha0)` | Polak-Ribière⁺ conjugate gradient | low memory, or L-BFGS curvature keeps getting discarded |
| `CG(alpha0, formula=CGFormula.fletcher_reeves, line_search=LineSearchMode.fixed)` | fixed-step Fletcher–Reeves | you know a suitable step for your force scale |
| `SteepestDescent(alpha, device=…, max_step=None)` | mass-weighted fixed step | you want to bound each atom’s move independently |
| `FIRE(dt0, dt_max, …)` | damped dynamics, no line search | far from the minimum, or the force source is noisy |
| `ProjectedGradient(targets, angle_targets=…)` | projected descent with backtracking | bond lengths or angles must stay fixed |
| `InternalCoordinates(inverse_curvature, max_step)` | descent in bonds, angles and torsions | a bonded molecule on CUDA; see [Methods](methods.md#minimizing-in-molecular-coordinates) |

Choose the direction and the step independently. The following example
constructs Fletcher–Reeves with backtracking and L-BFGS with a tighter
curvature test. Read the selections back as attributes of the optimizer.

```python
import atomiverse as atv

m = atv.minimizer
cg = m.CG(formula=m.CGFormula.fletcher_reeves, line_search=m.LineSearchMode.armijo)
qn = m.LBFGS(5, 0.01, 12, line_search=m.LineSearchMode.strong_wolfe, c2=0.5)
assert cg.line_search == m.LineSearchMode.armijo and qn.max_ls == 12
```

Both searches use `c1=1e-4` for sufficient decrease, `max_step=0.2` in the
run's length unit for the largest displacement component, and
`min_alpha=1e-8` for the minimum Armijo multiplier. Strong Wolfe also
checks curvature with `c2=0.1` for CG or `0.9` for L-BFGS. Choose
`0 < c1 < c2 < 1`. Omit `c2` with Armijo and all four search keywords
with `LineSearchMode.fixed`. Fixed CG has no displacement cap. Fixed
L-BFGS limits each component to 0.1 in the run's length unit.

CG allows 20 trials per search. L-BFGS defaults to `memory=5` and
`max_ls=10` trials. Strong Wolfe can keep an evaluated endpoint that
satisfies sufficient decrease if curvature is unreachable. If no trial
qualifies, the optimizer restores the origin, clears history and tries once
along the force unless that was already the direction. Exhaustion restores
coordinates, energy and forces, leaves `converged` false and reports
`lbfgs_line_search_failed` or `cg_line_search_failed`.

For `CG` and `LBFGS`, `alpha0` sets the displacement per unit force of a
fixed step (Å²/eV in metal units). Both constructors require a finite,
positive `alpha0` in every mode, even when a line search chooses the step.
If supplied, `max_step` and `min_alpha` must also be finite and positive.
`LBFGS` requires positive integers for `memory` and `max_ls` even with
fixed steps. Out-of-range values raise `ValueError` at construction.

For `FIRE`, `alpha0` is a dimensionless velocity-mixing fraction.
The pseudo-timestep `dt0` / `dt_max` sets the step scale. `FIRE` integrates
with unit mass and no unit factor (`v += dt·F`, `Δx = dt·v`). Here `dt²`
represents displacement per unit force. The pseudo-timestep has no direct
interpretation as elapsed time in the run's units.

Tolerances are **not** an optimizer argument. An optimizer publishes force /
displacement / energy metrics and a *criterion* judges them, which is what
makes them interchangeable under one `ForceConverged`. A driver takes one
optimizer, so build a new driver to try another:

```python
opt = atv.minimizer.Minimize(units="metal")
opt.set_optimizer(atv.minimizer.CG())  # or FIRE(dt0=1.0, dt_max=20.0)
opt.add_criterion(atv.minimizer.ForceConverged(ftol=0.01, rms_ftol=0.005))
opt.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
opt.set_evaluator(atv.potentials.pair.LJCut(epsilon, sigma, cutoff))
result = opt.run(frame, max_iter=100)
```

For **steepest descent**, set the same device on the driver and optimizer; the
optimizer's own default is `"cuda"`. The example uses `"cpu"`. To run it on a
GPU, change both device arguments to `"cuda"`.
Each mobile atom moves by its acceleration times `alpha` (positive, in
squared time units). Supply finite positive mobile masses. A positive `max_step`
limits the displacement length in run units while preserving the force
direction. Without a line search an oversized step can increase the energy.

On a single rank, the optional scalar int32 column `atoms.fixed` marks
anchors with 1 and mobile atoms with 0. Anchors retain their positions,
images and reaction forces. Velocities stay unchanged. `ForceConverged`
checks mobile maximum and RMS forces and absolute energy change. Steepest
descent supplies no displacement metrics. Here the unconstrained step
would move the second atom by one length unit. The cap limits it to 0.25.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(16)
atoms = molpy.Block()
atoms.insert("x", np.array([2.0, 4.0]))
for key in ("y", "z", "mass"):
    atoms.insert(key, np.ones(2))
atoms.insert("fixed", np.array([1, 0], dtype=np.int32))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds

opt = atv.minimizer.Minimize(device="cpu", units="lj")
opt.set_optimizer(atv.minimizer.SteepestDescent(0.5, device="cpu", max_step=0.25))
opt.set_evaluator(atv.potentials.bond.Harmonic([0.5], [0.0]))
result = opt.run(frame, 1)
np.testing.assert_array_equal(frame["atoms"]["x"], [2.0, 3.75])
assert result.iterations == 1 and not result.converged
```

For **fixed-step Fletcher–Reeves**, run locally without the MPI launcher. Each call to
`run` starts along the force. Later directions add the previous direction
weighted by the ratio of successive squared force norms. An uphill or
flat direction restarts along the force. The update uses `alpha0` directly
(Å²/eV in metal units), without a line search or displacement cap. Reduce
it if the energy rises. Omitting both keywords keeps Polak–Ribière⁺ with a
strong Wolfe line search.

This harmonic dimer starts 2 Å beyond equilibrium. Each atom moves 0.25 Å
toward the other on the first step. To run the same exact check on a double-precision GPU build,
change the driver to `atv.minimizer.Minimize(device="cuda", units="metal")`. Keep the
same harmonic bond coefficients and optimizer settings.

On CUDA use the default strong Wolfe settings with `LBFGS` or Polak–Ribière⁺
`CG`. Both take `bond.Harmonic` and `pair.LJCut`. `FIRE`, fixed-step `CG`,
`AnisotropicCellRelax` and `JointIsotropicRelax` take harmonic bonds only.
Electronic evaluators such as AM1 need `SteepestDescent`. A combination outside
this list raises `ValueError` at the second setter, whichever component you
register first.

```python
import molpy
import numpy as np
import atomiverse as atv
from atomiverse.potentials.bond import Harmonic

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
atoms.insert("x", np.array([15.0, 25.0]))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.zeros(2))
atoms.insert("mass", np.ones(2))
atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds

opt = atv.minimizer.Minimize(device="cpu", units="metal")
opt.set_optimizer(
    atv.minimizer.CG(
        alpha0=0.25,
        formula=atv.minimizer.CGFormula.fletcher_reeves,
        line_search=atv.minimizer.LineSearchMode.fixed,
    )
)
opt.set_evaluator(Harmonic([0.25], [8.0]))
opt.run(frame, 1)
np.testing.assert_array_equal(frame["atoms"]["x"], [15.25, 24.75])
```

For **FIRE**, use the same dimer and replace the block starting at
`opt = atv.minimizer.Minimize(...)` with the following lines. The first kick would
move each atom 0.25 Å. The cap limits the drift to 0.125 Å while retaining
the full pseudo-velocity for the next move. The default cap is 0.2 and
`max_step=None` removes it.

```python
frame["atoms"]["x"][:] = [15.0, 25.0]
opt = atv.minimizer.Minimize(device="cpu", units="metal")
opt.set_optimizer(atv.minimizer.FIRE(dt0=0.5, dt_max=1.0, max_step=0.125))
opt.set_evaluator(Harmonic([0.25], [8.0]))
result = opt.run(frame, 1)
np.testing.assert_array_equal(frame["atoms"]["x"], [15.125, 24.875])
```

Use `device="cuda"` for the same check on a GPU. Each run starts with zero pseudo-velocity and
leaves the physical velocities unchanged. A zero budget evaluates the
initial forces without moving the atoms.

`FIRE`'s defaults are ASE's and assume O(1) eV/Å forces. A soft system — an Ar
Lennard-Jones dimer has a residual of ~10⁻² eV/Å — needs a longer pseudo-time
scale, hence the `dt0=1.0, dt_max=20.0` retune above.

Each available metric must fall strictly below its `ForceConverged` tolerance.
In metal units the five possible checks cover the
largest per-atom force `ftol` and the RMS force `rms_ftol` (both eV/Å), the
largest and RMS displacement of the last step `max_dtol` / `rms_dtol` (Å), and
the energy change `etol` (eV).

On CPU any force source `MD.set_evaluator` accepts works here too, so a bonded force field, an Ewald split
(`CoulLong` + `KSpacePME` at the same `alpha`), `AM1` or
`PW` all drive an optimization.

### Variable-cell relaxation

The cell relaxers use the evaluator's virial to update the periodic box.
They remap positions with the box so fractional coordinates stay fixed
during scaling. Joint relaxation also moves atoms before scaling.

| Relaxer | Degrees of freedom |
| --- | --- |
| `IsotropicCellRelax(P_target, alpha0, max_scale, bulk_mod)` | one scale factor — volume only |
| `AnisotropicCellRelax(target=(xx, yy, zz))` | three independent box edges, maskable per axis |
| `TriclinicCellRelax(target=(xx, yy, zz, xy, xz, yz))` | full symmetric strain, so the cell may shear |
| `JointIsotropicRelax(P_target, atom_step, …)` | volume **and** a steepest-descent atom step |

Use `PressureConverged` for the mean pressure and `StressConverged` for
selected components. For a common normal pressure, set `P_target` and
`relax_x`, `relax_y`, `relax_z` on `AnisotropicCellRelax`. In that form the
criterion's `sigma_target` and `check_x`, `check_y`, `check_z` are independent.
Check the same axes to exclude reactions from frozen edges.
For `JointIsotropicRelax`, add both `ForceConverged` and `PressureConverged`.
Both must pass on the same step. The force test uses atomic forces,
displacements and energy change. The pressure test uses the virial and
current volume.

For an orthorhombic cell with periodic harmonic bonds, select
`Minimize(device="cuda")` or `Minimize(device="cpu")`. This example
expands x while keeping z fixed. Each active edge and its coordinates
scale together, preserving fractional coordinates. The criterion requires
every checked pressure to differ from its target by strictly less than
`stol`. Select at least one axis in each mask.

```python
import atomiverse as atv
import molpy
import numpy as np
from atomiverse.potentials.bond import Harmonic

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(16)
atoms = molpy.Block()
atoms.insert("x", np.array([1.0, 15.0]))
atoms.insert("y", np.ones(2))
atoms.insert("z", np.ones(2))
atoms.insert("mass", np.full(2, 12.0))
atoms.insert("atomic_number", np.full(2, 6, dtype=np.uint32))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in [("atomi", 0), ("atomj", 1), ("type_id", 0)]:
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds

opt = atv.minimizer.Minimize(device="cpu", units="metal")
opt.set_optimizer(atv.minimizer.AnisotropicCellRelax(alpha0=512, max_scale=0.125, relax_z=False))
opt.add_criterion(atv.minimizer.StressConverged(stol=1e-12, check_z=False))
opt.set_evaluator(Harmonic([2.0], [2.25]))
result = opt.run(frame, 8)
print(result.iterations, frame.box.lengths)  # One step to 18, 16, 16 Å
```

To move both atoms and the cell, continue with the periodic frame above.
The new spring has a longer rest length. The largest atomic displacement
before scaling is 0.01 Å. Each edge changes by at most 2% per step.
On CUDA use local periodic harmonic bonds without fixed atoms.
A zero gain (`alpha0=0`) holds the cell constant during the atomic step.

```python
opt = atv.minimizer.Minimize(device="cpu", units="metal")
opt.set_optimizer(atv.minimizer.JointIsotropicRelax(P_target=0, atom_step=0.01, max_scale=0.02))
opt.set_evaluator(Harmonic([2.0], [2.5]))
opt.add_criterion(atv.minimizer.PressureConverged(P_target=0, ptol=1e-12))
opt.add_criterion(atv.minimizer.ForceConverged())
result = opt.run(frame, 8)
print(result.iterations, result.converged)
```

For independent pressures on CPU, pass `target` as a keyword. For example,
`atv.minimizer.AnisotropicCellRelax(target=(100, -50, None))` drives x to
100 and y to −50 while holding z fixed in an orthorhombic box. Use three
entries for this optimizer and six for `TriclinicCellRelax`, in the order
xx, yy, zz, xy, xz, yz. Positive pressure means compression. A zero requests
zero pressure, while `None` disables that strain increment and excludes its
reaction from convergence. Supply at least one finite pressure. Omit scalar
pressure and mask arguments when using `target`.

Every triclinic run (default six active zeros) and every independent
orthorhombic run checks the selected pressures automatically.
Use `StressConverged(stol=...)` to change the tolerance and inherit the
optimizer's target. An explicit stress criterion must select exactly the
same components and pressures. Supplying `sigma_target` or any of
`check_x`, `check_y`, `check_z` selects a diagonal test. Even
`sigma_target=0` or `check_x=True` conflicts with the default
`TriclinicCellRelax()` because the optimizer also targets all three shears.
With scalar `AnisotropicCellRelax(P_target=...)`, the check mask remains
independent of the relaxed axes.

The largest selected absolute error must be strictly below `stol` on the
updated geometry. Additional criteria must pass on that same iteration.
Reaching the iteration limit alone leaves `result.converged` false.

Use an evaluator that supports the resulting cell. The strain step is
`alpha0 * (pressure - target) / bulk_mod`. Triclinic shear increments
are split equally between the two symmetric entries before clipping each
entry to `max_strain`. The orthorhombic cap is `max_scale`. The deformation
must be positive definite. It multiplies the cell and positions on the left,
preserving fractional coordinates. A frozen strain component constrains the
increment, so other active strains can still change a tilted lattice vector.

This bond drives xy shear. The Frame retains the internal potential energy
and extensive virial in eV. Compute all six signed errors in bar from the
final volume, using zero for inactive targets to display their reactions.
For reduced `lj` units use a conversion factor of 1.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.from_lengths_tilts([16, 20, 24], [2, 0, 0])
atoms = molpy.Block()
atoms.insert("x", np.array([8.0, 9.0]))
atoms.insert("y", np.array([8.0, 9.0]))
atoms.insert("z", np.array([8.0, 8.0]))
atoms.insert("mass", np.full(2, 12.0))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in [("atomi", 0), ("atomj", 1), ("type_id", 0)]:
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds

target = (None, None, None, 100.0, 0.0, 0.0)
opt = atv.minimizer.Minimize(device="cpu", units="metal")
opt.set_evaluator(atv.potentials.bond.Harmonic([2.0], [2.5]))
opt.set_optimizer(atv.minimizer.TriclinicCellRelax(target=target, alpha0=1.0, bulk_mod=160217.6634))
opt.add_criterion(atv.minimizer.StressConverged(stol=1e-8))
result = opt.run(frame, 1)
volume = abs(np.linalg.det(frame.box.matrix))
pressure = 1602176.634 * np.asarray(frame.meta["stress"]) / volume
errors = pressure - np.array([0 if t is None else t for t in target])
print(result.converged, errors)
```

On CPU all four relaxers require finite coordinates, forces, energy and virial
components and a finite, positive volume. If a cell step encounters invalid
state, `run()` raises an exception. Check all atom
coordinates, including those of atoms that contribute no force.

**The evaluator must write the virial.** Every classical pair and bonded style
does by default. `potentials.pair.Dpd` contributes its *conservative* virial
only, which is the term a pressure is built from. `AM1` writes
none — it is a molecular method with no cell — so it cannot drive a cell step.
A mounted `PW` computes its analytic virial whenever the plan consumes stress
(a cell relaxer or a `StressConverged` / `PressureConverged` criterion). With a
zero virial and zero targets the cell never moves and `PressureConverged(P_target=0.0, …)`
reports success on the untouched cell. (`PW.calc_stress(frame)` standalone returns
the plane-wave cell stress as a Voigt 6-vector in eV/Å³.)

This example relaxes a compressed argon crystal. Pressures are in bar.

```python
n_cells, a0 = 4, 5.0  # compressed fcc argon, lattice constant [Å]
basis = np.array([(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)])
cells = np.stack(np.meshgrid(*[np.arange(n_cells)] * 3, indexing="ij"), axis=-1).reshape(-1, 1, 3)
xyz = ((cells + basis) * a0).reshape(-1, 3)
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(n_cells * a0)
atoms = molpy.Block()
for axis, column in zip("xyz", xyz.T):
    atoms.insert(axis, column.copy())
atoms.insert("mass", np.full(len(xyz), 39.948))
atoms.insert("atomic_number", np.full(len(xyz), 18, dtype=np.uint32))
frame["atoms"] = atoms

opt = atv.minimizer.Minimize(units="metal")
opt.set_optimizer(atv.minimizer.IsotropicCellRelax(P_target=0.0, alpha0=0.08, max_scale=0.08, bulk_mod=1.6e5))
opt.add_criterion(atv.minimizer.PressureConverged(P_target=0.0, ptol=10.0))
opt.set_neighbor(atv.neighbor.NeighborList(8.5, 0.3))
opt.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 8.5))

result = opt.run(frame, max_iter=1000)
print(result.converged, frame.box.lengths[0] / n_cells)  # lattice constant, about 5.27 Å
stress = np.asarray(frame.meta["stress"])  # extensive Voigt virial [eV]
pressure = 1.602176634e6 * stress[:3].sum() / (3.0 * frame.box.volume())  # eV/Å³ → bar
```

`frame.meta["stress"]` is the **extensive** Voigt virial in the run's energy
unit for every classical evaluator, so the pressure above divides by the cell
volume and converts to bar. `PressureConverged` uses the same formula. Pressure
targets, tolerances and `bulk_mod` are in the run's pressure unit (`real` atm,
`metal` bar, reduced in `lj`), and a positive pressure is compressive.

These relaxers take steepest-descent steps with a soft modulus. Budget
iterations generously and check `result.converged`.

The multi-rank MPI launcher sends the configuration to the workers on
every `run()`. Its payload supports `atv.potentials.pair.LJCut`, `NeighborList` and the
cell relaxers, FIRE, and LBFGS or Polak–Ribière⁺ CG with the default strong
Wolfe settings. Explicit defaults work too. Custom searches, fixed steps,
Fletcher–Reeves, steepest descent and unsupported evaluators raise `RuntimeError`
naming the components. Run these configurations locally. Before the first
run, `opt.set_optimizer(CG())` replaces fixed-step CG and restores launcher
support if the other components are supported. A rejected optimizer change
leaves the previous selection in place.

## Vibrational analysis: frequencies and thermochemistry

Near a stationary point the energy surface is well approximated by a
quadratic form, and the matrix of its second derivatives with respect to the
nuclear Cartesian coordinates — the **Hessian** — is what turns a single
geometry into a spectrum. `Hessian.run(frame)` builds it by central finite differences:
it displaces every Cartesian coordinate by ±h (h = 1e-3 Å), differences the
forces the registered evaluator returns, symmetrizes, mass-weights, projects
out the translations and rotations and diagonalizes the rest. That takes
**6N displaced force evaluations** for N atoms and one at the restored geometry.

Minimize first. The harmonic approximation only means anything at a
stationary point; on a non-stationary geometry the driver does not fail, it
silently returns the curvature of a slope, usually with spurious imaginary
modes.

For a free molecule, `frequencies` has exactly 3N−6
entries (3N−5 for a linear molecule, and none at all for a lone atom), never
3N with five near-zero values to filter out. Imaginary modes — directions in
which the energy curves *down*, so the geometry is a saddle point — come back
as **negative** wavenumbers, the universal `imaginary_freq=False` chemistry
convention, and `n_imaginary` counts them.

Two Argon atoms at the Lennard-Jones minimum are the smallest system with a
closed-form answer, so it is worth running once to see the shape:

```python
import numpy as np
import molpy
import atomiverse as atv

eps, sigma, cutoff = 0.0104, 3.4, 8.5  # [eV], [Å], [Å]
r_min = 2.0 ** (1.0 / 6.0) * sigma  # 3.81637 Å

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, r_min]))
atoms.insert("atomic_number", np.full(2, 18, dtype=np.uint32))  # Ar
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)  # > 2 × cutoff: isolated dimer

driver = atv.vibration.Hessian()  # 298.15 K, 1 atm, singlet, σ = 1
driver.set_evaluator(atv.potentials.pair.LJCut(eps, sigma, cutoff))
driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 1.0))

result = driver.run(frame)
print(result.frequencies)  # ≈ [26.4564] — one mode: 3N-5 = 1 for a diatomic
print(result.reduced_masses)  # [39.948] amu
print(result.force_constants)  # about [0.102824] eV/Å²
print(result.is_linear, result.n_imaginary)  # True 0
print(result.hessian.shape, result.normal_modes.shape)  # (6, 6) (6, 1)
print(result.zpe, result.g_thermal)  # [Hartree]
print(result.s_tot)  # [Hartree/K]
```

Both molecular Hessian calls return fresh float64 arrays for
`reduced_masses` (amu) and `force_constants` (eV/Å²). Each entry follows
the corresponding column of `normal_modes` and the same index in
`frequencies`. The properties use unit-length Cartesian displacements.
For this equal-mass stretch that gives the atomic mass and twice the bond
stiffness. Zero and imaginary modes have zero and negative force constants,
respectively. A single atom gives arrays of shape `(0,)`. Within a degenerate
subspace the individual properties depend on the basis the solver chooses.

In the bond-length coordinate, the well curvature is
`k = V''(r_min) = 72 ε / (2^(1/3) σ²)` and the reduced mass is μ = m_Ar/2. The
stretch is `ν̃ = √(k/μ) / (2πc) = 26.456348 cm⁻¹`. The only error budget
between that closed form and the printed number is the central-difference
truncation at h = 1e-3 Å, which is 2.1 × 10⁻⁶ relative.

For a [fixed environment](../tutorial/ch14-vibrations.md#vibrations-against-a-fixed-environment),
use `run_partial(frame)` with `atoms.fixed` or tagged `fixed_axes`. Leave at
least one coordinate fixed and one mobile. The result keeps every mobile
mode, including zero and imaginary frequencies. It omits gas-phase
thermochemistry and leaves `last_result()` unchanged. Both `run(frame)` and
`run_partial(frame)` displace a private copy and leave the input frame unchanged.

**Masses come from atomic numbers.** The driver uses isotope-averaged
[IUPAC 2013](https://doi.org/10.1515/pac-2015-0305) weights for
**Z = 1–42, 44–60, 62–83 or 90–92**. It uses the conventional value
for an interval and the full central value otherwise. Editing `mass`
cannot select an isotope. Tc, Pm, Po through Ac and elements beyond U
lack standard weights. Unsupported numbers raise `ValueError` naming Z.
Check your force model separately for parameters for each element.

For example, model an Fe–Au dimer with a spring of stiffness 4 eV/Å².
The bond energy is \(2(r-2)^2\) eV for a separation \(r\) in Å.
Only the stretch survives projection of the five rigid motions.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
atoms.insert("x", np.array([0.0, 2.0]))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.zeros(2))
atoms.insert("atomic_number", np.array([26, 79], dtype=np.uint32))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds

driver = atv.vibration.Hessian(device="cpu")
driver.set_evaluator(atv.potentials.bond.Harmonic([2.0], [2.0]))
print(driver.run(frame).frequencies)  # [158.11393187] cm^-1
```

If you already have a Cartesian Hessian, pass it directly to
`atv.vibration.Hessian(device="cuda").run_from_cartesian(frame, hessian_ev_ang2)`
or omit `device` for the default driver. Supply a finite,
symmetric float64 NumPy array of shape (3N, 3N) in eV/Å², ordered by atom
with x, y, z together. This call needs no evaluator and leaves the force
plan unchanged. Energy and entropy fields are zero placeholders.
You can still read `cv_tot` and `cp_tot` at a positive temperature.
See the [spring example](../tutorial/ch14-vibrations.md#using-a-supplied-cartesian-hessian).

Both finite-difference calls require a force source. Without one, the
driver raises `RuntimeError`. Every pair style in `atv.potentials.pair`
needs a `NeighborList`. An electronic evaluator can run without one.

```python
h2 = molpy.Frame()
h2.meta["units_style"] = "electronic"
h2.box = molpy.Box.cube(40.0)
atoms = molpy.Block()
for axis, values in zip("xyz", ([0.0, 0.0], [0.0, 0.0], [0.0, 0.68])):
    atoms.insert(axis, np.array(values))
atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
h2["atoms"] = atoms

driver = atv.vibration.Hessian()
driver.set_evaluator(atv.semiempirical.AM1())  # no neighbor list
result = driver.run(h2)
```

Configure the driver before calling `run(frame)` or `run_partial(frame)`.
Once either call builds the force plan, every setter raises `RuntimeError`,
even if a later mask check fails. You can fix the mask and retry with the
same driver. To change the configuration, create a new `Hessian`.

**File output is opt-in.** `frequency_tsv` and `mode_xyz_prefix` default to
the empty string, which writes nothing at all — pass a path to opt in:

```python
driver = atv.vibration.Hessian(
    temperature=298.15,  # [K]
    pressure=1.01325,  # [bar] (run pressure unit) — enters the translational entropy only
    multiplicity=1,  # 2S+1; contributes R ln(M) to the entropy
    symmetry_number=2,  # rotational σ (2 for H2O, 3 for NH3, 12 for C6H6)
    frequency_tsv="freq.tsv",
    mode_xyz_prefix="anim",  # writes anim_mode0.xyz, anim_mode1.xyz, …
)
```

The TSV has one row per mode (`index`, `frequency_cm-1`, `type`). For
`run_partial(frame)`, the `#` trailer contains only `n_modes` and
`n_imaginary`. For `run(frame)`, it also includes the zero-point energy,
Gibbs terms and total entropy.

The TSV labels zero frequencies as `real`. Only **strictly positive**
frequencies produce XYZ animations. The file name `<prefix>_mode<k>.xyz`
uses the mode's index in `frequencies`. Each animation covers one sinusoidal
period in 20 frames with a 0.5 Å peak displacement.

Nothing derives `symmetry_number` for you — leaving it at 1 for a symmetric
molecule overestimates the rotational entropy by R ln σ, and so
under-estimates `g_tot`.

Both results give frequencies in cm⁻¹ and the Hessian in eV/Å².
The molecular result also reports `zpe`, `u_tot`, `h_tot`, `g_tot` and
`g_thermal` in Hartree and `s_tot`, `s_trans`, `s_rot`, `s_vib` and `s_elec`
in Hartree/K. One Hartree equals 27.211386 eV.

The electronic energy `E0` is taken as **zero**, so
`u_tot`, `h_tot` and `g_tot` are the *thermal* parts of U, H and G — add
your own electronic energy for an absolute one — and `g_tot` and
`g_thermal` therefore hold the same number. `g_thermal` is the one to
compare against another code, because it does not require the two codes to
agree on an electronic energy first.

This is *molecular* vibrational analysis — free-molecule translations and
rotations are projected out. For a crystal use `atv.vibration.Phonon` and
`PhononDispersion`. Hartree-Fock has an analytic Hessian in
`atv.scf.RHFHessian` and `atv.scf.UHFHessian`.

### Crystal phonons with plane-wave forces

Pass a configured `atv.pw.PW` to `atv.vibration.Phonon(na, nb, nc).set_evaluator`
before the first run. The driver keeps the evaluator alive. Use a periodic
frame with `atomic_number` and matching pseudopotentials. Choose the FFT grid
and electronic k mesh for the repeated cell. The lattice stays fixed. All 6N displaced
SCFs must converge. The [silicon example](../tutorial/methods/response-phonons.md#plane-wave-forces-in-python)
returns force constants in eV/Å² and all supercell Γ frequencies in cm⁻¹,
including translations.

### Crystal phonons

`atv.vibration.Phonon(na=1, nb=1, nc=1, *, acoustic_sum_rule=False)`
uses the same atomic weights as the molecular Hessian. Choose `run(frame)` for
finite displacements with an evaluator and neighbor list, or
`run_from_cartesian(frame, hessian_ev_ang2)` for supplied supercell
force constants without either component. Supply a finite symmetric
float64 matrix in eV/Å² with shape `(3*N, 3*N)` for N supercell atoms.
Order both axes by repeat indices a, b, c, unit atom, then xyz.

Set `acoustic_sum_rule=True` at construction to project out uniform
translations before mass weighting. Both calls retain all modes and
return the corrected Cartesian matrix as `result.hessian`.
`PhononDispersion.compute(result, frame)` averages equivalent cell origins
before interpolation when projection is enabled. The raw path uses only the
home cell.
See the [worked examples](../tutorial/methods/response-phonons.md#crystal-phonons-in-python).

For LO–TO splitting in a 3D insulator, start with analytic zero-field force
constants and call `path.gamma_frequencies_cm(result, unit, directions=d,
born_charges=z, dielectric=eps)` on a `PhononDispersion` instance.
Supply nonzero Cartesian directions of shape `(Q, 3)`, neutral Born tensors
in e of shape `(N, 3, 3)` in unit atom order (polarization, displacement),
and a symmetric positive definite electronic relative permittivity of
shape `(3, 3)`. All inputs must be finite. The result has shape `(Q, 3*N)`
for N unit atoms, with each row sorted in signed cm⁻¹. This uses the same
origin convention as `compute` and leaves the path unchanged. See the
[polar spring example](../tutorial/methods/response-phonons.md#directional-limits-at-gamma).

For a weighted integration mesh, call
`atv.vibration.phonon_thermodynamics(bands.frequencies_cm, bands.qfrac, weights, temperatures)`.
It returns vibrational Helmholtz energy in eV/cell and constant-volume
heat capacity in eV/(cell K), in the order of the temperatures in kelvin.
For a freely translating crystal, use the keyword `gamma_tolerance_cm`
to omit exactly three translations at each Γ. See the
[weighted spring example](../tutorial/methods/response-phonons.md#harmonic-crystal-thermodynamics).

### Crystal phonons from a supplied Hessian

Call `path.compute_from_cartesian(unit, supercell, hessian, na, nb, nc, hessian_units="eV/Angstrom^2")`
on an `atv.vibration.PhononDispersion` path. Use fully periodic frames
with `atomic_number` as for `Phonon` and a dense symmetric `float64` energy Hessian.
Order atoms by image then basis, with xyz together for each atom.
The [carbon chain example](../tutorial/methods/response-phonons.md#supplying-cartesian-force-constants)
shows the diagonal repeats, units and shortest-image convention.
The direct call returns all signed branches in cm⁻¹ without acoustic projection
or diagonalizing the full supercell matrix.

### Crystal phonons with Stillinger–Weber silicon

For a periodic metal-unit silicon frame, attach
`atv.potentials.StillingerWeber("Si")` to `Phonon.set_evaluator` and pass
`atv.neighbor.NeighborList(sw.neighbor_cutoff, 0.3)` to `set_neighbor`,
where `sw` is that evaluator. The cutoff excludes the skin. Keep the
default angular term for diamond silicon. The
[worked silicon example](../tutorial/methods/response-phonons.md#diamond-silicon-in-python)
builds the cell, computes force constants and reuses them along a reciprocal path.

## Monte Carlo: NVT, NPT and μVT

The MD driver above moves atoms by integrating Newton's equations. Monte
Carlo samples configurations by a random walk. The walk is a *Markov chain* — each configuration is
proposed from the previous one and from nothing else — and one step of it
is a **trial**: a *mover* proposes a small random change, the registered
energy sources score the changed configuration, and the proposal is either
**accepted** (kept) or **rejected** (undone). Accepting with probability
`min(1, exp(-ΔE / k_BT))` — the *Metropolis* rule for symmetric proposals, with `ΔE` the trial
energy minus the last accepted energy — is what makes the visited
configurations Boltzmann-distributed, so a plain average along the chain is
an ensemble average. Downhill trials are always accepted; uphill ones are
accepted often enough that the chain can climb out of a local minimum.

An *ensemble* is the set of macroscopic quantities held fixed, and the
acceptance rule selects it. Configure `MC(seed=...)` with
`set_nvt(temperature)`, `set_npt(temperature, pressure)`,
`set_semigrand(temperature, delta_mu)` or
`set_gcmc(temperature, mu, mass)`. The constructors `MC(temperature, seed)`,
`NptMC(temperature, pressure, seed)` and `GCMC(temperature, mu, mass, seed)`
return the same driver with the corresponding configuration.

The handle takes the same categorical setters as MD, minus everything that
only makes sense with dynamics: `set_evaluator` (plural — energy sources are
summed), `set_neighbor`, and the MC-only `set_mover` (singular). There is no
integrator, no thermostat, no `set_thermo`/`set_record`, and no explicit
`build()`. Equilibrium MC follows the selected `units_style`, with reduced
`lj` as the default. In `metal` style, temperature is in K, pressure in bar
(positive in compression), energy and chemical potential in eV, mass in
g/mol, and distance in Å. The following examples explicitly use `metal`.

```python
import atomiverse as atv
import molpy
import numpy as np

n_cells, a0 = 5, 5.26  # 500 argon atoms in a cubic cell of 26.3 Å
basis = np.array([(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)])
cells = np.stack(np.meshgrid(*[np.arange(n_cells)] * 3, indexing="ij"), axis=-1).reshape(-1, 1, 3)
xyz = ((cells + basis) * a0).reshape(-1, 3)
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(n_cells * a0)
atoms = molpy.Block()
for axis, column in zip("xyz", xyz.T):
    atoms.insert(axis, column.copy())
atoms.insert("mass", np.full(len(xyz), 39.948))
atoms.insert("atomic_number", np.full(len(xyz), 18, dtype=np.uint32))
frame["atoms"] = atoms

cutoff, skin = 8.5, 1.0  # [Å]
sim = atv.montecarlo.MC(300.0, seed=42)  # temperature [K]
sim.set_units("metal")
sim.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, cutoff))
sim.set_neighbor(atv.neighbor.NeighborList(cutoff, skin))
sim.set_mover(atv.montecarlo.TranslateMove(0.3))  # half-width [Å]

sim.run(frame, 20_000)  # equilibrate
sim.run(frame, 100_000)  # sample — SAME chain

print(sim.acceptance_ratio())  # trial acceptance diagnostic
print(sim.current_energy())  # [eV] == float(frame.meta["energy"])
```

`n_trials` counts **single trial moves**, not sweeps: each count is one
proposal and one accept/reject decision, so 500 atoms need ~500× more
trials here than they would "one attempted move per particle" sweeps.

The neighbor cutoff must be at least the pair potential's cutoff; a shorter
one raises. One rule is yours to keep, because nothing checks it:
`cutoff + skin` must stay **below half the shortest box edge**, since pair
distances are taken under the minimum-image convention — each pair is seen
only through its nearest periodic copy. The snippet above sits at 8.5 + 1.0 = 9.5 Å against
L/2 = 13.15 Å. Under `NptMC` the cell moves, so the margin has to hold at
the smallest volume the chain visits, not just at the starting cell.

After a single-box `MC.run()`, the frame holds the current positions, the box and the
last accepted energy in `frame.meta["energy"]`. Semigrand MC returns
physical forces in `fx`, `fy` and `fz`. NVT, NPT and μVT return zeroed
force columns. Existing velocities stay unchanged.

Consecutive `run()` calls **continue one Markov chain**: the tallies
accumulate and the configuration carries over, which is what makes the
`run(equilibrate); run(sample)` pattern above mean what it says. The frame
is materialized once, on the first call — edits made to the `molpy.Frame`
between calls are ignored, and a fresh chain means a fresh sampler object.

The execution plan is compiled on that same first call, so a `set_*` call
afterwards could not affect the running chain; rather than silently doing
nothing it raises `RuntimeError`. Configure the sampler completely before
the first `run()`, and start a new sampler when you want a new setup.

Statistics are sampler accessors (there are no acceptance keys on the
frame). `attempts()`, `accepts()` and `acceptance_ratio()` aggregate over
every move type; pass a *verb* — the kind of move a trial turned out to be,
one of `"displace"`, `"box"`, `"insert"`, `"delete"`, `"a_to_b"` or `"b_to_a"` — for one of them. An
unknown name raises `ValueError`. The aggregate also counts trials that
ended with no verb at all (a deletion drawn on an empty cell, a volume draw
that would take V ≤ 0; both always rejected), so `attempts()` is exactly the
number of trials run while the named verbs can sum to less.

`set_neighbor` takes the ordinary `NeighborList(cutoff, skin)` but builds it
in the MC-correct form (`every=1, delay=0, check=yes`): an accepted trial
move can cross the skin at any trial, so unlike MD the rebuild check is
never deferred.

### Whole-molecule moves

Use `atv.montecarlo.RigidTranslateMove(delta)` for a common shift with each
component uniform in `[-delta, delta]` in run length units. Use
`atv.montecarlo.RigidRotateMove(max_angle)` for a turn around the mass center.
Supply finite positive `atoms.mass` on all bonded sites. The angular limit
is in radians and must lie in $(0,\pi]$. The displacement limit must be
finite and positive.

Each trial selects one connected component of the Frame's bonds uniformly,
regardless of its size. Supply at least one bond and distinct atom tags.
Isolated atoms remain stationary. Branches and rings are allowed when
minimum-image bonds unfold consistently. The initial image flags need
only describe each atom's own trajectory. Crossing a face advances that
atom's image. A trial whose wrapped bonds would unfold differently is
rejected before moving any site and counts only in the aggregate tally.
A valid trial counts as `"displace"`, even if rejected by Metropolis.

Use a [fixed-weight selector](../tutorial/sampling.md#translating-and-rotating-a-molecule)
to sample both translation and orientation. These moves preserve the
current internal geometry. Other moves in a mixture may change it.
Give each live chain its own rigid mover, including movers inside a selector.
The mover caches the chain's bonded components between calls to `run`.
You can reuse it once the chain has been destroyed.

### Mixed ensembles: one move per trial

A trial is one proposal, so a mixed ensemble goes through a `MoveSelector`
— it draws exactly one child per trial with the given relative weights.
Registering two movers side by side would fire both every trial, which is
not a Monte Carlo trial at all.

```python
# NPT-MC: displacements + isotropic volume moves, 50/50.
npt = atv.montecarlo.NptMC(180.0, pressure=80.1088, seed=1337)  # P [bar]
npt.set_units("metal")
npt.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 6.8))
npt.set_neighbor(atv.neighbor.NeighborList(6.8, 1.0))
npt.set_mover(
    atv.montecarlo.MoveSelector()
    .add(atv.montecarlo.TranslateMove(1.0), 0.5)
    .add(atv.montecarlo.VolumeMove(400.0), 0.5)  # ΔV half-width [Å³]
)
npt.run(frame, 200_000)
print(npt.current_volume(), frame.box.volume())  # [Å³], the same cell
print(npt.acceptance_ratio("box"))  # volume moves alone
```

Repeated calls to `npt.run(frame, n)` advance the same chain and accumulate
acceptance counts. Read `frame.box.volume()` after each call to sample the
accepted cell. Discard the first
trials as equilibration before you average.

```python
# μVT (GCMC): displacements + insertion/deletion of one species.
gcmc = atv.montecarlo.GCMC(180.0, mu=-0.177, mass=39.948, seed=97)  # μ [eV], m [g/mol]
gcmc.set_units("metal")
gcmc.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 8.5))
gcmc.set_neighbor(atv.neighbor.NeighborList(8.5, 1.0))
gcmc.set_mover(
    atv.montecarlo.MoveSelector()
    .add(atv.montecarlo.TranslateMove(1.36), 0.5)
    .add(atv.montecarlo.InsertDeleteMove(1, 18, 39.948), 0.5)  # type 1, Z = 18 (Ar), m [g/mol]
)

gcmc.run(frame, 50_000)  # equilibrate
population = []
for _ in range(1000):
    gcmc.run(frame, 10)  # decorrelate
    population.append(gcmc.n_atoms())
print(sum(population) / len(population))  # ⟨N⟩
```

**What μ means here.** `mu` is the *total* chemical potential — the
ideal-gas part included, not the excess part alone. It reaches the
acceptance rule only through the *activity* z = e^{βμ}/Λ³ [1/Å³], where
β = 1/k_BT and Λ = h/√(2πmk_BT) [Å] is the thermal de Broglie wavelength,
the quantum length scale of a free particle of mass m at temperature T. For
an ideal gas z *is* the number density, so μ = k_BT·ln(zΛ³) turns a target
density into the number you pass. The −0.177 eV above is exactly that:
zσ³ = 0.05 for argon (m = 39.948 amu, σ = 3.4 Å) at T = 180 K. This is the
convention of Frenkel & Smit eq. 5.6.9.

By default `InsertDeleteMove` requires one neutral, unbonded species.
Set `allow_hosts=True` to exchange a single guest species in an unbonded
mixture. Guests must match every identity column present (`type_id`,
`atomic_number`, or both), have zero charge and share the reservoir mass.
At least one identity column is required. All interactions contribute to
the trial energy. Use this mover alone to keep hosts fixed in space.

For example, exchange type 2 with a reservoir at activity 0.16 in reduced
units. Here the guest mass, temperature and Planck constant are one.

```python
import math

import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box(molpy.core.Cell.matrix((8 * np.eye(3)).tolist()))
atoms = molpy.Block()
atoms.insert("type_id", np.array([1], dtype=np.uint32))
atoms.insert("mass", np.array([4.0]))
atoms.insert("tag", np.array([91], dtype=np.int32))
for axis in "xyz":
    atoms.insert(axis, np.array([3.0]))
frame["atoms"] = atoms

pair = atv.potentials.pair
rows = [pair.LJTypeCoeff(1, 1, 1, 1.1), pair.LJTypeCoeff(2, 2, 0.25, 0.9)]
mu = math.log(0.16 / (2 * math.pi) ** 1.5)
chain = atv.montecarlo.GCMC(1, mu, 1, seed=29, units="lj")
chain.set_evaluator(pair.LJCut(rows, 2.5, energy_shift=True))
chain.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
chain.set_mover(atv.montecarlo.InsertDeleteMove(2, 2, 1, allow_hosts=True))
chain.run(frame, 100)
print(np.count_nonzero(np.asarray(frame["atoms"]["type_id"]) == 2))
```

For `n` guests before the proposal, the insertion and deletion ratios
are `z V exp(−β ΔU)/(n+1)` and `n exp(−β ΔU)/(z V)`. Both directions
are equally likely. A deletion with no guests is rejected and counted
only in the aggregate `attempts()`. Include these trials when sampling.
`n_atoms()` includes hosts. Look up atoms by tag after each call because
a deletion can move the last row. Insertions always use fresh tags, even
when the first deletion removes the largest tag in the starting frame.
The chain rebuilds the atoms block after a population change or accepted
deletion, even if the final size is unchanged. The read-only
`mover.allow_hosts` property reports whether the mover permits hosts.

The rebuilt block carries positions (`x`, `y`, `z`), velocities (`vx`, `vy`, `vz`),
forces (`fx`, `fy`, `fz`), image counters (`ix`, `iy`, `iz`), `tag`, `charge`, `mass`
and whichever of `type_id` and `atomic_number` you supplied. Supply the guest
mass in run units. The rebuilt block uses the frame's original units and
reduced reference, including for host and guest masses. If you omit
`tag`, the rebuilt block identifies survivors by their original zero-based
row numbers. Missing image counters start at zero. New guests get a fresh
tag, the configured mass and identity, and zero velocity, charge and image
counters. Every GCMC call clears all three force components, including forces
from an earlier evaluation. Run `atv.Evaluate` on the result for physical forces.

Remove any extra atom columns before calling `run()`. New guests have no
defined values for annotations such as `group_mask`, `pw_species` or string
labels. If the mover includes `InsertDeleteMove`, even inside a `MoveSelector`,
each call checks for extra columns and raises `ValueError` before advancing
the chain or modifying the frame.

### Gibbs transfers

Use `atv.montecarlo.Gibbs(temperature, seed, units="lj")` for two periodic
boxes at a common temperature. By default the chain transfers particles
at fixed volumes. Supply both keyword arguments `dv_max` and
`volume_probability` to exchange volume at fixed total volume.
For example, `atv.montecarlo.Gibbs(1.0, 19, units="lj", dv_max=400.0, volume_probability=0.5)`
chooses either move with equal probability. Use a finite positive half-width
in run length cubed and a probability in (0, 1]. A probability of 1
keeps each particle count fixed.

Register a separate
`set_neighbor(i, list)` and `set_evaluator(i, pair)` for each box index 0
and 1, even when one is empty. Each list must cover its `LJCut` cutoff.
Use one rank and the same unit style and reduced reference for both Frames.
Configuration freezes at the first run.

Pass two distinct Frames with only an `atoms` block. Supply floating
`x`, `y`, `z` and positive `mass`, and globally unique int32 `tag` columns,
even at zero rows. The largest tag must leave room for the next tag in
the native `TagInt` type, even on a zero-trial call. With 32-bit native
tags (`ATV_ID_SIZE=smallbig`), the largest allowed tag is 2,147,483,646.
With 64-bit native tags (`bigbig`, the CMake default), all int32 tags fit.

Use matching identity columns (`type_id` and/or
`atomic_number`) and the same optional charge, velocity and image fields.
Absent optional fields stay absent. When supplied, image counters reset
to zero for the transferred particle. Volume exchange scales both cell matrices and
positions isotropically and leaves particle attributes and image counters
unchanged. Bonds and additional annotations are unsupported.

`a, b = chain.run(a, b, n_trials)` returns two new Frames with energies and
forces and leaves both inputs unchanged. Pass the returned pair to the same chain to
continue its seeded stream. Zero trials score both boxes without a draw.
Read cumulative `attempts` and `accepts` across both move types. Before the
first attempt `last` is `None`. Afterwards this dictionary reports
`delta_energy`, the unclipped `log_ratio` and `accepted`. A transfer sets
`donor`, `tag` and `position`. A volume attempt sets `delta_volume`, the
signed proposal for box 0, even on rejection. Unused entries are `None`.
An empty donor or invalid volume counts as a rejection without scoring
a trial, so both energy-related entries remain `None`. See the [six-particle example](../tutorial/sampling.md#transfer-particles-between-two-boxes).

### Semigrand transmutation

To sample composition at fixed N, V and T, use
`mc.set_semigrand(temperature, delta_mu)` with
`mc.set_mover(atv.montecarlo.TransmutationMove(type_a, type_b))`.
Supply the temperature and chemical potential difference μ_B − μ_A in run units. Both must be finite.
Positive `delta_mu` favours B. Zero still enables flips. The mover's read-only
`type_a` and `type_b` properties give the IDs in that order. See the
[periodic three-site example](../tutorial/sampling.md#sample-a-binary-composition-at-fixed-volume).

Use a complete, unbonded frame with distinct nonnegative A and B IDs, equal
positive finite masses on eligible sites and at least one A or B in
`atoms.type_id`. Either label may initially be absent. Register the mover
directly, without a `MoveSelector`. Supply a `NeighborList` and `LJCut`
without tail corrections, which assume fixed populations. A per-type
table must cover both IDs. Other labels remain spectators.

Each trial changes only one force-field label. The elemental identity
`atomic_number`, mass, charge and velocities stay fixed. Read the final
labels from `frame["atoms"]["type_id"]`. Both `current_energy()` and the
frame report physical energy without chemical work. A rejection restores
the old label and recomputes its forces. Count both outcomes with
`attempts("a_to_b")` and `attempts("b_to_a")`, and use the same direction
names with `accepts()` and `acceptance_ratio()`.

### Kinetic Monte Carlo

Construct `KMC` and attach an event component and a
solver. `StateTransitions` takes
`(source, destination, rate)` tuples with rates in ps⁻¹.

The default is `device="cpu"`. An unavailable device raises `ValueError`.
This example uses one spectator atom and stores the discrete state in Frame metadata.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
for axis in "xyz":
    atoms.insert(axis, np.zeros(1))
frame["atoms"] = atoms
frame.meta["units_style"] = "lj"
frame.meta["kmc_state"] = 0
kmc = atv.montecarlo.KMC(seed=17, device="cpu")
kmc.set_event(atv.montecarlo.StateTransitions([(0, 1, 2.0), (1, 2, 3.0)]))
kmc.set_selector(atv.montecarlo.LinearEventSelector())
events = kmc.run(frame, n_events=100)  # 2 events, then state 2 is absorbing
print(events, frame.meta["kmc_state"], frame.meta["kmc_time_ps"])  # time in ps
```

C++ models can implement `cpu::mc::Event` to enumerate rates from the
current `Frame` and apply the selected event. `KMC` advances the clock
and calls the end-of-step observers after successful events. The latest event
ID and waiting time are in `kmc_event_id` and `kmc_waiting_time_ps`. The
waiting time belongs to the pre-event state. A custom `Event` can report
`kmc_displacement`, an unwrapped vector in Frame length units, with
`kmc_has_displacement` set to true. Observe every event to retain the full
history. Rates stay in ps⁻¹ across Frame unit styles.

Keep the same driver and Frame to resume the random stream and clock.
Event IDs are zero-based row numbers in the original edge list, including
disabled rows with zero rate. An absorbing state consumes no random draws.
Use `states=[...]` on `StateTransitions` to declare labels absent from the edges.

For CUDA, pass `device="cuda"` to the same constructor. Only fixed
`StateTransitions` with `LinearEventSelector` are supported. CUDA uses a
prefix search and Philox, so seeded paths differ from CPU paths. The clock
and rates use double precision in every mode. Kinetic runs have no trial
acceptance ratio. Custom events and end-of-step observers require CPU.

For example, after the example above, restart the chain and collect
`(event_id, destination, waiting_time_ps, time_ps)` for every executed event.

```python
frame.meta["kmc_state"] = 0
frame.meta["kmc_time_ps"] = 0.0
gpu = atv.montecarlo.KMC(seed=17, device="cuda")
gpu.set_event(atv.montecarlo.StateTransitions([(0, 1, 2.0), (1, 2, 3.0)]))
gpu.set_selector(atv.montecarlo.LinearEventSelector())
print(gpu.run_history(frame, n_events=100))
```

For throughput use `gpu.run_ensemble(frames, n_events=100)` on a fresh
configured CUDA driver with a list of distinct Frames. It returns one count
per Frame. Keep the same size and order on later calls because each lane
owns its random stream. A single trajectory is sequential. History storage
scales with the requested event count and is available for one chain only.

Monte Carlo is single-rank by design — no MC task exists in the MPI
launcher protocol — so `run()` raises `RuntimeError` under
`atomiverse-launcher` instead of silently sampling one independent chain
per rank.

## Key concepts

### molpy.Frame in, molpy.Frame out

The frame must carry an `atoms` block with `x, y, z` columns (`mass`
required for MD) and the identity columns its methods read — two columns,
one meaning each:

- `atomic_number` [uint] — the chemical species Z (0 = no element). Read by
  every element lookup: SCF / DFT / semiempirical methods, D3, AM1-BCC,
  vibrational masses, element symbols in `XYZ` output.
- `type_id` [uint] — the force-field type index, the same convention the
  `bonds` / `angles` blocks use. Read by every per-type table: typed
  `atv.potentials.pair.LJCut` (`LJTypeCoeff`), `potentials.pair.LJCutCoulLong`, `potentials.pair.Born`, the DPD
  `a_matrix`, MC insertion.

A coarse-grained model carries `type_id` only; a QM geometry `atomic_number`
only; QM/MM both. A method whose column is missing raises with the how-to —
no type is ever derived from Z or the other way round. The string `type`
column is a force-field label Atomiverse does not read, and `element`
symbols are converted to `atomic_number` only explicitly (molpy
`Element.fill_atomic_numbers`). After
`run()` the frame holds updated `x/y/z`, `vx/vy/vz`, and `fx/fy/fz`. Global
results are exact-dtype typed metadata in `frame.meta`, read back as plain
Python values: `energy`, `kinetic`, and `conserved` are `float` (`f64` on
the wire); `stress` and `stress_kinetic` are 6-element sequences (`f64x6`).
There is no synthetic `scalars` or `stress` block. Missing required fields
fail loud with a `RuntimeError` naming the field.

### MD driver

Components register through **categorical setters**, mirroring the C++
`cpu::md::MD` / `Driver` API (same shape as `examples/cpp/08_md_lj.cpp`):

- `sim.set_integrator(atv.md.integrator.VelocityVerlet(dt))`
- `sim.set_integrator(atv.md.integrator.NVELimit(dt, xmax))` for initial relaxation
- `sim.set_thermostat(atv.md.thermostat.NoseHoover(T, tau_T, dt))`
- `sim.set_barostat(atv.md.barostat.BerendsenBarostat(P, tau_P, dt))` — rides alongside the
  integrator (see *Constant pressure: NPT* below)
- `sim.set_observer(atv.md.InitVelocity(T, seed))` — draws once when a trajectory
  starts; a seed gives the same velocities on the CPU and on CUDA (the draw
  follows the atom tags, not the row order)
- `sim.set_neighbor(atv.neighbor.NeighborList(cutoff, skin=None))`
- `sim.set_evaluator(atv.potentials.pair.LJCut / atv.potentials.bond.Harmonic / …)` — plural energy sources
- `sim.set_thermo(N)` — LAMMPS-style print cadence
- `sim.set_record(atv.recorder.XYZ(path, freq))` — trajectory output (LAMMPS `dump`):
  one XYZ frame every `freq` steps, element symbols taken from the frame's
  per-atom `atomic_number` column; CPU only
- `sim.set_record(atv.recorder.MrecRecorder(path, every))` — molrec (`*.mrec`)
  trajectory on CPU **and** CUDA (see *Trajectories: MrecRecorder* below)

For local MD, choose thermo columns before the first run. Cadence
alone selects the default columns. Include `press` to request the virial
on reporting steps. For example, with KSPACE enabled, use the same Ewald
splitting parameter for both halves of the electrostatic interaction.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("mass", np.ones(2))
atoms.insert("charge", np.array([1.0, -1.0]))
atoms.insert("x", np.array([4.0, 6.0]))
for axis in "yz":
    atoms.insert(axis, np.full(2, 5.0))
for axis in "xyz":
    atoms.insert("v" + axis, np.zeros(2))
frame["atoms"] = atoms

sim = atv.md.MD(device="cpu", units="metal", dt=0.001)  # or "cuda"
mesh, estimate = atv.longrange.KSpacePPPM.from_accuracy(
    frame, cutoff=3.4, absolute_force=1e-4, order=5, units="metal", return_estimate=True
)
print(estimate)  # Estimated RMS force error in eV/Å
sim.set_neighbor(atv.neighbor.NeighborList(3.4, 0.3))
sim.set_evaluator(atv.longrange.CoulLong(mesh.alpha, 3.4))
sim.set_evaluator(mesh)
sim.set_thermo(1, keywords=["pe", "press"])
sim.run(frame, 0)
print(frame.meta["stress"])  # Six configurational virial components
```

For 3D periodic point charges, supply one positive finite RMS force target.
`absolute_force` uses the run's force unit (eV/Å in metal, kcal/mol/Å in
real) and can exceed one. For a fraction of the force between two elementary
charges one ångström apart in vacuum, use
`atv.longrange.KSpacePPPM.from_accuracy(frame, 1e-4, 3.4, order=5, units="metal")`.
Relative accuracy is at most one. Both forms require the real-space cutoff
in run length units. The selector converts the frame's cell and charges to
the run units without changing the input frame.

A very loose absolute target can leave the automatic split without a
positive finite initial `alpha`. In that case the call raises `ValueError`.
Supplying a fixed positive `alpha` bypasses this initial estimate.
By default the call returns the reciprocal evaluator alone.

The optional estimate describes the selection frame. Rounding the mesh or
fixing `alpha` or `mesh` can put it above or below the target. The selected
counts stay fixed if the box changes.

An empty list selects the defaults. The MPI launcher does not carry custom
columns.

**Staggered PPPM**

Use two interlaced grids to reduce the dependence of the force on where
the ions sit within a mesh cell. This example evaluates a pair of unit
charges in a periodic orthorhombic box.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.from_lengths_tilts([32, 36, 40], [0, 0, 0])
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("mass", np.ones(2))
atoms.insert("charge", np.array([1.0, -1.0]))
for axis, values in zip("xyz", ([4.0, 8.0], [6.0, 9.0], [8.0, 10.0])):
    atoms.insert(axis, np.array(values))
frame["atoms"] = atoms

mesh = atv.longrange.KSpacePPPM(0.32, order=5, mesh=(16, 18, 20), staggered=True)
ev = atv.Evaluate(device="cpu", units="metal")
ev.set_neighbor(atv.neighbor.NeighborList(10.0, 1.0))
ev.set_evaluator(atv.longrange.CoulLong(mesh.alpha, 10.0))
ev.set_evaluator(mesh)
ev.run(frame)
print(frame.meta["energy"], frame.meta["stress"], frame["atoms"]["fx"])
```

In `metal` units the energy and six configurational virials
(xx, yy, zz, xy, xz, yz) are in eV and forces are in eV/Å.
Use local point charges, three periodic axes and order 3 through 7.
Choose the splitting parameter $\alpha$ (Å⁻¹) and either a fixed mesh
or a target `grid_spacing` (Å). Grid sizes round up to products of
2, 3 and 5 with at least order + 1 points per axis. The spacing option
tracks changes in the cell. The MPI task wire and `from_accuracy`
support ordinary PPPM only.

For order $p$, let $S(\theta)$ sum $\mathrm{sinc}^{2p}(\theta+\pi n)$
over integer aliases $n$, with $\theta=\pi h/K$ and
$\mathrm{sinc}(x)=\sin(x)/x$. Weighting each alias by $(-1)^n$ gives
$T=2\cos^{2p}(\theta/2)S(\theta/2)-S(\theta)$. The diagonal half-step
cancels cross terms of odd relative parity. Multiply the ordinary ik
influence by $2/[1+\prod_d(T_d/S_d)^2]$ to obtain $G$.
The mesh energy is $C\sum_{t,\mathbf{k}}G|\rho_t|^2/(4V)$, where $C$
is the Coulomb constant, $V$ the volume and $\rho_t$ the charge transform
on each grid. Gather the ik field on its own grid and average the forces
and virials. Count real-space, self and background energies once. For a
charged cell the staggered global virial omits the uniform background,
so it excludes that part of the energy's volume derivative.
See Neelov and Holm, *J. Chem. Phys.* **132**, 234103 (2010).

For a system with many neutral sites, pass `charge_threshold=0.0` to
`KSpacePPPM` to build stencils only for nonzero charges. The default
`None` builds a stencil for every atom. A finite threshold is in the
run's charge units. Each evaluation selects sites with
`abs(q) > abs(charge_threshold)`, so charges of either sign exactly at
the threshold are excluded. Changing charges on the Frame takes effect at
the next evaluation, even if the neighbor list stays the same.

Only selected sites deposit charge and receive mesh forces. A threshold
that omits nonzero charges introduces an approximation. The real-space
`CoulLong` pairs, self energy and uniform background still use every
charge, so an empty selection can have nonzero energy. The same keyword
works with `KSpacePPPM.from_accuracy`. Its mesh estimate uses all charges
and does not bound the extra error from omitting sites. The MD task carries
the threshold along with the mesh.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(16.0)
atoms = molpy.Block()
atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
atoms.insert("type_id", np.zeros(4, dtype=np.uint64))
atoms.insert("mass", np.ones(4))
atoms.insert("charge", np.array([0.75, 0.0, -0.75, 0.0]))
atoms.insert("x", np.array([2.0, 3.0, 5.0, 6.0]))
for axis in "yz":
    atoms.insert(axis, np.full(4, 4.0))
frame["atoms"] = atoms

driver = atv.Evaluate(device="cpu", units="lj")
driver.set_neighbor(atv.neighbor.NeighborList(3.5, 0.3))
driver.set_evaluator(atv.longrange.CoulLong(0.9, 3.5))
mesh = atv.longrange.KSpacePPPM(0.9, mesh=(24, 24, 24), order=5, charge_threshold=0.0)
driver.set_evaluator(mesh)
driver.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"])
```

To relax a crowded starting configuration, use `NVELimit` in the integrator
slot. Supply a positive finite timestep and maximum distance in the run’s
units. After each half-kick, any speed above `xmax / dt` is reduced to that
limit while preserving direction. Massless sites skip both kicks and drift.
**Clipping changes kinetic energy**, so start a fresh `MD` with
`VelocityVerlet` for energy-conserving production. The MPI launcher cannot
carry `NVELimit`.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(10.0)
atoms = molpy.Block()
atoms.insert("x", np.array([4.0, 5.0]))
atoms.insert("y", np.full(2, 5.0))
atoms.insert("z", np.full(2, 5.0))
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.ones(2, dtype=np.uint32))
frame["atoms"] = atoms

sim = atv.md.MD(device="cpu", units="lj")
sim.set_integrator(atv.md.integrator.NVELimit(dt=0.01, xmax=0.002))
sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
sim.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
sim.run(frame, 7)
sim.run(frame, 13)  # Continue on the same unedited frame.
print(frame["atoms"]["x"])
```

Use `sim.on(phase).add(component, order=...)` to choose a phase and execution
order. The default order is 0 for `atv.potentials.pair.LJCut`, `NeighborList`, `atv.potentials.bond.Harmonic`,
`potentials.angle.Harmonic`, `potentials.dihedral.MultiHarmonic` and `Thermo`.

For a uniform field, `sim.on("post_force").add(atv.md.FixEfield(Ex, Ey, Ez))`
defaults to order 100, before virtual sites redistribute forces to their
parents at order 110. Explicitly registering `FixEfield` at any other phase
raises `ValueError`. To apply the field during the `force` phase, use
`sim.set_evaluator(atv.md.FixEfield(Ex, Ey, Ez))` instead.

For local CUDA MD, the explicit phase API accepts only this
`post_force` field binding. Use `sim.set_observer` for a
`VirtualSites(device=device)` table and each fixed `FixWallLJ93` or
`FixWallLJ126` face. Match their `device` to the driver (default `"cpu"`).
The driver copies one table and keeps the walls alive so you can read
`wall.last_reaction` after each run. The default order transfers the
combined load before SHAKE or RATTLE, even at zero steps. See the
[water example](../tutorial/methods/md-constraints.md#apply-a-field-and-a-wall-to-a-massless-site).

Unsupported components passed to `sim.on(phase).add(...)` raise `TypeError`.

The `set_evaluator` slot is plural, so a force field is several calls. Install a
`NeighborList` covering the largest cutoff for `atv.potentials.pair.LJCut`, `potentials.pair.MieCut`, `potentials.pair.Table`
and the real-space electrostatic styles. A bonded style reads the matching topology
block of the frame (`bonds`, `angles`, `dihedrals`, `impropers`) and indexes
its parameters by that block's `type_id`.

Every pair style is truncated at a cutoff `r_c` [Å] — pairs farther apart are
skipped — and `r_c` is an explicit argument everywhere except for `potentials.pair.WCA` (derived
from `sigma`) and `potentials.pair.Table` (defaults to the last radius). "**Shifted at the cutoff**" in the table below means the
style subtracts the constant `U(r_c)` from every pair energy it does count, so
the energy reaches zero *continuously* at `r_c` rather than jumping there. A
constant has zero derivative, so this leaves the force untouched — the force
still steps at `r_c`, which over a long run is a slow source of energy drift.
Several styles also bring the force to zero. WCA cuts at the Lennard-Jones
minimum, DPD's weight `1 − r/r_c` vanishes at the cutoff, and
`potentials.pair.Buffered147` applies a smooth switch.

The table names a component by its class. Integrators are in
`atv.md.integrator`, thermostats in `atv.md.thermostat`, barostats in
`atv.md.barostat`, recorders in `atv.recorder`, and `pair.X`, `bond.X`,
`angle.X`, `dihedral.X` and `improper.X` in `atv.potentials`. Units in
brackets are those of `metal`; every parameter uses the units of the run.

| Setter | Component | Description |
|--------|-----------|-------------|
| `set_integrator` | `VelocityVerlet(dt)` | Symplectic integrator |
| `set_integrator` | `NVELimit(dt, xmax)` | Limit each atom’s displacement during relaxation |
| `set_integrator` | `NoseHooverNH(T, tau_T, P, tau_P, dt, drag=0, mtchain=3, mpchain=3, couple_axis=(True,True,True), T_stop=None)` | MTK NPT, [NPH](#isotropic-nph) with `tau_T=0`, or NVT with `tau_P=0` |
| `set_integrator` | `RigidNVT(temperature, tau, dt, tchain=10, titer=1, order=3)` | [Rigid bodies](#rigid-bodies-at-constant-temperature) with separate translation and rotation baths |
| `set_integrator` | `ParrinelloRahmanNPT(T, P, tau_T, tau_P, dt)` | Full-cell MTK NPT — cell tilts evolve; replaces the plain integrator (note the argument order) |
| `set_observer` | `md.InitVelocity(T, seed)` | Maxwell-Boltzmann init |
| `set_observer` | `md.ConstPotBO(eta)` | Call `bo.set_field(Ex, Ey, Ez)` [V/Å] before attachment for the [finite-field charge response](../tutorial/methods/md-electric-fields.md#neutral-electrode-python). Add `md.FixEfield(*E)` once via `set_evaluator` for the applied forces. Use `bo.set_thomas_fermi` with a common site density or per-row volumes for [finite screening](../tutorial/methods/md-thomas-fermi.md#python-screening). |
| `set_observer` | `md.ConstPotBO(eta, alpha, cutoff, accuracy)` | For an [open-z slab](../tutorial/methods/md-constant-potential.md#open-z-ewald-cell), choose `bo.set_solver("cg")` before attachment to solve in the neutral subspace, or keep the default `"cholesky"`. Set CG limits with `bo.set_convergence(tol)` and `bo.set_max_iter(max_iter)`. Enable [ASPC](../tutorial/methods/md-constant-potential.md#electrode-charge-predictor) with `bo.set_predictor(2)` for a warm start from step four. Read `bo.last_iters`, `bo.last_used_predictor` and `bo.last_slab_guess` (e, ascending tags, empty on a cold solve). A new Frame, external edits or changing order clears slab history. Call `bo.set_thomas_fermi(l_tf=0.5, site_density=1/16)` for a length in Å and density in Å⁻³. Alternatively supply `site_volume` in Å³ in the row order of the next run. Zero length disables screening. |
| `set_observer` | `md.ConstPotBO(eta, alpha, cutoff, accuracy)` | For a [normal field in an open-z cell](../tutorial/methods/md-constant-potential.md#normal-electric-field), call `bo.set_field(0, 0, Ez)` before attachment. Register one matching `md.FixEfield` for applied work and forces. |
| `set_observer` | `md.PotentialProfile(n_bins, z_min, z_max)` | [Planar charge density, field and potential](../tutorial/methods/md-electrode-observables.md#potential-profile-observer) from explicit charges on either local device. The last registered window writes its edge drop to `frame.meta["potential_drop"]` |
| `set_observer` | `md.SpeciesDensityProfile(species_types, n_bins, z_min, z_max)` | [Planar number density](../tutorial/methods/md-electrode-observables.md#species-density-profile) by force-field type, with in-window counts and a mean over steps |
| `set_thermostat` | `NoseHoover(T, tau_T, dt)` | NVT thermostat |
| `set_thermostat` | `Berendsen(T_start, tau, dt, T_stop=None)` | [Weak coupling](#berendsen-temperature-control) of all velocities after each step. |
| `set_thermostat` | `TempRescale(every, T_start, T_stop, window, fraction)` | [Periodic temperature rescaling](#periodic-temperature-rescaling) of all velocities after constraints. |
| `set_thermostat` | `Langevin(T_start, T_stop, damp, dt, seed)` | On CPU and CUDA, the integrator’s published timestep sets the random force amplitude (full `VelocityVerlet` step or outer rRESPA step). `dt` applies only if no timestep is published. |
| `set_thermostat` | `CSVR(T, tau, dt, seed, types=[], bias="none")` | Bussi velocity rescale (`fix temp/csvr`), CPU and CUDA; `types` = thermostatted force-field types (empty: all), `bias="com"` = `compute temp/com`; plural (one per group) |
| `set_barostat` | `BerendsenBarostat(P, tau_P, dt, bulk_modulus=10.0)` | Berendsen isotropic barostat (`fix press/berendsen iso`) — installed *alongside* `VelocityVerlet` + a thermostat |
| `set_neighbor` | `neighbor.NeighborList(cutoff, skin=None)` | Cell-list pair builder |
| `set_evaluator` | `pair.LJCut(ε, σ, cutoff, s12=1, s13=1, s14=1, energy_shift=True)` or `pair.LJCut([LJTypeCoeff(type_i, type_j, ε, σ, cutoff=None), …], cutoff, s12=1, s13=1, s14=1, energy_shift=True)` | Lennard-Jones 12-6, single-type or per-type table |
| `set_evaluator` | `pair.CoulDSF(alpha, cutoff, s12=1, s13=1, s14=1, coulomb=None)` | Damped shifted force Coulomb with self energy and per-atom charges |
| `set_evaluator` | `pair.CoulWolf(alpha, cutoff, s12=1, s13=1, s14=1, coulomb=None)` | Wolf Coulomb with self energy and per-atom charges |
| `set_evaluator` | `pair.CoulSlaterCut(decay_length, cutoff, s12=1, s13=1, s14=1, coulomb=None)` | Slater charges with a common decay length and cutoff, without self energy |
| `set_evaluator` | `pair.CoulCut(cutoff, s12=1, s13=1, s14=1, coulomb=None)` | Truncated Coulomb — complete on its own; needs a per-atom `charge` column [e] |
| `set_evaluator` | `longrange.CoulLong(alpha, cutoff, s12=1, s13=1, s14=1)` | Ewald/PME **real-space** half; `alpha` [1/Å] must match its reciprocal partner |
| `set_evaluator` | `longrange.KSpacePME(alpha, grid_spacing=1.0, order=6)` | Ewald/PME **reciprocal-space** half; only on `ATV_BUILD_KSPACE=ON` wheels |
| `set_evaluator` | `pair.ZBL(inner, outer)` | [Screened nuclear repulsion](#zbl-nuclear-repulsion) from atomic numbers |
| `set_evaluator` | `pair.Gauss(amplitude, B, cutoff)` | [Short-range Gaussian wells](#short-range-gaussian-wells) with signed amplitudes and optional type mixing |
| `set_evaluator` | `pair.LJPirani(alpha, beta, gamma, rm, epsilon, cutoff)` | [Improved Lennard-Jones potential](#pirani-pairs) with a variable exponent |
| `set_evaluator` | `pair.Buffered147(coeffs, cutoff, *, bond_bound, taper=None, special=(0, 0, 1, 1), overrides={})` | [Buffered 14-7 pairs](#buffered-14-7-pairs) on reduced sites |
| `set_evaluator` | `pair.MieCut(epsilon, sigma, n, m, cutoff)` | [Normalized Mie potential](#mie-pairs) with optional energy shift and per-type mixing |
| `set_evaluator` | `pair.Colloid(coeffs, cutoff, shift=False, special=(1, 1, 1))` | [Integrated colloid interactions](#integrated-colloid-interactions) between spheres and points |
| `set_evaluator` | `pair.UhlenbeckFord(epsilon, sigma, cutoff)` | [Repulsive reference fluid](#uhlenbeckford-reference-fluid) with geometric mixing and optional energy shift |
| `set_evaluator` | `pair.Table(radii, energy, force, length)` | [Linear or cubic pair tables](#pair-tables) with independent energy and radial force columns |
| `set_evaluator` | `pair.ThreeBodyTable(mapping, tables)` | [Tabulated triplets](#tabulated-three-body-interactions) with independent forces and energies |
| `set_evaluator` | `pair.Morse(D, alpha, r0, cutoff)` | Morse well `D(1−e^{−α(r−r₀)})²`, shifted at the cutoff. `D` [eV], `alpha` [1/Å], `r0` [Å], `cutoff` [Å] |
| `set_evaluator` | `pair.MorseSmoothLinear(D, alpha, r0, cutoff)` | [Force-shifted Morse pairs](#force-shifted-morse-pairs) with optional type-specific cutoffs |
| `set_evaluator` | `pair.Buck(A, rho, C, cutoff)` | Buckingham `A e^{−r/ρ} − C/r⁶`, shifted at the cutoff. `A` [eV], `rho` [Å], `C` [eV·Å⁶], `cutoff` [Å] |
| `set_evaluator` | `pair.BornGauss(A0, alpha, A1, beta, r0, cutoff)` | [Born repulsion and a Gaussian well](#born-repulsion-and-a-gaussian-well) with optional energy shift |
| `set_evaluator` | `pair.Born(type_i, type_j, A, rho, sigma, C, D, cutoff)` | Born-Mayer-Huggins / Fumi-Tosi table, one entry per row across the parallel sequences; type keys are **force-field types** (the frame's `type_id`), unlisted pairs do not interact. `A` [eV], `rho` [Å], `sigma` [Å], `C` [eV·Å⁶], `D` [eV·Å⁸], `cutoff` [Å] |
| `set_evaluator` | `pair.Yukawa(A, kappa, cutoff)` | Screened Coulomb `A e^{−κr}/r` — reads no `charge` column; `A` [eV·Å] is the whole strength. `kappa` [1/Å], `cutoff` [Å] |
| `set_evaluator` | `pair.WCA(epsilon, sigma)` | Purely repulsive LJ, cut and shifted at `2^(1/6)·σ` — the cutoff is **derived**, not an argument. `epsilon` [eV], `sigma` [Å] |
| `set_evaluator` | `pair.Dpd(a, gamma, temperature, cutoff, dt, seed=1)` | Groot-Warren DPD supplies a pairwise thermostat for `gamma > 0`. Set `gamma=0` to disable drag and noise. Stress carries the conservative virial only and the random force is redrawn every step. `a` [eV/Å] (a force), `gamma` [eV·ps/Å²], `temperature` [K], `cutoff` [Å], `dt` [ps] and must equal the integrator's |
| `set_evaluator` | `bond.Harmonic(K, r0)` | Bond stretching `K(r − r₀)²`. `K` [eV/Å²], `r0` [Å], per bond type |
| `set_evaluator` | `bond.HarmonicShift(Umin, r0, rc, truncate=False)` | Shift the parabola to zero at `rc` and optionally deactivate bonds beyond it. |
| `set_evaluator` | `bond.Gaussian(rows)` | Bond free energy from a fitted mixture of Gaussian peaks. Each row holds a temperature and a list of peak triples. |
| `set_evaluator` | `bond.SquaredDistance(K, r0)` | Harmonic in squared distance, `K(r² − r₀²)²`. Supply one coefficient [energy/length⁴] and one equilibrium length per bond type. |
| `set_evaluator` | [`bond.MM3(K, r0)`](#mm3-bond-stretching) | Anharmonic stretch with per-type stiffness [energy/length²] and equilibrium distance [length]. Requires a physical length scale. |
| `set_evaluator` | `bond.Morse(D0, alpha, r0)` | Unshifted Morse bond `D0 (1 − exp(−alpha (r − r0)))²`. Supply one positive, finite value per type for each parameter in run units of energy, inverse length and length, respectively. |
| `set_evaluator` | [`bond.Nonlinear(epsilon, r0, lambda_)`](#nonlinear-bonds) | Nonlinear spring with an energy scale, equilibrium length and extension limit per type. |
| `set_evaluator` | `bond.Table(radii, energies, forces, points, fp=[], interpolation="linear")` | Independent linear or cubic spline lookup of bond energy and radial force. |
| `set_evaluator` | `dihedral.Quadratic(K, phi0)` | Signed quadratic torsion with per-type targets in radians. |
| `set_evaluator` | `dihedral.Spherical(terms)` | Products coupling a torsion to both bends. One sequence of `dihedral.SphericalTerm` per type. |
| `set_evaluator` | `dihedral.Table(angles, energies, torques, points)` | Periodic linear or spline energy and torque lookup. |
| `set_evaluator` | `dihedral.TableCut(angles, energies, torques, points, K, theta_lo, theta_hi, spline=False)` | Weight a periodic table by both adjoining bends. |
| `set_evaluator` | `bond.Fene(K, R0)` | Pure spring `−½KR₀²ln(1 − (r/R₀)²)`. At `r ≥ R0` it raises `RuntimeError`. Supply `K` [energy/length²] and `R0` [length] per bond type |
| `set_evaluator` | `bond.Fene(K, R0, epsilon, sigma)` | [Bonded WCA core](#expanded-fene-bonds) with zero offset and the stretch limits of `FeneExpand` |
| `set_evaluator` | `bond.FeneNM(K, R0, E0, r0, n, m)` | [Generalized FENE spring with an unshifted n–m core](#generalized-fene-bonds) |
| `set_evaluator` | `angle.Harmonic(K, θ0)` | Angle bending `K(θ − θ₀)²`. `K` [eV/rad²], `θ0` [rad], per angle type |
| `set_evaluator` | `angle.Charmm(K, theta0, Kub, r0)` | CHARMM bend plus Urey–Bradley spring between the two endpoints |
| `set_evaluator` | `angle.Cross(Kss, Kbs0, Kbs1, r00, r01, theta0)` | [Stretch–stretch and stretch–bend couplings](methods.md#coupled-stretches-and-bends) on ordered legs, with reference lengths in run units and angles in radians. |
| `set_evaluator` | `angle.Fourier(K, C0, C1, C2)` | Three-term Fourier bending energy |
| `set_evaluator` | `angle.FourierSimple(K, C, n)` | Single Fourier mode with real order |
| `set_evaluator` | `angle.Gaussian(temperature, peaks)` | Gaussian mixture bending at a fixed reference temperature |
| `set_evaluator` | `angle.MM3(K, theta0)` | Sixth-order bending energy and independent angular force. Supply K in energy/rad² and theta0 in radians. |
| `set_evaluator` | `angle.NanotubeBend(rows)` | Carbon or custom nanotube bending, optionally with buckling |
| `set_evaluator` | `angle.WormLikeChain(K1, K2, mu, temperature)` | Meltable wormlike chain bending at a fixed reference temperature |
| `set_evaluator` | `angle.Table(angles_deg, energies, forces_per_degree, points, interpolation="linear", fp=[])` | Tabulated bending with independent signed forces. |
| `set_evaluator` | `angle.Cosine(K)` | LAMMPS `angle_style cosine` `K(1 + cos θ)`, minimum at θ = π (Kremer–Grest bending). `K` [eV], per angle type. Also on `MD(device="cuda")`, where the angle slot holds one style |
| `set_evaluator` | `angle.CosinePeriodic(C, B, n)` | [Periodic cosine bending](methods.md#periodic-cosine-angles) with scale `C` in run energy units, sign `B` (+1 or −1) and positive integer multiplicity `n` per raw angle type. |
| `set_evaluator` | `angle.CosineSquared(K, theta0)` | LAMMPS `angle_style cosine/squared` uses `K(cos θ − cos θ₀)²`. Supply K in run energy units and θ₀ in radians per angle type. |
| `set_evaluator` | `md.FixEfield(Ex, Ey, Ez)` | Uniform electric field (LAMMPS `fix efield`): `F = q E qe2f`, `E` in the run's field unit (V/Å for `real` and `metal`), so 1 e in 1 V/Å is 23.06055 kcal/mol/Å in `real` and 1 eV/Å in `metal`. Energy `−Σ q qe2f E·r^u` on unwrapped coordinates (image flags); no virial. Needs a `charge` column; also on `MD(device="cuda")` |
| `set_evaluator` | `dihedral.MultiHarmonic(Cn)` | Dihedral `Σₙ Cₙ cosⁿφ`. `Cn` [eV], one coefficient list per dihedral type |
| `set_evaluator` | `dihedral.Charmm(K, n, delta)` | CHARMM periodic torsion `K(1 + cos(nφ − δ))`. `K` [eV], `n` an integer multiplicity ≥ 1 (minima per full turn), `delta` [rad], per dihedral type |
| `set_evaluator` | `improper.CosineSquared(K, chi0)` | [Cosine-squared improper](#cosine-squared-impropers) on the two directed outer bonds. Supply one amplitude in run energy units and one phase in radians per type. |
| `set_evaluator` | `improper.Distance(K2, K4)` | [Quadratic and quartic restraint](#distance-impropers) on the distance from A to plane BCD |
| `set_evaluator` | [`improper.DistanceHarmonic(K, target, coordinate="distance")`](#plane-distance-impropers) | Harmonic energy in the signed height of I above JKL or its square. |
| `set_evaluator` | `improper.Harmonic(K, chi0)` | Harmonic out-of-plane torsion `K(χ − χ₀)²`; reads the frame's `impropers` block. `K` [eV/rad²], `chi0` [rad], per improper type |
| `set_evaluator` | `improper.InversionHarmonic(K, omega0)` | [Harmonic inversion](#harmonic-inversion) about the first atom, averaged over three unsigned elevations |
| `set_evaluator` | `improper.Umbrella(K, w0)` | [Ordered inversion about the first atom](#ordered-umbrella-impropers). Per-type `K` [eV] and `w0` [rad] |
| `set_pressure_series` | `path, every, epsilon_ev, direction` | [Lab-frame pressure during deformation](#lab-frame-pressure-during-deformation) |
| `set_thermo` | `N` (int) | Thermo print every N steps: the initial state (step 0), every N-th completed step and the last step of each run; `step` counts completed steps (LAMMPS `thermo`). `N=0` prints the first and last step only (LAMMPS `thermo 0`). Also on `MD(device="cuda")` (`cuda::Thermo`, printed asynchronously) |
| `on("end_of_step").add` | `Thermo(freq)` | Thermodynamic output |
| `set_record` | `XYZ(filename, freq=1)` | XYZ trajectory (CPU only) — one frame whenever the completed-step count is a multiple of `freq`, the frame being the state after that many steps (LAMMPS `dump`). A run writes the initial state (step 0) and then the end of every `freq`-th step, so 10 steps at `freq=5` write 3 frames (steps 0, 5 and 10). A recorder truncates the file on its first write and appends afterwards, so give a second run its own `XYZ(...)` |
| `set_record` | `MrecRecorder(path, every=1, flush_every=0, durable=True)` | molrec trajectory at end_of_step, same cadence rule as `XYZ`; CPU and `MD(device="cuda")`. Path must end in `.mrec`; replaced on the first frame |

#### Harmonic inversion

Use `atv.potentials.improper.InversionHarmonic(K, omega0)` with `Evaluate`
or local `MD` for a centre bonded to three neighbours. Put the **centre
first** in each `impropers` row. The remaining three atoms may appear in
any order. Supply equal, nonempty arrays of finite coefficients indexed
by the zero-based `type_id`. Use run energy per radian squared for `K`
(including any harmonic prefactor) and radians for `omega0`.

For each minimum-image leg from the centre, measure its unsigned elevation
above the plane of the other two legs. Each angle lies between zero and
π/2. The energy is $K\sum_{i=1}^3 (\omega_i-\omega_0)^2/3$.
Reflecting the group leaves this energy unchanged.

For an exactly planar group all three elevations vanish, so the energy is
$K\omega_0^2$. For example, $K=4.125$ and $\omega_0=23\pi/180$ give
$0.6647132871520715$ in run energy units. Use this value when checking
planar geometries. Recovering a small angle from a rounded cosine can
produce a spurious elevation even when all four atoms have the same height.
At a nonzero target the unsigned angle gives a cusp at the plane. Atomiverse
assigns zero force and virial there. The zero-force convention applies to
each elevation at or below $10^{-12}$ radians and leaves the energy unchanged.

Avoid coincident atoms and collinear legs, which leave a plane undefined.
An exactly perpendicular leg has no unique force direction and raises an
error when forces or stress are requested.

This example wraps the three neighbours across a periodic box.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(12.0)
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
atoms.insert("x", np.array([11.75, 1.0, 11.25, 0.0]))
atoms.insert("y", np.array([0.25, 0.625, 1.375, 11.375]))
atoms.insert("z", np.array([11.625, 11.375, 0.125, 0.375]))
atoms.insert("mass", np.ones(4))
atoms.insert("type_id", np.zeros(4, dtype=np.uint64))
frame["atoms"] = atoms

impropers = molpy.Block()
for row, key in enumerate(("atomi", "atomj", "atomk", "atoml")):
    impropers.insert(key, np.array([row], dtype=np.uint64))
impropers.insert("type_id", np.array([0], dtype=np.uint64))
frame["impropers"] = impropers

term = atv.potentials.improper.InversionHarmonic(K=[3.75], omega0=[np.deg2rad(17)])
atv.Evaluate(units="lj").set_evaluator(term).run(frame)
print(frame.meta["energy_improper"])  # 2.459084800959136
```

#### Cosine-squared impropers

Use `atv.potentials.improper.CosineSquared` with local `Evaluate` or `md.MD`.
Each row of `impropers` gives four atom row indices I, J, K, L and a
zero-based `type_id`. The evaluator takes the images of I, K and L nearest
J. Both directed bonds \(a=r_J-r_I\) and \(b=r_L-r_K\) must have nonzero
length. Their unsigned angle \(\theta\) lies between zero and π. Reversing
one bond changes it to \(\pi-\theta\).

For amplitude \(K\) and phase \(\delta=\mathtt{chi0}\), the energy is
\(U=K q^2/2\) with \(q=\cos(\theta-\delta)\). For positive \(K\), the
minimum lies at \(\theta-\delta=\pi/2\) modulo π. For example, these
outer bonds make an angle of π/4.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
xyz = np.array([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [2.0, 1.0, 2.0], [3.0, 2.0, 2.0]])
for axis, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(axis, column.copy())
atoms.insert("mass", np.ones(4))
frame["atoms"] = atoms
tuples = molpy.Block()
for index, key in enumerate(("atomi", "atomj", "atomk", "atoml")):
    tuples.insert(key, np.array([index], dtype=np.uint32))
tuples.insert("type_id", np.array([0], dtype=np.uint32))
frame["impropers"] = tuples

term = atv.potentials.improper.CosineSquared(K=[4.0], chi0=[0.0])
atv.Evaluate(units="lj").set_evaluator(term).run(frame)
assert np.isclose(frame.meta["energy_improper"], 1.0)
```

**Nearly collinear bonds.** This style follows LAMMPS 22 Jul 2025 Update 4
`improper_style cossq`. If roundoff puts the computed cosine \(c\) just
outside \([-1,1]\), the evaluator reduces its magnitude by 0.001 before
computing \(q\). Exact endpoints stay unchanged. For example, with
\(a=(1,1,1)\) and \(b=\pm a\), the magnitude can round to
1.0000000000000002. At zero phase with \(K=2\), the energy then drops
from 1 to about 0.998001. This jump can affect energy conservation even
at zero phase.

Away from that correction, zero phase gives conservative forces. The
evaluator reports \(F=-Kq\,\nabla\cos\theta\) using the outer bonds.
At nonzero phase this generally differs
from the negative energy gradient by the missing factor
\(\sin(\theta-\delta)/\sin\theta\). The virial in `frame.meta["stress"]`
uses the reported forces, in the order xx, yy, zz, xy, xz, yz.

#### Choosing p-SLLOD for extension

Use `psllod=True` when the streaming correction should depend on the
laboratory velocity \(v\). The default is plain SLLOD. Both thermostat the
peculiar velocity \(c = v - u\), where \(u\) is the streaming velocity.
With \(G = \dot H H^{-1}\) and thermostat scale \(a\), a p-SLLOD half-step
gives \(v' = u + a c - (\Delta t / 2)Gv\). Plain SLLOD uses \(Gc\) in the
correction. Both use the velocity before scaling and drift with the updated
laboratory velocity. In simple shear \(Gu = 0\), so
both choices agree. In extension an atom moving with the stream away
from the cell center feels a correction even when \(c = 0\).

For example, stretch the x edge of a periodic box at a constant
engineering rate of 0.5 in reduced units. Supply peculiar velocities
only at the start. The first positive step adds the stream. Keep the
laboratory velocities on the same Frame when continuing the run.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(8.0)
atoms = molpy.Block()
atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
atoms.insert("mass", np.ones(3))
atoms.insert("type_id", np.ones(3, dtype=np.uint32))
xyz = np.array([[2, 2.1, 2], [3.2, 2.3, 2.15], [5, 5.1, 5.25]])
for axis, column in zip("xyz", xyz.T):
    atoms.insert(axis, column.copy())
    atoms.insert("v" + axis, np.zeros(3))
frame["atoms"] = atoms
sim = atv.md.MD(device="cpu", units="lj")
sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
sim.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5, energy_shift=True))
bath = atv.md.integrator.NvtSllod(1, 0.1, 0.002, 0.5, 0, tchain=3, psllod=True)
sim.set_integrator(bath)
sim.run(frame, 7)
print(bath.psllod, frame.box.matrix[0][0], frame["atoms"]["vx"])
```

Choose one direction per run, numbered 0 through 5 for x, y, z, yz, xz
and xy. Use an upper-triangular cell. The integrator deforms the cell,
remaps velocities at periodic boundaries and includes its own Nosé–Hoover
chain (default length 1). Use it without another thermostat or deformation
component. The MPI launcher cannot carry this integrator.

#### Plane distance impropers

Use `atv.potentials.improper.DistanceHarmonic` with local `Evaluate` or `MD`.
In each ordered row I, J, K, L of the Frame's `impropers` block, I is the
point and J, K, L define the plane. The normal `n` points along `JK × KL`.
The signed height is `d = −n · IL` for unit `n`. Each vector uses its own
minimum image. Keep the group compact across periodic boundaries so
that the images describe one plane. A zero or nonfinite normal raises
an error. Nearly collinear planes can give large forces.

The virial contribution is `−d (dE/dd) n ⊗ n`. It uses the same images of
JK, KL and IL as the energy, even when IJ or IK would wrap differently.

Both choices use `K (q − target)²`. Supply equal, nonempty tables of
finite values in run units indexed by zero-based improper `type_id`.
Include any harmonic prefactor in `K`.

| `coordinate` | q | Units of `target` | Units of `K` |
| --- | --- | --- | --- |
| `"distance"` (default) | d | length | energy/length² |
| `"squared_distance"` | d² | length² | energy/length⁴ |

For a compact group, exchanging K and L reverses the sign of d.
Use the squared coordinate when either side is equivalent. For example,
a preferred height of ±0.5 Å takes a target of 0.25 Å². At d = 0 the
squared law has zero force even with a positive target.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
xyz = np.array([[4.25, 4.25, 5.0], [4.0, 4.0, 4.0], [5.0, 4.0, 4.0], [4.0, 5.0, 4.0]])
for key, values in zip("xyz", xyz.T):
    atoms.insert(key, values.copy())
atoms.insert("mass", np.full(4, 12.0))
frame["atoms"] = atoms
terms = molpy.Block()
for row, key in enumerate(("atomi", "atomj", "atomk", "atoml")):
    terms.insert(key, np.array([row], dtype=np.uint32))
terms.insert("type_id", np.array([0], dtype=np.uint32))
frame["impropers"] = terms

for coordinate, target in [("distance", 0.5), ("squared_distance", 0.25)]:
    driver = atv.Evaluate(units="metal")
    driver.set_evaluator(atv.potentials.improper.DistanceHarmonic([2.0], [target], coordinate))
    driver.run(frame)
    print(frame.meta["energy_improper"])  # 0.5 eV, then 1.125 eV
```

#### Ordered umbrella impropers

Use `atv.potentials.improper.Umbrella(K, w0)` with local `Evaluate` or `MD`.
Supply equal-length, nonempty lists of finite energies in the run units
and angles in radians. Each improper's zero-based `type_id` indexes both
lists. Enter parameters directly. The MPI task wire and force-field
importer do not carry this style.

Each row of `impropers` contains four atom row indices I, J, K, L.
J determines the nearest periodic images of I, K and L. I is the
inversion center. The potential measures how far IL tilts out of plane
IJK, counting each row once without permutation averaging. Use distinct
atoms with a well-defined plane. Zero-length IJ or IK raises an error.

Let `s` be the cosine of the tilt. Its sign is negative when IL projects
positively onto the sum of the unit IJ and IK directions, positive
otherwise. Zero `w0` gives `K (1 − s)`. Otherwise the energy is
`K (s − cos(w0))² / (2 sin²(w0))`. Nonzero multiples of π are singular.

For MD, avoid nearly collinear I, J, K, very short IL and IL nearly
perpendicular to plane IJK. The evaluator floors `|IJ × IK|`, `|IL|` and
`|s|` at 0.001 in squared length units, length units and dimensionless
units, respectively. Forces and the virial use these regularized
denominators. In particular, with `c` the cosine between IL and the plane
normal, the force law still uses `ds/dc = −c/s` at the floor. Forces and
the virial can therefore disagree with derivatives of the reported
energy while any floor is active. For example, setting L to
`(4.0005, 4, 5)` in the example below gives a locally constant energy of
2.002 eV but an x-force on L of about −1 eV/Å.

With the original coordinates, the example gives `s = −3/5` and stores
3.2 eV in `energy_improper`.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
xyz = np.array([[4.0, 4.0, 4.0], [5.0, 4.0, 4.0], [4.0, 5.0, 4.0], [7.0, 4.0, 8.0]])
for name, values in zip("xyz", xyz.T):
    atoms.insert(name, values.copy())
atoms.insert("mass", np.full(4, 12.0))
atoms.insert("type_id", np.ones(4, dtype=np.uint32))
frame["atoms"] = atoms
terms = molpy.Block()
for row, key in enumerate(("atomi", "atomj", "atomk", "atoml")):
    terms.insert(key, np.array([row], dtype=np.uint32))
terms.insert("type_id", np.array([0], dtype=np.uint32))
frame["impropers"] = terms
driver = atv.Evaluate(units="metal")
driver.set_evaluator(atv.potentials.improper.Umbrella(K=[2.0], w0=[0.0]))
driver.run(frame)
print(frame.meta["energy_improper"])  # 3.2 eV
```

#### Lab-frame pressure during deformation

Use `set_pressure_series(path, every, epsilon_ev, direction)` before the first
local MD run. This example follows xy shear through a cell flip. The first
row uses the input velocities. On the first integration step, SLLOD adds
the streaming velocity to the supplied peculiar velocities.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.from_lengths_tilts([10, 9, 8], [4.955, 0, 0])
atoms = molpy.Block()
atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
atoms.insert("type_id", np.ones(3, dtype=np.uint32))
atoms.insert("mass", np.ones(3))
atoms.insert("x", np.array([8.55, 4.3, 3.12]))
atoms.insert("y", np.array([8.998, 0.95, 1.27]))
atoms.insert("z", np.array([3.0, 3.55, 3.21]))
atoms.insert("vx", np.array([0.17, -0.21, 0.32]))
atoms.insert("vy", np.array([0.6, -0.31, 0.27]))
atoms.insert("vz", np.array([-0.23, 0.11, 0.18]))
frame["atoms"] = atoms

sim = atv.md.MD(device="cpu", units="lj")
sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
sim.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5, energy_shift=True))
sim.set_integrator(atv.md.integrator.NvtSllod(1, 0.1, 0.002, 1, 5))
with TemporaryDirectory() as directory:
    path = Path(directory) / "pressure.txt"
    sim.set_pressure_series(path, every=2, epsilon_ev=2, direction=5)
    sim.run(frame, 3)
    assert frame.box.matrix[0][1] > 5  # flip pending
    sim.run(frame, 0)
    assert frame.box.matrix[0][1] > 5
    sim.run(frame, 1)
    assert frame.box.matrix[0][1] < 0  # equivalent basis after the drift
    sim.run(frame, 3)
    rows = np.loadtxt(path)
    assert rows[:, 0].tolist() == [0, 2, 4, 6]
    print(rows[:, [0, 1, 7]])  # completed step, strain, −Pxy*
```

Keep the same `MD` and `Frame` objects for each block. The strain clock,
Nosé–Hoover chain and any pending flip carry over. A zero-step call leaves
them unchanged. The tilt can equal half the parallel edge without a flip.
Once it exceeds that magnitude, the basis changes after the next drift.
Use the current cell and image flags when unwrapping positions.

Choose one direction per trajectory, numbered 0 through 5 for x, y, z,
yz, xz and xy. For constant engineering rate $R$ in entry $ij$ of the
upper-triangular cell $H$, $\dot H_{ij}=R H_{jj}(0)$. Extension keeps the
cell center fixed. With lower corner $b$, streaming is
$u=\dot H H^{-1}(r-b)+\dot b$. The Frame stores $r-b$ and, after the first
step, laboratory velocity $v$. Both half-steps use the incoming peculiar
velocity $c=v-u$ to update $v$ to
$u+a c-(\Delta t/2)\dot H H^{-1}c$, where $a$ is the thermostat scale.
All directions drift with the half-step laboratory velocity.

Editing positions or laboratory velocities between blocks refreshes the
peculiar kinetic energy. If an atom crossed a periodic face while the
neighbor list was reused, rebuilding after an edit wraps its position and
adjusts its laboratory velocity together. This preserves its unwrapped
position and peculiar velocity even on a zero-step call.

To change the cell, masses or atom identities, start a new trajectory with
a different Frame and supply peculiar velocities again. If a live edit is
rejected, restore the original inputs and retry on the same Frame to
continue the trajectory.

Each row gives the step, strain, six values of −P* in xx, yy, zz, yz,
xz, xy order, then lx, ly, lz, yz, xz, xy. The recorder uses the
force-phase virial plus the kinetic tensor of the lab velocities, divided
by the volume after deformation and by the positive energy scale.
The CPU recorder writes a second comment below the column names with
`units_style` for the run. For LJ with a physical reference it also writes
the quoted `units_lj_identity` and the per-particle SI scales
`units_lj_mass_kg`, `units_lj_length_m` and `units_lj_energy_j`.
Physical styles and referenced LJ use Å for the cell and eV for the
energy scale (σ = 1 Å). Unscaled LJ uses reduced lengths and energies.

Use a finite upper-triangular cell with positive edges. Directions 0, 1
and 2 measure the fractional change of the x, y or z edge. Directions
3, 4 and 5 report yz/Lz₀, xz/Lz₀ and xy/Ly₀. Initial tilt therefore
counts toward shear strain, and a basis flip makes it jump.

A fresh run replaces the file and writes step zero even for a zero-step
run. Continuing on the same CPU Frame keeps the reference cell and writes
each multiple of the positive stride once. Use a single continuous run
on CUDA. The MPI launcher cannot serialize this recorder.

#### Rigid bodies at constant temperature

Use one positive integer in `atoms.body_id` for each rigid body. IDs can
have gaps and are independent of force-field types and bond exclusions.
Each body needs at least two distinct sites with positive masses. If a
body crosses a periodic face, supply the integer image counters `ix`,
`iy` and `iz` so its unwrapped coordinates describe the intended shape.

The example combines a dimer and a bent trimer in reduced units.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
xyz = np.array([[3.0, 3.0, 3.0], [4.125, 3.0, 3.0], [5.35, 3.3, 3.2], [6.52, 3.5, 3.4], [5.62, 4.4, 3.68]])
for k, values in zip("xyz", xyz.T):
    atoms.insert(k, values.copy())
atoms.insert("mass", np.ones(5))
atoms.insert("type_id", np.ones(5, dtype=np.uint64))
atoms.insert("body_id", np.array([7, 7, 23, 23, 23], dtype=np.uint64))
atoms.insert("tag", np.arange(1, 6, dtype=np.int32))
frame["atoms"] = atoms

md = atv.md.MD(units="lj")
rigid = atv.md.integrator.RigidNVT(temperature=0.8, tau=0.05, dt=0.001)
md.set_integrator(rigid)
md.set_observer(atv.md.InitVelocity(0.8, 71))
md.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
md.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
md.run(frame, 8)
print(rigid.body_ids, rigid.com_velocities, rigid.angular_velocities)
print(rigid.translational_energy, rigid.rotational_energy, rigid.temperature)
```

Each live MD driver needs its own rigid integrator. You can reuse the
integrator after the driver releases it. A new trajectory starts both
thermostat chains from rest and projects site velocities onto rigid motion.
For a linear body, the two transverse moments are equal. The order of
the split rotations still matters at finite timestep. At setup the
integrator uses the two largest components of the body direction to
choose a transverse axis in their coordinate plane.

Between calls to `run` on the same frame, you can translate a body,
rewrap sites or resize the cell. Keep the image counters consistent
with the new box. If the unwrapped site offsets and velocities stay the
same, the body keeps its rotation axes and momenta. Changing the offsets
or velocities projects the site velocities onto rigid motion again.
Both chains keep their history when the mode counts stay the same.

Body results are sorted by ID.
Linear bodies have no spin about their axis. The Frame retains the evaluator's
potential energy and atomic forces, including intrabody interactions unless
the force model excludes them. The reported stress omits constraint corrections.

Use a fixed three-dimensional box, one rank and one timestep. Do not add a
thermostat, barostat, deformation or another constraint. Both `tau` and `dt`
are positive times in run units. Set positive `tchain` and `titer` for the
chain length and subcycles, and `order` to 3 or 5 for the number of stages.
See [the two temperature conventions](../tutorial/ch11-ensembles.md#rigid-body-nvt).

#### Distance impropers

Use `atv.potentials.improper.Distance(K2, K4)` with `Evaluate` or `MD`
to restrain an atom to the plane of three neighbours. In each row of
`impropers`, `atomi` is the displaced atom A. The other three columns
`atomj`, `atomk` and `atoml` define the plane BCD. All four columns
hold zero-based atom rows.

Each term adds `K2 d² + K4 d⁴` to `energy_improper`, where d is the
perpendicular distance from A to BCD. Supply equal-length, nonempty
tables of finite coefficients in run energy per length squared and per
length to the fourth power. The raw `type_id` indexes both tables.
Include any prefactor in the coefficients.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(12.0)
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
atoms.insert("type_id", np.ones(4, dtype=np.uint64))
atoms.insert("mass", np.ones(4))
atoms.insert("x", np.array([0.25, 11.75, 0.75, 11.75]))
atoms.insert("y", np.array([1.25, 1.0, 1.0, 2.0]))
atoms.insert("z", np.array([2.5, 2.0, 2.0, 2.0]))
frame["atoms"] = atoms

terms = molpy.Block()
for row, key in enumerate(("atomi", "atomj", "atomk", "atoml")):
    terms.insert(key, np.array([row], dtype=np.uint64))
terms.insert("type_id", np.array([1], dtype=np.uint64))
frame["impropers"] = terms

driver = atv.Evaluate(units="lj")
driver.set_evaluator(atv.potentials.improper.Distance([0, 2.75], [0, 1.125]))
driver.run(frame)
assert frame.meta["energy_improper"] == 0.7578125
```

Here A is half a length unit above the plane. The forces on B, C and D
account for movement of the plane. Reversing C and D leaves the energy
and forces unchanged. The calculation uses minimum images of C and D
relative to B and of B relative to A. Coincident or collinear plane
points give no unique normal and raise an error. The six components of
`frame.meta["stress"]` contain the extensive virial in xx, yy, zz, xy, xz,
yz order, using independently imaged displacements from A.

#### Harmonic angles

Pass `atomiverse.potentials.angle.Harmonic(K, theta0)` to
`Evaluate.set_evaluator` or `MD.set_evaluator`. Each bend contributes
`K (θ − theta0)²` to `energy_angle`. K includes the half factor and uses
the run's energy unit per radian squared. Convert equilibrium angles
from degrees to radians. Supply two nonempty, equally long lists of
finite values indexed by the raw angle `type_id`. Leave space for unused IDs.

The three angle columns hold zero-based atom rows. Use distinct nonzero
legs from the middle atom. The evaluator takes each leg's minimum
image separately and floors the sine in the force denominator at 0.001.
This regularizes nearly straight bends without changing their energy.

Here type 2 selects a 60° equilibrium angle. The first leg crosses the
periodic boundary, giving a 90° bend and an energy of 2(π/6)² eV.

```python
import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.potentials.angle import Harmonic

frame = molpy.Frame()
frame.box = molpy.Box.cube(10.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("x", np.array([9.0, 0.0, 0.0]))
atoms.insert("y", np.array([0.0, 0.0, 1.0]))
atoms.insert("z", np.zeros(3))
atoms.insert("type_id", np.ones(3, dtype=np.uint64))
atoms.insert("mass", np.ones(3))
frame["atoms"] = atoms
angles = molpy.Block()
for i, key in enumerate(("atomi", "atomj", "atomk")):
    angles.insert(key, np.array([i], dtype=np.uint64))
angles.insert("type_id", np.array([2], dtype=np.uint64))
frame["angles"] = angles
driver = Evaluate(device="cpu", units="metal")
driver.set_evaluator(Harmonic([0, 0, 2], [0, 0, np.deg2rad(60)]))
driver.run(frame)
print(frame.meta["energy_angle"])
```

#### Squared cosine bending

For a right angle with a target of 60°, the squared cosine difference is
0.25. A stiffness of 2 eV therefore gives 0.5 eV. The coefficient already
includes any factor of one half. Convert LAMMPS angles from degrees to
radians before passing them to the constructor.

```python
import math
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(10.0)
atoms = molpy.Block()
for axis, values in zip("xyz", ([2.0, 1.0, 1.0], [1.0, 1.0, 2.0], [1.0, 1.0, 1.0])):
    atoms.insert(axis, np.array(values))
atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
atoms.insert("type_id", np.ones(3, dtype=np.uint64))
atoms.insert("mass", np.ones(3))
frame["atoms"] = atoms
angles = molpy.Block()
for key, value in zip(("atomi", "atomj", "atomk", "type_id"), (0, 1, 2, 0)):
    angles.insert(key, np.array([value], dtype=np.uint64))
frame["angles"] = angles

device = "cpu"  # Set to "cuda" for a GPU run.
sim = atv.Evaluate(device=device, units="metal")
sim.set_evaluator(atv.potentials.angle.CosineSquared([2.0], [math.radians(60)]))
sim.run(frame)
assert math.isclose(frame.meta["energy"], 0.5)
```

Each triple uses zero-based atom rows with `atomj` at the center.
The angle `type_id` selects a row in both coefficient lists. Both lists must
be finite, nonempty and equally long. A zero-length arm raises an error.
Collinear arms of nonzero length have zero force. The same evaluator works
with local `MD.set_evaluator` and occupies the single angle slot on CUDA.
MPI launcher serialization is unavailable.

#### Restricted squared-cosine bending

Use `atv.potentials.angle.CosineSquaredRestricted(K, theta0)` with local
`Evaluate` or `MD` to penalize nearly straight or folded chains. The
restricted bend of Bulacu et al. (JCTC **9**, 3282–3292, 2013) contributes
$K(\cos\theta-\cos\theta_0)^2/\sin^2\theta$ per angle. Supply finite,
equal-length, nonempty tables indexed by the raw angle `type_id`.
The stiffness includes the conventional factor of one half and uses the
run's energy units. Give the reference angle in radians.

Each leg takes the minimum image from the center `atomj`. There is no
lower bound on the sine in the denominator. A zero-length leg or a cosine
that rounds to either endpoint raises `RuntimeError`, even for energy alone.
Exactly parallel or antiparallel legs also raise this error in any
orientation, even if rounding puts the cosine just inside the interval.

Here the first leg crosses a periodic face. The angle is 135° and the
target is 90°, so the squared cosine difference and squared sine are both
one half. The energy equals the stiffness.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(10.0)
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
atoms.insert("x", np.array([9.0, 0.0, 1.0]))
atoms.insert("y", np.array([0.0, 0.0, 1.0]))
atoms.insert("z", np.zeros(3))
atoms.insert("mass", np.ones(3))
atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
frame["atoms"] = atoms
angles = molpy.Block()
for key, index in (("atomi", 0), ("atomj", 1), ("atomk", 2), ("type_id", 0)):
    angles.insert(key, np.array([index], dtype=np.uint64))
frame["angles"] = angles

run = atv.Evaluate(device="cpu", units="lj")
run.set_evaluator(atv.potentials.angle.CosineSquaredRestricted([5.0], [np.pi / 2]))
run.run(frame)
assert np.isclose(frame.meta["energy_angle"], 5.0)
```

#### CHARMM angles

Register `atomiverse.potentials.angle.Charmm`
directly with local `Evaluate` or `MD`. This native component needs a complete
Frame. It has no MPI task serialization or force-field compiler entry.
Each angle contributes `K (θ − theta0)² + Kub (r − r0)²` to the angle energy.
The middle atom is the center. The two nonzero minimum-image legs determine
the endpoint distance r, even when it exceeds half the box.

Supply four equally long finite lists indexed by the raw angle `type_id`.
Use energy/rad² for K, radians for theta0, energy/length² for Kub and
length for r0. Both stiffnesses already include the factor of one half.
Convert LAMMPS equilibrium angles from degrees with `np.deg2rad`.
Set Kub to zero for bending alone. The angular force uses a minimum sine
of 0.001. Coincident endpoints give zero spring force.

This right angle has a 5 Å endpoint separation and stores 2.5 eV in
the endpoint spring. To run the example on a GPU, set `device="cuda"` in
`Evaluate`. With `MD(device="cuda")`, register just one angle style and put
all angle types in its four coefficient tables.

```python
import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.potentials.angle import Charmm

frame = molpy.Frame()
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("x", np.array([3.0, 0.0, 0.0]))
atoms.insert("y", np.array([0.0, 0.0, 4.0]))
atoms.insert("z", np.zeros(3))
atoms.insert("type_id", np.ones(3, dtype=np.uint64))
atoms.insert("mass", np.ones(3))
frame["atoms"] = atoms
angles = molpy.Block()
for i, key in enumerate(("atomi", "atomj", "atomk")):
    angles.insert(key, np.array([i], dtype=np.uint64))
angles.insert("type_id", np.array([0], dtype=np.uint64))
frame["angles"] = angles
driver = Evaluate(device="cpu", units="metal")
driver.set_evaluator(Charmm([2], [np.pi / 2], [2.5], [4]))
driver.run(frame)
print(frame.meta["energy_angle"])
```

#### SDK angles

Use `atomiverse.potentials.angle.SDK` with local
`Evaluate` or `MD`. The center is atom j. Supply finite K (energy/rad²)
and theta0 (radians) per zero-based angle type. Each angle contributes
`K (θ − theta0)²` plus the repulsive part of the endpoint potential to
`energy_angle`. Use nonzero legs and distinct endpoints.

Give every unordered pair of zero-based atom types once, including
diagonals. Each entry is a tuple of a label (`lj9_6`, `lj12_4`, `lj12_5`
or `lj12_6`), nonnegative ε (energy) and positive σ (length).
The endpoint potential is shifted to zero at its minimum and vanishes
beyond it. The two minimum-image legs determine the endpoint separation.

The optional `repscale` list follows LAMMPS 22 July 2025. Any positive
entry enables **full repulsion for every angle type**, even for a fractional
value. Omitting the list enables repulsion. For bending alone pass one zero
per angle type and an empty coefficient dictionary.

This right angle has no bending energy. Its endpoints are σ apart, so the
shifted 12–6 interaction contributes one unit of energy.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("x", np.array([3.0, 0.0, 0.0]))
atoms.insert("y", np.array([0.0, 0.0, 4.0]))
atoms.insert("z", np.zeros(3))
atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
atoms.insert("mass", np.ones(3))
frame["atoms"] = atoms
angles = molpy.Block()
for i, key in enumerate(("atomi", "atomj", "atomk")):
    angles.insert(key, np.array([i], dtype=np.uint64))
angles.insert("type_id", np.array([0], dtype=np.uint64))
frame["angles"] = angles

driver = atv.Evaluate(device="cpu", units="lj")
driver.set_evaluator(atv.potentials.angle.SDK([2], [np.pi / 2], {(0, 0): ("lj12_6", 1, 5)}))
driver.run(frame)
print(frame.meta["energy_angle"])
```

A nonzero bend stiffness requires two nonzero minimum-image legs.
Active repulsion with positive ε requires distinct endpoint positions in
that molecular image. Violating either condition raises `RuntimeError`.

Ordinary pair cutoffs and exclusions leave the bonded repulsion active.
When adding `potentials.pair.SDK`, supply the bonds and set `special=(0, 0, 1)`
to exclude ordinary 1–2 and 1–3 interactions. Keeping the ordinary 1–3
weight at one adds its pair energy separately.

#### Tabulated angles

Use `atomiverse.potentials.angle.Table`
directly with local `Evaluate` or `MD`. Each zero-based angle type selects
one row of knots, energies and signed angular forces. Supply at least two
finite samples per row, strictly increasing in angle from 0 to 180 degrees
(endpoint tolerance 1e-10 degrees). Use the run's energy units and
energy per **degree** for the force, conventionally −dU/dθ. The evaluator
interpolates this column independently. Inconsistent samples can therefore
cause energy drift.

Both lookup modes first resample clamped cubic splines onto `points`
uniform angles including the endpoints (minimum two). Choose `"linear"`
for straight segments or `"spline"` for cubic interpolation on that grid.
At an exact lookup angle both modes return the stored energy and signed
force, preserving zeros at interior knots and endpoints. Any odd number
of lookup points places a knot at exactly 90 degrees.
Optional `fp` gives the force slopes at 0 and 180 in energy per degree
squared. Omit it or use `None` for a type to take slopes from the first
and last sample pairs. Both slopes must be finite in energy per radian
squared. If conversion or a secant overflows, `ValueError` identifies the
zero-based angle type and the endpoint in degrees.

Each minimum-image leg from the center `atomj`
must have positive length. The force denominator uses at least 0.001
for sin θ near folded and straight angles.

This right angle samples the 90-degree knot at 0.2 eV.

```python
import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.potentials.angle import Table

frame = molpy.Frame()
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("x", np.array([3.0, 0.0, 0.0]))
atoms.insert("y", np.array([0.0, 0.0, 4.0]))
atoms.insert("z", np.zeros(3))
atoms.insert("type_id", np.ones(3, dtype=np.uint64))
atoms.insert("mass", np.ones(3))
frame["atoms"] = atoms
angles = molpy.Block()
for i, key in enumerate(("atomi", "atomj", "atomk")):
    angles.insert(key, np.array([i], dtype=np.uint64))
angles.insert("type_id", np.array([0], dtype=np.uint64))
frame["angles"] = angles
driver = Evaluate(device="cpu", units="metal")
driver.set_evaluator(
    Table(
        angles_deg=[[0, 90, 180]],
        energies=[[1.1, 0.2, 1.1]],
        forces_per_degree=[[0.02, 0, -0.02]],
        points=181,
        interpolation="spline",
    )
)
driver.run(frame)
print(frame.meta["energy_angle"])
```

#### Class-II angles through sixth order

Use `atv.potentials.angle.Class2([row])` with the `class2` build module.
For an ordered angle $i,j,k$, let $r$ and $t$ be the minimum-image lengths
of $i-j$ and $k-j$, and $d=\theta-\theta_0$. The energy is

$$
E=\sum_{n=2}^{6} K_n d^n
  + M(r-b_1)(t-b_2)
  + d [N_1(r-a_1)+N_2(t-a_2)].
$$

Supply `theta0` in radians and `k2` through `k6` in run energy divided by
radians raised to the corresponding power. The keyword-only `k5` and `k6` default to zero for a quartic bend.
The bond–bond coefficient `bb_m` has units of energy per length squared.
The bond–angle coefficients `ba_n1` and `ba_n2` have units of energy per
length per radian. The two pairs of reference lengths are independent.
In each pair, suffix 1 refers to $i-j$ and suffix 2 to $k-j$. Reversing an
angle therefore requires swapping both pairs and the two bond–angle
coefficients. All coefficients must be finite.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(12.0)
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
atoms.insert("x", np.array([11.15, 0.35, 1.40]))
atoms.insert("y", np.array([0.35, 11.55, 11.13]))
atoms.insert("z", np.array([11.80, 0.45, 1.81]))
atoms.insert("mass", np.ones(3))
atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
frame["atoms"] = atoms
angles = molpy.Block()
for i, key in enumerate(("atomi", "atomj", "atomk")):
    angles.insert(key, np.array([i], dtype=np.uint64))
angles.insert("type_id", np.array([1], dtype=np.uint64))
frame["angles"] = angles

row = atv.potentials.angle.Class2Coeff(
    type_id=1,
    theta0=np.deg2rad(125),
    k2=2.1,
    k3=-0.8,
    k4=1.4,
    bb_m=-3.9,
    bb_r1=1.2,
    bb_r2=1.8,
    ba_n1=2.7,
    ba_n2=-1.3,
    ba_r1=0.95,
    ba_r2=1.55,
    k5=-2.3,
    k6=3.7,
)
driver = atv.Evaluate(device="cpu", units="lj")
driver.set_evaluator(atv.potentials.angle.Class2([row])).run(frame)
print(frame.meta["energy_angle"])  # about 1.18016, including both couplings
```

Supply one row per angle type ID. The evaluator rejects a zero-length leg.
Near a straight or folded angle the angular force projection divides by
$\max(0.001,\sin\theta)$. The energy still uses the actual angle.

#### Gaussian mixture angles

Use `atv.potentials.angle.Gaussian(temperature, peaks)` with `Evaluate` or
`MD` when a bend has several preferred angles. Each zero-based
`angles.type_id` selects a fixed positive reference temperature in the run's
temperature units and a nonempty list of $(A,w,\theta_0)$ triples in radians.
The temperature stays fixed as the system heats or cools. The read-only
properties `temperature` and `peaks` return copies of the input tables.

For each peak, $A>0$ is its area on the real line and $w>0$ is twice its
standard deviation. The energy follows Milano, Goudeau and Müller-Plathe,
*J. Polym. Sci. B* **43**, 871 (2005).

$$
U(\theta)=-k_B T\log\sum_p
\frac{A_p}{w_p\sqrt{\pi/2}}
\exp\left[-2\left(\frac{\theta-\theta_{0p}}{w_p}\right)^2\right].
$$

Use finite inputs. Both minimum-image legs from the middle atom must be
nonzero. The displacement from each center is unwrapped. The sum retains
the absolute areas, with no angular Jacobian or energy shift. Doubling all
areas lowers the energy by $k_B T\log 2$ and leaves forces unchanged.
The implementation sums in log space to handle very small densities.
Peak exponents and slopes must fit in double precision over $[0,\pi]$.
Forces and the virial use $\max(\sin\theta,0.001)$ in the denominator.
Within this floor the force is regularized and differs from the exact
energy gradient. Exactly collinear legs give zero force.

This example uses two peaks for a single bend across a periodic boundary.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(12.0)
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
atoms.insert("x", np.array([11.0, 0.0, 0.25]))
atoms.insert("y", np.array([4.0, 4.0, 5.0]))
atoms.insert("z", np.full(3, 3.0))
atoms.insert("mass", np.ones(3))
atoms.insert("type_id", np.ones(3, dtype=np.uint64))
frame["atoms"] = atoms
angles = molpy.Block()
for i, key in enumerate(("atomi", "atomj", "atomk")):
    angles.insert(key, np.array([i], dtype=np.uint64))
angles.insert("type_id", np.array([0], dtype=np.uint64))
frame["angles"] = angles

bend = atv.potentials.angle.Gaussian(
    temperature=[1.2],
    peaks=[[(0.43, 0.51, np.deg2rad(88)), (0.78, 0.74, np.deg2rad(119))]],
)
atv.Evaluate(device="cpu", units="lj").set_evaluator(bend).run(frame)
print(frame.meta["energy_angle"], frame["atoms"]["fy"], frame.meta["stress"])
```

#### MM3 anharmonic angles

Use `atv.potentials.angle.MM3(K, theta0)` with local `Evaluate` or `MD`.
Supply two nonempty, equally long lists of finite values. Each angle's
`type_id` indexes both lists directly, starting at zero. Give `K` in run
energy units per radian squared, with the factor of one half already
included, and `theta0` in radians. The read-only properties `term.K` and
`term.theta0` return copies in the same type order. Editing a copy leaves
the bend unchanged. The three columns `atomi`, `atomj`
and `atomk` hold zero-based atom rows. Both minimum-image legs from
the center `atomj` must have nonzero length.

For the angular displacement $d=\theta-\theta_0$, the bend contributes
energy $E$ and signed angular force $q$ given by

$$
\begin{aligned}
E &= K d^2 (1 - 0.802141d + 0.183837d^2 - 0.131664d^3 + 0.237090d^4), \\
q &= -2 K d (1 - 1.203211d + 0.367674d^2 - 0.3239159d^3 + 0.711270d^4).
\end{aligned}
$$

These independent polynomials make the force **nonconservative**.
Use this convention to reproduce MM3 bending forces. Avoid it when
you need energy gradients, stress from energy derivatives or exact
energy conservation. Cartesian forces and the virial use
$q/\max(0.001,\sin\theta)$, including near straight and folded angles.

Here the first leg crosses the periodic boundary. The resulting right
angle is compressed relative to its 107.5 degree equilibrium value.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("x", np.array([19.0, 0.0, 0.0]))
atoms.insert("y", np.array([0.0, 0.0, 1.0]))
atoms.insert("z", np.zeros(3))
atoms.insert("mass", np.full(3, 12.0))
atoms.insert("type_id", np.ones(3, dtype=np.uint64))
frame["atoms"] = atoms
angles = molpy.Block()
for i, key in enumerate(("atomi", "atomj", "atomk")):
    angles.insert(key, np.array([i], dtype=np.uint64))
angles.insert("type_id", np.array([0], dtype=np.uint64))
frame["angles"] = angles

term = atv.potentials.angle.MM3(K=[4.125], theta0=[107.5 / 180 * np.pi])
print(term.K[0], term.theta0[0])
driver = atv.Evaluate(units="metal")
driver.set_evaluator(term).run(frame)
print(frame.meta["energy_angle"], frame["atoms"]["fy"], frame.meta["stress"])
```

#### Nanotube bending and buckling

Use `atv.potentials.angle.NanotubeBend` with local `Evaluate` or `MD`.
Each zero-based `angles.type_id` selects a row. Both minimum-image legs
about `atomj` must be nonzero. The bend $b=\pi-\theta$ is zero for a
straight chain. The energy in run units is

$$
E(b)=\begin{cases}
H b^2 & \text{harmonic mode or } b<\beta,\\
B b+\beta(H\beta-B) & b\geq\beta \text{ in buckling mode}.
\end{cases}
$$

Energy is continuous at the switch. The moment changes from $2H\beta$
to $B$, with $B$ used at equality. There is no hysteresis or stored
buckling flag. Forces use $\max(0.001,\sin\theta)$ in the denominator,
so very close to collinearity they are regularized.

- A positive scalar $H$ gives harmonic bending. A tuple `(H, B, beta)`
  enables buckling. Supply positive finite $H$ in energy/rad² and $B$
  in energy/rad, with $0<\beta\leq\pi$ in radians. Custom rows also
  work in reduced units.
- For carbon, use `(n, m, L, mode)` with nonnegative integer chiral
  indices (at least one positive), a positive segment rest length $L$
  in physical run units, and `NanotubeBend.Mode.harmonic` or
  `NanotubeBend.Mode.buckling`. The numerical radius in Å is
  $R=1.421\sqrt{3(n^2+nm+m^2)}/(2\pi)$. The rigidity
  $D=63.80 R^{2.93}$ eV Å gives $H=D/(2L)$, $B=0.7D/(275\,\text{Å})$
  and $\beta=\arctan(L/(275\,\text{Å}))$ after unit conversion.
  See [Zhigilei, Wei and Srivastava (2005)](https://doi.org/10.1103/PhysRevB.71.165417)
  and Volkov and Zhigilei, *ACS Nano* **4**, 6187 (2010).

This example bends a (10,10) tube with 14 Å segments. Add
`bond.NanotubeStretch` separately for axial elasticity.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(64.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("x", np.array([8.0, 22.0, 36.0]))
atoms.insert("y", np.array([8.0, 8.0, 10.0]))
atoms.insert("z", np.full(3, 8.0))
atoms.insert("mass", np.full(3, 3000.0))
atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
frame["atoms"] = atoms
angles = molpy.Block()
for i, key in enumerate(("atomi", "atomj", "atomk")):
    angles.insert(key, np.array([i], dtype=np.uint64))
angles.insert("type_id", np.zeros(1, dtype=np.uint64))
frame["angles"] = angles

Bend = atv.potentials.angle.NanotubeBend
term = Bend([(10, 10, 14.0, Bend.Mode.buckling)])
atv.Evaluate(device="cpu", units="metal").set_evaluator(term).run(frame)
print(frame.meta["energy_angle"], frame["atoms"]["fy"], frame.meta["stress"])
```

#### Meltable wormlike chain angles

Use `atv.potentials.angle.WormLikeChain(K1, K2, mu, temperature)` with a local
`Evaluate` or `MD` driver to model a chain whose bends can melt.
Each zero-based `angles.type_id` selects one entry from each of four
equally long, nonempty tables of finite numbers. The intact and melted
stiffnesses $K_1$ and $K_2$ and the melting cost $\mu$ have energy units.
The positive reference temperature $T$ stays fixed in run temperature
units, independent of the kinetic temperature.

For the angle $\theta$ at `atomj`, let $s=1+\cos\theta$ and $\tau=k_B T$.
The [two-state model](https://doi.org/10.1103/PhysRevLett.133.148101) gives

$$
U=-\tau\log\frac{\exp(-K_1s/\tau)+\exp[-(K_2s+\mu)/\tau]}
                       {1+\exp(-\mu/\tau)}.
$$

A straight chain has zero energy. Equal stiffnesses give the cosine law
$U=K_1s$. Both minimum-image arms must have nonzero length. The example
uses reduced units and a right angle, where the two states have equal
weight because $K_1=K_2+\mu$.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(12.0)
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
atoms.insert("x", np.array([2.0, 1.0, 1.0]))
atoms.insert("y", np.array([1.0, 1.0, 2.0]))
atoms.insert("z", np.ones(3))
atoms.insert("mass", np.ones(3))
atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
frame["atoms"] = atoms

angles = molpy.Block()
for i, key in enumerate(("atomi", "atomj", "atomk")):
    angles.insert(key, np.array([i], dtype=np.uint64))
angles.insert("type_id", np.array([0], dtype=np.uint64))
frame["angles"] = angles

bend = atv.potentials.angle.WormLikeChain(K1=[5.0], K2=[0.8], mu=[4.2], temperature=[1.0])
driver = atv.Evaluate(device="cpu", units="lj")
driver.set_evaluator(bend).run(frame)
print(frame.meta["energy_angle"], frame["atoms"]["fy"])
```

#### Fourier angles

Use `atomiverse.potentials.angle.Fourier`
with local `Evaluate` or `MD` on a complete Frame.
Set `device="cuda"` on the driver for a single GPU. CUDA MD accepts one
angle style per run. To request virials at step zero, call
`driver.set_pressure_series(os.devnull, every=1, epsilon_ev=1.0, direction=0)`
after importing `os`. Register the evaluator
directly. It has no MPI task serialization or force-field compiler entry.

Each angle contributes `K (C0 + C1 cos θ + C2 cos 2θ)` with no implicit
half factor. K uses the run's energy units. C0, C1 and C2 are dimensionless.
Changing C0 shifts energy without changing forces. Supply four nonempty,
equally long lists of finite numbers. Signed and zero values are allowed.
Each zero-based angle `type_id` selects the same index in all four lists.

The `atomi`, `atomj` and `atomk` columns index atom rows from zero.
If either endpoint coincides with the center `atomj` after minimum-image
wrapping, the driver raises `RuntimeError`.
Straight and folded angles are valid. The force uses the derivative
with respect to cos θ, so it needs no division by sin θ.

At this right angle cos θ vanishes and cos 2θ is −1, giving 4 eV.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("x", np.array([3.0, 0.0, 0.0]))
atoms.insert("y", np.array([0.0, 0.0, 4.0]))
atoms.insert("z", np.zeros(3))
atoms.insert("type_id", np.ones(3, dtype=np.uint64))
atoms.insert("mass", np.ones(3))
frame["atoms"] = atoms
angles = molpy.Block()
for i, key in enumerate(("atomi", "atomj", "atomk")):
    angles.insert(key, np.array([i], dtype=np.uint64))
angles.insert("type_id", np.array([0], dtype=np.uint64))
frame["angles"] = angles
driver = atv.Evaluate(device="cpu", units="metal")
driver.set_evaluator(atv.potentials.angle.Fourier(K=[2], C0=[3], C1=[6], C2=[1]))
driver.run(frame)
print(frame.meta["energy_angle"])

# At the same right angle the third harmonic vanishes, leaving 2 eV.
driver = atv.Evaluate(device="cpu", units="metal")
driver.set_evaluator(atv.potentials.angle.FourierSimple(K=[2], C=[-0.5], n=[3]))
driver.run(frame)
print(frame.meta["energy_angle"])
```

For a single Fourier mode, use `atv.potentials.angle.FourierSimple(K, C, n)`
with local `Evaluate` or `MD`. The energy is `K (1 + C cos(nθ))` with θ
in radians. The scale K multiplies the constant too and uses run energy
units. C and the real order n are dimensionless. Pass three finite,
nonempty lists of equal length. Each zero-based angle type selects one
row. Read the original signed triples through `rows`. Reversing the sign
of n leaves the energy unchanged. At n = 0 the energy is constant at
`K (1 + C)`.

The same minimum-image and zero-length rules apply. Integer modes have
zero force at both collinear geometries. At π a fractional mode with
nonzero K and C has no unique Cartesian gradient, so requesting forces
or a virial raises `RuntimeError`. Its energy remains defined. For a bend
close to π, a nonzero cross product still defines the bending plane even
when the cosine rounds to −1. The evaluator compensates for rounding in
the cross product so exactly opposite legs are detected in any orientation.
It uses the same bending plane for `atan2(sin θ, cos θ)`, forces and the
virial. For example, with K = C = 1, n = 0.5 and legs (1, 0, 0) and
(−1, δ, 0), the first atom's y force approaches −0.5 as δ approaches
zero from above. At δ = 0 the energy is 1 and the gradient is undefined.

For integer orders the evaluator differentiates the Chebyshev polynomial
in x = cos θ by binary doubling, with cost logarithmic in the order.
In the interior, dE/dx = KCn sin(nθ)/sin θ. At 60 degrees and n = 3
this derivative vanishes. The [fourier/simple calculation in LAMMPS
22 July 2025 Update 4](https://github.com/lammps/lammps/blob/stable_22Jul2025_update4/src/EXTRA-MOLECULE/angle_fourier_simple.cpp#L123)
uses an endpoint approximation even here and gives −3KC. The reference
checks use its energy and evaluate the same expression with
`lepton no_offset` for the interior gradients.

#### Integrated colloid interactions

Use `atv.potentials.pair.Colloid` with local `Evaluate` or `MD` to model
uniform solid spheres and point particles. The
[Everaers–Ejtehadi interaction](https://doi.org/10.1103/PhysRevE.67.041710)
integrates a Lennard-Jones 12–6 potential over the volume of each sphere.
A zero diameter denotes a point. Two points interact with well depth
$A/144$ and zero crossing $\sigma$.

Supply each unordered pair of `type_id` values from zero through the largest
type exactly once. Each row gives `(A, sigma, diameter_i, diameter_j)` and
optionally a fifth value overriding the center cutoff. In metal units the
Hamaker constant $A$ is in eV and lengths are in Å. Use positive `sigma`,
nonnegative diameters and equal diameters on a diagonal row. Explicit cross
rows let you choose point–sphere interactions without mixing diameters.

Both the cutoff and the center separation of interacting sites must exceed
$(d_i+d_j)/2$. The energy and force vanish at and beyond the cutoff.
With `shift=True`, each row subtracts its own cutoff energy inside that
radius and leaves the force unchanged. The three `special` weights in
$[0,1]$ multiply the resulting energy and force for 1–2, 1–3 and 1–4
bonded neighbors. A zero weight excludes that pair.

This periodic example places a point 1.75 Å from a sphere's center.
The read-only `pair.cutoff` gives the largest resolved cutoff.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(14.0)
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
atoms.insert("x", np.array([1.0, 2.75]))
atoms.insert("y", np.full(2, 2.0))
atoms.insert("z", np.full(2, 3.0))
frame["atoms"] = atoms

coeffs = {
    (0, 0): (144, 1, 0, 0, 3),
    (0, 1): (71, 0.94, 0, 1.2, 3.2),
    (1, 1): (38, 0.95, 1.2, 1.2),
}
pair = atv.potentials.pair.Colloid(coeffs, cutoff=4, shift=True, special=(1, 1, 1))
driver = atv.Evaluate(device="cpu", units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3))
driver.set_evaluator(pair)
driver.run(frame)
print(frame.meta["energy_pair"])  # about -0.129278 eV
```

#### Force-shifted Morse pairs

Use `atv.potentials.pair.MorseSmoothLinear(D, alpha, r0, cutoff)` when a
pair crossing the cutoff should contribute zero energy and zero force.
The ordinary `pair.Morse` subtracts a constant from the energy. This
variant subtracts the tangent to the Morse curve at the cutoff $c$.

With $x=\exp[-\alpha(r-r_0)]$, $U(r)=D x(x-2)$ and $q=x(c)$,
the cutoff slope is $g=2D\alpha q(1-q)$. For $0<r<c$ the energy and
outward radial force at unit weight are

$$
E(r)=U(r)-U(c)-(r-c)g,\qquad F_r=2D\alpha x(x-1)+g.
$$

Both are zero for $r\ge c$. At the bare equilibrium separation $r_0$
the shifted force is $g$. For $D>0$ and $q<1/2$ the minimum moves to
$r_*=r_0-\log(1-q)/\alpha$. A shorter cutoff with $q\ge1/2$ leaves no
interior minimum.

Supply a nonnegative depth in energy units, a positive inverse width
in inverse length, and positive distances in the run's length units.
For several types, give one row per unordered pair of zero-based
`atoms.type_id` values, including every cross interaction. The fourth
entry overrides the default cutoff. The example uses eV and Å.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.ortho([24.0, 24.0, 24.0])
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
atoms.insert("mass", np.array([39.948, 39.948]))
atoms.insert("x", np.array([2.0, 6.0]))
atoms.insert("y", np.array([3.0, 3.0]))
atoms.insert("z", np.array([4.0, 4.0]))
frame["atoms"] = atoms

coeffs = {
    (0, 0): (0.0104, 1.4, 3.8, 8.0),
    (1, 0): (0.0124, 1.3, 3.9),
    (1, 1): (0.009, 1.5, 3.7, 7.75),
}
pair = atv.potentials.pair.MorseSmoothLinear(coeffs, cutoff=8.5)
ev = atv.Evaluate(device="cpu", units="metal")
ev.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3))
ev.set_evaluator(pair)
ev.run(frame)
print(frame.meta["energy_pair"], frame["atoms"]["fx"])
```

Register a neighbor list covering `pair.cutoff`, the largest resolved
radius. Inspect the rows with `pair.coeffs`. The uniform constructor
reports its row under `(0, 0)` and needs no type column. Both constructors
accept `special=(1, 1, 1)` for 1–2, 1–3 and 1–4 weights in $[0,1]$.
A zero depth or weight disables the interaction. Other coincident sites
raise `RuntimeError` because the radial direction is undefined.

#### Born repulsion and a Gaussian well

The Bomont–Bretonnet potential (J. Chem. Phys. **124**, 054504, 2006) uses
$B=A_0 e^{-αr}$ and $G=A_1 e^{-β(r-r_0)^2}$. Inside the common cutoff,
$U=B-G$ and the outward radial force is $αB-2β(r-r_0)G$. With positive
amplitudes the Gaussian pulls toward $r_0$ from either side. Energy and
force are zero at and beyond the cutoff. Set `energy_shift=True` to
subtract $U(r_c)$ inside it without changing forces. The default is unshifted.
There is no tail correction.

Use run units of energy for both amplitudes and length for `r0` and
`cutoff`. Positive `alpha` and `beta` have units of inverse length and inverse
length squared. Pass five coefficients followed by the cutoff for a uniform
interaction, or supply every unordered pair of zero-based `atoms.type_id`
values once. There is no mixing. The optional `special=(1, 1, 1)` weights
scale energy and force for 1–2, 1–3 and 1–4 neighbours. Each weight must
lie in $[0, 1]$. A zero weight excludes the pair, even at coincidence.

When two distinct sites coincide, evaluation raises `RuntimeError` for
a nonexcluded pair if $A_0 \ne 0$ or if both $A_1 \ne 0$ and $r_0 \ne 0$.
A pure Gaussian centred at zero ($A_0 = 0$, $r_0 = 0$) has finite energy
and zero force there.

The read-only properties `coeffs`, `cutoff`, `energy_shift` and `special`
report the settings. `coeffs` returns a copy of the uniform row or a
dictionary with one row per type pair, smaller type ID first.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
atoms.insert("x", np.array([1.0, 3.3]))
for axis in "yz":
    atoms.insert(axis, np.full(2, 3.0))
frame["atoms"] = atoms
coeffs = {
    (0, 0): (85, 1.8, 0.8, 3.4, 1.85),
    (0, 1): (100, 2, 1, 4, 2),
    (1, 1): (110, 2.15, 1.2, 3.6, 2.15),
}
ev = atv.Evaluate(device="cpu", units="lj")
ev.set_neighbor(atv.neighbor.NeighborList(5, 0.3))
pair = atv.potentials.pair.BornGauss(coeffs, 5)
print(pair.coeffs[0, 1], pair.energy_shift)
ev.set_evaluator(pair)
ev.run(frame)
print(frame.meta["energy_pair"])  # 0.30750724839232724
```

For an additional $-1/r^6$ dispersion term, register this second evaluator
before `ev.run(frame)`. It has its own shift setting.

```python
ev.set_evaluator(
    atv.potentials.pair.Born(
        [0, 0, 1],
        [0, 1, 1],
        [0] * 3,
        [1] * 3,
        [0] * 3,
        [1] * 3,
        [0] * 3,
        5,
        energy_shift=False,
    )
)
```

#### Pair tables

Use `atv.potentials.pair.Table` with local
`Evaluate` or `MD`. Supply at least two increasing positive radii, energies
and radial forces in the run's units. Positive force means repulsion.
The three columns must be finite and equally long. For example, evaluate
two particles at distance 2 in reduced units.

```python
import atomiverse as atv
import molpy
import numpy as np
from atomiverse.neighbor import NeighborList

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
atoms.insert("x", np.array([4.0, 6.0]))
atoms.insert("y", np.full(2, 4.0))
atoms.insert("z", np.full(2, 4.0))
frame["atoms"] = atoms

pair = atv.potentials.pair.Table([1, 3], [1, 9], [2, 12], length=2)
driver = atv.Evaluate(device="cpu", units="lj")
driver.set_neighbor(NeighborList(pair.cutoff, 0.3))
driver.set_evaluator(pair)
driver.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"])  # 4.0 and [-5.5, 5.5]
```

`length` is the number of internal nodes (at least two), equally spaced
in squared distance. Energy and force divided by radius are interpolated
independently on that grid. For LAMMPS R tables supply evenly spaced
radii. Set `rsq=True` for RSQ tables to regenerate radii from the endpoints.
The default `interpolation="linear"` uses the columns directly for an RSQ
table with matching length and full range.
Otherwise clamped cubic splines in radius resample both columns. Endpoint
energy slopes are minus the supplied radial forces. Optional
`fprime=(left, right)` gives force slopes in energy per length squared.
Omit it to use the two endpoint secants.

An active pair below the first radius raises an error. The optional
`cutoff` must exceed the first radius and cannot exceed the last.
Pairs at or beyond it contribute zero. Pass `special=(0, 0, 0.5)`
to exclude 1–2 and 1–3 pairs before checking distances and halve 1–4
contributions. Each weight is in [0, 1] and defaults to one.

For typed coefficients use `atv.potentials.pair.Table(coeffs, length)`. Map every
unordered pair of zero-based `atoms.type_id` values through the largest
type exactly once to `(radii, energy, force, cutoff, fprime, rsq)`.
Use `None` for default cutoff or slopes. There is no mixing. Cover the
largest radius returned by `pair.cutoff` with the neighbor list.
For either constructor, the read-only property `pair.interpolation`
reports `"linear"` (the default) or `"spline"`.

Choose `interpolation="spline"` for a clamped cubic lookup in
$q=r^2$ for every type pair. This mode always fits the input columns in
radius first, including matching RSQ tables. It then fits energy and
$G=F/r$ independently in $q$. The force on the first atom is
$G(\mathbf r_i-\mathbf r_j)$ in the nearest image. It can differ from
the negative gradient of the interpolated energy. Check the consistency
of the two input columns before using a table for energy conservation.

At each end of the lookup grid the energy slope is $-G/2$. A supplied
force slope $F'$ gives $dG/dq=(F'-G)/(2q)$ at the first radius and, for a
full table, the last radius. With no slopes, or at a shortened outer cutoff,
the corresponding slope comes from a one-sided secant over one tenth of
a lookup interval in $q$. The supplied outer slope still shapes the
initial radial spline.

For example, use the two-atom frame above with different tables for like
and unlike pairs. The cross table has a shorter cutoff.

```python
like = ([1, 2, 3], [4, 2.5, 0], [1, 2, 3], None, (1, 1), False)
cross = ([1, 2, 3], [5.25, 2.25, -2.75], [2, 4, 6], 2.5, (2, 2), False)
pair = atv.potentials.pair.Table({(0, 0): like, (0, 1): cross, (1, 1): like}, length=64, interpolation="spline")
assert pair.interpolation == "spline"
driver = atv.Evaluate(device="cpu", units="lj")
driver.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3))
driver.set_evaluator(pair)
driver.run(frame)
np.testing.assert_allclose(frame.meta["energy"], 2.25)
```

#### Tabulated three-body interactions

Use `atv.potentials.pair.ThreeBodyTable(mapping, tables)` to supply independent
forces and energies for a centre and two neighbours. The following example
has one contributing triplet. Its two legs have length 2 Å and their endpoints
lie 4 Å apart, beyond the 3 Å leg cutoff.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
atoms.insert("x", np.array([6.0, 4.0, 8.0]))
atoms.insert("y", np.full(3, 6.0))
atoms.insert("z", np.full(3, 6.0))
frame["atoms"] = atoms

# N = 2 gives three radial pairs and four angular bins per pair.
rows = [(0.1, 0.1, -0.1, 0.0, -0.1, 0.0, 0.25)] * 12
term = atv.potentials.pair.ThreeBodyTable({0: "A"}, {("A", "A", "A"): (3.0, 2, 1.0, 3.0, rows)})
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
driver.set_evaluator(term)
driver.run(frame)
assert frame.meta["energy_pair"] == 0.25
```

Map each nonnegative `type_id` to a label. Labels may repeat. Supply a
`(cut, N, rmin, rmax, rows)` tuple for every ordered label triple
`(I, J, K)`, including both orders of unlike neighbours. All lengths are
in run units. An image of J at centre I enters strictly inside the cutoff
of `(I, J, J)`. The mixed cutoff contributes to the required list coverage.
There is no additional cutoff between neighbours or two-body energy.

The lower neighbour tag selects J. Images sharing a tag use lexicographic
displacement order. For order-sensitive data this can differ from programs
that follow neighbour-list order. Supply exchange-consistent tables when
the answer should be invariant to renumbering.

Each radial axis has $N \ge 2$ equally spaced knots from positive `rmin` to
`rmax`. For each first radial index, enumerate the second index in ascending
order, starting at the first index for like neighbours and at zero otherwise.
For each pair supply $2N$ angle midpoints in ascending order from 0° to 180°.
This takes $N^2(N+1)$ rows for like neighbours and $2N^3$ otherwise.
The linear table convention selects the nearest sample. Both outer half
intervals include their endpoints. A positive leg length outside these
intervals gives zero contribution. Every leg inside a positive cutoff must
have positive length. Coincident atoms raise `ValueError` even outside the
sampled interval or when the centre has no second neighbour.
Subtracting $10^{-8}$ in length units or degrees before binning assigns
interior ties to the lower bin.

Each row is `(f11, f12, f21, f22, f31, f32, U)`. With the table already
selected, order the displacement vectors $a,b$ by increasing length, keeping
tag order on a tie. Their lengths index the two radial axes. The centre,
first radial neighbour and second radial neighbour receive respectively
$a f_{11}+b f_{12}$, $a f_{21}+(b-a) f_{22}$ and $b f_{31}+(b-a) f_{32}$.
Coefficients have units of energy per length squared. The extensive virial
uses the outer products of each leg with its neighbour force. Each triplet
adds $U$ once. Choose balanced coefficients for momentum conservation.
The tabulated forces need not differentiate the piecewise constant energy.

#### ZBL nuclear repulsion

Use `atv.potentials.pair.ZBL(inner, outer)` for
short-range nuclear collisions. Both lengths use the run units and must
satisfy `0 < inner < outer`. Supply physical units or a physical reference
for reduced units. Each atom needs an integer `atomic_number` from 1 to 118.
Partial charges, force-field types, dielectric screening and special-bond
weights do not scale this interaction. Coincident nuclei raise an error.

The bare interaction is \(V(r)=k_e e^2 Z_i Z_j \phi(r/a)/r\), with
\(a=0.46850\,\mathrm{Å}/(Z_i^{0.23}+Z_j^{0.23})\) and
\(\phi(x)=0.02817e^{-0.20162x}+0.28022e^{-0.40290x}
+0.50986e^{-0.94229x}+0.18175e^{-3.19980x}\).
A constant shifts the core energy. Starting at `inner`, a quartic
correction brings energy, force and curvature smoothly to zero at
`outer`. At and beyond `outer` the pair contributes exactly zero. Just
inside it, direct screening exponentials and the LAMMPS metal operation
order preserve the small residual before conversion to run units.
Use a neighbor list covering `outer` with Evaluate or local MD.

```python
import atomiverse as atv
import molpy
import numpy as np
from atomiverse.neighbor import NeighborList

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("mass", np.array([16.0, 28.0]))
atoms.insert("atomic_number", np.array([8, 14], dtype=np.uint64))
atoms.insert("x", np.array([4.0, 4.75]))
atoms.insert("y", np.array([4.0, 4.5]))
atoms.insert("z", np.array([4.0, 4.25]))
frame["atoms"] = atoms
pair = atv.potentials.pair.ZBL(inner=1.0, outer=3.0)
sim = atv.Evaluate(device="cpu", units="metal")
sim.set_neighbor(NeighborList(pair.cutoff, 0.3))
sim.set_evaluator(pair)
sim.run(frame)
print(frame.meta["energy"])  # eV
```

#### Pirani pairs

Use `atv.potentials.pair.LJPirani` when the repulsive exponent changes
with distance. The following example evaluates two sites at the reference
separation in reduced units.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(24.0)
atoms = molpy.Block()
atoms.insert("x", np.array([2.0, 3.0]))
atoms.insert("y", np.array([3.0, 3.0]))
atoms.insert("z", np.array([4.0, 4.0]))
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
frame["atoms"] = atoms

pair = atv.potentials.pair.LJPirani(4, 8, 6, 1.0, 1.25, cutoff=9.0)
print(pair.coeffs[0, 0])  # [4.0, 8.0, 6.0, 1.0, 1.25, 9.0]
sim = atv.Evaluate(device="cpu", units="lj")
sim.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3))
sim.set_evaluator(pair)
sim.run(frame)
print(frame.meta["energy"])  # -1.25
```

The arguments are `alpha, beta, gamma, rm, epsilon, cutoff`. The first
three are dimensionless, `rm` and `cutoff` are lengths and `epsilon` is
an energy in the run's units. All must be finite. Require positive lengths
and `gamma`, and nonnegative `epsilon`. With $q=(r/r_m)^2$,
$n=\beta+\alpha q$, $L=-\log(q)/2$ and $g=\gamma$, the unshifted
potential of Pirani et al. (*Phys. Chem. Chem. Phys.* **10**, 5489–5503,
2008) is

$$
H=\frac{e^{nL}-e^{gL}}{n-g},\qquad U=\epsilon(gH-e^{gL}).
$$

The force on the first site is $-\partial U/\partial\log r$ times
$(\mathbf r_i-\mathbf r_j)/r^2$. Its derivative includes
$\partial n/\partial\log r=2\alpha q$. At $n=g$ the continuous limits are
$H=L e^{gL}$ and $\partial H/\partial n=L^2 e^{gL}/2$.
For $(\alpha,\beta,\gamma)=(0,12,6)$ this is the ordinary 12–6 well
with its minimum at `rm`. Choose exponents appropriate for a repulsive core.
Arbitrary slopes and intercepts can give an unbounded potential. Powers
and the requested energy offset must fit in floating-point range.

For mixed systems use `LJPirani(coeffs, cutoff)`. Supply every unordered pair
of zero-based `atoms.type_id` values once, including diagonals. Each
`coeffs[(i, j)]` holds the first five arguments and optionally a pair cutoff.
There is no mixing or tail correction. The read-only `pair.cutoff` is the
largest resolved radius. Pairs at or beyond their own cutoff contribute zero.
Both constructors accept `shift=True` to subtract each cutoff energy without
changing forces, and `special=(1, 1, 1)` to weight 1–2, 1–3 and 1–4 energies,
forces and virials in the range [0, 1]. The default is unshifted.
Coincident sites raise an error unless the weight or well depth is zero.
For local dynamics mount the same pair and a covering list on `atv.md.MD`.

Read `pair.shift` and `pair.special` to inspect the shift flag and weights.
`pair.coeffs` returns a copy of the wells in run units, with each resolved
cutoff in the sixth position. A uniform well uses the key `(0, 0)`. A typed
table keeps the keys you supplied, so an override for `(1, 0)` is available
at `pair.coeffs[1, 0][5]`. These properties are read-only.

#### Soft-core class-II 9–6 pairs

Use `atv.potentials.pair.LJClass2Soft(epsilon, sigma, cutoff, lambda_=0.375)`
to couple every pair equally. At full coupling (`lambda_=1`, the default),
`epsilon` is the well depth in run energy units and `sigma` is the distance
at the minimum in run length units. The unshifted energy inside the cutoff is

$$
D = (r/\sigma)^6 + \alpha(1-\lambda)^2, \qquad
U = \epsilon\lambda^n (2D^{-3/2} - 3/D).
$$

Use finite, positive `alpha` and `n` (defaults 0.5 and 2), positive lengths,
nonnegative well depths and couplings in [0, 1]. Zero coupling turns off the
interaction. Below full coupling, overlapping sites have finite energy and
zero force. At full coupling the ordinary 9–6 potential is singular there,
so coincident interacting sites raise an error.

For mixtures, supply one diagonal per `type_id` starting at zero. Each
row holds `[epsilon, sigma, lambda]` and an optional cutoff. The example
uses the default cutoff for type 1 and mixes the cross term across a
periodic boundary.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.ortho([12.0, 13.0, 14.0])
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
atoms.insert("mass", np.ones(2))
atoms.insert("x", np.array([0.25, 11.25]))
atoms.insert("y", np.array([2.0, 2.375]))
atoms.insert("z", np.array([3.0, 3.625]))
frame["atoms"] = atoms

pair = atv.potentials.pair.LJClass2Soft(
    coeffs={(0, 0): [0.8, 1.05, 0.375, 2.75], (1, 1): [1.3, 0.95, 0.375]},
    cutoff=3.0,
    shift=True,
)
print(pair.coeffs[1, 1], pair.default_cutoff, pair.cutoff)
driver = atv.Evaluate(device="cpu", units="lj")
driver.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3))
driver.set_evaluator(pair).run(frame)
print(frame.meta["energy_pair"], frame.meta["stress"])
```

Read the original well parameters through `epsilon`, `sigma` and `lambda_`,
even at zero coupling. For typed wells those three properties are `None`.
`coeffs` returns a copy of the supplied rows before mixing, with the smaller
type first in each key. A uniform well uses the key `(0, 0)`.
`default_cutoff` holds the input radius and `cutoff` the largest resolved
radius. Both forms expose `alpha`, `n`, `shift` and `special` as read-only properties.

Missing cross terms require equal diagonal couplings. With
$S=\sigma_i^6+\sigma_j^6$, the mixed distance is $(S/2)^{1/6}$ and the
depth is $2\sqrt{\epsilon_i\epsilon_j}\,\sigma_i^3\sigma_j^3/S$.
Cutoffs mix by the same sixth-power rule as distances. Supply a cross row
such as `(0, 1): [0.9, 1.125, 0.625, 2.25]` once to override both directions.

Use a neighbor list covering `pair.cutoff` with either `Evaluate` or local
`atv.md.MD`. Pairs at or beyond their own cutoff contribute zero.
`shift=True` subtracts the energy at each cutoff and leaves forces unchanged.
There is no tail correction. The three `special` weights for 1–2, 1–3 and
1–4 bonded neighbors default to one. Values in [0, 1] scale the shifted
energy, force and extensive virial together.

#### Short-range Gaussian wells

Use `atv.potentials.pair.Gauss(amplitude, B, cutoff)` for a uniform
interaction. The signed amplitude $A$ has units of energy. Positive $A$
attracts, negative $A$ repels and zero turns the interaction off.
The decay coefficient $B$ must be positive and has units of inverse length
squared. The well uses no charges or self energy.

For $r < r_c$, the energy and the force on site $i$ are

$$
U = -A e^{-B r^2} + C, \qquad
\mathbf F_i = -2 A B e^{-B r^2} (\mathbf r_i - \mathbf r_j).
$$

At and beyond the cutoff both vanish. Distinct coincident sites have
finite energy and zero force. The default is $C=0$. Setting `shift=True`
uses $C=A e^{-B r_c^2}$, so the energy approaches zero continuously
without changing the force or virial. Three `special` weights in $[0,1]$
scale shifted energy, force and virial at one, two and three bonds of
separation. All default to one.

For mixtures, pass a dictionary mapping unordered pairs of zero-based
`type_id` values to `[A, B]` or `[A, B, cutoff]`. Supply all diagonals from
type zero. Explicit cross terms take precedence. For missing pairs,
mix the widths $s_i=1/\sqrt{2B_{ii}}$ and the cutoffs by the same rule,
then set $B_{ij}=1/(2s_{ij}^2)$. The default `geometric` uses geometric
means, `arithmetic` uses arithmetic means and `sixthpower` takes the
sixth root of the mean sixth power. The mixed amplitude has magnitude
$\sqrt{|A_{ii}A_{jj}|}$, multiplied for `sixthpower` by
$2s_i^3s_j^3/(s_i^6+s_j^6)$. It is negative if either diagonal is negative.

Read `pair.amplitude` and `pair.B` for a uniform well. Both are `None` for
typed wells. `pair.coeffs` returns a copy of the input rows before mixing,
with the smaller type first and key `(0, 0)` for a uniform well.
`pair.default_cutoff` is the input radius before overrides. The settings
`pair.mix`, `pair.shift` and `pair.special` are also read-only.

Register a neighbor list covering `pair.cutoff`, the largest resolved
radius in run length units, before adding the skin. This example evaluates
a mixed well and advances the same frame in local MD.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12)
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
atoms.insert("mass", np.ones(2))
for axis, values in zip("xyz", [[4.0, 5.0], [4.0, 4.0], [4.0, 4.0]], strict=True):
    atoms.insert(axis, np.array(values))
    atoms.insert("v" + axis, np.zeros(2))
    atoms.insert("i" + axis, np.zeros(2, dtype=np.int32))
frame["atoms"] = atoms

coeffs = {(0, 0): [1.7, 0.49], (1, 1): [-0.85, 1.21, 2.5]}
pair = atv.potentials.pair.Gauss(coeffs, cutoff=3.0, shift=True)
print(pair.coeffs, pair.mix, pair.shift, pair.special)
driver = atv.Evaluate(device="cpu", units="lj")
driver.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3))
driver.set_evaluator(pair)
driver.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"])

md = atv.md.MD(device="cpu", units="lj")
md.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3))
md.set_evaluator(atv.potentials.pair.Gauss(coeffs, cutoff=3.0, shift=True))
md.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
md.run(frame, 10)
```

#### Uhlenbeck–Ford reference fluid

Use `atv.potentials.pair.UhlenbeckFord(epsilon, sigma, cutoff)` for a
repulsive fluid with the same parameters for every pair. The
[scaled Uhlenbeck–Ford model](https://doi.org/10.1103/PhysRevE.96.032115)
has energy $U(r)=-\epsilon\ln(1-\exp[-(r/\sigma)^2])$ below the cutoff.
Supply a finite, nonnegative energy scale `epsilon` and finite positive
lengths `sigma` and `cutoff` in the units of the run. At and beyond the
cutoff the energy and force are zero. The default is unshifted.
`shift=True` subtracts $U(r_c)$ inside each cutoff without changing the
force. There is no tail correction or time-dependent force scaling.

For a mixture, give one diagonal row for every `type_id` starting at zero.
Each row holds `[epsilon, sigma]` and optionally a third value overriding
the default cutoff. Missing cross pairs use the geometric mean of each
diagonal parameter, including the two radii. Add a row such as
`(0, 1): [0.9, 1.125, 2.25]` to override both directions.

These four sites interact across the periodic boundary in reduced units.
The neighbor list must cover `pair.cutoff`, the largest resolved radius.

```python
import molpy
import numpy as np

import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.ortho([12.0, 13.0, 14.0])
atoms = molpy.Block()
atoms.insert("x", np.array([0.25, 11.25, 1.625, 11.75]))
atoms.insert("y", np.array([2.0, 2.375, 2.75, 3.875]))
atoms.insert("z", np.array([3.0, 3.625, 2.5, 2.75]))
atoms.insert("mass", np.ones(4))
atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
atoms.insert("type_id", np.array([0, 1, 0, 1], dtype=np.uint64))
frame["atoms"] = atoms

pair = atv.potentials.pair.UhlenbeckFord(
    coeffs={(0, 0): [0.8, 0.85, 2.75], (1, 1): [1.3, 1.25]},
    cutoff=3.0,
    shift=True,
)
driver = atv.Evaluate(device="cpu", units="lj")
driver.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3))
driver.set_evaluator(pair).run(frame)
print(frame.meta["energy_pair"])  # about 0.500626631
print(frame.meta["stress"])  # extensive pair virial, xx yy zz xy xz yz
```

Local `atv.md.MD` uses the same setters. Give each driver its own pair and
list. The optional `special=(1, 1, 1)` weights for 1–2, 1–3 and 1–4 neighbors
lie in [0, 1] and scale energy, force and virial together. A zero weight
or zero strength disables the interaction. Other coincident sites raise
`RuntimeError` because the energy diverges at zero separation.

The read-only `coeffs` property returns a copy of the input rows with the
smaller type first. `default_cutoff` gives the input radius. For a uniform
pair, read `epsilon` and `sigma` directly. Both are `None` for a mixture.

#### Buffered 14-7 pairs

Use `atv.potentials.pair.Buffered147` for the van der Waals term of
AMOEBA in a local `Evaluate` or `md.MD` run. Supply any bonded,
electrostatic and polarization terms separately. The example uses Å and
kcal/mol in `real` units. The hydrogen site lies 91% of the way from its
oxygen to its nucleus. The third atom probes the pair interaction.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "real"
frame.box = molpy.Box.from_lengths_tilts([30.0] * 3, [0.0] * 3)
atoms = molpy.Block()
atoms.insert("tag", np.array([11, 14, 20], dtype=np.int32))
atoms.insert("type_id", np.array([1, 2, 1], dtype=np.uint64))
atoms.insert("mass", np.array([15.995, 1.008, 15.995]))
atoms.insert("x", np.array([4.0, 4.96, 8.1]))
atoms.insert("y", np.full(3, 3.0))
atoms.insert("z", np.full(3, 3.0))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in [("atomi", 0), ("atomj", 1), ("type_id", 1)]:
    bonds.insert(key, np.array([value], dtype=np.uint64))
frame["bonds"] = bonds

pair = atv.potentials.pair.Buffered147({1: (3.405, 0.110), 2: (2.655, 0.0135, 0.91)}, 9.0, bond_bound=1.2)
driver = atv.Evaluate(units="real")
driver.set_neighbor(atv.neighbor.NeighborList(pair.neighbor_cutoff, 2.0))
driver.set_evaluator(pair)
driver.run(frame)
print(frame.meta["energy_pair"], frame["atoms"]["fx"])
```

Map every `type_id` to an R-min diameter, a nonnegative well depth and
an optional reduction factor $k$. Diameters use the cubic mean
$R=(D_i^3+D_j^3)/(D_i^2+D_j^2)$ and depths use the HHG rule
$4\epsilon_i\epsilon_j/(\sqrt{\epsilon_i}+\sqrt{\epsilon_j})^2$
with zero depth for two zeros. To replace both mixed values, pass
`overrides={(1, 2): (3.03, 0.052)}` with the full pair distance and
depth. Convert sigma inputs to diameters by multiplying by $2^{1/6}$.

With $0<k<1$, supply Frame bonds using zero-based row indices and unique
atom tags. Python builds the special list automatically when importing
bonds. In C++, call `frame.build_special_list()` after adding or changing
bonds and before evaluation. If a bond owner has an empty first shell,
setup rejects the frame when reduction or special scaling needs the list.

A singly bonded atom receives fraction $k$ of the site force
and its parent receives the rest. Atoms with other coordination keep their
nuclear sites, as do omitted reductions, parameter-file zeros and $k=1$.
Set `bond_bound` to cover the longest reduced bond throughout the run.
The evaluator checks this bound using minimum images. Its
`neighbor_cutoff` pads `cutoff` by twice the largest possible site shift
before adding the list skin.

The default `special=(0, 0, 1, 1)` scales 1–2 through 1–5 pairs by
shortest bond path on the original atoms. The site energy follows Halgren
(JACS 114, 7827, 1992) with buffer constants 0.07 and 0.12. A quintic
switch brings energy and force smoothly to zero between `taper`
(default 0.9 times the cutoff) and `cutoff`. The virial uses site
separations. Interacting sites must be distinct.

Read the supplied `coeffs`, `overrides`, `bond_bound`, `cutoff` and `special`
as read-only properties. `pair.taper` gives the resolved switch onset,
8.1 Å in this example.

#### Mie pairs

For a local CUDA run, use `atv.Evaluate(device="cuda", units="lj")` in the
example below or pass the same evaluator to `atv.md.MD(device="cuda", units="lj")`.
Use one device and a neighbor list covering the largest pair cutoff.
The typed form requires `atoms.type_id`. The uniform form ignores it.
For CUDA MD, call `driver.set_thermo(1, keywords=["step", "pe", "press"])` to request the pressure virial
at every step, including step zero.

Use `atv.potentials.pair.MieCut(epsilon, sigma, n, m, cutoff)` for a uniform Mie potential.
The unshifted well has depth `epsilon` in run energy units and crosses zero
at `sigma` in run length units. Require finite values, `epsilon >= 0`,
positive lengths and dimensionless exponents `n > m > 0`. The 12–6 choice
gives Lennard-Jones. Pairs at or beyond their cutoff contribute zero.
Distinct sites at the same position raise a singular interaction error
unless their well depth or special-bond weight is zero.
The default is unshifted. Set `shift=True` to subtract the cutoff energy
without changing forces. There is no tail correction.
For steep interactions such as `pair.MieCut(1, 4, 520, 6, 5)`, the evaluator
can use powers of `sigma / r` even when `sigma**n` overflows. If the ratio power
itself overflows, the evaluator combines it with the well depth in log
space. The normalization and any requested cutoff shift must remain finite.

For mixtures, key the coefficients by pairs of `atoms.type_id`. Supply
every diagonal from zero through the largest type. Each row takes
`[epsilon, sigma, n, m]` and an optional fifth value for its cutoff.
A cross row overrides mixing in both directions. List it only once.

```python
import atomiverse as atv
import molpy
import numpy as np
from atomiverse.neighbor import NeighborList

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
atoms.insert("x", np.array([4.0, 5.2]))
atoms.insert("y", np.array([4.0, 4.0]))
atoms.insert("z", np.array([4.0, 4.0]))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
    bonds.insert(key, np.array([value], dtype=np.uint64))
frame["bonds"] = bonds

pair = atv.potentials.pair.MieCut(
    {(0, 0): [1.2, 0.93, 13.5, 5.25, 2.5], (1, 1): [0.7, 1.1, 10.2, 6.3]},
    cutoff=3.0,
    mix="geometric",
    shift=True,
    special=(0.25, 0.5, 0.75),
)
driver = atv.Evaluate(device="cpu", units="lj")
driver.set_neighbor(NeighborList(pair.cutoff, 0.3))
driver.set_evaluator(pair)
driver.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"])
```

The default `geometric` rule uses geometric means throughout.
`arithmetic` keeps the geometric mean for epsilon and averages sigma,
both exponents and the cutoff arithmetically. It averages the exponent
gaps separately so adjacent exponents retain the well depth.
`sixthpower` takes the
sixth root of the mean sixth power for those four quantities and multiplies
the geometric epsilon by 2 σᵢ³ σⱼ³ / (σᵢ⁶ + σⱼ⁶).
For very different sizes, the rule scales the well depth one factor at a
time so that underflow of the cubed size ratio cannot erase the interaction.
The three `special` weights apply to atoms separated by one, two or three
bonds. They default to one. The example uses zero-based atom rows in
`frame["bonds"]`, so the two sites receive a quarter of the shifted pair
energy, force and virial. Set a weight to zero to exclude that shell.
The bonds define connectivity here and contribute no bond energy.
Local `MD` accepts the same evaluator and requires a neighbor list covering
`pair.cutoff`, the largest interaction radius. Launcher serialization is
unsupported.

#### SDK pairs

Use `atv.potentials.pair.SDK(epsilon, sigma, cutoff)` for a uniform 9–6 well.
For a mixture, pass a dictionary and a default cutoff. Give every unordered
pair of zero-based `atoms.type_id` values once, including the diagonals.
There is no mixing rule. A row holds `(label, epsilon, sigma)` and may end
with a cutoff override. Choose `lj9_6`, `lj12_4`, `lj12_5` or `lj12_6` per
row. Omitting the label selects 9–6.

For powers $n,m$ in the label, the unshifted potential inside the cutoff is

$$
U(r) = \frac{n}{n-m}\left(\frac{n}{m}\right)^{m/(n-m)}
\epsilon\left[(\sigma/r)^n-(\sigma/r)^m\right].
$$

The minimum is $-\epsilon$ at $r=\sigma(n/m)^{1/(n-m)}$. Supply finite
values in run units, with nonnegative well depth and positive zero crossing
and cutoff. The pair contributes zero at and beyond its cutoff. By default
the energy is unshifted. Set `shift=True` to subtract each pair's cutoff
energy without changing its force. There is no tail correction.

With `MD` or `Evaluate`, cover the largest radius with the neighbor list.
For bonded systems, supply the frame's `bonds` block. Each `special` weight
is in [0, 1] and defaults to one. For example, `special=(0, 0.25, 0.75)`
excludes 1–2 pairs and scales the shifted energy, force and virial of 1–3
and 1–4 pairs by 0.25 and 0.75. Active pairs require distinct positions.
Register `potentials.angle.SDK` separately for bonded repulsion. Its endpoint
cutoff stays at the minimum regardless of the pair cutoff.

```python
import atomiverse as atv
import molpy
import numpy as np
from atomiverse.neighbor import NeighborList

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
atoms.insert("x", np.array([4.0, 5.2]))
atoms.insert("y", np.array([4.0, 4.0]))
atoms.insert("z", np.array([4.0, 4.0]))
frame["atoms"] = atoms

pair = atv.potentials.pair.SDK(
    {
        (0, 0): [1, 1],
        (1, 0): ("lj12_5", 1.2, 0.95, 2.5),
        (1, 1): ("lj12_4", 0.8, 1.1),
    },
    cutoff=3.0,
    shift=True,
)
driver = atv.Evaluate(device="cpu", units="lj")
driver.set_neighbor(NeighborList(pair.cutoff, 0.3))
driver.set_evaluator(pair)
driver.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"])
```

#### Tabulated bonds

Use `atv.potentials.bond.Table` with `atv.Evaluate` or `atv.md.MD`.
Each zero-based bond type selects one row in each
array. Give at least two strictly increasing nonnegative radii per row,
with matching energies and signed radial forces. Positive forces push
atoms apart. Use the run’s length, energy and energy/length units.
The example evaluates a quadratic potential at 1.625 Å, halfway between
two lookup points.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("x", np.array([4.0, 5.625]))
atoms.insert("y", np.full(2, 4.0))
atoms.insert("z", np.full(2, 4.0))
atoms.insert("mass", np.ones(2))
frame["atoms"] = atoms
bonds = molpy.Block()
bonds.insert("atomi", np.array([0], dtype=np.uint32))
bonds.insert("atomj", np.array([1], dtype=np.uint32))
bonds.insert("type_id", np.array([0], dtype=np.uint32))
frame["bonds"] = bonds

driver = atv.Evaluate(device="cpu", units="metal")
driver.set_evaluator(
    atv.potentials.bond.Table(
        radii=[[1.0, 1.5, 2.0]],
        energies=[[0.25, 0.0, 0.25]],
        forces=[[1.0, 0.0, -1.0]],
        points=5,
        fp=[(-2.0, -2.0)],
        interpolation="spline",
    )
)
driver.run(frame)
print(frame.meta["energy_bond"])  # 0.015625 eV at 1.625 Å
```

The constructor fits separate cubic splines for energy and force and
samples them at `points` equally spaced radii (at least three). Endpoint
energy slopes are minus the supplied forces. The optional `fp` gives two
force slopes per type in energy/length². Omit it or use `None` for a row
to use the adjacent secants of the original force data.

The default `interpolation="linear"` joins the resampled values by straight
lines. With `interpolation="spline"`, the constructor fits a second pair of
clamped cubics on the uniform grid, retaining the endpoint slope rules.
Both modes interpolate energy and force independently in distance.
Inconsistent input can give a force different from the negative energy
derivative. Read the selected mode from `table.interpolation`.

Use positive minimum-image distances in the sampled range. Both modes
allow excursions of less than one grid spacing past either endpoint.
For spline lookup, Atomiverse continues the first or last cubic, including
above the upper endpoint. Exactly one spacing outside, larger excursions,
and coincident atoms raise a run error.

#### Exponential shifted-cosine torsions

Use `atv.potentials.dihedral.CosineShiftExp(umin, phi0, a)` with
`atv.Evaluate` or `atv.md.MD` to set the depth, phase and width of a
torsion well independently. Supply three nonempty, equally sized tables
of finite values indexed by zero-based dihedral `type_id`. Use run energy
units for `umin`, radians for `phi0` and dimensionless values for `a`.

For consecutive minimum-image bonds $b_1,b_2,b_3$ from $i$ to $l$,
$\phi$ is the signed right-handed rotation from $b_1\times b_2$ to
$b_2\times b_3$ about $b_2$. Both planes must be defined. Cis and trans
are valid and can carry torque when the phase is shifted.

$$
h=\frac{1+\cos(\phi-\phi_0)}{2},\qquad
U=-U_{\min}\frac{\exp(a h)-1}{\exp(a)-1}.
$$

With positive `umin`, the energy is $-U_{\min}$ at the reference phase
and zero half a turn away. Positive `a` narrows the well and negative
`a` broadens it. At zero, $U=-U_{\min} h$. Forces follow the derivative
of this energy even for $0<|a|<0.001$, where the small-parameter
approximation in LAMMPS 22 Jul 2025 Update 4 gives a different torque.

This example puts a 90° torsion at its minimum. The central bond crosses
the periodic x boundary.

```python
from math import radians

import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("x", np.array([11.5, 11.5, 0.5, 0.5]))
atoms.insert("y", np.array([6.0, 5.0, 5.0, 5.0]))
atoms.insert("z", np.array([4.0, 4.0, 4.0, 5.0]))
atoms.insert("mass", np.ones(4))
frame["atoms"] = atoms
torsions = molpy.Block()
for row, axis in enumerate("ijkl"):
    torsions.insert("atom" + axis, np.array([row], dtype=np.uint32))
torsions.insert("type_id", np.array([0], dtype=np.uint32))
frame["dihedrals"] = torsions

driver = atv.Evaluate(device="cpu", units="lj")
driver.set_evaluator(atv.potentials.dihedral.CosineShiftExp([2.0], [radians(90)], [2.5]))
driver.run(frame)
print(frame.meta["energy_dihedral"])  # -2.0
```

#### Restricted squared-cosine torsions

Use `atv.potentials.dihedral.CosineSquaredRestricted(K, phi0)` with
`atv.Evaluate` or `atv.md.MD` to keep a chain away from planar
configurations. The restricted torsion of Bulacu et al. (JCTC **9**,
3282–3292, 2013) has energy

$$
U(\phi) = K \frac{(\cos\phi - \cos\phi_0)^2}{\sin^2\phi}.
$$

Supply one finite value per raw `type_id` in each table, starting at
zero. Use run energy units for `K` and radians for `phi0`. There is no
extra factor of one half. The two signs of the reference angle give the
same energy. Each ordered quadruplet contributes once to
`energy_dihedral` and `energy`.

This chain crosses the periodic x boundary between the middle beads.

```python
from math import radians

import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.ortho([12, 13, 14])
atoms = molpy.Block()
xyz = np.array([[11.5, 6, 4], [11.5, 5, 4], [0.5, 5, 4], [0.5, 5.6, 4.8]])
for axis, values in zip("xyz", xyz.T, strict=True):
    atoms.insert(axis, values.copy())
atoms.insert("mass", np.ones(4))
frame["atoms"] = atoms
torsions = molpy.Block()
for i, label in enumerate("ijkl"):
    torsions.insert("atom" + label, np.array([i], dtype=np.uint32))
torsions.insert("type_id", np.array([0], dtype=np.uint32))
frame["dihedrals"] = torsions
term = atv.potentials.dihedral.CosineSquaredRestricted(K=[2], phi0=[radians(120)])
atv.Evaluate(device="cpu", units="lj").set_evaluator(term).run(frame)
print(frame.meta["energy_dihedral"])  # 3.78125
```

Avoid cis and trans configurations and collinear adjacent bonds.
Undefined planes and zero denominators raise a run error. Normally the
denominator is $\sin^2\phi$, which vanishes for a planar torsion.
If either adjacent **bond** angle has a sine below 0.001, the evaluator
uses 0.001 for that sine in the torsion cosine $c$ and the Cartesian
force projection. It then uses $1-c^2$ as the denominator, so even an
exactly planar torsion can have finite energy.

#### Spherical coupled torsions

Use `atv.potentials.dihedral.Spherical` to let the torsional barrier depend on
both adjacent bends. Each ordered `dihedrals` row $(i,j,k,l)$ contributes

$$
U = \sum_t C_t
[u_t-\cos(K_t(\phi-a_t))]
[v_t-\cos(L_t(\alpha-b_t))]
[w_t-\cos(M_t(\beta-c_t))].
$$

The interior angles are $\alpha=\angle ijk$ and $\beta=\angle jkl$.
The torsion $\phi$ turns from the projection of $i-j$ to that of $l-k$
about the directed $j\to k$ axis by the right-hand rule. Each bond uses
its minimum image. The bends lie in $[0,\pi]$ and the torsion in $[0,2\pi)$.
A fractional $K$ can give a jump across zero. Choose an integer $K$ for a
smooth periodic torsion. Planar torsions can carry torque. Collinear bonds
leave a plane undefined and raise a run error.

Pass `SphericalTerm(C, K, a, u, L, b, v, M, c, w)` with finite values,
$C$ in run energy units, shifts $a,b,c$ in radians and dimensionless real
multipliers and offsets. A zero multiplier leaves the offset minus one.
For example, use $(M,c,w)=(0,0,2)$ to remove dependence on the last bend.
Each zero-based `type_id` selects a sequence of terms. Only unused types
can have empty sequences. The bends need no separate `angles` block.

```python
from math import radians

import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.ortho([12, 12, 12])
atoms = molpy.Block()
xyz = np.array([[11.15, 0.35, 11.80], [12.35, -0.45, 12.45], [13.40, -0.87, 13.81], [13.85, 0.48, 13.53]])
for axis, column in zip("xyz", (xyz % 12).T, strict=True):
    atoms.insert(axis, column.copy())
atoms.insert("mass", np.ones(4))
frame["atoms"] = atoms
torsions = molpy.Block()
for i, label in enumerate("ijkl"):
    torsions.insert("atom" + label, np.array([i], dtype=np.uint32))
torsions.insert("type_id", np.array([0], dtype=np.uint32))
frame["dihedrals"] = torsions

dihedral = atv.potentials.dihedral
first = dihedral.SphericalTerm(1.7, 2, radians(31), 0.8, 1, radians(73), 1.2, 3, radians(-19), -0.4)
second = dihedral.SphericalTerm(-0.63, 1.25, radians(-41), 1.3, 2.5, radians(14), -0.2, 1, radians(83), 0.7)
term = dihedral.Spherical([[first, second]])
atv.Evaluate(device="cpu", units="lj").set_evaluator(term).run(frame)
print(frame.meta["energy_dihedral"])  # approximately -2.59309552
```

The same evaluator works with `atv.md.MD`. It adds to `energy_dihedral`,
`energy`, atomic forces and the extensive virial in `stress`. The virial
uses the three minimum-image bonds to reconstruct positions relative to $j$.

#### Quadratic signed torsions

Use `atv.potentials.dihedral.Quadratic(K, phi0)` in local `Evaluate` or `MD`.
Each zero-based dihedral `type_id` selects a finite, nonnegative stiffness
in run energy units per radian squared and a finite target angle in radians.
The two arrays must have the same nonzero length. A zero stiffness disables
the energy and force for that type. All four atoms must still be present.
The read-only properties `term.K` and `term.phi0` return copies in type
order, including the original target angle for each disabled type.

The right-handed torsion $\phi$ about the central bond $j\to k$ is zero
at cis and $+\pi$ at exact trans. Start with $\Delta=\phi-\phi_0$.
Subtract one turn if $\Delta>\pi$ or add one if $\Delta<-\pi$.
Both ties retain their sign. Use targets in $[-\pi,\pi]$ for the shortest
displacement. The energy is $K\Delta^2$ with no extra factor of one half.

```python
from math import pi
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
xyz = np.array([[3.0, 4.0, 4.0], [4.0, 4.0, 4.0], [4.0, 5.0, 4.0], [4.0, 5.0, 5.0]])
for axis, column in zip("xyz", xyz.T):
    atoms.insert(axis, column.copy())
atoms.insert("mass", np.ones(4))
frame["atoms"] = atoms
torsions = molpy.Block()
for row, letter in enumerate("ijkl"):
    torsions.insert("atom" + letter, np.array([row], dtype=np.uint32))
torsions.insert("type_id", np.array([0], dtype=np.uint32))
frame["dihedrals"] = torsions

term = atv.potentials.dihedral.Quadratic(K=[1.5], phi0=[pi / 3])
assert term.K == [1.5] and term.phi0 == [pi / 3]
atv.Evaluate(device="cpu", units="lj").set_evaluator(term).run(frame)
print(frame.meta["energy_dihedral"])  # 1.5 * (pi / 6)**2
```

Use nonzero minimum-image bonds. Near a straight adjacent angle, its sine
in the cosine normalization is bounded below by 0.001. The force uses a
positive denominator of $10^{-5}$ when $|\sin\phi|<10^{-5}$, including
on the negative side. Near cis and trans, the signed arccosine of the
normalized plane-normal dot product sets both the displacement and the
sine used for this check. Rounding at the threshold can therefore change
the force sign for a negative angle. The force uses the gradient of
$\cos\phi$ on both sides of the threshold. Near cis or trans,
subtraction of nearly equal terms can still reduce the relative precision
of small force and virial components. Avoid both guards when checking
energy gradients.

#### Tabulated dihedrals

Use `atomiverse.potentials.dihedral.Table`
with local `Evaluate` or `MD`. Each zero-based dihedral type selects one
row of angles in radians, energies in run units and torques in energy per
radian. For a LAMMPS degree table, multiply angles by π/180 and torques
by 180/π. The signed angle runs around the central bond from j to k.

```python
from math import pi
import atomiverse as atv
import molpy
import numpy as np
from atomiverse.driver import Evaluate

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
xyz = np.array([[4.0, 4.0, 4.0], [5.0, 4.0, 4.0], [5.0, 5.0, 4.0], [5.0, 5.0, 5.0]])
for axis, values in zip("xyz", xyz.T):
    atoms.insert(axis, values.copy())
atoms.insert("mass", np.ones(4))
frame["atoms"] = atoms
tuples = molpy.Block()
for index, label in enumerate("ijkl"):
    tuples.insert("atom" + label, np.array([index], dtype=np.uint64))
tuples.insert("type_id", np.array([0], dtype=np.uint64))
frame["dihedrals"] = tuples

term = atv.potentials.dihedral.Table(
    angles=[[0, pi / 2, pi, 3 * pi / 2]],
    energies=[[2, 1, 0, 1]],
    torques=[[0, 1, 0, -1]],
    points=360,
)
Evaluate(device="cpu", units="metal").set_evaluator(term).run(frame)
print(frame.meta["energy_dihedral"])  # 1 eV at pi/2
```

Supply at least two finite, strictly increasing angles per type spanning
less than one turn. Omit the repeated endpoint. The constructor resamples
each column linearly on a periodic grid of at least three points and
rejects grossly inconsistent torque samples. An empty torque row
(`torques=[[]]` for one type) requests the LAMMPS NOF convention of
negative centered energy differences on that grid.

Pass `spline=True` to `atv.potentials.dihedral.Table` to use periodic cubic splines
for both resampling and lookup. With an empty torque row, this mode
uses the negative derivative of the uniform energy spline.

With supplied samples, energy and torque interpolate independently across
each grid interval, including the last to the first. The torque can
therefore differ from the negative slope of the reported energy.
Collinear triples with undefined torsion contribute zero. The table adds
no endpoint pair interaction.

#### Angle-weighted tabulated dihedrals

Use `atv.potentials.dihedral.TableCut` in `Evaluate` or `MD` to couple
the torsion to the bends $\alpha=\angle ijk$ and $\beta=\angle jkl$.
For the [Salerno and Bernstein potential](https://doi.org/10.1021/acs.jctc.7b01229),
the energy is $U(\phi)g(\alpha)g(\beta)$, where

$$
g(\theta) = K\left[1 - \left(
\frac{\max(0,\theta-\theta_{\rm lo})}{\theta_{\rm hi}-\theta_{\rm lo}}
\right)^2\right].
$$

Supply one dimensionless `K` and two thresholds in **radians** per type,
with $0 \le \theta_{\rm lo} < \theta_{\rm hi} \le \pi$. Convert degree thresholds
even when the table knots are already in radians. The three properties
are read-only. Below both onsets the energy is $K^2 U$. At the upper
threshold the weight vanishes, but its slope can still exert a force.
Above it the quadratic continues and the weight changes sign for positive
`K`. Keep the energy offset when preparing the table because it affects
both bend forces.

The periodic interpolation and empty torque rows follow `Table` above.
For `TableCut` supply at least three knots per spline. Interpolation
wraps across the $0/2\pi$ seam. A sine floor multiplies the torsional
force by $\min(1,|\sin\phi|/10^{-7})$. At exactly planar geometries
this contribution vanishes even for a nonzero tabulated torque. The
energy and both bend forces retain their full weights. A collinear
triple leaves the torsion undefined and contributes zero.

Reuse the four-atom Frame above. Both bends are at $\pi/2$, halfway
between the thresholds, so each weight is 0.6.

```python
weighted = atv.potentials.dihedral.TableCut(
    angles=[[0, pi / 2, pi, 3 * pi / 2]],
    energies=[[2, 1, 0, 1]],
    torques=[[]],
    points=128,
    K=[0.8],
    theta_lo=[pi / 3],
    theta_hi=[2 * pi / 3],
    spline=True,
)
driver = atv.Evaluate(units="metal")
driver.set_evaluator(weighted)
driver.run(frame)
print(frame.meta["energy_dihedral"])  # 0.36 eV
print(frame["atoms"]["fx"], frame["atoms"]["fy"], frame["atoms"]["fz"])
print(frame.meta["stress"])  # extensive virial in xx, yy, zz, xy, xz, yz order
```

#### Restraining each bond to its initial length

Use `atv.potentials.bond.HarmonicRestrain(K)` in `Evaluate` or `MD` to
keep the individual lengths of bonds that share a type. Each bond contributes
$K(r-r_0)^2$. The radial force $-2K(r-r_0)$ reverses at equilibrium and
has no displacement cap. At overlap, the vector force is zero and the energy
is $K r_0^2$.

Supply a nonempty list of finite stiffnesses in energy per length squared,
including the usual factor of one half. Each bond's `type_id` indexes
the read-only `K` table directly. Pad index zero for one-based types.
Store each bond once in the bonds block.

The first successful setup captures Cartesian coordinates before motion.
Both the current and reference distances use the current cell's minimum
image. Reuse the same evaluator to keep the reference across runs. Keep
the unit style fixed. With `lj` units, either omit the reduced reference on
every run or use the same identity and the same mass, length and energy
scales on every run. Use a new evaluator if you change this convention.

Supply unique, stable `atoms.tag` values when reordering rows or removing
atoms. Without tags, row order defines identity.
Use a new evaluator to add atoms or reset the reference. The snapshot
lives on the evaluator and is absent from a saved Frame. To resume with a
new evaluator, run it on the original reference Frame first. This requires
a complete Frame on one rank.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("x", np.array([3.0, 4.25]))
atoms.insert("y", np.full(2, 4.0))
atoms.insert("z", np.full(2, 5.0))
atoms.insert("mass", np.ones(2))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds

driver = atv.Evaluate(device="cpu", units="lj")
driver.set_evaluator(atv.potentials.bond.HarmonicRestrain(K=[2.0]))
driver.run(frame)  # capture r0 = 1.25
frame["atoms"].insert("x", np.array([3.0, 4.375]))
driver.run(frame)
assert frame.meta["energy_bond"] == 0.03125
```

#### Shifted harmonic bonds

Use `atv.potentials.bond.HarmonicShift(Umin, r0, rc, truncate=False)`
in `Evaluate` or `MD` to set a bond's energy to zero at a chosen length.
For the nearest periodic image distance $r$, the active potential is

$$
g = (r_0-r_c)^2, \qquad K = U_{\min}/g, \qquad
E = K[(r-r_0)^2-g].
$$

Supply three nonempty, equal-length lists of finite values in run units.
Each bond's zero-based `type_id` indexes all three lists. The signed energy
parameter `Umin` includes any prefactor. At $r_0$ the active energy is
$-U_{\min}$. The lengths `r0` and `rc` must differ, with finite nonzero
$g$ and finite $K$. Either length can be larger, and `r0` can be zero.
All four properties are read-only.

By default the parabola continues past `rc`. With `truncate=True`, energy
and force vanish for $r>r_c$. The bond remains in the Frame and becomes
active again when it shortens. At exactly $r_c$ the active radial force
$-2K(r_c-r_0)$ still applies, so truncation introduces a force discontinuity.
Coincident endpoints have zero force and retain the active energy.

This dimer spans the periodic boundary at exactly the cutoff.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("x", np.array([0.5, 11.0]))
atoms.insert("y", np.full(2, 4.0))
atoms.insert("z", np.full(2, 5.0))
atoms.insert("mass", np.ones(2))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds

driver = atv.Evaluate(device="cpu", units="lj")
driver.set_evaluator(atv.potentials.bond.HarmonicShift([2.0], [1.0], [1.5], truncate=True))
driver.run(frame)
assert frame.meta["energy_bond"] == 0.0
np.testing.assert_array_equal(frame["atoms"]["fx"], [-8.0, 8.0])
```

#### Gaussian-mixture bonds

Use `atv.potentials.bond.Gaussian(rows)` in `Evaluate` or `MD` when a
coarse-grained bond samples several preferred lengths. Each zero-based
`bonds.type_id` selects a row `(T, [(A, w, r0), ...])`. Supply at least one
row and at least one peak in each row. All four numbers must be finite
and positive. The fit assumes a positive temperature `T` in the run's
temperature units, held fixed even as the atoms heat or cool. The area
`A`, width `w` and center `r0` all have length units. Read the input
parameters back with `bond.rows`.

For the minimum-image distance $r$, the free energy is

$$
U(r)=-k_B T\log\left[\sum_p \frac{A_p}{w_p\sqrt{\pi/2}}
\exp\left(-2\left(\frac{r-r_{0p}}{w_p}\right)^2\right)\right].
$$

The weights are absolute. Doubling every area lowers each bond's energy
by $k_BT\log 2$ and leaves forces and virials unchanged. The mixture
minimum can lie between centers. A coincident pair retains its energy
with zero force and virial.

In this example the bond crosses the boundary. Its length is exactly
the first center, yet the second peak pulls the atoms apart.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("x", np.array([0.25, 11.25]))
atoms.insert("y", np.full(2, 1.125))
atoms.insert("z", np.full(2, 2.25))
atoms.insert("mass", np.ones(2))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds

bond = atv.potentials.bond.Gaussian(rows=[(0.75, [(0.75, 0.375, 1.0), (0.3125, 0.5, 1.625)])])
driver = atv.Evaluate(device="cpu", units="lj")
driver.set_evaluator(bond)
driver.run(frame)
print(frame.meta["energy_bond"])  # -0.3607445349
print(np.asarray(frame["atoms"]["fx"]))  # [ 0.10158243 -0.10158243]
```

Each bond contributes once to `energy_bond` and `energy`. The six entries
in `stress` accumulate the extensive configurational virial in
`xx, yy, zz, xy, xz, yz` order. Add a neighbor list when combining this
topology term with a pair evaluator.

#### Bonds harmonic in squared distance

Use `atv.potentials.bond.SquaredDistance(K, r0)` in `Evaluate` or `MD` for
$E = K(r^2-r_0^2)^2$. If your force field gives $k(r^2-r_0^2)^2/4$,
pass `K = k/4`. In the run's units, `K` has dimensions of energy divided
by length to the fourth power and `r0` is a nonnegative length. Supply
finite, nonempty lists of equal length. Each bond's `type_id` indexes
both lists directly. For types starting at 1, pad index 0 in both lists.
The read-only properties `K` and `r0` return copies of the supplied lists.
Editing a copy leaves the bond parameters unchanged.

Each row in the bonds block connects two atom rows once. The evaluator
uses the nearest periodic image with no radial cutoff. At equilibrium
the energy and force vanish. At coincidence the energy is $K r_0^4$
and the force is zero. Setting `r0` to zero gives a pure quartic bond.
Start a new run if the topology outgrows the initial bond storage.

Here the two atoms are 1.5 length units apart across the periodic boundary.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("x", np.array([0.5, 11.0]))
atoms.insert("y", np.full(2, 4.0))
atoms.insert("z", np.full(2, 5.0))
atoms.insert("mass", np.ones(2))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds

driver = atv.Evaluate(device="cpu", units="lj")
bond = atv.potentials.bond.SquaredDistance(K=[2.0], r0=[1.0])
print(bond.K, bond.r0)  # [2.0] [1.0]
driver.set_evaluator(bond)
driver.run(frame)
print(frame.meta["energy_bond"])  # 3.125
print(np.asarray(frame["atoms"]["fx"]))  # [-15.  15.]
```

#### Nonlinear bonds

Use `atv.potentials.bond.Nonlinear(epsilon, r0, lambda_)` with `Evaluate`
or `MD` for the spring of Rector, Van Swol and Henderson
(*Molecular Physics* **82**, 1009, 1994). With minimum-image length $r$
and displacement $s=r-r_0$, the energy and signed radial force are

$$
U=\frac{\epsilon s^2}{\lambda^2-s^2},\qquad
F_r=-\frac{2\epsilon s\lambda^2}{(\lambda^2-s^2)^2}.
$$

Keep $r>0$ and $|s|<\lambda$ for a physical spring. At coincidence or
either pole, `run` raises `RuntimeError`. Beyond a pole the formula
continues without a cap or rupture and gives negative energy for positive
`epsilon`. Choose a time step small enough to stay inside the interval.

Supply matching nonempty lists of finite values in run units. The energy
scale `epsilon` has units of energy. Both `r0` (nonnegative) and
`lambda_` (positive, with a finite nonzero square) have units of length.
Each bond's zero-based `type_id` selects the same row in all three lists.
The evaluator exposes the lists as read-only properties.

This chain has one bond across a periodic face and one compressed bond.
Store each bond once, using atom row indices for its endpoints.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("x", np.array([0.5, 11.5, 10.5]))
atoms.insert("y", np.full(3, 4.0))
atoms.insert("z", np.full(3, 5.0))
atoms.insert("mass", np.ones(3))
frame["atoms"] = atoms
bonds = molpy.Block()
bonds.insert("atomi", np.array([0, 1], dtype=np.uint32))
bonds.insert("atomj", np.array([1, 2], dtype=np.uint32))
bonds.insert("type_id", np.array([0, 1], dtype=np.uint32))
frame["bonds"] = bonds

driver = atv.Evaluate(device="cpu", units="lj")
driver.set_evaluator(atv.potentials.bond.Nonlinear(epsilon=[2, 3.5], r0=[1, 1.25], lambda_=[0.5, 0.75]))
driver.run(frame)
print(frame.meta["energy_bond"])  # 0.4375
print(np.asarray(frame["atoms"]["fx"]))  # [0.0, 3.9375, -3.9375]
```

#### MM3 bond stretching

Use `atv.potentials.bond.MM3(K, r0)` in `Evaluate` or `MD` for the
anharmonic stretch of Allinger, Yuh and Lii (*JACS* **111**, 8551–8566, 1989).
For a minimum-image bond length $r$, let $d=r-r_0$ and
$u=2.55\,d/(1\,\text{Å})$. The bond contributes

$$
U=K d^2\left(1-u+\frac{7}{12}u^2\right),\qquad
\frac{dU}{dr}=K d\left(2-3u+\frac{7}{3}u^2\right).
$$

For positive `K`, compressing a bond costs more energy than extending it
by the same distance. The quartic term grows without bound, so this
model does not describe dissociation. Coincident atoms retain the energy
at $r=0$ with zero force and virial.

Store each bond once. Its zero-based `type_id` selects a row in both
nonempty tables. Supply finite `K` in energy per length squared, including
any harmonic half factor, and finite nonnegative `r0` in run lengths.
Reading either property gives a copy. The properties have no setters. The evaluator
converts one angstrom to the run length unit, so reduced LJ units require
a physical reference. Use a new run if the topology exceeds the reserved
bond storage.

This dimer is stretched by 0.25 Å across the periodic boundary.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("x", np.array([0.25, 11.0]))
atoms.insert("y", np.full(2, 4.0))
atoms.insert("z", np.full(2, 5.0))
atoms.insert("mass", np.ones(2))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds

driver = atv.Evaluate(device="cpu", units="metal")
driver.set_evaluator(atv.potentials.bond.MM3(K=[2.0], r0=[1.0]))
driver.run(frame)
print(frame.meta["energy_bond"])  # 0.0749462890625 eV
print(np.asarray(frame["atoms"]["fx"]))  # [-0.517890625, 0.517890625] eV/Å
```

#### Morse bonds

Use `atomiverse.potentials.bond.Morse` with
`Evaluate` or `MD` on a single rank. Each row of the bonds block names
two atom rows and a zero-based coefficient index. Supply three nonempty
lists of equal length.

When rebuilding the topology, `potentials.bond.Morse` checks each owned atom's
`num_bond` before reading bond types or partners. A count of zero or
exactly `bond_per_atom` (the number of slots per row) is valid. A count
outside this range raises `RuntimeError` with the row, count and allowed
range. Correct the topology before retrying.

If a topology change adds more bonds than the
run reserved at setup, start a new run with the expanded Frame.

The example stretches a bond from 1.25 Å to 1.5 Å.

```python
import atomiverse as atv
import molpy
import numpy as np
from atomiverse.driver import Evaluate

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("x", np.array([4.0, 5.5]))
atoms.insert("y", np.full(2, 4.0))
atoms.insert("z", np.full(2, 4.0))
atoms.insert("mass", np.ones(2))
frame["atoms"] = atoms
bonds = molpy.Block()
bonds.insert("atomi", np.array([0], dtype=np.uint64))
bonds.insert("atomj", np.array([1], dtype=np.uint64))
bonds.insert("type_id", np.array([0], dtype=np.uint64))
frame["bonds"] = bonds

driver = Evaluate(device="cpu", units="metal")
driver.set_evaluator(atv.potentials.bond.Morse(D0=[2.5], alpha=[1.75], r0=[1.25]))
driver.run(frame)
print(frame.meta["energy_bond"], frame["atoms"]["fx"])
```

The bond uses the nearest periodic image. Its energy is zero at `r0` and
approaches `D0` as the distance increases. It stays in the topology at
every separation. Coincident atoms retain the energy at zero distance
and exert zero force. Add any pair interactions separately.

#### Isotropic NPH

Set `tau_T=0` and a positive `tau_P` to let pressure drive the volume
without a particle thermostat. Run this example from the repository root.
The target pressure is 1 bar, the pressure damping time is 0.5 ps and the
time step is 0.001 ps. The 100 K reference sets the masses of the barostat
and its chain. It does not force the atoms to stay at 100 K.

```python
import atomiverse as atv
from examples.python.md_lj_argon import build_argon_frame

frame = build_argon_frame()
sim = atv.md.MD(device="cpu", units="metal")
sim.set_neighbor(atv.neighbor.NeighborList(6.8, 0.5))
sim.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 6.8))
sim.set_observer(atv.md.InitVelocity(94.4, 42))
sim.set_integrator(atv.md.integrator.NoseHooverNH(100.0, 0, 1.0, 0.5, 0.001))
# For weak coupling during equilibration, uncomment the next line.
# sim.set_thermostat(atv.md.thermostat.Berendsen(80.0, 0.1, 0.001))
for count in (0, 1, 2, 5):
    sim.run(frame, count)
    print(sim.barostat_reference_temperature, frame.box.volume(), frame.meta["kinetic"])
```

With initial velocities already on the Frame, use `T_target=0` to infer
the reference once. An inferred temperature below `1e-6` in run units
requires a positive explicit reference. Leave `T_stop` unset. The pressure
chain has three links by default and `mpchain=0` disables it.
Read `barostat_reference_temperature` on the local driver after setup.
A zero-step call initializes forces without exchanging heat. Reuse the
same unedited Frame and driver to carry the strain rate and chain across
calls. Editing the velocities refreshes the kinetic energy at setup
while the mass reference stays fixed.

For bare NPH, monitor the extended Hamiltonian in `conserved`. With a
[Berendsen bath](#berendsen-temperature-control), energy flows to or from
the bath and this quantity can change. Instantaneous enthalpy is a
different observable. In reduced LJ units it is `energy + kinetic + P * V`,
where `P * V` is one third of the sum of the first three entries of
`stress` and `stress_kinetic` together.

#### Berendsen temperature control

To reproduce a weak-coupling protocol, run this from the repository root.
The bath target falls from 100 K to 80 K in eight steps. The coupling time
is 0.1 ps and the time step is 0.001 ps in metal units.

```python
import atomiverse as atv
from examples.python.md_lj_argon import build_argon_frame

frame = build_argon_frame()
sim = atv.md.MD(device="cpu", units="metal")
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
sim.set_neighbor(atv.neighbor.NeighborList(6.8, 0.5))
sim.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 6.8))
sim.set_observer(atv.md.InitVelocity(100.0, 42))
sim.set_thermostat(atv.md.thermostat.Berendsen(100.0, tau=0.1, dt=0.001, T_stop=80.0))
sim.set_run_span(0, 8)
for steps in (0, 3, 5):
    sim.run(frame, steps)
print(frame.meta["thermostat_energy"], frame.meta["conserved"])  # eV
```

Use one bath on a local CPU driver without the MPI launcher. Supply finite,
positive temperatures and times in run units. The integrator's timestep
overrides `dt`. Omit `T_stop` for a constant target. For a ramp across
chunks, set the span before the first run. Otherwise the first positive
run on each new Frame defines the span. Setup exchanges no heat. Each
completed step uses the interpolated target at that step and the target
stays at its endpoint after the ramp.

A `pair.Dpd` evaluator with `gamma > 0` already controls temperature.
Combining it with Berendsen raises `ValueError` on the second registration
in either order. Use `gamma=0` to keep the conservative DPD repulsion
alongside Berendsen.

After constraints the bath scales all velocities, including centre-of-mass
motion, by \(\sqrt{1+(\Delta t/\tau)(T_*/T-1)}\). The measured temperature
uses \(3N-3-N_\mathrm{constraints}\) degrees of freedom. With none, the
bath does nothing. A zero or nonfinite temperature or an invalid square
root raises an error. The Frame accumulates \(K_\mathrm{before}-K_\mathrm{after}\)
in `thermostat_energy`, positive for cooling.

With `VelocityVerlet`, `conserved` is the sum of potential energy, kinetic
energy and bath work. With [isotropic NPH](#isotropic-nph), the bath acts
once after the final pressure update. The kinetic energy, kinetic stress
and extended energy then reflect the returned velocities. Bath work stays
separate in `thermostat_energy`.

Berendsen coupling suppresses kinetic fluctuations. Use `CSVR` for
canonical sampling.

#### Sinusoidal extension and shear

Use `MD.set_deform("wiggle", ...)` to cycle one entry of the periodic cell.
Run locally without the MPI launcher, which cannot send the wiggle settings to workers.
Choose `axis` from 0 through 5 for x, y, z, yz, xz and xy respectively.
At completed step \(k\) the selected entry is
\(H_{ij}(0)+A\sin(2\pi k\,dt/T)\). Both edge and tilt amplitudes
\(A\) are signed lengths. The period \(T\) is positive and uses the same
time unit as the integrator. Only one component may control the box.

This example restarts an xy shear from a frame saved after five steps.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(10)
atoms = molpy.Block()
atoms["type_id"] = np.ones(2, dtype=np.uint32)
atoms["mass"] = np.ones(2)
atoms["x"] = np.array([2.0, 3.2])
atoms["y"] = np.array([2.0, 2.4])
atoms["z"] = np.array([2.0, 2.3])
for key in ("vx", "vy", "vz"):
    atoms[key] = np.zeros(2)
frame["atoms"] = atoms

for elapsed, steps in [(0, 5), (5, 11)]:
    sim = atv.md.MD(dt=0.002, units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    sim.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5))
    sim.set_deform("wiggle", axis=5, amplitude=0.02, period=0.032, remap="v", elapsed_steps=elapsed)
    sim.run(frame, steps)
print(frame.box.matrix)
```

The default `remap="x"` preserves fractional positions and leaves velocities
unchanged. With `remap="v"` the laboratory coordinates stay fixed during
deformation. Edge changes move both faces symmetrically, so coordinates
relative to the lower corner shift by half the length change. At a neighbor
rebuild, crossing \(n_j\) periodic images changes \(v_i\) by
\(-n_j(2\pi A/T)\cos(2\pi t/T)\) using the last completed step.

The driver changes the cell after the final kick. The returned energy,
forces and configurational virial belong to the preceding force evaluation.
For the same uninterrupted trajectory, reuse the driver and frame across
calls, including zero-step calls. A fresh driver recovers the reference
entry from the saved cell and `elapsed_steps`, evaluates the forces again
and starts with zero velocity correction for the first exchange.

Use an upper triangular periodic cell with positive edges. Every driven edge
must stay positive. Throughout the cycle each tilt must fit within half
its parallel edge, and the largest single-step tilt change must be strictly
smaller than that half edge. The drive does not flip the cell basis.
See the [nonequilibrium roadmap](../roadmap/molecular-dynamics.md) for backend coverage.

#### Periodic temperature rescaling

Run this example from the repository root. The argon target drops from
100 K to 80 K over eight steps. Every second completed step, the
thermostat closes half the gap if the measured temperature differs from
the target by **more than** 1 K. Setup and the end of a chunk cause no
extra correction.

```python
import atomiverse as atv
from examples.python.md_lj_argon import build_argon_frame

frame = build_argon_frame()
sim = atv.md.MD(device="cpu", units="metal")
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
sim.set_neighbor(atv.neighbor.NeighborList(6.8, 0.5))
sim.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 6.8))
sim.set_observer(atv.md.InitVelocity(100.0, 42))
sim.set_thermostat(atv.md.thermostat.TempRescale(2, 100.0, 80.0, 1.0, 0.5))
sim.set_run_span(0, 8)
for steps in (0, 3, 5):
    sim.run(frame, steps)
print(frame.meta["kinetic"], frame.meta["thermostat_energy"])  # eV
```

Choose `MD(device="cpu")` for this thermostat. Supply nonnegative numeric targets and window in
run temperature units. Without an explicit span, the first positive
`run(frame, n)` sets the ramp from step 0 to step n. The target stays at
its final value afterwards. For C++ ramps, call `TempRescale::set_run_span`
before installing the thermostat.

The temperature uses all translational kinetic energy and
\(3N-3-N_\mathrm{constraints}\) degrees of freedom. Rescaling includes
centre-of-mass motion. A system with no degrees of freedom remains
unchanged. Otherwise zero kinetic energy on a scheduled step raises an
error even inside the window. For target \(R\) and positive fraction
\(f\), the new temperature is \(T'=T-f(T-R)\). Fractions above one
overshoot and a negative or nonfinite result raises an error.

The thermostat multiplies all velocities by \(\sqrt{T'/T}\) after velocity
constraints. It leaves forces and potential energy unchanged.
`thermostat_energy` accumulates heat removed, positive for cooling and
negative for heating. At setup (`run(frame, 0)`) and after each step,
`conserved` adds this heat to potential and kinetic energy. Use deterministic rescaling for temperature control. For canonical
sampling with kinetic energy fluctuations, use `CSVR`.

#### Constant-temperature Langevin dynamics

From the repository root, run 12 velocity Verlet steps at 80 K in three
chunks. In metal units the timestep is 0.001 ps and the damping time is
0.1 ps. Equal start and stop temperatures keep the target fixed.

```python
import atomiverse as atv
from examples.python.md_lj_argon import build_argon_frame

frame = build_argon_frame()
sim = atv.md.MD(device="cpu", units="metal")
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
sim.set_neighbor(atv.neighbor.NeighborList(6.8, 0.5))
sim.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 6.8))
sim.set_thermostat(atv.md.thermostat.Langevin(80, 80, 0.1, 0.001, 42))
sim.run(frame, 0)
for steps in (3, 4, 5):
    sim.run(frame, steps)
print(frame.meta["energy"], frame.meta["kinetic"])
```

Zero steps evaluate the initial forces, including drag and noise. Keep the
same driver and unedited Frame to continue the seeded trajectory. The
integrator sets the timestep used for noise scaling. Drag and noise change
the forces without adding potential energy. At positive temperature the
Gaussian kicks match the variance of LAMMPS uniform kicks, so individual
trajectories differ between engines.

#### Adaptive Verlet timesteps

To shorten steps during close encounters, give `set_adaptive_timestep` a
positive displacement limit in run length units. This example uses 0.03 Å,
a 0.002 ps ceiling and a 0.001 eV work limit. Run it from the repository root.

```python
import atomiverse as atv
from examples.python.md_lj_argon import build_argon_frame

frame = build_argon_frame()
sim = atv.md.MD(dt=0.002, units="metal")
sim.set_observer(atv.md.InitVelocity(120.0, 42))
sim.set_neighbor(atv.neighbor.NeighborList(6.8, 0.5))
sim.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 6.8))
sim.set_adaptive_timestep(0.03, every=2, tmax=0.002, emax=0.001)
print(sim.adaptive_timestep.every, sim.adaptive_timestep.tmax)
sim.run(frame, 0)
print(sim.time, sim.timestep)
sim.run(frame, 10)
print(sim.time, sim.timestep)
```

`sim.adaptive_timestep` is `None` for fixed steps. Otherwise its read-only
properties `xmax`, `every`, `tmin`, `tmax`, `emax` and `group_mask` show the
configured limits and cadence. Omitted bounds and masks remain `None`.

`sim.timestep` gives the next interval. `sim.time` and the recorded time axis
count only completed intervals. Each call, including `run(frame, 0)`, selects
an interval after initial forces are available. During integration the driver
selects again after each multiple of `every` completed steps (default 1).
Reusing the Frame preserves the clock and cadence. Splitting a run between
multiples adds an estimate at the split and can change the trajectory.
A different Frame starts at time zero.

The estimate uses the most restrictive speed and acceleration limits and
optionally limits force magnitude times speed times interval to `emax`
(in run energy units). This estimates work even for perpendicular force
and velocity. One correction shortens the trial interval if the predicted
Verlet drift exceeds `xmax`. The final bounds `tmin` and `tmax` are optional
in run time units, with `0 <= tmin < tmax` and a positive ceiling. A lower
bound can override the displacement and work limits. Supply a ceiling for
a stationary system with zero force, which otherwise selects 1e20.

All integrated atoms participate by default. To restrict the estimate, pass
a positive `group_mask` and supply nonnegative integer `atoms.group_mask`
values. Rows sharing any selected bit determine one interval for the whole
system. Use a top-level velocity Verlet run without rRESPA, constant-velocity
steering, an elastic solid or the MPI task launcher. See the
[MD roadmap](../roadmap/molecular-dynamics.md) for backend coverage.

#### Langevin temperature ramps with Verlet

Run this example from the repository root. Set the full span before the
first call, even if you start with a zero-step force evaluation. Setup
uses 100 K. The first step uses 97.5 K and the eighth uses 80 K.
Continuing on the same Frame preserves the clock. These temperatures
are thermostat targets, so the measured kinetic temperature can differ.

For one CUDA GPU, use `atv.md.MD(device="cuda", units="metal")` below.
The graph reads the current step on the device at each replay. CUDA uses
tagged Philox noise, so equal seeds give the same target schedule but
different random forces on CPU and CUDA.

```python
import atomiverse as atv
from examples.python.md_lj_argon import build_argon_frame

frame = build_argon_frame()
sim = atv.md.MD(units="metal")
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
sim.set_neighbor(atv.neighbor.NeighborList(6.8, 0.5))
sim.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 6.8))
sim.set_thermostat(atv.md.thermostat.Langevin(100, 80, 0.1, 0.001, 42))
sim.set_run_span(0, 8)
sim.run(frame, 0)
sim.run(frame, 3)
sim.run(frame, 4)
sim.run(frame, 1)
```

#### Langevin temperature ramps with rRESPA

Run this example from the repository root to heat the argon lattice from
80 to 100 K over 200 outer steps. Each 0.001 ps step contains four inner
steps. Langevin adds drag and noise at the outermost `post_force` using
the full 0.001 ps timestep. A single `set_run_span` keeps the ramp going
across both calls to `run` on the same Frame.

```python
import atomiverse as atv
from examples.python.md_lj_argon import build_argon_frame

frame = build_argon_frame()
sim = atv.md.MD(units="metal")
sim.set_respa([4])
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
sim.set_neighbor(atv.neighbor.NeighborList(6.8, 0.5))
sim.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 6.8))
sim.set_thermostat(atv.md.thermostat.Langevin(80, 100, 0.1, 0.001, 42))
sim.set_run_span(0, 200)
sim.run(frame, 100)
sim.run(frame, 100)
```

The first `run` rejects a standalone `NoseHoover` thermostat under rRESPA.
The `NoseHooverNH` integrator has its own level hooks.

#### Choose a force level for a constant bias

Use `efield` to set how often the integrator applies the electric field.
In this example the field acts on each of six inner steps per 0.002 ps
outer step. The harmonic bond also acts on the innermost level. The
example starts with a charged dimer in a periodic 20 Å cube.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
for key, values in {
    "x": [8.0, 9.2],
    "y": [9.0, 9.3],
    "z": [10.0, 10.2],
    "mass": [12.0, 16.0],
    "charge": [0.75, -0.5],
    "vx": [0.7, -0.3],
    "vy": [-0.4, 0.1],
    "vz": [0.2, -0.6],
}.items():
    atoms.insert(key, np.array(values))
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.array([1, 2], dtype=np.uint32))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in {"atomi": 0, "atomj": 1, "type_id": 1}.items():
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds

sim = atv.md.MD(units="metal")
sim.set_respa([2, 3], {"bond": 1, "efield": 1})
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
sim.set_evaluator(atv.potentials.bond.Harmonic([0.0, 10.0], [1.0, 1.1]))
sim.set_evaluator(atv.md.FixEfield(0.31, -0.13, 0.23))
sim.run(frame, 4)
print(frame.meta["energy"])
```

You can mount the field with `sim.on("post_force").add(field)` in place of
`sim.set_evaluator(field)`. Register each bias once. Omitting its level
selects the outermost step. The schedule also accepts `addforce` for
the constant type-selected load described in the
[force tutorial](../tutorial/methods/sampling-free-energy.md).
Both choices apply to all instances of their kind. Only levels 1 through
the number of levels are valid. The driver rejects zero and out-of-range
values, even where a reference input would reset or clip the request.

#### Harmonic bond types and zero separation

Pass equally long lists of force constants `K` and rest lengths `r0` to
`bond.Harmonic`. The default CPU `Evaluate` raises `ValueError` at
`set_evaluator` if the lengths differ. During `run`, Frame conversion raises
`RuntimeError` if an unsigned bond `type_id` exceeds the maximum value of
a C++ `int`. For types that fit in an `int`, evaluation raises `ValueError`
if `type_id >= len(K)`.

Type 0 uses the first entries. For one-based types, pad both lists at
index 0. Empty lists can only describe a frame without bonds. Zero force
constants and zero rest lengths are valid.

For a zero-rest tether, let `d` be the minimum-image displacement from
atom j to atom i. The energy is `K * dot(d, d)` and the force on i is
`-2 * K * d`. Both vanish when the atoms coincide. With positive rest
length the force direction at coincidence is undefined. The harmonic bond
evaluator follows LAMMPS and returns zero force and virial while keeping
the energy `K * r0**2`. This rule applies to each bond independently,
even when two types share an atom. Use the same coefficients with
`Evaluate` or a zero-step `MD.run(frame, 0)` to inspect the initial forces.

This example uses reduced LJ units. Bond type 1 reads entry 1 of each
coefficient list, so entry 0 is unused.

```python
import molpy
import numpy as np
from atomiverse import Evaluate
from atomiverse.potentials import bond

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12)
atoms = molpy.Block()
for axis in "xyz":
    atoms.insert(axis, np.array([4.0, 4.0]))
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in [("atomi", 0), ("atomj", 1), ("type_id", 1)]:
    bonds.insert(key, np.array([value], dtype=np.uint64))
frame["bonds"] = bonds

for rest in (0, 1.2):
    driver = Evaluate(device="cpu", units="lj")  # use device="cuda" on a GPU
    driver.set_evaluator(bond.Harmonic([0, 3], [0, rest])).run(frame)
    np.testing.assert_allclose(frame.meta["energy_bond"], 3 * rest**2)
    assert not np.any(frame.meta["stress"])
    assert all(not np.any(frame["atoms"][key]) for key in ("fx", "fy", "fz"))
```

#### Multi-harmonic torsions

`dihedral.MultiHarmonic(Cn)` reads row `Cn[t]` for the raw dihedral
`type_id` **t**. Entry **k** multiplies **cos(φ)ᵏ** in the run's energy
units. Supply a row for every referenced ID. The CPU evaluator raises
`ValueError` for an out-of-range ID before accumulating any torsions.
An empty or all-zero row contributes zero and still requires valid atom
partners. For one-based IDs, keep row zero as padding.

This example uses one active torsion and one disabled torsion.

```python
import molpy
import numpy as np
from atomiverse import Evaluate
from atomiverse.potentials import dihedral

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12)
atoms = molpy.Block()
for key, values in zip("xyz", ([4, 5, 6, 6, 7], [4, 4, 5, 6, 6], [4, 4, 4, 5, 6])):
    atoms.insert(key, np.array(values, dtype=float))
atoms.insert("type_id", np.zeros(5, dtype=np.uint64))
frame["atoms"] = atoms
torsions = molpy.Block()
for i, key in enumerate("ijkl"):
    torsions.insert("atom" + key, np.array([i, i + 1], dtype=np.uint64))
torsions.insert("type_id", np.array([1, 2], dtype=np.uint64))
frame["dihedrals"] = torsions

rows = [[0] * 5, [0.5, -1.3, 0.8, 0.4, -0.2], [0] * 5]
Evaluate(device="cpu", units="lj").set_evaluator(dihedral.MultiHarmonic(rows)).run(frame)
print(frame.meta["energy"])
```

#### Weighted CHARMM torsions

Use `atv.potentials.dihedral.Charmm(K, n, delta, weights, lj14)` with `Evaluate` or `MD` to
include an unswitched LJ and Coulomb interaction between the first and last
atoms of each torsion. The three-argument form computes just the angle.
The optional arguments belong together. Each dihedral type has one weight
in [0, 1]. It scales the pair energy and forces even when K is zero.
The angular energy is independent of the weight.

This four-site chain uses reduced LJ units. Keep the entire chain in one
frame. For a single GPU, set `device="cuda"`. The distance
between the ends is √3, so the half-weight Coulomb contribution is −1/(2√3).

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("x", np.array([0.0, 1.0, 1.0, 1.0]))
atoms.insert("y", np.array([0.0, 0.0, 1.0, 1.0]))
atoms.insert("z", np.array([0.0, 0.0, 0.0, 1.0]))
atoms.insert("mass", np.ones(4))
atoms.insert("charge", np.array([1.0, 0.0, 0.0, -1.0]))
atoms.insert("type_id", np.zeros(4, dtype=np.uint32))
frame["atoms"] = atoms
for name, ends, count in [("bonds", "ij", 3), ("dihedrals", "ijkl", 1)]:
    block = molpy.Block()
    for offset, end in enumerate(ends):
        block.insert("atom" + end, np.arange(offset, offset + count, dtype=np.uint32))
    block.insert("type_id", np.zeros(count, dtype=np.uint32))
    frame[name] = block

sim = atv.Evaluate(device="cpu", units="lj")
lj14 = [atv.potentials.pair.LJTypeCoeff(0, 0, 0.25, 1.0)]
sim.set_evaluator(atv.potentials.dihedral.Charmm([0.0], [1], [0.0], [0.5], lj14))
sim.run(frame)
print(frame.meta["energy_pair"], frame.meta["energy_dihedral"])
```

Index K (run energy), n (positive integer), phase (radians) and weight by
raw dihedral type. Give each unordered atom-type pair at most one
`LJTypeCoeff(i, j, epsilon, sigma)` in run energy and length units, without
a cutoff. Missing cross rows mix diagonal epsilon geometrically and sigma
arithmetically. To inherit ordinary LJ values, pass those rows explicitly.

Positive weights require a complete frame with unique atom identities,
charges, atom types and bonds. The torsion must follow a shortest three-bond
path. Each registration counts toward the same limit of one per endpoint
pair, even if you register the same evaluator twice or reverse the atom
order. Split the weight across equivalent paths or give
extra Fourier terms zero weight. For ordinary nonbonded interactions use
`atv.potentials.pair.LJCut` and/or `potentials.pair.CoulCut` with `s14=0`, the run Coulomb constant
and the same rRESPA level as the torsion. Setup rejects other pair styles
whose exclusions it cannot verify. The force-field compiler still rejects
CHARMM weights. Register the evaluator directly as above.

#### Trajectories: MrecRecorder

`MrecRecorder` writes a *molrec* store (`*.mrec`, the MolCrafts record
format; reference implementation molpy `io::mrec`). It is the one trajectory
recorder that runs on both devices with the same frames:

```python
from pathlib import Path
import atomiverse as atv
from molpy.io.mrec import MrecReader

# `frame` is the argon crystal of the quickstart.
sim = atv.md.MD(device="cpu", units="metal")  # or "cuda"
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))  # dt [ps] (1 fs)
sim.set_neighbor(atv.neighbor.NeighborList(8.5, 0.5))
sim.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 8.5))
sim.set_record(atv.recorder.MrecRecorder("traj.mrec", every=100))
sim.run(frame, 10_000)

with MrecReader(Path("traj.mrec")) as traj:
    print(traj.step[:3], traj.time[:3])  # [0, 100, 200] [0.0, 0.1, 0.2]
    first = traj[0]  # a molpy.Frame
    x_unwrapped = first["atoms"]["x"] + first["atoms"]["ix"] * first.box.matrix[0, 0]
```

The units below are those of `metal`, the style of this example.

| Stored | Content |
| ------ | ------- |
| `atoms` columns | `x y z` [Å], `vx vy vz` [Å/ps], `fx fy fz` [eV/Å], `charge` [e], `ix iy iz` (int32 image counts), `tag`, `atomic_number`, `mass` [amu] — rows in ascending tag order |
| box | the cell of that step (a barostat or deform moves it) |
| meta | `energy`, `energy_pair`/`_bond`/`_angle`/`_dihedral`/`_improper`, `kinetic`, `conserved`, `stress` (the step's virial), `stress_kinetic` [eV] |
| axes | `step` — completed MD steps, the frame being the state after that many (LAMMPS `dump`; a run of `n` steps at `every=k` records `0, k, …, n`) — and elapsed `time` in run units when an integrator is set |

- **After `run()` returns, the store holds every frame of that run** on both
  devices; open it with `MrecReader(Path(path))` (a plain `str` is refused
  as ambiguous by molpy).
- `run()` calls on the same frame continue one trajectory on both devices,
  and the recorder keeps appending to it; the step axis continues and the
  boundary step is written once (`run(f, 4); run(f, 4)` at `every=2` gives
  steps 0, 2, 4, 6, 8).
- **CUDA:** Frames are copied to the host asynchronously and written by a
  worker thread. They pass through the driver's capture buffer
  (`MD(capture_buffer_bytes=…)`, 256 MiB by default). When it is full, the run
  waits for the writer, so no frame is dropped. If writing fails, `run()`
  raises `RuntimeError`.
- Under the MPI launcher, rank 0 gathers the atoms and writes the store.

#### Constant pressure: NPT

An *ensemble* is the set of macroscopic quantities held fixed while the atoms
move. Bare `VelocityVerlet` holds particle number, cell volume and total
energy fixed (NVE). Adding a *thermostat* — a component that couples the atoms
to a notional heat bath so their mean kinetic energy tracks a target
temperature `T` [K] — gives NVT. NPT goes one step further: the simulation
cell is allowed to change size so that the internal pressure tracks a target
`P`, and the component that rescales the cell is the *barostat*. Pressure is
in the run's LAMMPS pressure unit — **atm under `units real`, bar under
`units metal`** — with the LAMMPS sign (positive ⇔ compressive); pass `0.0`
for a zero-pressure run. Every route below
derives the pressure from the stress tensor, and the driver auto-installs the
virial (stress) observer that supplies it — you never register that yourself.

There are two routes, and they are mutually exclusive.

**Berendsen — a barostat beside the integrator.** Keep `VelocityVerlet` and an
optional thermostat, then add `set_barostat(BerendsenBarostat(P, tau_P, dt))`. Once per
step it rescales the cell edges and every atom position by one isotropic
factor that drives the instantaneous pressure toward `P` with relaxation time
`tau_P` [time] (LAMMPS `Pdamp`). The optional `bulk_modulus` (β [pressure],
LAMMPS `modulus`) divides that factor, so a larger β means a smaller per-step
rescale and slower relaxation. Its default is LAMMPS's **10.0**, in the run's
pressure unit.
Berendsen relaxes pressure smoothly and is a good equilibration tool, but it
does not sample a rigorous NPT distribution.

The pressure uses the final velocities and the force virial at the volume
before remapping. Excess pressure expands the box. The volume multiplier
`1 + dt * (pressure - P) / (tau_P * bulk_modulus)` is limited to [0.5, 2].
Positions scale about zero. Subtract the current lower box bound from
LAMMPS coordinates before comparing them. Remapping keeps velocities and
forces unchanged, including the force for the next half-kick. Continue on
the same unedited frame to retain that force.

This reduced-unit pair relaxes toward a pressure of 1.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(8.0)
atoms = molpy.Block()
atoms.insert("type_id", np.ones(2, dtype=np.uint32))
atoms.insert("mass", np.ones(2))
for axis, second in zip("xyz", [2.01, 1.3, 1.2]):
    atoms.insert(axis, np.array([1.0, second]))
    atoms.insert("v" + axis, np.array([0.1, -0.1]))
frame["atoms"] = atoms
sim = atv.md.MD(device="cpu", units="lj")
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
sim.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5))
sim.set_barostat(atv.md.barostat.BerendsenBarostat(1.0, 0.5, 0.002, bulk_modulus=3.0))
sim.run(frame, 2)
sim.run(frame, 6)
print(frame.box.lengths)
```

**MTK — an NPT integrator in place of the plain one.** `NoseHooverNH` and
`ParrinelloRahmanNPT` are Martyna-Tobias-Klein integrators: the position and
velocity update, a Nose-Hoover thermostat and a barostat are fused into a
single time step. They therefore *replace* `VelocityVerlet` and go in through
`set_integrator`. In NPT mode both controls are internal.
`NoseHooverNH` with `tau_T=0` runs [NPH](#isotropic-nph) and accepts an
external thermostat. With `tau_P=0` it runs NVT and accepts an external barostat. `NoseHooverNH` keeps the cell axis-aligned (only
the edge lengths move); `ParrinelloRahmanNPT` propagates the full cell matrix,
so the off-diagonal tilt factors move too — the choice when the *shape* of the
cell, not just its size, has to relax. Mind the argument order: `NoseHooverNH`
pairs each setpoint with its own coupling time, `ParrinelloRahmanNPT` takes
both setpoints first. Keyword names are `T_target` / `P_target` (the table
above abbreviates them).

```python
# Rigorous NPT — one component covers integration, thermostat and barostat
npt = atv.md.MD(units="real")  # K, fs, atm
npt.set_integrator(
    atv.md.integrator.NoseHooverNH(
        300.0,  # T_target [K]
        100.0,  # tau_T    [fs]
        1.0,  # P_target [atm]
        1000.0,  # tau_P    [fs]
        0.5,  # dt       [fs]
    )
)

# Full-cell NPT — same physics, tilt factors free.
# Argument order here is T, P, tau_T, tau_P, dt.
full_cell = atv.md.MD(units="real")
full_cell.set_integrator(atv.md.integrator.ParrinelloRahmanNPT(300.0, 1.0, 100.0, 1000.0, 0.5))

# Berendsen equilibration — barostat rides alongside integrator + thermostat
berendsen = atv.md.MD(units="real")
berendsen.set_integrator(atv.md.integrator.VelocityVerlet(0.5))
berendsen.set_thermostat(atv.md.thermostat.NoseHoover(300.0, 100.0, 0.5))
berendsen.set_barostat(atv.md.barostat.BerendsenBarostat(1.0, 1000.0, 0.5))
```

`NoseHooverNH` additionally exposes the LAMMPS `fix npt` knob tail, each
argument optional and already at its C++ default:

- `drag` — empirical extra damping on the Nose-Hoover chains; `0` disables it.
- `mtchain` / `mpchain` — length of the thermostat chain attached to the atoms
  and to the barostat. A *chain* is a cascade of fictitious thermostat
  variables, each one thermostatting the previous; 3 is the standard choice.
- `couple_axis` — per-axis barostat enable `(x, y, z)`. Setting
  `couple_axis[i] = False` freezes cell axis `i`: that edge never rescales,
  e.g. `(False, False, True)` lets only the z edge relax (uniaxial coupling).
- `T_stop` — end temperature [K] of a LAMMPS-style linear temperature ramp.
  The setpoint moves linearly from `T` to `T_stop` across the run span. The
  first `run(frame, n_steps)` sets the span to its own steps and later calls
  continue it. Call `sim.set_run_span(0, total)` before the first run to
  spread one ramp over several calls. The default `None` holds the setpoint at `T`.

### Units

A driver built without `units=` runs in `lj`, reduced units in which the
Boltzmann constant is 1. Parameters in K, ps or bar need a style:
`atv.md.MD(units="metal")`, or `atv.units.set_units("metal")` for every driver built
afterwards.

| Quantity | Unit in `metal` |
|----------|-----------------|
| Distance | Å (Angstrom) |
| Energy | eV |
| Time | ps (1 fs = 0.001) |
| Mass | g/mol (amu) |
| Temperature | K |
| Force | eV/Å |

## REST2 solute tempering

Use `atv.path.Rest2` to evaluate a configuration
or exchange configurations at fixed temperature. For a ladder, pass all Frames
except slot zero as `replicas` and one distinct positive lambda per slot. Call `run` with slot zero
and the number of exchange rounds. Each round pairs adjacent slots starting
at index 0 or 1, alternating across calls. Two slots pair every round.
The returned list contains one decision per pair in proposal order. Each
attempt updates both Frames in place without propagating dynamics. Supply
one uniform draw per pair for replay or set a constructor `seed` for random draws.
After each call, `ladder.trace` holds immutable tuples of the zero-based round,
left and right slot indices, draw and decision. Round numbering continues
across calls. Each decision exposes `components_x` and `components_y` for the
two inputs before the swap, ordered as unscaled solute–solute, mixed and
solvent–solvent energies in eV. Multiply them by λ, √λ and 1 and sum to
recover the energy at any slot.
All operations reject singular nonbonded overlaps before publishing results.
Exchange probabilities use only the solute and mixed energy differences. The
four reported energies still include solvent contributions.

```python
import molpy
import numpy as np
import atomiverse as atv


def replica(distance):
    f = molpy.Frame()
    f.meta["units_style"] = "metal"
    f.box = molpy.Box.cube(30.0)
    a = molpy.Block()
    a.insert("tag", np.array([7, 12], dtype=np.int32))
    a.insert("solute", np.array([1, 0], dtype=np.uint64))
    a.insert("mass", np.array([20.0, 20.0]))
    a.insert("charge", np.array([0.1, -0.1]))
    a.insert("x", np.array([0.0, distance]))
    for axis in "yz":
        a.insert(axis, np.zeros(2))
    f["atoms"] = a
    return f


x, y = replica(3.5), replica(4.1)
h = atv.path.Rest2(
    temperature=300, epsilon=0.006, sigma=3.1, cutoff=9.0, coulomb=14.3996454784255, spring=0.22, length=3.3
)
print(h.evaluate(x, lambda_=1.0))
result = h.attempt(x, y, li=1.0, lj=0.25, draw=0.4)
print(result.ui_x, result.uj_y, result.ui_y, result.uj_x)
print(result.probability, result.accepted, x.meta["energy"], x["atoms"]["fx"])

ladder = atv.path.Rest2(300, 0.006, 3.1, 9.0, 14.3996454784255, 0.22, 3.3, replicas=[y], lambdas=[1.0, 0.25], seed=42)
print([d.accepted for d in ladder.run(x, n_exchanges=3)])
```

Use metal units (Å, eV, elementary charges, amu and K). Each periodic
orthorhombic edge must exceed twice the cutoff. Replicas must agree by
unique tag on mass, charge, binary solute membership, box, bond endpoints
and bond types. The typed form also checks each atom's type by tag.
Set `atoms.solute` independently of atom type, with 1 for solute and 0
for solvent. A pair or bond gets weight λ for two solute atoms, √λ for
one and 1 for neither. Lambdas must be finite and positive.

Choose one of two parameter conventions.

- For uniform interactions, pass `epsilon` (eV), `sigma` (Å), `spring`
  (eV/Å²) and `length` (Å). Atom types are optional. All bonds use type 1.
- For typed interactions, supply `atoms.type_id` as uint64. Give `coeffs`
  one `atv.potentials.pair.LJTypeCoeff(i, j, epsilon, sigma)` per unordered
  type pair, including every diagonal. List either orientation once. REST2
  rejects missing combinations and duplicate rows. Use zero epsilon to
  disable LJ for a pair. Sigma must be positive. Map every bond type to
  its `(spring, length)` in `bond_coeffs`, or pass `{}` for no bonds.
  Type IDs may be sparse. The read-only properties `h.coeffs` and
  `h.bond_coeffs` return copies with the original IDs. The LJ rows retain
  their input order and orientation. Uniform parameters appear as one
  LJ row for (0, 0) and one bond entry for type 1.

Both forms use unshifted 12–6 LJ and direct Coulomb (coefficient in
eV Å/e²) at distances strictly below the same cutoff. Omit per-pair
cutoffs or set them to that value. There is no switching, long-range
correction or PME. List each bond once using zero-based atom row indices
`atomi` and `atomj` and a `type_id` (all uint64). Each bond replaces
only its direct pair with a minimum-image spring of energy
`spring * (r - length)**2 / 2` before scaling, even beyond the cutoff.
Pairs separated by two or three bonds remain active. Other bonded terms
are unsupported.

This three-type example assigns two spring constants and evaluates at λ = ¼.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(24.0)
atoms = molpy.Block()
atoms.insert("tag", np.array([7, 2, 11], np.int32))
atoms.insert("type_id", np.array([0, 1, 2], np.uint64))
atoms.insert("solute", np.array([1, 1, 0], np.uint64))
atoms.insert("charge", np.array([0.12, -0.18, 0.06]))
atoms.insert("mass", np.full(3, 12.0))
atoms.insert("x", np.array([1.2, 3.7, 2.1]))
atoms.insert("y", np.array([1.5, 1.8, 4.8]))
atoms.insert("z", np.array([1.7, 2.1, 2.5]))
frame["atoms"] = atoms
bonds = molpy.Block()
bonds.insert("atomi", np.array([0, 1], np.uint64))
bonds.insert("atomj", np.array([1, 2], np.uint64))
bonds.insert("type_id", np.array([1, 2], np.uint64))
frame["bonds"] = bonds

row = atv.potentials.pair.LJTypeCoeff
h = atv.path.Rest2(
    temperature=300,
    coeffs=[
        row(0, 0, 0.005, 2.1),
        row(0, 1, 0.007, 2.3),
        row(0, 2, 0.009, 2.5),
        row(1, 1, 0.012, 2.4),
        row(1, 2, 0.006, 2.2),
        row(2, 2, 0.008, 2.6),
    ],
    cutoff=9.0,
    coulomb=14.3996454784255,
    bond_coeffs={1: (0.45, 2.4), 2: (0.27, 2.9)},
)
print(h.coeffs[1].epsilon, h.bond_coeffs[2])
print(h.evaluate(frame, lambda_=0.25))
print(frame.meta["energy_pair"], frame.meta["energy_bond"])
```

The four read-only energies refer to the original configurations. A draw
in [0, 1) strictly below the probability exchanges positions, image counters
and unscaled velocities by tag. Otherwise they stay in place. Both outcomes
write the final potential energy, forces and configurational virial
(`meta["stress"]`, xx, yy, zz, xy, xz, yz in eV) of each receiving slot.

## Hamiltonian replica exchange

`atomiverse.path.HRemd` runs a ladder of harmonic springs at one temperature.
It requires both the `md` and `path` modules.
Each replica has just one potential, `0.5 * lambda * (r - center)**2`.
The minimum-image distance `r` joins two atoms identified by distinct tags.
Provide a finite positive `atoms.mass` for every atom, including those outside
the selected pair. If a tag or mass is missing, correct the Frame and retry
the first call on the same ladder.
Supply at least two distinct positive spring constants.
In `metal` units the center is in Å, stiffnesses in eV/Å², temperature in K
and both the timestep and CSVR coupling time in ps.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(30.0)
atoms = molpy.Block()
atoms.insert("tag", np.array([73, 11], dtype=np.int32))
atoms.insert("mass", np.full(2, 39.948))
atoms.insert("x", np.array([0.0, 4.0]))
for axis in "yz":
    atoms.insert(axis, np.zeros(2))
frame["atoms"] = atoms

ladder = atv.path.HRemd(
    73,
    11,
    center=4.0,
    lambdas=[1.0, 4.0, 16.0],
    temperature=300.0,
    dt=0.001,
    steps_per_exchange=800,
    seed=11,
    thermostat_tau=0.1,
    units="metal",
)
ladder.run(frame, n_exchanges=2)
for slot, walker in enumerate(ladder.assignment):
    snapshot = ladder.replica(slot)
    print(slot, walker, snapshot.meta["energy"], snapshot["atoms"]["vx"])
print(ladder.exchange_accepts(), ladder.exchange_attempts(), frame.meta["energy"])
```

For three or more slots the first round proposes (0, 1), (2, 3), … and
the next proposes (1, 2), (3, 4), …. The parity continues across calls.
For a two-slot ladder each call proposes (0, 1) on its first, third and
subsequent odd-numbered rounds. Counters accumulate across calls. The Frame
receives slot zero's coordinates, images and forces in input tag order and
its potential energy under `lambdas[0]`, including after a swap.
The virial describes the final coordinates. The kinetic energy and kinetic
tensor use the final velocities after CSVR, even when slot zero rejects a
swap or sits out the last round. The bath keeps its accumulated heat, so
`conserved` equals `energy + kinetic + thermostat_energy`. Continue on that unchanged Frame or
construct a new ladder for new inputs.

Both `atv.path.HRemd` and `atv.md.Remd` expose the original walker at each
fixed slot through the read-only list property `assignment`. Each read
returns a copy. After a run, `replica(i)` returns a detached Frame in caller
units and tag order. Indices start at zero. An invalid index or a read
before the first run raises `IndexError`. The snapshot includes velocities,
forces and virial for the receiving slot. Hamiltonian exchange keeps the
incoming velocities unchanged and recomputes forces for that slot.
Temperature exchange rescales velocities to the destination temperature.
See the [temperature ladder example](../tutorial/sampling.md) for restart
and continuation options.

### Soft-core coupling ladder

Omit the spring tags and center to vary the dimensionless coupling of a
single LJSoft pair potential. Build with the path, MD, potentials, neighbor
and evaluate modules. Configure the ladder before its first run. Use distinct
couplings in $[0,1]$ and leave the LJSoft template's `lambda_` at 1. Python
checks the derivative at that endpoint when constructing the template, so
every ladder requires $p \ge 1$, even when all its couplings are below 1.
Register a neighbor list covering the raw cutoff. Bonded neighbors also
participate in LJ. For a bonded system supply harmonic tables indexed by
the raw bond type, including row zero. Other bonded terms are unsupported.

This example uses reduced LJ units ($k_B=1$). For `metal`, use eV for
$\epsilon$, Å for all lengths, eV/Å² for $K$, K for temperature and ps
for both times.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("tag", np.array([73, 11], dtype=np.int32))
atoms.insert("mass", np.ones(2))
for axis, delta in zip("xyz", [0.54, 0.72, 0.0]):
    atoms.insert(axis, np.array([4.0 + delta, 4.0]))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in [("atomi", 0), ("atomj", 1), ("type_id", 0)]:
    bonds.insert(key, np.array([value], dtype=np.uint64))
frame["bonds"] = bonds

h = atv.path.HRemd([0.2, 0.6, 1.0], 1.0, 0.002, 3, 11, 0.1, units="lj")
h.set_evaluator(atv.potentials.pair.LJSoft(1.0, 1.0, 3.0, alpha=0.5, p=2))
h.set_evaluator(atv.potentials.bond.Harmonic([2.0], [1.1]))
h.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))
h.run(frame, 3)
print(h.assignment, [d.accepted for d in h.trace])
x, y = h.replica(0), h.replica(1)
decision = h.attempt(x, y, left=0, draw=0.5)
print(decision.probability, x.meta["energy_pair"], x.meta["energy_bond"])
```

For minimum-image distance $r < r_c$, let
$t=\sigma^6/[r^6+\alpha\sigma^6(1-\lambda)^p]$ and $c=(\sigma/r_c)^6$.
The pair contributes $4\epsilon\lambda(t^2-t-c^2+c)$ and vanishes outside
the cutoff. Each stored bond adds $K(r-r_0)^2$ at every coupling.

For configurations $x,y$ at adjacent slots $i,j$, the four decision fields
`ui_x`, `uj_y`, `ui_y`, `uj_x` give the two local and two proposed potentials
in run units. The log ratio is
$[U_i(x)+U_j(y)-U_i(y)-U_j(x)]/(k_BT)$. The common bond terms cancel
before the difference is formed. A swap occurs when `draw` is strictly below
`probability = exp(min(0, log_ratio))`. Positions, image counters and
unscaled velocities move by tag. Couplings, topology and baths stay in
their slots. `trace` holds only the latest call's decisions, with zero-based
`left` and `right` indices. `assignment` gives the initial walker index at
each slot.

`replica(index)` returns a detached snapshot including velocities in the
caller's units and row order. For `attempt`, supply two distinct detached
Frames in **run units** with the same box, typed bond graph and reduced-unit
references. Match all fixed atom inputs by tag, including species, masses,
charges (`atoms.charge`), force-field types (`atoms.type_id`) and any imported
group masks (`atoms.group_mask`). Row order, positions, velocities and image
counters may differ between walkers. The draw must lie in $[0,1)$. Replay writes
the selected configurations, forces, potential components and configurational
virial (`stress` in xx, yy, zz, xy, xz, yz order) to both Frames even on
rejection. It leaves the ladder, RNG, trace and counters unchanged.

## Free and trapped ring polymers

Build the `path` and `md` modules together. Each atom describes one independent
ring polymer. Supply at least one atom, equal finite positive masses and
at least two beads. This example uses reduced LJ units.

```python
import molpy
import numpy as np
from atomiverse.path import Pimd

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
for name, value in {"mass": 1.0, "x": 1.0, "y": 0.0, "z": 0.0, "vx": 0.25}.items():
    atoms.insert(name, np.array([value]))
frame["atoms"] = atoms

polymer = Pimd(
    n_beads=4, temperature=0.75, dt=0.007, steps_per_block=3, seed=42, k_external=0.0, units="lj", device="cpu"
)
polymer.run(frame, n_blocks=2)
print(frame["atoms"]["x"], polymer.radius_of_gyration_sq())
polymer.run(frame, n_blocks=2)
print(polymer.n_beads, polymer.free_particle_rg2_analytic())
```

Use `device="cuda"` in the same example to keep the modes on the GPU.
The default is `device="cpu"`. Each backend has its own random stream,
so equal seeds reproduce a draw on that backend but need not give the same
internal modes across devices. Local PILE requires the CPU driver.

The initial positions and velocities set the centroid. Missing velocities
start at zero. The seed selects independent Gaussian internal coordinates
and velocities at the requested temperature. By default each call advances the exact
harmonic modes by `dt * steps_per_block * n_blocks` and writes centroid
positions back to the Frame. Reuse the same unchanged Frame to continue.
`steps_per_block` accepts positive integers through `2**63 - 1`. Elapsed time is computed in double precision.
Start a fresh `Pimd` with a different seed for an independent sample.

Zero `k_external` gives a free particle. A positive value K adds
`K * |r|² / 2` about the origin **per bead**. To average a physical oscillator
over P beads use `k_external=k_physical/P`. Both `spring_constant()` and K use
energy per squared length. `mean_bead_spread()` and `radius_of_gyration_sq()`
give the same squared distance from the centroid averaged over beads and atoms
in run units. Both use the internal normal modes, so translating a free polymer
leaves its measured spread unchanged even at large unwrapped coordinates.
After a run, `free_particle_rg2_analytic()` gives the free finite-bead thermal
expectation at that mass, even if a trap was used. The propagation assumes
unwrapped positions and independent atoms.

### Local PILE thermostat

To sample with Langevin noise, enable local PILE before the first run.
For example, start a fresh trajectory from the Frame above and continue it
for two more blocks.

```python
thermal = Pimd(4, 0.75, 0.007, steps_per_block=3, seed=42, units="lj")
thermal.set_local_pile(tau_centroid=0.04)
thermal.run(frame, n_blocks=2)
thermal.run(frame, n_blocks=2)
print(thermal.radius_of_gyration_sq())
```

Give a finite positive centroid relaxation time in the same units as
`dt` (reduced time for `lj`, ps for `metal`). The centroid friction is its
reciprocal. Each internal mode uses twice its free frequency, even in a
trap. Every timestep applies independent Gaussian velocity updates before
and after the exact rotation. A free centroid diffuses, so its position
has no stationary distribution. Reuse the driver and unchanged Frame to
preserve the modes and random streams. This equal-mass `Pimd` mode
handles free particles and harmonic traps. For interactions, use `Rpmd` below.

### Physical-mass ring-polymer dynamics

By default, `atv.path.Rpmd` and `atv.path.Pimd(mode="rpmd")` generate
microcanonical trajectories. Temperature sets the cyclic spring frequency.
Enable local PILE for canonical sampling with interactions.
The following two beads start on opposite sides of their centroid.

```python
import molpy
import numpy as np
from atomiverse.path import Pimd


def bead(x):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, value in zip(("mass", "x", "y", "z", "vx", "vy", "vz"), (2.0, x, 0.0, 0.0, 0.1, 0.0, 0.0)):
        atoms.insert(key, np.array([value]))
    frame["atoms"] = atoms
    return frame


centroid = bead(0.0)
ring = Pimd(mode="rpmd", steps_per_block=1, n_beads=2, temperature=0.7, dt=0.001, k_external=1.0, units="lj")
ring.initialize([bead(-0.2), bead(0.2)])
ring.run(centroid, 0)
ring.run(centroid, 20)
print(ring.steps, ring.total_energy, ring.bead(0)["atoms"]["x"])
```

Omit `initialize` to copy the input positions and velocities to every bead.
Provide positive masses and matching tags, topology, units and
boxes. Use the same row order except in a periodic box, which matches by tag. Masses can differ between atoms. If you annotate the
centroid with an LJ reference, use the same reference on every bead and
throughout the run. Its mass, length and energy scales set the reduced
Planck constant used for the springs. Continue on the same
unchanged Frame. A zero-step call publishes the initial observables.
The centroid receives mean positions, velocities, physical forces and potential
energy. `bead(i)` returns a detached Frame with the physical force and potential
at that copy. Later centroid edits leave bead inputs unchanged.
`kinetic`, `spring`, `potential` and `total_energy` are sums
over the ring in run energy units.

The default is free motion. A positive `k_external` adds an isotropic
potential K |r|²/2. Both cases use exact mode rotations. For any other system
leave `k_external` at zero and mount evaluators with `ring.set_evaluator(...)`
before the first run, one call per term, and the neighbor list of the pair
evaluators with `ring.set_neighbor(...)`. Every bead sets up its own copy.
An electronic method keeps the state of its last geometry, so supply one
per bead, `ring.set_evaluator([AM1() for _ in range(n_beads)])`. A Python
function is an evaluator too: it fills `meta["energy"]` and the columns `fx`,
`fy`, `fz` of the Frame it receives. The kicks around the exact rotation of the
free ring make the propagation second order. Reduce `dt` to control energy
drift in microcanonical runs. Constraints are unsupported.

The `Rpmd` driver can evaluate the slow terms on M projected copies of P
beads. Choose an odd positive M below P
or M = P for the full ring. M = 1 evaluates the centroid. The driver
keeps the lowest Fourier modes, scales the slow energy by P/M and
distributes its derivative to all P beads. All spring links remain active.
Mount the slow terms with `set_slow_evaluator`, and with `set_slow_neighbor` if
they need a list, before running, without a trap. Terms from `set_evaluator` still
act on every physical bead.

#### Sampling an interacting ring with local PILE

This example splits a harmonic bond between a fast term on eight physical
beads and a slow term on three projected copies. The atoms have different
masses. Only the slow force evaluation uses the smaller ring.

```python
import atomiverse as atv
import molpy
import numpy as np

f = molpy.Frame()
f.meta["units_style"] = "lj"
atoms = molpy.Block()
for key in ("x", "y", "z", "vx", "vy", "vz"):
    atoms.insert(key, np.array([0.0, 1.0 if key == "x" else 0.0]))
atoms.insert("mass", np.array([1.0, 2.0]))
atoms.insert("tag", np.array([1, 2], np.int32))
f["atoms"] = atoms
bonds = molpy.Block()
for key, value in zip(("atomi", "atomj", "type_id"), (0, 1, 0), strict=True):
    bonds.insert(key, np.array([value], np.uint32))
f["bonds"] = bonds

ring = atv.path.Rpmd(8, 0.7, 0.001, units="lj")
ring.set_evaluator(atv.potentials.bond.Harmonic([1.0], [0.9]))
ring.set_slow_evaluator(atv.potentials.bond.Harmonic([2.0], [0.9]), contracted_beads=3)
ring.set_local_pile(tau_centroid=0.04, seed=41)
ring.run(f, 0)
ring.run(f, 10)
ring.run(f, 10)
print(ring.steps, ring.potential, ring.bead(0)["atoms"]["fx"])
```

Set a finite positive `tau_centroid` in the units of `dt` (reduced time
for `lj`, ps for `metal`). Supply a fast evaluator, a slow evaluator or
both and leave `k_external` at zero. The seed defaults to 1. Read the
settings through `ring.tau_centroid` and `ring.pile_seed`. Both are
`None` when the thermostat is off. The first run locks the settings,
even at zero steps. It consumes no random draws at zero steps. Continuing
on the same unchanged Frame preserves the noise streams and cached forces.

The target weight is $\exp[-H/(P k_B T)]$ for the extensive ring
Hamiltonian $H$. Independent Langevin half-steps bracket the two force
kicks and the exact free rotation. They act on all $P$ modes with
centroid friction $1/\tau$ and internal frictions $2\omega_j$.
Each atom's bead-averaged velocity has equilibrium variance
$k_B T/M_i$ per component, where $M_i$ includes the kinetic-energy unit
conversion. The bath exchanges energy with the ring and changes time
correlations. Use these trajectories for equilibrium sampling.
See [Ceriotti et al., equations 26–36](https://doi.org/10.1063/1.3489925).

`Rpmd.run(frame, steps)` takes individual steps. With `Pimd(mode="rpmd")`,
the same setter applies and `run(frame, n_blocks)` advances
`n_blocks * steps_per_block` steps (default 10 per block).

#### Periodic rings

For a nonperiodic ring, omit the box. If you supply a box, Python RPMD
requires periodicity on all three axes. Use the same fixed orthorhombic
or triclinic cell on every bead, with unique matching atom tags and all
three velocity components.

For each atom, supply integer `ix`, `iy`, `iz` on every bead or omit them
everywhere. Explicit images take precedence, including zeros and images
that give long springs. Without images, bead zero anchors the ring. Each
successive bead takes the nearest Cartesian image to its predecessor.
A tie on any link or a shortest closing link that winds to another image
of bead zero requires explicit images.

RPMD averages positions before wrapping. The centroid and each bead store
a wrapped position `r` and an image triple. Recover the unwrapped position
with `r + H @ image`, where the columns of `H` are the lattice vectors.
Continue on the same unchanged centroid Frame to preserve those images.
Here the second bead lies across a tilted face.

```python
import atomiverse as atv
import molpy
import numpy as np

H = np.array([[8.0, 3.0, 1.0], [0.0, 8.0, 2.0], [0.0, 0.0, 8.0]])
copies = []
for xyz in ([5.0, 8.7, 3.2], [2.0, 0.9, 3.2]):
    f = molpy.Frame()
    f.meta["units_style"] = "lj"
    f.box = molpy.Box(molpy.core.Cell.matrix(H.tolist()))
    a = molpy.Block()
    a.insert("mass", np.ones(1))
    a.insert("tag", np.ones(1, np.int32))
    for axis, value in zip("xyz", xyz, strict=True):
        a.insert(axis, np.array([value]))
        a.insert("v" + axis, np.zeros(1))
    f["atoms"] = a
    copies.append(f)

centroid = copies[0].copy()
ring = atv.path.Rpmd(2, 1.0, 0.001, units="lj")
ring.initialize(copies)
ring.run(centroid, 0)
a = ring.bead(1)["atoms"]
r = np.array([a[k][0] for k in "xyz"])
image = np.array([a["i" + k][0] for k in "xyz"])
print(r + H @ image)  # [5.  8.9 3.2]
```

The trap requires a nonperiodic Frame.

## Plane-wave DFT (`pw` module)

```python
import atomiverse as atv
import molpy
import numpy as np


def silicon(a=5.43):
    """Primitive cell of diamond silicon, lattice constant in Å."""
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    half = a / 2
    frame.box = molpy.Box(molpy.core.Cell.matrix([[0, half, half], [half, 0, half], [half, half, 0]]))
    atoms = molpy.Block()
    for axis in "xyz":
        atoms.insert(axis, np.array([0.0, a / 4]))
    atoms.insert("atomic_number", np.array([14, 14], dtype=np.uint32))
    atoms.insert("mass", np.full(2, 28.085))
    frame["atoms"] = atoms
    return frame


frame = silicon()
pw = atv.pw.PW(
    potentials=[atv.pw.GthPseudopotential(14, "GTH-PBE-q4")],  # analytic GTH for Si; no external file
    ecut_ry=30.0,
)
pw.set_k_points(atv.pw.MonkhorstPack((4, 4, 4), gamma_centered=True))
pw.build(frame)
result = pw.calc_energy(frame)
print(result.energy)  # [Ry]
print(result.converged, result.iterations)
```

### Independent k-point offsets

Choose each reciprocal axis separately with the keyword-only `offsets`.
Each flag is 0 for an unshifted axis or 1 for half a mesh spacing.
The flags replace ordinary Monkhorst–Pack centering, so leave
`gamma_centered=False`. To use the silicon calculation above with six
representatives of twelve points, set the mesh before calling `calc_energy`.

```python
import atomiverse as atv

pw = atv.pw.PW(potentials=[atv.pw.GthPseudopotential(14, "GTH-PBE-q4")], ecut_ry=30)
pw.set_k_points(atv.pw.MonkhorstPack((2, 2, 3), offsets=(1, 0, 1)))
points, weights = pw.k_points.sample()
assert len(points) == 6
```

`sample()` returns copies of the fractional triples in (−½, ½] and their
normalized weights. Use `time_reversal=False` for all twelve points.
With `offsets=(0, 0, 0)` four points map to themselves under inversion,
so the folded mesh has eight representatives.

### Charge density cutoff

```python
from atomiverse.pw import GthPseudopotential, PW

si = GthPseudopotential(14, "GTH-PBE-q4")
pw = PW(potentials=[si], ecut_ry=12, ecutrho_ry=72)
assert pw.ecutrho_ry == 72
```

The read-only `ecutrho_ry` gives the resolved density cutoff in Ry.
Omitting it or passing `None` selects four times `ecut_ry`. PW requires
a finite value at least this large to keep all norm-conserving orbital
products, even where another code would accept a smaller one.
Increasing it can raise FFT memory and runtime without adding orbital modes.

### Isolated GPW with XDM

For neutral restricted PBE at Γ, call `method.set_nonperiodic(True)` and
pass `atv.gpw.XDM([atv.gpw.XDMReference(1), atv.gpw.XDMReference(8)])`
to `method.set_dispersion` before building the method. The converged
`calc_energy(frame)` result includes `e_disp` in Hartree. Inspect
`xdm_atoms`, `volume_ratios` and `xdm_pair(i, j)` on that snapshot.
This orbital correction gives energy only. Calling `atv.gpw.XDM()`
without references selects the fixed free-atom model.
See the [runnable H₂ example](../tutorial/methods/gpw-xdm.md#isolated-density-derived-energy)
for spline conventions and units.

### Explicit GPW basis and potential

Pass a table name or an explicit value independently for each argument of
`atv.gpw.Kind(atomic_number, basis, potential)`. Explicit names are labels.
The objects own their data and expose read-only properties. The following
trial hydrogen parameters illustrate the input format.

```python
import atomiverse as atv
import molpy
import numpy as np

shells = atv.gpw.GaussianBasisSet(
    1,
    0,
    [2],
    [8.3744350009, 1.8058681460, 0.4852531032, 0.1658235797],
    [[-0.0238943732, 0], [-0.185, 0], [-0.2530970874, 0], [-0.6955307423, 1]],
)
basis = atv.gpw.GaussianBasis(1, "trial", [shells])
channel = atv.gpw.GthNonlocalChannel(0, 0.35, [[0.20, -0.075], [-0.075, 0.10]])
potential = atv.gpw.GthPotential(1, "trial", 1, 0.2, [-4.17890044, 0.72446331], [channel])
h = atv.gpw.Kind(1, basis, potential)

bohr = 1 / 1.8897261245650618
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12, 11, 10]) * bohr))
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("mass", np.full(2, 1.008))
for axis, values in zip("xyz", ([5.45, 6.55], [5.15, 5.65], [4.40, 4.80])):
    atoms.insert(axis, np.array(values) * bohr)
    atoms.insert("f" + axis, np.zeros(2))
frame["atoms"] = atoms
method = atv.gpw.GpwDft([h], 400, "PBE")
method.set_grid(1, 40)
method.set_local_pp_on_grid(False)
method.set_eps_default(1e-12)
method.set_convergence(1e-10, residual=1e-10)
method.set_max_iter(200)
method.build(frame)
forces = method.calc_forces(frame)
print(method.last_result.energy_ha, forces)  # Ha and eV/Å
```

Substitute `atv.gpw.Kind(1, basis, "GTH-PBE-q1")` to use a tabulated core,
or `atv.gpw.Kind(1, "DZV-GTH-PADE", potential)` to use tabulated orbitals.

`GaussianBasisSet(n, lmin, nshell, exps, coef)` labels the set with `n`.
Each entry of `nshell` counts radial shells starting at `lmin`. Give one
row of raw coefficients per exponent (Bohr⁻²), with `sum(nshell)` columns
ordered by angular momentum and then shell. The set and channel constructors
reject inconsistent matrix shapes. Supply a full symmetric matrix in Ha for
each channel, radii in Bohr, and unscaled local coefficients in Ha.

`Kind` checks that the basis and potential match the element (Z from 1 to 118),
that the valence charge lies in 1…Z, and that exponents and active radii
are positive. All numbers must be finite. Supply at least one set, no zero
contraction columns and strictly increasing channel angular momenta.
Both angular ranges are 0…6. Empty local coefficients, an empty channel
list and inactive channels with `h=[]` are valid. Supply one kind per
element in the Frame. The method rejects duplicates and checks for missing
species at build time.

### Periodic GPW with Grimme D2

For a neutral closed-shell Γ calculation, pass a `pw.D2` to
`set_dispersion` of `gpw.GpwDft`, or of `gpw.CudaGpwDft` in a CUDA build.
`None`, the default, leaves the electronic calculation uncorrected. This standalone
method requires an orthorhombic cell. Rebuild when the species change.
The scaled pair coefficient and radius sum must fit in double precision.
GPW raises an error before publishing a D2 energy, force or virial that
overflows in electronic Frame units (eV for energy and virial, eV/Å for force).

```python
import molpy
import numpy as np
from atomiverse import gpw
from atomiverse.pw import D2

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(6.0)  # Å
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("mass", np.full(2, 1.008))
for axis, values in zip("xyz", ([2.8, 3.5], [2.7, 3.0], [2.3, 2.6])):
    atoms.insert(axis, np.array(values))
    atoms.insert("f" + axis, np.zeros(2))
frame["atoms"] = atoms
h = gpw.Kind(1, "DZV-GTH-PADE", "GTH-PBE-q1")
model = D2(scale=0.75, cutoff_bohr=16, elements={1: (5, 1.9)})
method = gpw.GpwDft([h], 80, "PBEsol")
method.set_dispersion(model)
method.set_convergence(1e-10)
method.build(frame)
result = method.calc_energy(frame)
if result.converged:
    print(result.energy_ha, result.e_disp)  # Ha, total includes dispersion
    print(method.calc_forces(frame))  # eV/Å
    print(method.calc_stress(frame))  # eV/Å³
```

The element override is (C6 in Ry Bohr⁶, radius in Bohr). Double both
CP2K's C6 in Ha Bohr⁶ and its D2 `R_CUTOFF` in Bohr for this API.
Forces and stress each run a fresh SCF. Stress returns xx, yy, zz, xy,
xz, yz with zero shear. Call `set_stress_axes((True, False, False))`
to compute only xx and return zeros for the other entries.

### Periodic Grimme D2

Pass `dispersion=D2()` to add the periodic correction to the total energy,
forces and cell stress. Omitting `dispersion` or passing `None` leaves it off.
This example uses a displaced SiC cell and overrides two table entries.

```python
import molpy
import numpy as np
from atomiverse.pw import D2, PW, GthPseudopotential

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box(molpy.core.Cell.matrix([[0.03, 2.21, 2.18], [2.17, 0.01, 2.20], [2.19, 2.16, -0.02]]))
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([14, 6], dtype=np.uint32))
for axis, offset in zip("xyz", [1.173, 1.037, 1.129]):
    atoms.insert(axis, np.array([0.0, offset]))
frame["atoms"] = atoms

model = D2(scale=0.82, cutoff_bohr=17.3, elements={14: (120, 3.1), 6: (32, 2.6)})
pw = PW(potentials=[GthPseudopotential(z, "GTH-PBE-q4") for z in (14, 6)], ecut_ry=16, dispersion=model)
pw.set_grid((16, 16, 16))
pw.set_mixing(0.3)
pw.set_convergence(1e-9)
pw.set_max_iter(200)
forces = pw.calc_forces(frame)
assert pw.last_result.converged
print(pw.last_result.energy_ha, forces, pw.calc_stress(frame))
```

`scale` is dimensionless and nonnegative. Its default is 0.75 for PBE.
Choose the scale explicitly for other functionals. The inclusive image
cutoff must be positive and defaults to 200 Bohr. The optional `elements`
mapping replaces table entries by atomic number (1–86). Each pair gives
a nonnegative C6 in Ry Bohr⁶ and a positive radius in Bohr. Zero C6 turns
off pairs involving that element. The method copies the model at construction.

A plane-wave basis *is* the set of plane waves commensurate with the
simulation cell, so `frame.box` is not optional: every entry point
(`build`, `calc_energy`, `calc_forces`, `calc_stress`) raises `RuntimeError` naming the box
rather than iterating to a NaN energy.

`result` also carries `energy_ha` [Hartree], `magnetization` [electrons],
`e_fermi` [Ry], `n_elec_occ`, `e_entropy` [Ry] and `n_kpts`. The last four
are the metallic-smearing channels — with fixed occupations `e_fermi`,
`n_elec_occ` and `e_entropy` stay 0, because that path runs no Fermi-level
search and fractional occupations are what carry an electronic entropy.

### Forces and cell stress

Keep the same `pw` instance for successive energy, force and stress calls.
Standalone `calc_forces` and `calc_stress` calls reuse the preceding SCF and its
`last_result` when the geometry, species, cell and settings match. Changing
these inputs, calling `pw.calc_energy(frame)` explicitly or evaluating inside a parent
driver starts a fresh solve and updates `last_result`.

```python
forces = pw.calc_forces(frame)  # (n_atoms, 3) [eV/Å]; also writes fx/fy/fz
print(frame.meta["energy"])  # [eV] — the SCF that produced those forces
stress = pw.calc_stress(frame)  # Voigt xx, yy, zz, xy, xz, yz [eV/Å³]
```

With an explicit `pw.set_grid` and restricted fixed occupations, PW tightens
the density stopping threshold to `min(tol, max(2e-14, 1e-4 * tol))`.
Small force components can still change after the total energy stabilizes,
so these calculations may need more SCF iterations.

The forces are analytic — local Hellmann-Feynman + Ewald ion-ion +
Kleinman-Bylander nonlocal, evaluated at the converged density rather than
by differencing energies — and are written back to the frame's `fx`/`fy`/`fz`
columns along with that SCF's total energy in eV. The stress is the
Nielsen-Martin cell derivative in the mechanical (CP2K) sign,
σ = −(1/V)·∂E/∂ε, so a cell compressed below its equilibrium lattice
constant returns a positive diagonal. Its returned vector is intensive
[eV/Å³], while `frame.meta["stress"]` stores the extensive virial
`stress * frame.box.volume()` [eV], excluding the kinetic contribution.
Limits are listed in the [DFT roadmap](../roadmap/dft.md).

Note the unit split: `PWResult` keeps the solver's Rydberg — 1 Ry = ½
Hartree, spelled 1 Ry = 13.605693 eV in the engine
(`cpu::pw::rounded_units::rydberg_to_ev`, the Quantum ESPRESSO-rounded value) —
while Frame energies use eV, forces use eV/Å, and the Frame's extensive
virial uses eV. Divide that virial by the cell volume [Å³] to obtain stress
[eV/Å³]. Molecular SCF and GPW result energies use Hartree; these method
result conventions do not change the shared Frame units.

### Spin, functionals and metals

```python
pw = atv.pw.PW(
    potentials=[atv.pw.GthPseudopotential(14, "GTH-PBE-q4")], ecut_ry=30.0, xc="LSDA"
)  # name, not an enum; unknown names raise ValueError
pw.set_k_points(atv.pw.MonkhorstPack((4, 4, 4), gamma_centered=True))
# Collinear; needed for an odd electron count. With fixed occupations
# N↑ − N↓ = M − 1 exactly; the default M is the lowest one possible.
pw.set_spin(True, multiplicity=1)
# Or "none" (default), "fermi_dirac", "methfessel_paxton"; width [Ry].
pw.set_smearing("gaussian", width_ry=0.01)
pw.set_extra_bands(8)  # empty states above E_F for the μ search
```

The plane-wave `xc` names are `"LSDA"`, `"PZ81"`, `"PW92"` (CPU, with Slater exchange),
`"PBE"` (default), `"PBEsol"`, `"RevPBE"`, `"RPBE"`, `"PW86PBE"`, `"BLYP"`,
`"OptB88VdW"`, `"B3LYP"`, `"PBE0"`, `"B2PLYP"`, `"CAMB3LYP"`, `"PADE"`. There is no fallback — an
unknown name raises `ValueError` listing them.

The default restricted path doubly occupies every band, so it needs an even
valence-electron count and refuses an odd one with `ValueError` (a single H
atom in a box is the standard case: call `set_spin(True)`). Metallic smearing accepts an odd count instead, by
letting the occupations be fractional.

For reference, Si₂ in the fcc primitive cell at *a* = 5.43 Å with one atom
displaced +0.08 Å along *x*, `GTH-PBE-q4`, `ecut_ry = 8`, Γ-only
(the default), `tol = 1e-6`, `max_iter = 40`, `xc = "LSDA"` gives
max|F| = 2.517979 eV/Å.

### Plane-wave Born-Oppenheimer MD

```python
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.pw import PW, GthPseudopotential

frame = silicon()  # defined at the start of this section
pw = PW(potentials=[GthPseudopotential(14, "GTH-PBE-q4")], ecut_ry=8.0)
pw.set_convergence(1e-4)
pw.set_max_iter(12)  # one step is one whole SCF — budget it

sim = MD(units="metal")  # Å, eV, ps, g/mol, K
sim.set_integrator(VelocityVerlet(0.0005))  # dt [ps] (0.5 fs)
sim.set_evaluator(pw)
sim.run(frame, 3)
print(frame.meta["energy"])  # [eV]
```

`PW` rides the same plural `set_evaluator` slot as the pair styles
and `AM1`; registering it makes the loop Born-Oppenheimer dynamics —
the electrons re-converged at every geometry the nuclei reach, with analytic
forces from the converged density. It takes no `NeighborList` (a plane-wave
Hamiltonian is not a pair style), needs the frame's `atomic_number` [Z] and
`mass` [amu] columns and a box, and the driver borrows the same method instance, keeping its Python owner
alive. Per-step results land on both the frame and the method's `last_result` property. Cost is the thing to
plan around: a step is *one* SCF solve (the analytic forces reuse the
converged density), seconds of work at production settings. A
Python-side run therefore wants a small cell, a low `ecut_ry` and a modest
`max_iter`.

### Immutable norm-conserving potentials

| Member | What it takes |
|--------|---------------|
| `potentials` | Ordered sequence of immutable `GthPseudopotential(atomic_number, name)` and `UpfPseudopotential(path)` providers. Each position is a zero-based provider slot. GTH selects a published table for an explicit element; UPF loads its declared element and integral valence once. |

To use multiple providers for the same element, set `atoms.pw_species` to a
`uint64` column of zero-based indices into `potentials`. Each selected
provider must match the atom’s `atomic_number`. Without this column, supply
exactly one provider for each element in the Frame.

A single
calculation can combine GTH and NC-UPF providers. XML NC-UPF nonlinear core
corrections are applied; USPP, PAW and spin-orbit channels are rejected at
admission. The CPU PW path uses one
NC operator implementation for built-in and independently authored C++
providers. A physical provider never owns an electronic Driver.

Without the `pw` module the PW types are not exported; rebuild with
`python -m atomiverse config pw …` to use this API.

## Profiling

```python
sim.enable_profiling("components")  # "off" | "components" | "scopes" | "trace"
sim.run(frame, 1000)
profile = sim.profile()  # parsed atomiverse.profile/1 JSON
for site in profile["sites"]:
    print(site["key"], site["category"], site["calls"], site["total_s"])
```

`enable_profiling` clears the samples recorded so far, so calling it after a
warm-up run starts a fresh measurement. The CPU default is `"components"`,
which also prints the LAMMPS-style time breakdown at the end of every run;
`"off"` silences it. The CUDA default is `"off"`: profiling brackets each
launch with CUDA events and keeps CUDA graphs off. The document's fields are
described in the [profiling page](../developer/profiling.md).

## Examples

`examples/python/` holds five scripts. They use the MolCrafts stack only —
molpy and numpy — never ASE or matplotlib.

The first three run on a `config md minimize am1` build, need no external program, finish in
seconds, and **exit nonzero** when their own sanity check fails, so they
can be smoke-run:

| Script | What it demonstrates |
|--------|----------------------|
| `md_lj_argon.py` | NVT molecular dynamics: 64 Lennard-Jones argon atoms, `VelocityVerlet` + `Langevin`, 200 steps; reads potential and kinetic energy back from `frame.meta`. Checks the energies are finite, the kinetic energy positive and the atoms moved. |
| `minimize_lj_dimer.py` | L-BFGS geometry optimization of an Ar dimer onto the analytic minimum `r* = 2^(1/6)·sigma`, with `ForceConverged` as the separate stop policy. Checks \|r − r\*\| < 0.01 Å and that the criterion — not the iteration budget — ended the run. |
| `am1_ch4.py` | AM1 semiempirical single point on methane: total energy [eV], heat of formation [eV] and Mulliken charges [e] written back to the frame's `charge` column. Checks the SCF converged, the charges sum to zero and carbon is negative. |

```bash
cd /path/to/Atomiverse
# Development tree; an installed wheel needs no PYTHONPATH at all.
export PYTHONPATH="$PWD/build-py:$PWD/python/src"

python examples/python/md_lj_argon.py
python examples/python/minimize_lj_dimer.py
python examples/python/am1_ch4.py
```

`gaff_parameterize.py` types ethanol with molpy's GAFF2 typifiers, assigns
AM1-BCC charges with `atomiverse.semiempirical.AM1BCCCharges` (needs the `am1`
module) and writes `ethanol.mol2` / `ethanol.frcmod` to the working directory.

`cantilever.py` compares standard and enhanced eight-node hexahedra, quadratic
hexahedra and two tetrahedral elements. A transverse end force bends and
shears the beam, so the reference deflection includes both effects. The
example needs the `fem` module.

## Next steps

- **Benchmarks** — the native timing cases (see `benchmarks/README.md`).
- **Tests** — `python/tests` shows every class in use; `regressions` checks the
  physical principles.
