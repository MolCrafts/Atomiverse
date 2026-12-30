# Classical short-range pair styles and walls

Short-range pair potentials and continuum walls for molten salts, ionic
crystals and electrode walls, each a Component on `cpu::Evaluate` or
`cpu::md::MD` (never a Driver category), parameterized by constructor
arguments and `set_*` calls (no `*Config` bag, no factory). Energies land on
`kEnergy`, forces on `kAtom_f*`.

- `cpu::PairBorn` — Born–Mayer–Huggins (LAMMPS `pair_style born`),
  `Potential`; single-type `PairBorn{A, rho, sigma, C, D, rc}` or a multi-type
  `std::vector<BornTypeCoeff>` table (Fumi–Tosi ion–ion short range; no
  Lorentz–Berthelot mixing — unlisted type pairs do not interact).
- `cpu::PairBuck(A, rho, C, cutoff)` — Buckingham (LAMMPS `pair_style buck`),
  `Potential`.
- `cpu::md::FixWallLJ1043` — Steele 10-4-3 continuum wall (LAMMPS
  `fix wall/lj1043`), `Bias`, default `md::Phase::post_force` order +100.
- Coulomb is always a separate component (`cpu::PairCoulCut`, or `CoulLong` +
  a reciprocal partner).

For backend coverage see the [force-field roadmap](../../roadmap/force-fields.md)
and [moving walls](../../roadmap/molecular-dynamics.md#4-nonequilibrium).

Record of the comparison with the reference program: [`regressions/forcefield/pair-styles/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/forcefield/pair-styles).

## Common setup

- **Build:** every section requires `-DATV_BUILD_POTENTIALS=ON`.
- **Reference: LAMMPS** unless specified otherwise, version **30 Mar 2026 -
  Development**, `units metal` (eV, Å), `run 0`, thermo PE + forces dumped with
  `%.16e`. Each pin is also checked against an independent analytic evaluation
  of the same algebra. See also the
  [capability map](https://github.com/MolCrafts/Atomiverse/blob/78e444926ce90bfb51985d702f1ecd644ab5c866/.claude/notes/metalwalls-capability-map.md).
- **Energy shift.** `PairBorn` and `PairBuck` shift so \(U(r_c)=0\)
  (LAMMPS `pair_modify shift yes`); `PairBorn::set_energy_shift(false)` turns
  the shift off. Forces use the unshifted derivative (the
  shift is constant). `PairCoulCut` is unshifted.
- **Neighbor list.** Every pair style walks the list of the registered
  `NeighborList`, the multi-type `PairBorn` included. Without one, `build()`
  raises an error.
- **Units.** `set_units("metal")` makes the numbers below eV and Å and selects
  the Coulomb constant of `PairCoulCut`. The default style is `lj`.
- **Out of scope:** special-bond scaling tables and long-range Coulomb.

## born-repulsion-foothold — Born–Mayer–Huggins ion dimer (LAMMPS `pair_style born`) {#born-repulsion-foothold}

### Summary

Born–Mayer–Huggins (BMH) short-range pair energy and force: exponential core
repulsion plus attractive \(r^{-6}\) and \(r^{-8}\) tails, shifted so
\(U(r_c)=0\). The section is a two-atom single-type dimer against LAMMPS
`pair_style born` (`pair_modify shift yes`), asserting energy and \(F_x\) to
\(10^{-10}\) eV (eV/Å). Coulomb is not included — compose with `PairCoulCut` /
`coul/long` for ionic force fields (see [`fumi-tosi-nacl`](#fumi-tosi-nacl)).

### Method

LAMMPS `pair_style born` form (coeff order `A rho sigma C D`; \(\rho\) is the
softness length in Å):

\[
E(r) = A\,e^{(\sigma-r)/\rho} - \frac{C}{r^{6}} + \frac{D}{r^{8}},
\quad r < r_c,
\qquad
E_{\mathrm{shift}}(r) = E(r) - E(r_c)
\]

\[
\frac{\mathrm{d}E}{\mathrm{d}r}
  = -\frac{A}{\rho}\,e^{(\sigma-r)/\rho}
  + \frac{6C}{r^{7}}
  - \frac{8D}{r^{9}}
\]

| Item | Setting |
| ---- | ------- |
| Atoms | 2 (single type, `kAtom_type = 0`) |
| Separation \(r\) | 2.5 Å along \(x\) |
| Box | cubic 40 Å, fully periodic |
| \(A\) | 1000.0 eV |
| \(\rho\) | 3.0 Å |
| \(\sigma\) | 1.0 Å |
| \(C\) | 50.0 eV·Å⁶ |
| \(D\) | 20.0 eV·Å⁸ |
| \(r_c\) | 8.0 Å |
| Driver | `cpu::Evaluate` + `set_evaluator(PairBorn{…})` |

LAMMPS twin: `pair_style born 8.0`, `pair_coeff 1 1 1000.0 3.0 1.0 50.0 20.0`,
`pair_modify shift yes`.

### Usage

```cpp
const double A = 1000.0;   // eV
const double rho = 3.0;    // Å
const double sigma = 1.0;  // Å
const double C = 50.0;     // eV·Å⁶
const double D = 20.0;     // eV·Å⁸
const double rc = 8.0;     // Å
const double r = 2.5;      // Å

cpu::Frame f(2);
f.span(kAtom_x)[0] = 0;
f.span(kAtom_y)[0] = 0;
f.span(kAtom_z)[0] = 0;
f.span(kAtom_x)[1] = r;
f.span(kAtom_y)[1] = 0;
f.span(kAtom_z)[1] = 0;
for (int i = 0; i < 2; ++i) {
    f.span(kAtom_mass)[i] = 1.0;
    f.span(kAtom_type)[i] = 0;
    f.span(kAtom_tag)[i] = i + 1;
}
f.box = cpu::Box::cubic(40.0);

cpu::Evaluate eval;
eval.set_units("metal");
eval.set_neighbor(cpu::NeighborList<>{rc, /*skin=*/0.3});
eval.set_evaluator(cpu::PairBorn{A, rho, sigma, C, D, rc});
eval.build();
eval.run(f);

const double E = f.meta.get(kEnergy);  // [eV]
```

Multi-type Fumi–Tosi table:

```cpp
// type_i, type_j, A [eV], rho [Å], sigma [Å], C [eV·Å⁶], D [eV·Å⁸]
const std::vector<cpu::BornTypeCoeff> coeffs{
    {0, 0, 25.4435, 0.317, 2.340, 101.1719, 48.1771},
    {0, 1, 20.3548, 0.317, 2.755, 48.1771, 48.1771},
    {1, 1, 25.4435, 0.317, 3.170, 278.122, 694.480},
};
cpu::PairBorn born(coeffs, /*cutoff [Å]=*/12.0);
```

On classical MD the same component binds with `sim.set_evaluator(...)`. Files:
`pair_born.h` (`PairBorn`, `BornTypeCoeff`), `src/cpu/potentials/pair_born.cpp`;
unit tests in `tests/cpu/potentials/test_pair_born.cpp` (analytic shifted \(U\)
and \(\mathrm{d}U/\mathrm{d}r\) to \(10^{-12}\)).

### Validation (reference: LAMMPS)

| Quantity | Atomiverse / pin | LAMMPS pin | Tol | Notes |
| -------- | ---------------: | ---------: | --- | ----- |
| \(E\) [eV] | **509.3671885909988** | **509.3671885909988** | \(\lvert\Delta E\rvert\le 10^{-10}\) | shifted pair energy |
| \(F_{1x}\) [eV/Å] | **−2.0172730961087780×10²** | **−2.0172730961087780×10²** | \(\lvert\Delta F\rvert\le 10^{-10}\) | atom at \(x=0\) |
| \(F_{2x}\) [eV/Å] | **+2.0172730961087780×10²** | **+2.0172730961087780×10²** | \(\lvert\Delta F\rvert\le 10^{-10}\) | atom at \(x=2.5\) Å |
| \(F_{1y},F_{1z},F_{2y},F_{2z}\) | **0** | **0** | \(10^{-10}\) | transverse components |

### References

- LAMMPS `pair_style born` (Born–Mayer–Huggins), `pair_modify shift`
- Born–Mayer; Huggins–Mayer / Fumi–Tosi molten-salt short-range forms

## buckingham-pair-lammps — Buckingham ion dimer (LAMMPS `pair_style buck`) {#buckingham-pair-lammps}

### Summary

`cpu::PairBuck` evaluates the Buckingham (Born–Mayer repulsion + \(C/r^{6}\)
dispersion) pair potential, matching LAMMPS `pair_style buck` with
`pair_modify shift yes`, on a two-atom single-type dimer. Energy and forces are
asserted against the offline LAMMPS pins to \(10^{-10}\) eV (eV/Å) — a
dimer single point is algebraically exact against the shifted formula, so the
tolerance catches a wrong shift, units or force sign without neighbor-rebuild
noise.

### Method

\[
E(r) = A\,e^{-r/\rho} - \frac{C}{r^{6}},\quad r < r_c,
\qquad
E_{\mathrm{shift}}(r) = E(r) - E(r_c),\qquad
E(r_c)=A\,e^{-r_c/\rho}-\frac{C}{r_c^{6}}
\]

\[
\frac{\mathrm{d}E}{\mathrm{d}r}
  = -\frac{A}{\rho}\,e^{-r/\rho} + \frac{6C}{r^{7}}
\]

Newton third-law pair forces along \(\mathbf{r}_{ij}\); min-image under PBC.

| Item | Setting |
| ---- | ------- |
| Atoms | 2, single type; atom 0 at origin, atom 1 at \((2.5, 0, 0)\) Å |
| Box | cubic 40 Å, PBC |
| \(A\) | 1000.0 eV |
| \(\rho\) | 0.3 Å |
| \(C\) | 50.0 eV·Å⁶ |
| \(r_c\) | 8.0 Å |
| LAMMPS twin | `pair_style buck 8.0`, `pair_coeff 1 1 1000.0 0.3 50.0`, `pair_modify shift yes` |

**Out of scope:** multi-type coefficients / mixing (the multi-type salt path is
`PairBorn`, [`fumi-tosi-nacl`](#fumi-tosi-nacl)).

### Usage

Same frame as [`born-repulsion-foothold`](#born-repulsion-foothold):

```cpp
cpu::Evaluate eval;
eval.set_units("metal");
eval.set_neighbor(cpu::NeighborList<>{/*cutoff=*/8.0, /*skin=*/0.3});
eval.set_evaluator(cpu::PairBuck{/*A=*/1000.0, /*rho=*/0.3, /*C=*/50.0,
                                 /*rc=*/8.0});
eval.build();
eval.run(f);

const double E = f.meta.get(kEnergy);           // eV
const double fx0 = f.span(kAtom_fx)[0];         // eV/Å
const double fx1 = f.span(kAtom_fx)[1];         // eV/Å
```

Files: `pair_buck.h`, `src/cpu/potentials/pair_buck.cpp`; unit tests in
`tests/cpu/potentials/test_pair_buck.cpp` (analytic \(E,F\); zero at \(r_c\);
invalid parameters).

### Validation (reference: LAMMPS)

| Quantity | Atomiverse / pin | LAMMPS offline pin | Tol | Notes |
| -------- | ---------------: | -----------------: | --- | ----- |
| \(E\) [eV] | **0.03576020865970150342** | **0.03576020865970150342** | \(1\times 10^{-10}\) eV | |
| \(F_{1x}\) [eV/Å] | **−0.30971158806504689** | **−0.30971158806504689** | \(1\times 10^{-10}\) eV/Å | atom 0 (at origin) |
| \(F_{2x}\) [eV/Å] | **+0.30971158806504689** | **+0.30971158806504689** | \(1\times 10^{-10}\) eV/Å | atom 1; Newton III |
| \(F_{iy}, F_{iz}\) | **0** | **0** | \(1\times 10^{-10}\) eV/Å | transverse components |

## fumi-tosi-nacl — Fumi–Tosi multi-type Born + Coulomb, NaCl four-ion square {#fumi-tosi-nacl}

### Summary

Fumi–Tosi short-range ion–ion interactions for molten salts / alkali halides
are the BMH pair with per type-pair coefficients plus a separate Coulomb term:
multi-type `cpu::PairBorn` + `cpu::PairCoulCut` on `cpu::Evaluate`, against
LAMMPS `pair_style hybrid/overlay born coul/cut` on a four-ion planar NaCl
square.

### Method

BMH (shifted, as in [`born-repulsion-foothold`](#born-repulsion-foothold),
LAMMPS `pair_modify pair born shift yes`):

\[
E_{\mathrm{born}}(r)=A\,e^{(\sigma-r)/\rho}-\frac{C}{r^{6}}+\frac{D}{r^{8}}-E(r_c),
\quad r < r_c
\]

Coulomb (unshifted cut, LAMMPS metal `coul/cut`):

\[
E_{\mathrm{coul}}(r)=\mathrm{qqr2e}\,\frac{q_i q_j}{r},\quad
\mathrm{qqr2e}=14.399645\ \mathrm{eV\cdotÅ}
\]

(same as `units::coulomb`). LAMMPS twin:

```text
pair_style hybrid/overlay born 12.0 coul/cut 12.0
pair_modify pair born shift yes
```

| Field | Value |
| ----- | ----- |
| Atoms | 4 (2 Na + 2 Cl planar square) |
| Edge \(d\) | 2.82 Å |
| Positions [Å] | Na(10,10,20), Cl(12.82,10,20), Na(12.82,12.82,20), Cl(10,12.82,20) |
| Box | cubic 40 Å, PBC |
| Types | Na = frame type 0 / LAMMPS type 1; Cl = 1 / 2 |
| Charges | \(q_{\mathrm{Na}}=+1\), \(q_{\mathrm{Cl}}=-1\) |
| \(r_c\) | 12.0 Å (Born and Coulomb) |

| Pair | \(A\) [eV] | \(\rho\) [Å] | \(\sigma\) [Å] | \(C\) [eV·Å⁶] | \(D\) [eV·Å⁸] |
| ---- | ---------: | -----------: | -------------: | ------------: | ------------: |
| Na–Na | 25.4435 | 0.317 | 2.340 | 101.1719 | 48.1771 |
| Cl–Cl | 25.4435 | 0.317 | 3.170 | 278.122 | 694.480 |
| Na–Cl | 20.3548 | 0.317 | 2.755 | 48.1771 | 48.1771 |

The parameter set is a regression table, not a production NaCl force-field
catalog; callers supply their own Fumi–Tosi tables as `BornTypeCoeff`.

### Usage

```cpp
const double d = 2.82;
const double rc = 12.0;

cpu::Frame f(4);
const double xs[4] = {10.0, 10.0 + d, 10.0 + d, 10.0};
const double ys[4] = {10.0, 10.0, 10.0 + d, 10.0 + d};
const int types[4] = {0, 1, 0, 1};
const double qs[4] = {1.0, -1.0, 1.0, -1.0};
const double masses[4] = {22.9898, 35.453, 22.9898, 35.453};
for (int i = 0; i < 4; ++i) {
    f.span(kAtom_x)[i] = xs[i];
    f.span(kAtom_y)[i] = ys[i];
    f.span(kAtom_z)[i] = 20.0;
    f.span(kAtom_type)[i] = types[i];
    f.span(kAtom_charge)[i] = qs[i];
    f.span(kAtom_mass)[i] = masses[i];
    f.span(kAtom_tag)[i] = i + 1;
}
f.box = cpu::Box::cubic(40.0);

cpu::PairBorn born(
    {{0, 0, 25.4435, 0.317, 2.340, 101.1719, 48.1771},
     {1, 1, 25.4435, 0.317, 3.170, 278.122, 694.480},
     {0, 1, 20.3548, 0.317, 2.755, 48.1771, 48.1771}},
    rc);

cpu::Evaluate eval;
eval.set_units("metal");
eval.set_evaluator(std::move(born));
eval.set_evaluator(cpu::PairCoulCut{rc});
eval.set_neighbor(cpu::NeighborList<>{rc, /*skin=*/0.3});
eval.build();
eval.run(f);
```

Both terms walk the same neighbor list.

### Validation (reference: LAMMPS)

| Quantity | Atomiverse / pin | LAMMPS | Tol | Notes |
| -------- | ---------------: | -----: | --- | ----- |
| \(E\) [eV] | `54.7707332302457` | same | \(1\times 10^{-9}\) eV | total PE = Born + Coulomb |
| \(E_{\mathrm{vdwl}}\) (Born) [eV] | — | `67.97442356628899` | diagnostic | LAMMPS thermo `evdwl` |
| \(E_{\mathrm{coul}}\) [eV] | — | `-13.20369033604329` | diagnostic | LAMMPS thermo `ecoul` |
| \(F_{0x}=F_{0y}\) (Na, atom 0) [eV/Å] | `-5.1254154966280602e+01` | same | \(1\times 10^{-8}\) eV/Å | planar symmetry |
| \(F_{1x}=-F_{1y}\) (Cl, atom 1) [eV/Å] | `+5.5205811735300870e+01` | same | \(1\times 10^{-8}\) eV/Å | |
| \(F_{iz}\) | `0` | `0` | \(1\times 10^{-8}\) eV/Å | planar square |
| Atom 2 force | \(-F_0\) | symmetry | \(1\times 10^{-8}\) eV/Å | opposite-corner Na |

The section asserts \(E\), \(F_0\), \(F_1\), zero \(F_z\) and the opposite-corner
Na force; the \(E_{\mathrm{vdwl}}\) / \(E_{\mathrm{coul}}\) split is a diagnostic.

### Limitations

- **Four ions** prove multi-type table + hybrid Born/Coulomb parity, not bulk
  molten-salt throughput or thermodynamics.
- **Cutoff Coulomb only.** No PME / `coul/long` in this pin.

### References

- LAMMPS `pair_style born`, `pair_style coul/cut`, `pair_style hybrid/overlay`
- F. G. Fumi, M. P. Tosi, *J. Phys. Chem. Solids* **25**, 31 (1964); M. P. Tosi, F. G. Fumi, *J. Phys. Chem. Solids* **25**, 45 (1964)

## Fixed LJ 9-3 and 12-6 walls in Python

Register one face per plane. Here a single argon atom lies between two
different walls. The same objects report the reaction after a single point
and after a Verlet step.

```python
import atomiverse as atv
import molpy
import numpy as np
from atomiverse.md import FixWallLJ93, FixWallLJ126

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(32.0)
atoms = molpy.Block()
atoms.insert("type_id", np.array([0], dtype=np.uint64))
for key, value in zip(("x", "y", "z", "mass"), (10.0, 10.0, 7.0, 39.948)):
    atoms.insert(key, np.array([value]))
frame["atoms"] = atoms

low = FixWallLJ93(axis=2, side=-1, wall_pos=4, epsilon=0.010338, sigma=3.6, cutoff=12)
high = FixWallLJ126(2, 1, 12, 0.010338, 3.6, 12)
point = atv.Evaluate(units="metal")
md = atv.md.MD(units="metal")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
for driver in (point, md):
    driver.set_evaluator(low)
    driver.set_evaluator(high)
point.run(frame)
print(frame.meta["energy"], low.last_reaction, high.last_reaction)
md.run(frame, 1)
print(frame["atoms"]["fz"], low.last_reaction, high.last_reaction)
```

Axes 0, 1 and 2 mean x, y and z. A low face (−1) requires every atom
above the plane along that axis. A high face (+1) requires every atom
below it. Contact or crossing raises an error. In metal units the plane,
sigma and cutoff are in Å, epsilon in eV and the timestep in ps. Use
positive epsilon, sigma and cutoff. Energy is shifted to zero at the
cutoff. The interior force is unchanged and both quantities vanish at
and beyond the cutoff.

The read-only `last_reaction` is the signed force on the plane along
the positive axis (eV/Å here), opposite to the sum of that face's forces
on local atoms. It starts at zero and updates after each successful
face evaluation. Drivers retain registered faces. Use a single rank
without the MPI launcher.

## Compress a slab with moving LJ 9-3 walls

Give each face a `ramp=(stop, first, last)` to move it linearly from
`wall_pos` to `stop` in run length units. The example moves both faces
inward by 0.2 over four Verlet steps and leaves the box unchanged.
Register each face once with `md.set_observer(face)`. This works for
moving 9-3 faces on CPU and fixed faces on CPU or CUDA. The CPU example
below uses the equivalent `md.set_evaluator(face)`. On CPU, the read-only
`face.ramp` returns the schedule tuple or `None` for a fixed face.

The reference for moving walls is LAMMPS 22 Jul 2025 Update 4 with
`units lj`, `fix wall/lj93` and variable coordinates in box units.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12, pbc=[False, True, True])
atoms = molpy.Block()
atoms.insert("type_id", np.ones(2, dtype=np.uint32))
atoms.insert("mass", np.ones(2))
for key, values in zip("xyz", ([2.95, 8.8], [3.0, 6.0], [3.0, 6.0])):
    atoms.insert(key, np.array(values))
    atoms.insert("v" + key, np.zeros(2))
frame["atoms"] = atoms

md = atv.md.MD(units="lj")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
low = atv.md.FixWallLJ93(0, -1, 2, 0.5, 1, 2.5, ramp=(2.2, 0, 4))
high = atv.md.FixWallLJ93(0, 1, 10, 0.75, 1, 2.5, ramp=(9.8, 0, 4))
print(low.ramp, high.ramp)
md.set_evaluator(low)
md.set_evaluator(high)
for steps in (0, 2, 2):
    md.run(frame, steps)
    print(frame.meta["energy"], low.last_reaction, high.last_reaction)
```

Use a single rank and integer steps with `0 <= first < last`. The face
holds its initial position through `first` and its final position from
`last` onward. A zero-step run evaluates the current position. Successive
runs on the same frame continue the schedule. A fresh frame starts at
step zero and `Evaluate` uses the starting plane. Keep the other axes
periodic unless they also have confinement. Choose the timestep and wall
speed so no atom touches or crosses either face.

Only the plane position changes. The reported potential includes the
instantaneous shifted wall energy. It excludes accumulated compression
work, so the driven system need not conserve energy.

## Fixed harmonic wall

Use `atv.md.FixWallHarmonic` to repel atoms near a fixed plane. For example,
a particle at \(x=9.5\) is 1.5 length units above this lower wall.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(16, pbc=[False, True, True])
atoms = molpy.Block()
atoms.insert("type_id", np.ones(1, dtype=np.uint32))
for key, value in zip(("x", "y", "z", "mass"), (9.5, 8.0, 8.0, 1.0)):
    atoms.insert(key, np.array([value]))
frame["atoms"] = atoms

wall = atv.md.FixWallHarmonic(axis=0, side=-1, wall_pos=8, epsilon=1.25, cutoff=4)
point = atv.Evaluate(units="lj")
point.set_evaluator(wall)
point.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"][0], wall.last_reaction)
# 7.8125  6.25  -6.25
```

The five constructor arguments are read-only properties. For example,
`wall.wall_pos` is 8 and `wall.cutoff` is 4 in the run's length units.

Choose axis 0, 1 or 2 for x, y or z. With plane coordinate \(p\) and
side \(s=-1\) (low) or \(+1\) (high), the inward distance is
\(d=s(p-x_a)\). For \(0<d<c\), the energy is \(\epsilon(c-d)^2\),
the axial force is \(-2s\epsilon(c-d)\), and the normal virial is
\(2\epsilon d(c-d)\). Energy and force vanish at and beyond the cutoff
\(c\). Supply finite lengths for the plane and positive cutoff, and a
positive finite `epsilon` in energy per length squared. Contact or
penetration raises an error before this face adds any force.

For dynamics, register each face with `MD.set_evaluator` on a single
rank. The wall acts before the first Verlet kick and after each force
evaluation. Use a nonperiodic normal axis for confinement. A periodic
axis still wraps positions. Read `last_reaction` on each face for the
opposite of its total force on the atoms, in run force units.

## Fixed spherical and cylindrical walls

`FixWallRegion` confines atoms inside (`"in"`) or outside (`"out"`) a sphere.
Set `axis=0`, `1` or `2` for an infinite cylinder through `center` parallel to
x, y or z. The wall uses Cartesian coordinates without periodic imaging.
Run on a single rank. Register the same kind of evaluator with
`atv.md.MD.set_evaluator` for velocity Verlet, including the first kick.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("type_id", np.zeros(1, dtype=np.uint64))
for key, value in zip(("x", "y", "z", "mass"), (13.0, 6.0, 11.25, 1.0), strict=True):
    atoms.insert(key, np.array([value]))
frame["atoms"] = atoms

wall = atv.md.FixWallRegion((10, 10, 10), 4.5, "out", epsilon=2.5, cutoff=2, axis=2)
point = atv.Evaluate(units="lj")
point.set_evaluator(wall)
point.run(frame)
print(wall.distance((13, 6, 11.25)), wall.last_energy, wall.last_reaction)
```

Here the gap is 0.5, the energy is 5.625 and the wall feels the reaction
`(-4.5, 6, 0)`, opposite the sum of its forces on the atoms. Pass a positive
`group_mask` to select atoms sharing any bit with the nonnegative
`atoms.group_mask` column. By default the wall acts on every owned atom.
To change membership between Verlet runs, edit `frame["atoms"]["group_mask"]`
on the same Frame. The wall uses the new selection before the next half-kick.
Every other component in the run must also accept changes to atom identity.

For radial distance \(\rho\) from the centre or axis and radius \(R\),
`distance` returns \(d=s(\rho-R)\) in run lengths, with \(s=-1\) inside and
\(s=1\) outside. A selected atom at \(d\le0\) raises an error before the wall
adds forces. Within the positive cutoff \(c\), the wall adds
\(U=\epsilon(c-d)^2\) and \(\mathbf F=2\epsilon(c-d)\nabla d\), where
\(\epsilon>0\) has units of energy per length squared. Both vanish at and
beyond the cutoff and at the interior centre or axis, where the radial
direction is undefined. The contact virial is
\(\mathbf F\otimes(d\nabla d)\).

## Fixed Morse wall

Use one `FixWallMorse` per plane with `Evaluate.set_evaluator` or
`MD.set_evaluator` on a single rank. This lower z face repels an atom
3 Å from the plane. Beyond the equilibrium distance it attracts the atom
until the cutoff. The energy is shifted to zero there. The axial force
is unshifted inside the cutoff and zero at and beyond it.

```python
import atomiverse as atv
import molpy
import numpy as np
from atomiverse.md import FixWallMorse

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(32.0)
atoms = molpy.Block()
atoms.insert("type_id", np.array([0], dtype=np.uint64))
for key, value in zip(("x", "y", "z", "mass"), (10.0, 10.0, 7.0, 39.948)):
    atoms.insert(key, np.array([value]))
frame["atoms"] = atoms

face = FixWallMorse(axis=2, side=-1, wall_pos=4, epsilon=0.010338, alpha=1.25, r0=3.6, cutoff=12)
point = atv.Evaluate(units="metal")
point.set_evaluator(face)
point.run(frame)
print(frame.meta["energy"], frame["atoms"]["fz"], face.last_reaction)
```

In metal units, use Å for the plane coordinate, nonnegative equilibrium
distance `r0` and positive cutoff. Supply positive well depth `epsilon`
in eV and positive inverse range `alpha` in Å⁻¹. Axes 0, 1 and 2 select
x, y and z. All atoms must stay strictly above a low plane (−1) or below
a high plane (+1). Contact raises an error before that face adds any force.
The signed `last_reaction` in eV/Å is the opposite of the total axial
force this face applied to the atoms.

## steele-wall-argon — Steele 10-4-3 continuum wall, single Ar (LAMMPS `fix wall/lj1043`) {#steele-wall-argon}

### Summary

Steele 10-4-3 is the integrated Lennard-Jones continuum wall for a planar solid
surface (Steele 1973). `cpu::md::FixWallLJ1043` mirrors LAMMPS
`fix wall/lj1043` — not `wall/lj93`, which is the **9-3** integrated form; do
not compare against it. Energy is shifted so \(U(r_c)=0\); force is along the
wall normal only. The section is a one-atom Ar single point above a \(z\)-lo
wall at \(z=0\), pinned to the LAMMPS PE and \(F_z\).

### Method

For perpendicular distance \(r\) from the wall plane to a fluid-side atom, with
well depth \(\varepsilon\) and length \(\sigma\):

\[
V(r)=2\pi\varepsilon\left[
  \frac{2}{5}\left(\frac{\sigma}{r}\right)^{10}
  -\left(\frac{\sigma}{r}\right)^{4}
  -\frac{\sqrt{2}\,\sigma^{3}}{3\bigl(r+(0.61/\sqrt{2})\sigma\bigr)^{3}}
\right].
\]

For \(0<r\le r_c\), \(U(r)=V(r)-V(r_c)\). At exactly \(r_c\) the energy
vanishes and the force retains its interior value, as in LAMMPS
`wall_particle`. Both vanish for \(r>r_c\). For an interacting atom,
only the normal component is nonzero. A lo wall (`side = -1`) places fluid at
coordinates greater than `wall_pos`; \(F_z < 0\) at \(r=4\) Å is attraction
toward the wall on the equilibrium side of the well.

| Item | Setting |
| ---- | ------- |
| Atoms | 1 Ar (mass 39.948 amu) |
| Position | \((10, 10, 4)\) Å |
| Box | \(20\times 20\times 30\) Å orthorhombic |
| Wall | axis \(z\) (`axis=2`), lo (`side=-1`), `wall_pos=0` Å |
| \(\varepsilon\) | 0.010338 eV |
| \(\sigma\) | 3.40 Å |
| \(r_c\) | 12.0 Å |
| Pair | none (wall only; LAMMPS twin uses `pair_style zero`) |

LAMMPS twin: `fix wall/lj1043 zlo 0.0 0.010338 3.40 12.0`,
`fix_modify energy yes`, `pair_style zero`.

**Out of scope:** variable / moving wall position, several walls in one object,
lattice units, `fld yes` / field-only modes.

### Usage

```cpp
cpu::Frame f(1);
f.span(kAtom_x)[0] = 10.0;
f.span(kAtom_y)[0] = 10.0;
f.span(kAtom_z)[0] = 4.0;   // r = 4 Å above zlo wall at 0
f.span(kAtom_mass)[0] = 39.948;
f.span(kAtom_type)[0] = 0;
f.span(kAtom_tag)[0] = 1;
f.box = cpu::Box::orthorhombic(20.0, 20.0, 30.0);

cpu::Evaluate eval;
eval.set_units("metal");
eval.on(evaluate::Phase::evaluate)
    .add(cpu::md::FixWallLJ1043{/*axis=*/2, /*side=*/-1, /*wall_pos=*/0.0,
                                /*epsilon [eV]=*/0.010338,
                                /*sigma [Å]=*/3.40,
                                /*cutoff [Å]=*/12.0});
eval.build();
eval.run(f);

const double E = f.meta.get(kEnergy);   // [eV]
const double fz = f.span(kAtom_fz)[0];  // [eV/Å]
```

On `cpu::md::MD` the component binds at `post_force` (+100), after
pair/bonded/kspace forces. Files: `fix_wall_lj1043.h`,
`src/cpu/dynamics/fix_wall_lj1043.cpp` (precompute + `launch` with the LAMMPS
coefficients).

### Validation (reference: LAMMPS)

| Quantity | Atomiverse / pin | LAMMPS pin | Tol | Notes |
| -------- | ---------------: | ---------: | --- | ----- |
| \(E\) [eV] | **−0.035247965699900359** | same | \(\lvert\Delta E\rvert\le 10^{-10}\) | |
| \(F_z\) [eV/Å] | **−0.025162258813859549** | same | \(\lvert\Delta F_z\rvert\le 10^{-10}\) | normal force |
| \(F_x, F_y\) [eV/Å] | **0** | 0 | \(\lvert F_{x,y}\rvert\le 10^{-12}\) | planar wall |
| Analytic vs LAMMPS dump | — | forces.dump %.16e | ≥ 1e-15 | independent closed-form check |

Cross-check heights (same \(\varepsilon,\sigma,r_c\); not asserted):

| \(r\) [Å] | \(E\) [eV] | \(F_z\) [eV/Å] |
| --------: | ---------: | -------------: |
| 3.0 | −2.892345800523042×10⁻² | +1.508268784423809×10⁻¹ |
| 4.0 | −3.524796569990036×10⁻² | −2.516225881385955×10⁻² |
| 5.0 | −1.687854854072667×10⁻² | −1.207703871038502×10⁻² |
| \(r_c=12\) | 0 | −2.4924894798222536×10⁻⁴ |
| \(r>r_c\) | 0 | 0 |

### Limitations

- **Behind-wall atoms.** \(r\le 0\) raises `std::runtime_error` naming the axis,
  the wall position and the offending coordinate. The 10-4-3 form is defined
  only on \(0<r<r_c\) — it diverges as \(r\to0^+\) and turns attractive past its
  pole at \(r=-(0.61/\sqrt2)\sigma\) — so a behind-wall atom has no wall energy
  to report. Reduce the timestep or move the wall.

### References

- W. A. Steele, *Surf. Sci.* **36**, 317 (1973); LAMMPS `fix wall` / `wall/lj1043` documentation
