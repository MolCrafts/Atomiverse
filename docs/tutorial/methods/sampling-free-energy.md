# Free-energy methods

Use `FixAddForce` to apply a constant load to one atom type in a single
point or throughout an MD run. In Python MD, `sim.set_evaluator(pull)`
applies the load at `post_force` order +100. In C++, `MD::set_evaluator`
runs at `force` order 0. Register the load explicitly at `post_force` as
shown below to match Python. This lets adaptive biasing force (ABF)
sample the force difference at order +50 before the load acts on either atom.
See the [MD roadmap](../../roadmap/molecular-dynamics.md) for backend coverage.

Build with `-DATV_BUILD_MD=ON`.

Record of the comparison with the reference program: [`regressions/sampling/free-energy/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/sampling/free-energy).

## constant-force-pull-ion — Constant-force ion pull (LAMMPS `fix addforce`) {#constant-force-pull-ion}

### Summary

Constant-force pull applies a fixed external force \(\mathbf{F}^{\mathrm{add}}\)
to a selected atom type each step, for example to pull an ion under a constant
load. The test system is a two-atom textbook case (pulled ion + inert
background, `pair_style zero` twin): Gate A checks force and bias energy at
`run 0`; Gate B checks short NVE displacement and work against a LAMMPS pin.

### Method

For every local atom \(i\) whose `type_id` matches the selected type, each
launch accumulates

\[
\mathbf{F}_i \mathrel{+}= \mathbf{F}^{\mathrm{add}},\qquad
U \mathrel{+}= -\mathbf{F}^{\mathrm{add}}\cdot\mathbf{r}_i^{\mathrm{u}},
\]

in the run's force and energy units (eV/Å and eV for `metal`). The signed
image columns `ix`, `iy`, `iz` give the vector \(n_i\). With the current
lattice vectors in the columns of \(H\), the application point is
\(\mathbf r_i^{\mathrm u}=\mathbf r_i+Hn_i\), including across tilted faces.
Other types receive zero added force. For a fixed load the work delivered
between two frames is the initial bias energy minus the final bias energy.

The default leaves the interaction virial unchanged. Set `virial=True` to add
\(W_{ab}=F^{\mathrm{add}}_a\sum_i r^{\mathrm u}_{ib}\) over selected atoms to
`frame.meta["stress"]` when requested. The entries are xx, yy, zz, xy, xz, yz
in energy units, with no volume scaling or kinetic term. For example, xy
uses the x force times the unwrapped y position without symmetrizing.
Both the energy and this external virial depend on the choice of origin.

**Trajectory (Gate B).** From rest under constant \(F_z\) with VelocityVerlet
NVE, the ion accelerates along \(z\). Work proxy and bias energy at the final
geometry:

\[
W = F_z\,\Delta z,\qquad
U = -\mathbf{F}^{\mathrm{add}}\cdot\mathbf{r}^{\mathrm{u}}.
\]

`MD::run` evaluates the forces, the added force included, before the first
half-kick, as LAMMPS does in its setup.

| Item | Setting |
| ---- | ------- |
| Atoms | 2 (type 1 ion, type 2 inert background) |
| Box | \(L=20\) Å cubic, PBC |
| \(\mathbf{F}^{\mathrm{add}}\) | \((0,\,0,\,0.05)\) eV/Å on type 1 only |
| Ion (type 1) | \(q=+1\), \(m=39.948\) amu, \(\mathbf{r}=(10,10,5)\) Å, \(\mathbf{v}=\mathbf{0}\) |
| Background (type 2) | \(q=0\), \(m=39.948\) amu, \(\mathbf{r}=(10,10,15)\) Å, \(\mathbf{v}=\mathbf{0}\) |
| Pair | none (`pair_style zero` twin) |
| Gate A | `cpu::Evaluate` + `FixAddForce` single-point |
| Gate B | `cpu::md::MD` + `VelocityVerlet`, \(dt = 1\) fs, 100 NVE steps |

### Usage

This single point puts the first atom one image below the tilted cell.
Its unwrapped position is (7, 4.5, −1) Å, so the bias is −2.25 eV.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box(molpy.core.Cell.matrix([[20, 3, -2], [0, 18, 1.5], [0, 0, 16]]))
atoms = molpy.Block()
atoms.insert("type_id", np.array([1, 2], dtype=np.uint64))
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
for axis, values in zip("xyz", ([5.0, 9.0], [6.0, 12.0], [15.0, 7.0]), strict=True):
    atoms.insert(axis, np.array(values))
    atoms.insert("i" + axis, np.array([-1 if axis == "z" else 0, 0], dtype=np.int32))
frame["atoms"] = atoms

pull = atv.md.FixAddForce(0.5, -0.25, 0.125, type_id=1, virial=True)
atv.Evaluate(units="metal").set_evaluator(pull).run(frame)
print(pull.last_energy, frame.meta["stress"])
```

Use `pull.set_force(Fx, Fy, Fz)` to change the load between runs. The read-only
`pull.last_energy` reports only this load's contribution at the latest evaluation.

In the C++ single point (Gate A), the bias adds to `kEnergy` and the force
components add to `kAtom_fx`, `kAtom_fy` and `kAtom_fz`.

```cpp
cpu::Frame f(2);
f.span(kAtom_x)[0] = 10.0; f.span(kAtom_y)[0] = 10.0; f.span(kAtom_z)[0] = 5.0;
f.span(kAtom_x)[1] = 10.0; f.span(kAtom_y)[1] = 10.0; f.span(kAtom_z)[1] = 15.0;
f.span(kAtom_type)[0] = 1;
f.span(kAtom_type)[1] = 2;
f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 39.948;
f.span(kAtom_charge)[0] = 1.0;
f.span(kAtom_charge)[1] = 0.0;
f.span(kAtom_tag)[0] = 1;
f.span(kAtom_tag)[1] = 2;
f.box = cpu::Box::cubic(20.0);

const double Fz = 0.05;  // [eV/Å]
cpu::Evaluate eval;
eval.set_units("metal");
eval.on(evaluate::Phase::evaluate)
    .add(cpu::md::FixAddForce{/*Fx=*/0.0, /*Fy=*/0.0, /*Fz=*/Fz, /*type=*/1});
eval.build();
eval.run(f);

const double U = f.meta.get(kEnergy);   // [eV]  bias only → −0.25
const double fz = f.span(kAtom_fz)[0];  // [eV/Å] → 0.05 on type 1
```

For the short NVE run (Gate B), keep `pull` alive while `sim` borrows it.

```cpp
cpu::md::FixAddForce pull{0.0, 0.0, Fz, /*type=*/1};
cpu::md::MD sim;
sim.set_units("metal");
sim.set_integrator(cpu::md::VelocityVerlet{/*dt [ps]=*/0.001});
sim.on(md::Phase::post_force).add_ref(pull, pull.default_bindings().front().order);
sim.build();
sim.run(f, /*n_steps=*/100);
```

To update the load three times per outer step, add the following before
`sim.build()` in the MD example. The field, if present, can run at a
different level. Omit a bias assignment to keep that bias outermost.

```cpp
ATV::md::Respa schedule({2, 3});
schedule.set_level(ATV::md::RespaTerm::addforce, 2);
schedule.set_level(ATV::md::RespaTerm::efield, 1);
sim.set_respa(schedule);
```

Public header `fix_addforce.h`; implementation `src/cpu/dynamics/fix_addforce.cpp`
(`launch`: constant path + bias energy).

### Validation (reference: LAMMPS)

Reference: LAMMPS **30 Mar 2026 - Development**, metal units, `fix addforce 0 0 0.05` on
the type-1 group, `pair_style zero`, Gate A `run 0` + Gate B NVE 100 steps at
`timestep 0.001` ps (= 1 fs).

**Gate A — single point (`run 0`)**

| Quantity | Atomiverse / pin | LAMMPS pin | Tol | Notes |
| -------- | ---------------: | ---------: | --- | ----- |
| \(U\) bias [eV] | **−0.25** | −0.25 (`f_1`) | \(10^{-12}\) | \(U=-F_z z_0\), \(z_0=5\) Å |
| \(F_x,F_y,F_z\) ion [eV/Å] | **(0, 0, 0.05)** | same | \(10^{-12}\) | type 1 only |
| \(F_x,F_y,F_z\) bg [eV/Å] | **(0, 0, 0)** | same | \(10^{-12}\) | type 2 inert |
| Pair PE [eV] | **0** | 0 | — | `pair_style zero` |

**Gate B — NVE 100 steps, \(dt=1\) fs, \(v_0=0\)**

| Quantity | Atomiverse / pin | LAMMPS pin | Tol | Notes |
| -------- | ---------------: | ---------: | --- | ----- |
| \(z_{\mathrm{ion}}\) final [Å] | **5.060381832778068** | same | \(5\times10^{-6}\) | `UnitSystem::velocity_impulse` vs metal `ftm2v` |
| \(\Delta z\) [Å] | **0.0603818327780683** | same | (from \(z\)) | |
| Work proxy \(W=F_z\Delta z\) [eV] | **0.00301909163890342** | same | \(5\times10^{-7}\) | |
| Bias \(U\) final [eV] | **−0.2530190916389034** | `f_1` same | \(5\times10^{-7}\) | recomputed last `post_force` |
| \(z_{\mathrm{bg}}\) [Å] | **15** | 15 | \(10^{-12}\) | unmoved |
| \(F_z\) ion still [eV/Å] | **0.05** | 0.05 | \(10^{-12}\) | constant force path |

### Limitations

The load is uniform within one atom type. Variable force expressions,
region selection and a custom energy are unsupported.
For a moving spring use `atv.md.FixSMD`.

### References

- LAMMPS: <https://docs.lammps.org/fix_addforce.html>

## Uniform gravity

Use `FixGravity` to give atoms of different positive masses the same
acceleration. Supply a signed magnitude in the run's force per mass units and
a finite, nonzero direction. The evaluator normalizes the direction and adds
\(m_i g \hat d\) before the first kick and after each drift. Velocity Verlet
converts force per mass into acceleration. Supply `atoms.mass` in the run's
mass units on every call to `run`. A site with an explicit zero mass feels
no gravity.

```python
import molpy
import numpy as np
from atomiverse.neighbor import NeighborList
from atomiverse.md import MD, FixGravity

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(10.0)
atoms = molpy.Block()
atoms.insert("type_id", np.array([1, 2], dtype=np.uint32))
atoms.insert("mass", np.array([1.0, 4.0]))
for axis in "xyz":
    atoms.insert(axis, np.array([2.0, 4.0]))
frame["atoms"] = atoms

sim = MD(device="cpu", units="lj", dt=0.01)
sim.set_neighbor(NeighborList(2.5, 0.3))
gravity = FixGravity(0.25, 0, 0, -2)
sim.set_evaluator(gravity)
sim.run(frame, 0)
print(gravity.last_energy)  # 4.5 in LJ energy units
sim.run(frame, 10)
print(frame["atoms"]["vz"])  # both velocities are -0.025
```

The local MD evaluator acts on all atoms without a charge column or MPI
launcher. Its energy \(-\sum_i m_i g \hat d \cdot r_i\) is included in
`frame.meta["energy"]`. It uses stored coordinates relative to the origin,
so remapping a periodic coordinate along the field can cause an energy jump.
Gravity adds no virial.
