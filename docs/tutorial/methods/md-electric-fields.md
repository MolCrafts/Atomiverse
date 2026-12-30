# External electric and displacement fields

Uniform electric fields on classical point charges, and the finite-field
routes of electrochemical MD built on them. Every variant is a `Bias`
Component on `cpu::md::MD` (default `md::Phase::post_force`, order +100) or on
`cpu::Evaluate` for a single-point check. Parameters
are constructor arguments and `set_*` calls. Forces accumulate on `kAtom_f*`,
energies on `kEnergy`.

- `cpu::md::FixEfield{Ex, Ey, Ez}` — constant field (LAMMPS `fix efield`).
- `cpu::md::FixOscillatingEfield(Ex0, Ey0, Ez0, period, dt, phase)` — AC cosine
  field (LAMMPS `fix efield` with an equal-style variable).
- `cpu::md::ConstPotBO` (`set_field(Ex, Ey, Ez)` on the BO right-hand side) +
  `FixEfield` + `cpu::md::ClassicalPolarization` — finite field with a single
  constant-potential electrode (Dufils).
- `cpu::md::FixDfield(Dx, Dy, Dz)` with `set_polarization_feedback(true)` — the
  Zhang–Sprik constant-\(D\) ensemble.

For vacuum coupling (\(\mathbf E=\mathbf D\)), leave
the polarization feedback off, its default. The
[CUDA example](#cuda-displacement-and-polarization) shows how to measure
polarization with either coupling.

See the [MD roadmap](../../roadmap/molecular-dynamics.md) for backend coverage.

Record of the comparison with the reference program: [`regressions/md/electric-fields/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/electric-fields).

## Common setup

- **Build:** `-DATV_BUILD_MD=ON`.
- **References.** The constant and oscillating fields are compared with LAMMPS
  (30 Mar 2026 - Development, metal units). The single-wall finite field and
  constant \(D\) are compared with closed-form literature expressions of the
  functionals MetalWalls implements.
- **Units.** The snippets select `metal` units: V/Å, e, ps, eV. The default
  style is `lj`.
- **Field physics.** In metal units the force conversion factor is
  \(q_{\mathrm{e2f}} = 1\), so for a field \(\mathbf{E}\) [V/Å] on charges
  \(q_i\) [e]

\[
\mathbf{F}_i = q_i\,\mathbf{E},
\qquad
U = -\sum_i q_i\,\mathbf{E}\cdot\mathbf{r}_i^{\mathrm{u}}
\quad\text{[eV/Å, eV]},
\]

  with positions unwrapped by the Frame image flags,
  \(\mathbf{r}_i^{\mathrm{u}} = \mathbf{r}_i + H\,\mathrm{image}_i\) with the
  lattice vectors in the columns of \(H\). `FixEfield` accepts orthorhombic and
  triclinic cells; `FixOscillatingEfield` and `FixDfield` throw on a triclinic one.
- **Three-charge pin geometry** (`external-efield-md`, `oscillating-efield-md`):
  cubic \(L = 20\) Å, PBC; atom 1 \(q=+1\) at \((5,10,10)\) Å, atom 2 \(q=-1\) at
  \((7,10,10)\) Å, atom 3 \(q=+0.5\) at \((10,12,8)\) Å; image flags all zero;
  no pair (LAMMPS twin `pair_style zero`). Here \(\sum_i q_i z_i = 4\) Å·e.
- **Timing** (LAMMPS sections): 1000 atoms, 5000 steps, one thread, same
  machine; LAMMPS `pair zero` + `fix nve`; ATV inert `cpu::PairLJCut` (rc = 2 Å ≪
  spacing) + VelocityVerlet, dt = 1 fs. The times isolate field bookkeeping + MD
  step overhead.
- **Shared limitations.** Charges are inputs: the field Components do not
  induce or solve electrode charges. No `region` keyword, no dipole torque path.
  The MetalWalls capability map is [metalwalls-capability-map.md](https://github.com/MolCrafts/Atomiverse/blob/78e444926ce90bfb51985d702f1ecd644ab5c866/.claude/notes/metalwalls-capability-map.md).

### References

- LAMMPS `fix efield`: <https://docs.lammps.org/fix_efield.html>
- A. Marin-Laflèche et al., *J. Open Source Softw.* **5**, 2373 (2020) (MetalWalls)

## external-efield-md — Constant external field (LAMMPS `fix efield`) {#external-efield-md}

### Summary

Uniform, time-constant external field on classical point charges through
`cpu::md::FixEfield` (components `Ex`, `Ey`, `Ez` [V/Å]). The pin is the LAMMPS `fix efield` `run 0` on the
three-charge geometry with \(\mathbf{E} = (0.1,\,-0.05,\,0.2)\) V/Å (dump forces
+ fix scalar `f_1`). Expected forces are \(\mathbf{F}_i = q_i\mathbf{E}\)
exactly; field energy \(U = -0.8\) eV.

**Out of scope:** variable (`v_`) fields, the minimization-only variable energy
keyword, time-varying or gradient fields (see
[`oscillating-efield-md`](#oscillating-efield-md)), and the single-electrode
finite field ([`finite-field-single-electrode`](#finite-field-single-electrode)).

### Usage

```cpp
cpu::Frame frame(3);
// set kAtom_x/y/z, kAtom_charge, kAtom_mass, kAtom_type, kAtom_tag, zero forces
frame.box = cpu::Box::cubic(20.0);

cpu::Evaluate eval;
eval.set_units("metal");
eval.on(evaluate::Phase::evaluate)
    .add(cpu::md::FixEfield{/*Ex=*/0.1, /*Ey=*/-0.05, /*Ez=*/0.2});
eval.build();
eval.run(frame);

const double U = frame.meta.get(kEnergy);  // [eV]
// forces on frame.span(kAtom_fx/fy/fz) [eV/Å]
```

On classical MD the component self-binds at `post_force` (order +100), so
pair/kspace forces accumulate first. Unit tests: `tests/cpu/dynamics/test_fix_efield.cpp`.

### Validation (reference: LAMMPS)

| Atom | \(q\) [e] | \(F_x\) | \(F_y\) | \(F_z\) [eV/Å] | Tol |
| ---: | --------: | ------: | ------: | -------------: | --- |
| 1 | +1 | 0.1 | −0.05 | 0.2 | \(10^{-12}\) |
| 2 | −1 | −0.1 | 0.05 | −0.2 | \(10^{-12}\) |
| 3 | +0.5 | 0.05 | −0.025 | 0.1 | \(10^{-12}\) |

| Quantity | Atomiverse / pin | LAMMPS | Tol | Notes |
| -------- | ---------------: | -----: | --- | ----- |
| Field energy \(U\) [eV] | −0.8 | −0.8 (`f_1`) | \(10^{-12}\) | \(U=-\sum q_i\mathbf{E}\cdot\mathbf{r}_i^{\mathrm{u}}\) |
| Pair PE [eV] | 0 | 0 | — | twin uses `pair_style zero` |

Force and energy must both match. With zero image flags, wrapped ≡ unwrapped
for the energy pin.

### Performance

| Twin | Workload | \(T_{\mathrm{LAMMPS}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(T_{\mathrm{ATV}}/T_{\mathrm{LAMMPS}}\) |
| ---- | -------- | --------------------------: | -----------------------: | -----------------------------------------: |
| Pure efield MD | \(N=1000\), 5000 steps, dt = 1 fs; LAMMPS `fix efield 0.05 0 0`; ATV `FixEfield{0.05,0,0}` | 0.21 | 0.126 | **0.60** |

### Limitations

- **Constant field only.** No `v_` variable field and no spatial region mask.
- **Single rank.** The comparison does not cover MPI.

## oscillating-efield-md — Oscillating (AC) external field {#oscillating-efield-md}

### Summary

Time-dependent uniform field on classical point charges: an AC cosine envelope
\(\mathbf{E}(t)=\mathbf{E}_0\cos(2\pi t/T+\varphi)\) with forces
\(\mathbf{F}_i=q_i\mathbf{E}(t)\) and constant-path potential energy at frozen
\(E(t)\), via `cpu::md::FixOscillatingEfield`. The reference is
LAMMPS variable `fix efield` (equal-style `v_Ez`). Time follows the run style:
in `metal`, a 1000 fs period and a 1 fs step are \(T=1\) ps and
\(\Delta t=0.001\) ps.

### Method

\[
\mathbf{E}(t) = \mathbf{E}_0\cos\!\bigl(2\pi\, t / T + \varphi\bigr),
\qquad t = n_{\mathrm{step}}\,\Delta t,
\]

\[
\mathbf{F}_i \mathrel{+}= q_i\,\mathbf{E}(t),\qquad
U \mathrel{+}= -q_i\,\mathbf{E}(t)\cdot\mathbf{r}_i^{\mathrm{u}}
\quad\text{[eV, eV/Å]}.
\]

Instantaneous energy freezes \(\mathbf{E}\) over the timestep (LAMMPS
variable-path convention, with atom-style `potential`
\(\phi=-\mathbf{E}\cdot\mathbf{r}\)). Pin settings on the three-charge geometry:
\(\mathbf{E}_0 = (0,\,0,\,0.2)\) V/Å, period \(T = 1\) ps,
\(\Delta t = 0.001\) ps, \(\varphi = 0\).
With \(\sum_i q_i z_i = 4\) Å·e,

\[
U(t) = -4\,E_z(t)\ \mathrm{eV},\qquad
F_{z,i}(t) = q_i E_z(t).
\]

LAMMPS `run 0` at selected steps:

| step \(n\) | \(t\) (ps / fs) | \(E_z\) [V/Å] | \(U\) [eV] | \(F_{z,1}\) | \(F_{z,2}\) | \(F_{z,3}\) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | **0.2** | **−0.8** | 0.2 | −0.2 | 0.1 |
| 125 | 0.125 / 125 | **0.14142135623731000** | **−0.5656854249492400** | \(q_i E_z\) | … | … |
| 250 | 0.25 | ~0 (≤ 2e−17) | ~0 | ~0 | ~0 | ~0 |
| 375 | 0.375 | **−0.14142135623731000** | **+0.5656854249492400** | … | … | … |
| 500 | 0.5 | **−0.2** | **+0.8** | −0.2 | 0.2 | −0.1 |
| 750 | 0.75 | ~0 | ~0 | ~0 | ~0 | ~0 |
| 1000 | 1.0 | **0.2** | **−0.8** | 0.2 | −0.2 | 0.1 |

Steps **0, 125, 500** (max / mid-quarter / min) are compared: per-atom
\(\mathbf{F}\) and `frame.meta.get(kEnergy)`. Each pin step is a
single-point `cpu::Evaluate` at step 0 with the step folded into the phase,
\(\varphi = 2\pi n\,\Delta t/T\), so \(E(0,\varphi) = E(n, 0)\).

**Out of scope:** atom-style spatial fields, an arbitrary equal-style expression
engine beyond the AC cosine envelope, coupling the AC field into the
`ConstPotBO` right-hand side (Dufils AC + constant potential).

### Usage

```cpp
cpu::Frame frame(3);
frame.span(kAtom_charge)[0] = 1.0;   // atom 1: q=+1 at (5,10,10)
frame.span(kAtom_x)[0] = 5.0;
frame.span(kAtom_y)[0] = 10.0;
frame.span(kAtom_z)[0] = 10.0;
// … fill atoms 2–3; tags/types/mass as needed
frame.box = cpu::Box::cubic(20.0);

// Metal units. Evaluate samples step zero, so fold the sample time into phase.
const double phase = 2.0 * std::acos(-1.0) * 125 * 0.001 / 1.0;
cpu::md::FixOscillatingEfield osc(0.0, 0.0, 0.2, 1.0, 0.001, phase);
cpu::Evaluate eval;
eval.set_units("metal");
eval.set_evaluator_ref(osc);
eval.build();
eval.run(frame);
// osc.last_Ez() is about 0.141421 V/Å at the selected time.
```

### Changing the field between runs

Keep the field and the original Frame. Change any of `Ex0`, `Ey0`, `Ez0`,
`period` or `phase` between calls to `run`. At completed step \(n\), MD
recomputes the force with the edited schedule before the first Verlet
half-kick. After drift it samples step \(n+1\). No intervening zero-step
call is needed. In C++, borrow the field with `sim.set_evaluator_ref(osc)`
or `sim.on(md::Phase::post_force).add_ref(osc, 100)`.
If two drivers borrow the same field and run in turn, each uses its own
unit style to convert the shared amplitudes into forces and energy.

This local Python example changes the phase at step 3. The two ions have
explicit charges in elementary charge units and start at rest.

```python
import molpy
import numpy as np
from atomiverse.neighbor import NeighborList
from atomiverse.md import MD, FixOscillatingEfield

atoms = molpy.Block()
atoms.insert("x", np.array([5.0, 12.0]))
for key in ("y", "z"):
    atoms.insert(key, np.full(2, 8.0))
atoms.insert("mass", np.full(2, 40.0))
atoms.insert("type_id", np.ones(2, dtype=np.uint32))
atoms.insert("charge", np.array([1.0, -1.0]))
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(20.0)
frame["atoms"] = atoms

field = FixOscillatingEfield(0.1, -0.05, 0.2, period=0.008, dt=0.001, phase=0.37)
sim = MD(dt=0.001, units="metal")
sim.set_neighbor(NeighborList(3.0, 0.5))
sim.set_evaluator(field)
sim.run(frame, 3)
field.set_waveform(period=0.008, phase=-0.21)
sim.run(frame, 1)
print(np.asarray(frame["atoms"]["fx"]))
```

Use finite amplitudes (V/Å in `metal`), phase in radians and positive finite
period and timestep (ps in `metal`). The integrator publishes the effective
`field.dt` at each run boundary. The constructor value or
`field.set_timestep(h)` applies only without a published clock. Python
copies the Verlet specification at registration. In C++, replacing a
borrowed `VelocityVerlet` at the same address changes both kicks and sets
the field clock to \(n h\) with the new step length \(h\).

### Validation (reference: LAMMPS)

Reference: LAMMPS variable `fix efield`, equal-style cosine.

| Quantity | Atomiverse | LAMMPS pin | Tol | Notes |
| -------- | --------------: | ---------: | --- | ----- |
| \(E_z(0)\) [V/Å] | `last_Ez()` | **0.2** | abs ≤ **1e-12** | \(\cos 0 = 1\) |
| \(U(0)\) [eV] | `kEnergy` | **−0.8** | abs ≤ **1e-12** | \(U=-4 E_z\) |
| \(F_{z,1..3}(0)\) [eV/Å] | per-atom \(q_i E_z\) | **0.2, −0.2, 0.1** | abs ≤ **1e-12** | |
| \(E_z(125)\) [V/Å] | `last_Ez()` | **0.14142135623731000** | abs ≤ **1e-12** | \(0.2\cos(\pi/4)\) |
| \(U(125)\) [eV] | `kEnergy` | **−0.5656854249492400** | abs ≤ **1e-12** | mid-quarter |
| \(F_{z,i}(125)\) | \(q_i E_z\) | \(q_i\times\) pin \(E_z\) | abs ≤ **1e-12** | |
| \(E_z(500)\) [V/Å] | `last_Ez()` | **−0.2** | abs ≤ **1e-12** | half-period min |
| \(U(500)\) [eV] | `kEnergy` | **+0.8** | abs ≤ **1e-12** | sign flip |
| \(F_{z,1..3}(500)\) | \(q_i E_z\) | **−0.2, 0.2, −0.1** | abs ≤ **1e-12** | |

### Performance

| Twin | Workload | \(T_{\mathrm{LAMMPS}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(T_{\mathrm{ATV}}/T_{\mathrm{LAMMPS}}\) | Caveat |
| ---- | -------- | --------------------------: | ----------------------: | ----: | ------ |
| oscillating efield | LAMMPS variable `fix efield 0 0 v_Ez`, dt=0.001 ps; ATV `FixOscillatingEfield{0,0,0.05,1,0.001}` | **0.0585** (Loop time) | **0.124** | **2.12** | one thread; amplitude 0.05 V/Å |

### Limitations

- **Uniform AC cosine only.** No atom-style \(E(\mathbf{r})\), no region mask,
  no arbitrary equal-style expression beyond
  \(\mathbf{E}_0\cos(2\pi t/T+\varphi)\).
- Use an orthorhombic cell. Energy uses unwrapped positions.
- The MPI launcher cannot carry a borrowed Python field.

## Measure the classical dipole and polarization in Python

Choose the same `device` for the local MD driver and `ClassicalPolarization`. At the end of each
step, after charge updates, it sums charge times unwrapped position. The
`polarization` vector is that dipole divided by the current cell volume.
For a tilted cell with lattice vectors in the columns of \(H\), each atom
contributes \(q_i(\mathbf r_i + H\mathbf n_i)\) to the dipole, where
\(\mathbf n_i\) holds its signed images.
Supply `atoms.charge` even for zero charges. In metal units the dipole is in
e·Å and the polarization is in e/Å².

```python
import molpy
import numpy as np
import atomiverse as atv
from atomiverse.neighbor import NeighborList
from atomiverse.md import MD, ClassicalPolarization
from atomiverse.md.integrator import VelocityVerlet

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.ortho([20.0] * 3)
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.ones(2, dtype=np.uint32))
atoms.insert("mass", np.ones(2))
atoms.insert("charge", np.array([1.0, -1.0]))
for key in ("x", "y", "vx", "vy", "vz"):
    atoms.insert(key, np.zeros(2))
atoms.insert("z", np.array([12.0, 8.0]))
frame["atoms"] = atoms

device = "cpu"  # or "cuda" with a CUDA build
sim = MD(units="metal", device=device)
sim.set_integrator(VelocityVerlet(0.001))
sim.set_neighbor(NeighborList(2.0, 0.3))
sim.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.0))
pol = ClassicalPolarization(device=device)
sim.set_observer(pol)
sim.run(frame, 1)
print(pol.dipole, pol.polarization)  # (0, 0, 4) and (0, 0, 0.0005)
print(pol.px, pol.py, pol.pz)
```

The vectors are snapshots of the last completed step in the run units.
Keep the same frame for continuation so the signed int32 columns `ix`, `iy`
and `iz` follow periodic crossings. Each missing image column starts at zero.
For a wrapped initial configuration supply the image counts needed to
recover the original positions. See the [two-charge crossing example](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/classical-polarization/REFERENCE.md).

## finite-field-single-electrode — Finite field with a single electrode (Dufils) {#finite-field-single-electrode}

### Summary

A uniform field couples to each charge through \(-q_i\mathbf E\cdot\mathbf r_i\).
Use one Gaussian electrode group at potential \(\Psi\). The vacuum example
lets the total charge vary. The [Python example](#neutral-electrode-python)
keeps the electrode neutral and measures charge transfer between its sites.

1. `ConstPotBO.set_field` adds \(\mathbf E\cdot\mathbf r_i\) to the charge
   equation. The solver writes the new charges before force evaluation.
2. Register `FixEfield` once with `set_evaluator` to apply
   \(\mathbf F_i=q_i\mathbf E\) to every charged atom, including electrode sites.
3. Optionally observe \(\mathbf P=V^{-1}\sum_i q_i\mathbf r_i^u\) with
   `ClassicalPolarization` at the end of each step.

### Method

Siepmann–Sprik / Reed Gaussian electrode charges of width \(\eta\) [1/Å]. With
\(k_e = 14.39964547849\) eV·Å/e² in metal units, the self elastance is

\[
A_{ii} = k_e\,\eta\sqrt{\frac{2}{\pi}}.
\]

For a uniform external field the BO equation on electrode sites is

\[
(A Q)_i = \Psi_i - b_i + \mathbf{E}\cdot\mathbf{r}_i,
\]

where \(b_i\) is the electrolyte contribution to the potential at site \(i\)
(zero in the vacuum pin). Electroneutrality is off for a free total \(Q\) on a
single wall (MetalWalls / Dufils single-electrode geometry). Forces on free
charges come from `FixEfield` (Common setup), and the classical polarization
density (MetalWalls / Dufils observable) is

\[
\mathbf{P} = \frac{1}{V}\sum_i q_i\,\mathbf{r}_i^{u}
\quad [e/\mathrm{Å}^2].
\]

LAMMPS ELECTRODE `ffield on` implements the
**two-electrode** finite-field path (\(E_z=\Delta\Psi/L_z\), requires exactly two
groups), not the single-wall Dufils geometry.

| Item | Setting |
| ---- | ------- |
| Box | \(L=20\) Å cubic, 3D PBC |
| \(\eta\) | \(2.0\) Å⁻¹ |
| \(\Psi\) | \(0\) V |
| \(\mathbf{E}\) | \((0,\,0,\,0.1)\) V/Å |
| Electrode | type 1 at \(\mathbf{r}=(0,0,10)\) Å, mass 196.966553 amu |
| Neutrality | **off** |
| \(xy\) images | `0` (primary cell only) |
| Electrolyte | none (vacuum pin); the field-force check is a separate one-atom frame |

Analytic numbers:

\[
A_{ii} = 22.97850961664\ \mathrm{V}/e,
\quad
Q_{\mathrm{pin}} = \frac{E_z z}{A_{ii}} = 0.0435189234064\,e,
\]

\[
P_{z,\mathrm{pin}} = \frac{Q z}{V} = 5.43986542580\times 10^{-5}\ e/\mathrm{Å}^2
\quad (V=L^3=8000\,\mathrm{Å}^3).
\]

Field force on a test ion \(q=+1\): \(F_z = q E_z = 0.1\) eV/Å.

### Usage

```cpp
cpu::Frame frame(1);
frame.span(kAtom_x)[0] = 0.0;
frame.span(kAtom_y)[0] = 0.0;
frame.span(kAtom_z)[0] = 10.0;   // [Å]
frame.span(kAtom_charge)[0] = 0.0;
frame.span(kAtom_type)[0] = 1;
frame.span(kAtom_mass)[0] = 196.966553;
frame.span(kAtom_tag)[0] = 1;
frame.box = cpu::Box::cubic(20.0);

cpu::md::ConstPotBO conp(/*eta [1/Å]=*/2.0);
conp.add_electrode(/*type=*/1, /*Psi [V]=*/0.0);
conp.set_field(0.0, 0.0, 0.1);   // [V/Å] — BO RHS only
conp.set_neutrality(ATV::md::ElectrodeNeutrality::None);  // free total Q (single wall)
conp.set_rebuild_matrix_every_step(true);

cpu::md::ClassicalPolarization pol;
cpu::md::FixEfield field(0.0, 0.0, 0.1);

cpu::md::MD sim;
sim.set_units("metal");
sim.set_neighbor(cpu::NeighborList<>{/*cutoff=*/2.0, /*skin=*/0.3});
sim.set_evaluator(cpu::PairLJCut{/*eps=*/0.0, /*sigma=*/1.0, /*cutoff=*/2.0});
sim.set_integrator(cpu::md::VelocityVerlet{/*dt [ps]=*/0.0001});
sim.set_observer_ref(conp);    // pre_force −50
sim.set_evaluator_ref(field);  // force phase
sim.set_observer_ref(pol);     // end_of_step +50
sim.build();
sim.run(frame, /*nsteps=*/1);

const double Q = conp.total_charge(0);  // [e] → pin 0.0435189234064
// pol.Pz() → pin 5.43986542580e-5 [e/Å²]
```

The standalone charge/polarization check uses the same composition without
`FixEfield` and with `VelocityVerlet{0.0}`; the field-force check is a
one-atom `cpu::Evaluate` with `FixEfield{0.0, 0.0, 0.1}` at
`evaluate::Phase::evaluate` (\(q = +1\) → \(F_z = 0.1\) eV/Å). Headers:
`const_pot_bo.h`, `fix_efield.h`, `classical_polarization.h`; unit tests in
`tests/cpu/dynamics/test_const_pot_bo.cpp`,
`tests/cpu/dynamics/test_fix_efield.cpp`,
`tests/cpu/observe/test_classical_polarization.cpp`.

### Validation (reference: literature analytic)

Dufils et al., *Phys. Rev. Lett.* **123**, 195501 (2019) finite field + single
constant-potential electrode; Reed / Siepmann–Sprik Gaussian electrode kernels
(same family as MetalWalls and `ConstPotBO`).

| Quantity | Atomiverse | Analytic pin | Tol | Notes |
| -------- | --------------------: | -----------: | --- | ----- |
| \(A_{ii}\) [V/e] | \(k_e\eta\sqrt{2/\pi}\) | **22.97850961664** | identity | Reed self-term |
| \(Q\) [e] | within **1e-10** of pin | **0.0435189234064** | abs ≤ **1e-10** | \(Q=(E_z z)/A_{ii}\), \(\Psi=0\), \(b=0\) |
| \(P_z\) [e/Å²] | within **1e-12** of pin | **5.43986542580×10⁻⁵** | abs ≤ **1e-12** | standalone `ClassicalPolarization` |
| \(P_x,P_y\) | ~0 | 0 | abs ≤ **1e-14** | vacuum pin orientation |
| \(F_z\) ion [eV/Å] | within **1e-12** of \(E_z\) | **0.1** | abs ≤ **1e-12** | `FixEfield`, \(q=+1\) |
| MD \(Q\) (1 VV step) | same as pin | **0.0435189234064** | abs ≤ **1e-10** | `ConstPotBO` + `FixEfield` + pol on `MD` |
| MD \(P_z\) | same as pin | **5.43986542580×10⁻⁵** | abs ≤ **1e-10** | large mass / \(v=0\); looser than standalone |

The same numbers in Python:

```python
import math

coulomb = 14.3996454784879
eta, Ez, z, L = 2.0, 0.1, 10.0, 20.0
Aii = coulomb * eta * math.sqrt(2 / math.pi)
Q = (Ez * z) / Aii
Pz = Q * z / (L**3)
print(Aii, Q, Pz)
# 22.97850961664  0.0435189234064  5.43986542580e-05
```

### A neutral electrode in Python {#neutral-electrode-python}

Use a single type for both electrode sites. Each ion is equally far from
both sites, and the two ions have opposite charges at the same distance.
Their contributions to each site potential cancel. In the primary cell
the two sites are \(d=3\) Å apart. With \(a=A_{ii}\) and
\(c=k_e\operatorname{erf}(\eta d/\sqrt{2})/d\), imposing
\(Q=(-s,s)\) reduces the charge-dependent energy to

\[
U(s)=(a-c)s^2-s\,\mathbf E\cdot(\mathbf r_2-\mathbf r_1),
\qquad
s=\frac{\mathbf E\cdot(1,2,2)\,\mathrm{Å}}{2(a-c)}.
\]

The common potential multiplies the zero total charge. Changing it from
0 to 1.25 V leaves both charges unchanged. Reversing the field exchanges
their signs.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
atoms = molpy.Block()
xyz = np.array([[9.5, 9, 9], [10.5, 11, 11], [12, 9, 10], [8, 11, 10]])
for axis, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(axis, column.copy())
atoms.insert("mass", np.ones(4))
atoms.insert("type_id", np.array([1, 1, 2, 2], dtype=np.uint32))
atoms.insert("charge", np.array([0.0, 0.0, 0.5, -0.5]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)
atv.units.annotate(frame, "metal")

E = (0.08, -0.03, 0.12)  # V/Å
bo = atv.md.ConstPotBO(eta=1.2)
bo.add_electrode(1, 1.25)
bo.set_neutrality("electrodes")
bo.set_field(*E)
sim = atv.md.MD(dt=0.001, units="metal")
sim.set_observer(bo)
sim.set_evaluator(atv.md.FixEfield(*E))
sim.run(frame, 0)

atoms = frame["atoms"]
print(np.asarray(atoms["charge"]))  # [-0.01446252, 0.01446252, 0.5, -0.5] e
print(np.column_stack([atoms["f" + axis] for axis in "xyz"]))  # eV/Å
print(bo.total_charge(0), bo.neutrality_residual)  # both zero to roundoff
```

### Limitations

- Configure the constant field before `set_observer`. Read it back through
  `bo.Ex`, `bo.Ey` and `bo.Ez`. The evaluator copies the field, so use a
  fresh driver and solver for a different field.
- The zero-step example keeps the electrode geometry and box fixed. The
  solver caches the Gaussian matrix and uses minimum-image distances
  with no extra image sums. The [open-z slab solver](md-constant-potential.md#normal-electric-field)
  accepts a field along z and uses unwrapped heights.
- The example isolates the applied energy and force. It omits Gaussian
  self and interaction energies and the ion–electrode forces. Using
  `FixEfield(0, 0, 0)` leaves the induced charges intact and removes the
  applied forces.

### References

- [Dufils et al., *Phys. Rev. Lett.* **123**, 195501 (2019)](https://doi.org/10.1103/PhysRevLett.123.195501)
- Reed, Lanning and Madden, *J. Chem. Phys.* **126**, 084704 (2007)

## constant-d-polarization-feedback — Constant-D polarization feedback (Zhang–Sprik) {#constant-d-polarization-feedback}

### Summary

With `set_polarization_feedback(true)`, `cpu::md::FixDfield(Dx, Dy, Dz)` turns the
vacuum D-field coupling (\(\mathbf{E}\equiv\mathbf{D}\), no screening) into the
self-consistent constant-\(D_z\) ensemble of Zhang & Sprik: the Maxwell field
along z responds to the instantaneous itinerant polarization of the cell,
\(E_z = D_z - 4\pi k_e P_z\), and the electric-enthalpy term
\(U_D = V E_z^2/(8\pi k_e)\) enters the energy so the force
\(F_{i,z} = q_i E_z\) is exactly \(-\partial U_D/\partial z_i\). Free charges
screen the applied displacement field — the physical content of MetalWalls'
finite-field route for bulk electrolytes. Accessors: `last_energy()`,
`last_Pz()`, `last_Ez()`. The section pins a ±1 e pair in a cubic cell against
the closed-form constant-D expressions: static screening at \(D_z=0.5\) V/Å,
the Cox–Sprik plasma-like polarization oscillation at \(D_z=0\), and the
pair with vacuum coupling, which must not move.

### Method

In metal units (eV, Å, e, ps; \(k_e =\) `units::coulomb` \(= 14.39964547849\)
eV·Å/e²), along the cell z axis:

\[
P_z = \frac{1}{V}\sum_i q_i\, z_i^{\mathrm u} \quad [\mathrm{e/\AA^2}]
\qquad\text{(itinerant polarization, unwrapped coordinates)}
\]

\[
E_z = D_z - 4\pi k_e P_z \quad [\mathrm{V/\AA}],
\qquad
U_D = \frac{V\,E_z^2}{8\pi k_e} \quad [\mathrm{eV}],
\qquad
F_{i,z} = -\frac{\partial U_D}{\partial z_i} = q_i E_z .
\]

This is the electric-enthalpy functional
\(F = E_{\mathrm{PBC}} + V(D-4\pi P)^2/8\pi\) that MetalWalls implements for its
finite-field route. Because the force is the exact gradient of \(U_D\),
constant-D MD conserves \(KE + U_D\) when the field does the only work. \(P_z\)
uses unwrapped coordinates (`kAtom_image`) so it tracks charge transport across
the boundary. Two consequences are checked:

- **Static screening.** At fixed geometry, a polarized cell reduces the
  Maxwell field below the applied \(D_z\) (the vacuum coupling
  keeps \(E_z = D_z\) exactly).
- **Plasma-like oscillation.** At \(D_z = 0\) the itinerant polarization of a
  ±q pair sits in a harmonic well \(U = 2\pi k_e q^2 d^2/V\) (Cox & Sprik), so
  the pair separation oscillates as \(d(t) = d_0\cos\omega t\) with
  \(\omega = \sqrt{4\pi k_e q^2/(\mu V)\cdot\texttt{force\_to\_accel}}\).

x and y keep the vacuum coupling — MetalWalls applies \(D\) along the cell
normal only. Mainline LAMMPS has no constant-D ensemble, so the pins are the
closed-form expressions of the finite-field papers evaluated with the project's
Coulomb constant.

| Quantity | Value |
| -------- | ----- |
| Charges | +1 e at \(z_0 + d/2\), −1 e at \(z_0 - d/2\) (on the z axis) |
| Separation \(d\) | 2 Å |
| Box | cubic \(L = 10\) Å (\(V = 1000\) Å³) |
| Masses | 1 amu each (reduced mass \(\mu = 0.5\) amu) |
| Gate A field | \(D_z = 0.5\) V/Å, static (no MD) |
| Gate B field | \(D_z = 0\), VV dt = 0.1 fs, 532 steps (half period) |
| Gate C | feedback **off**, \(D = 0\) — vacuum coupling |

Gate A pins (static, \(D_z = 0.5\) V/Å):

| Quantity | Value | Units |
| -------- | ----: | ----- |
| \(P_z\) | 2.0e−3 | e/Å² |
| \(E_z\) | 0.13809743640387992 | V/Å |
| \(U_D\) | 0.05269623335027438 | eV |
| \(F_z(+q)\) | 0.13809743640387992 | eV/Å |
| \(E_z\) without feedback | 0.5 (= \(D_z\), unscreened) | V/Å |

Gate B (dynamics, \(D_z = 0\)): \(\omega =\) **0.059091699116584** fs⁻¹
(period 106.329 fs), \(d(t) = d_0\cos\omega t\) with \(d_0 = 2\) Å, total
energy \(U_0 =\) **0.3619025635961201** eV.

### Usage

For local Python MD, pass the same `device` to the driver and the field.
Supply point charges and an orthorhombic cell. Feedback requires positive
volume. The field uses signed image columns `ix`, `iy`, `iz` for unwrapping.
Here a pair at rest screens the applied field along z.

```python
import molpy
import numpy as np
import atomiverse as atv
from atomiverse.neighbor import NeighborList
from atomiverse.md import MD, FixDfield

device = "cpu"
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(10.0)
atoms = molpy.Block()
atoms.insert("type_id", np.ones(2, dtype=np.uint32))
atoms.insert("mass", np.ones(2))
atoms.insert("charge", np.array([1.0, -1.0]))
atoms.insert("x", np.full(2, 5.0))
atoms.insert("y", np.full(2, 5.0))
atoms.insert("z", np.array([6.0, 4.0]))
frame["atoms"] = atoms
field = FixDfield(0, 0, 0.5, polarization_feedback=True, device=device)
sim = MD(dt=0.0001, units="metal", device=device)
sim.set_neighbor(NeighborList(2.0, 0.5))
sim.set_evaluator(field)
sim.run(frame, 0)
print(field.last_Pz, field.last_Ez, field.last_energy)
field.set_field(0.0, 0.0, 0.0)
sim.run(frame, 266)
```

Read the diagnostics after each run. Call `field.set_polarization_feedback(False)`
to return to vacuum coupling. Changes to any field component or the feedback
flag take effect from the next run's first kick. The field unit is V/Å for
`metal` and `real`, and reduced field for `lj`. The energy is in the run's
energy unit and polarization in charge per area. No field virial is added.

Static single evaluation (Gate A):

```cpp
cpu::Frame f(2);                       // ±1 e pair on z, cubic L = 10 Å
f.span(kAtom_z)[0] = 6.0;  f.span(kAtom_charge)[0] = +1.0;
f.span(kAtom_z)[1] = 4.0;  f.span(kAtom_charge)[1] = -1.0;
// ... x/y/mass/type/tag as in the MD example below ...
f.box = cpu::Box::cubic(10.0);

cpu::md::FixDfield d(/*Dx=*/0.0, /*Dy=*/0.0, /*Dz [V/Å]=*/0.5);
d.set_polarization_feedback(true);        // constant-D ensemble (default: vacuum)

cpu::Evaluate eval;
eval.set_units("metal");
eval.set_evaluator_ref(d);
eval.build();
eval.run(f);

double Pz = d.last_Pz();       // [e/Å²]  itinerant polarization
double Ez = d.last_Ez();       // [V/Å]   D_z − 4π k_e P_z
double U  = d.last_energy();   // [eV]    V E_z² / (8π k_e)
// forces q_i E_z added to frame.span(kAtom_fz)
```

Constant-D MD (Gate B) starts from rest. Select `metal` on the driver.
The timestep is 0.0001 ps (0.1 fs) and the energy is in eV.

```cpp
cpu::Frame frame(2);
frame.box = cpu::Box::cubic(10.0);
for (int i = 0; i < 2; ++i) {
    frame.span(kAtom_tag)[i] = i + 1;
    frame.span(kAtom_type)[i] = 1;
    frame.span(kAtom_mass)[i] = 1.0;
    frame.span(kAtom_charge)[i] = i == 0 ? 1.0 : -1.0;
    frame.span(kAtom_x)[i] = frame.span(kAtom_y)[i] = 5.0;
    frame.span(kAtom_z)[i] = i == 0 ? 6.0 : 4.0;
}

cpu::md::FixDfield dfield(0.0, 0.0, 0.0);
dfield.set_polarization_feedback(true);

cpu::md::MD sim;
sim.set_units("metal");
sim.set_threads(1);
sim.set_integrator(cpu::md::VelocityVerlet{0.0001});  // ps
sim.on(ATV::md::Phase::post_force).add_ref(dfield, 100);
sim.build();
sim.run(frame, 266);           // probe at 26.6 fs
sim.run(frame, 266);           // half a polarization-oscillation period (532 steps)
```

Between runs you can change the borrowed field, for example
`dfield.set_field(0.0, 0.0, 0.5);`. The coupling stays as it was.
The next run uses the new field from the first half kick.

### CUDA displacement and polarization

Start with the two-charge `frame` above, immediately after filling its columns.
The CUDA reduction covers the owned atoms on one device. Use a single rank
for whole-cell polarization and feedback. In the Python example above, set
`device = "cuda"` to run both the driver and the field on that device.
`FixDfield` requires an orthorhombic cell. Retrieval reports even a temporary
tilt during a field run. The standalone polarization observer accepts tilted
cells. Feedback and the observer require
positive volume. Keep the image flags current because the dipole uses unwrapped
coordinates.

```cpp
ATV::cuda::md::FixDfield field(0.0, 0.0, 0.5);
field.set_polarization_feedback(true);  // omit for vacuum
ATV::cuda::md::ClassicalPolarization observer;
ATV::cuda::md::MD sim;
sim.set_units("metal");
sim.set_neighbor(ATV::cuda::NeighborList{2.0, 0.1});
sim.set_integrator(ATV::cuda::md::VelocityVerlet{0.0001});
sim.on(ATV::md::Phase::post_force).add_ref(field, 100);
sim.on(ATV::md::Phase::end_of_step).add_ref(observer, 50);
sim.build();
sim.run(frame, 266);
const auto polarization = observer.P();
const double ez = field.last_Ez();
```

Keep both borrowed objects alive for the lifetime of `sim`. Read the final
step’s polarization, dipole and field samples after `run` returns. You can
assign `observer = ATV::cuda::md::ClassicalPolarization{};` between runs to
clear its retrieved sample without registering it again.

### Validation (reference: literature)

| Quantity | ATV | Closed-form constant-D | Tol | Notes |
| -------- | --- | ----------------------------------: | --- | ----- |
| A: \(P_z\) [e/Å²] | `last_Pz()` | **2.0e−3** | abs ≤ **1e-13** | \(q\,d/V\), static |
| A: \(E_z\) [V/Å] | `last_Ez()` | **0.13809743640387992** | abs ≤ **1e-13** | \(D_z - 4\pi k_e P_z\), screened below \(D_z=0.5\) |
| A: \(U_D\) [eV] | `last_energy()` | **0.05269623335027438** | abs ≤ **1e-13** | \(V E_z^2/(8\pi k_e)\) |
| A: \(F_z(+q)\) [eV/Å] | `span(kAtom_fz)[0]` | **0.13809743640387992** | abs ≤ **1e-13** | \(q_i E_z\) = exact gradient |
| A: twin \(E_z\) [V/Å] | feedback off | **0.5** (= \(D_z\), unscreened) | exact | vacuum coupling |
| B: \(d(t{=}26.6\,\mathrm{fs})\) [Å] | VV, dt = 0.1 fs | \(d_0\cos(\omega\,26.6)\), \(\omega=\) **0.059091699116584** fs⁻¹ | abs ≤ **5e-5** | VV error ≤ 4.6e−6 Å |
| B: \(d(t{=}53.2\,\mathrm{fs})\) [Å] | VV, dt = 0.1 fs | \(d_0\cos(\omega\,53.2)\approx-d_0\) | abs ≤ **5e-5** | half period (106.329 fs / 2) |
| B: \(KE + U_D\) [eV] | at step 532 | **0.3619025635961201** | abs ≤ **1e-6** | energy conservation, \(U_0\) |
| B: \(E_z + 4\pi k_e P_z\) [V/Å] | every probe | **0** (self-consistency at \(D_z=0\)) | abs ≤ **1e-13** | field tracks motion |
| C: \(z_+, z_-\) [Å] | after 532 steps | **6.0, 4.0** (unmoved) | exact | feedback off, \(D=0\) → zero force |
| C: \(E_z\) [V/Å] | after 532 steps | **0** (= \(D_z\)) | exact | vacuum coupling |

### Limitations

- **z axis only** for the self-consistent ensemble; x,y keep the vacuum
  coupling.
- **Point charges / itinerant polarization only** — no Berry-phase or
  electronic polarization, no induced-dipole contribution to \(P_z\)
  (PIM dipoles: [`md-polarizable.md`](md-polarizable.md)).
- **Uniform-field coupling** — the constant-D term sits on top of whatever
  Coulomb pipeline the simulation composes; this pin runs it stand-alone (no
  PME) so the closed-form well is exact.

### References

- C. Zhang, M. Sprik, *Phys. Rev. B* **93**, 144201 (2016), DOI [10.1103/PhysRevB.93.144201](https://doi.org/10.1103/PhysRevB.93.144201) (constant-D electric enthalpy \(F = E_{\mathrm{PBC}} + V(D-4\pi P)^2/8\pi\))
- S. J. Cox, M. Sprik, *J. Chem. Phys.* **151**, 064506 (2019), DOI [10.1063/1.5099207](https://doi.org/10.1063/1.5099207) (finite-field bulk electrolyte formalism)
- M. Stengel, N. A. Spaldin, D. Vanderbilt, *Nat. Phys.* **5**, 304 (2009), DOI [10.1038/nphys1185](https://doi.org/10.1038/nphys1185) (constant-D functional origin)
