# Ewald and PME electrostatics

Point-charge Coulomb in periodic cells by the Ewald split: a short-range erfc
real-space pair style (`cpu::CoulLong`) plus a reciprocal-space solver
(`cpu::KSpaceEwald` over `longrange::EwaldSum`), bound as the matched
long-range pair on `cpu::Evaluate` or `cpu::md::MD`. For planar geometries the
call `cpu::KSpaceEwald::set_slab_factor(f)` switches on the Yeh–Berkowitz
quasi-2D correction (LAMMPS `kspace_modify slab f`); without it the sum is pure
3D Ewald.

## A periodic single point in Python

Use the same inverse length `alpha` in both evaluators. The neighbor list
must cover the real-space cutoff. This example uses reduced LJ units and
a neutral pair in a cube with periodic boundaries in all three directions.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("charge", np.array([1.0, -1.0]))
atoms.insert("x", np.array([1.0, 4.0]))
atoms.insert("y", np.array([2.0, 3.0]))
atoms.insert("z", np.array([3.0, 4.0]))
frame["atoms"] = atoms

alpha, cutoff = 1.0, 5.0
sim = atv.Evaluate(device="cpu", units="lj")
sim.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
sim.set_evaluator(atv.longrange.CoulLong(alpha, cutoff))
sim.set_evaluator(atv.longrange.KSpaceEwald(alpha, accuracy=1e-12))
sim.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"], frame.meta["stress"])
```

`KSpaceEwald` requires `alpha > 0` and `0 < accuracy < 1`. The constructor
raises `ValueError` in Python or throws `std::invalid_argument` in C++ if
either value is outside its range. The `accuracy` parameter sets the
reciprocal Gaussian cutoff. Check convergence separately
with respect to this value and the real-space cutoff. The six stress entries
are extensive virials in xx, yy, zz, xy, xz, yz order. A net charge Q adds
a uniform background energy −πQ²/(2α²V) in these units and the same value
to each diagonal virial. Include that term when comparing with the raw
LAMMPS Ewald virial for a charged box.
To run the
example on one GPU, use `Evaluate(device="cuda", units="lj")`. Keep the
atom set and charges fixed. When the cell changes, the wave vectors and
weights follow it, but the integer modes stay fixed until the next build.

## Per-atom energy and virial

For a local 3D calculation, use the frame and parameters from the example above
with a fresh driver. Request both quantities when registering the reciprocal term.

```python
import atomiverse as atv

sim = atv.Evaluate(units="lj")
sim.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
sim.set_evaluator(atv.longrange.CoulLong(alpha, cutoff))
sim.set_evaluator(atv.longrange.KSpaceEwald(alpha, accuracy=1e-12), per_atom=True)
sim.run(frame)
atoms = frame["atoms"]
print(atoms["ewald_energy"], atoms["ewald_virial_xy"])
```

The site energy and all six extensive virials use the Frame's energy unit.
For example, a `metal` evaluation on a `real` Frame returns kcal/mol.

For each retained pair of opposite wave vectors, the site weight is
\(q_i\operatorname{Re}[e^{i\mathbf{k}\cdot\mathbf{r}_i}S(\mathbf{k})^*]\).
It sums to \(|S(\mathbf{k})|^2\), so the same weight partitions the mode
energy and all six virial components. Each energy also includes
\(-k_e[\alpha q_i^2/\sqrt{\pi}+\pi q_i Q/(2V\alpha^2)]\).
The virials omit both corrections. In a charged cell the total extensive
virial is \(W_{\rm real}+\sum_i W_i+E_{\rm bg}I\), with
\(E_{\rm bg}=-k_e\pi Q^2/(2V\alpha^2)\).
For comparison with a pressure contribution per atom, multiply by volume.
For a negative stress-volume convention, reverse the sign and convert the units.

## Common setup

- **Build:** direct Ewald needs no FFT. Enable potentials and neighbors for
  the matched real-space term and MD for dynamics. The mesh solvers use
  `-DATV_BUILD_KSPACE=ON` and an FFT library.
- **Reference:** LAMMPS 30 Mar 2026 - Development; see the
  [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/longrange/ewald-pme).
- **Ewald method.** Coulomb is split at Ewald parameter \(\alpha\):

\[
E_{\mathrm{real}}
  = \frac{k_e}{2}\sum_{i\neq j}
    q_i q_j \frac{\mathrm{erfc}(\alpha r_{ij})}{r_{ij}},
\quad
E_{\mathrm{recip}}
  = k_e\,\frac{2\pi}{V}\sum_{\mathbf{k}\neq 0}
    \frac{e^{-k^2/4\alpha^2}}{k^2}\,|S(\mathbf{k})|^2,
\]

  plus self and net-charge terms (metal units: \(k_e =\) `units::coulomb`;
  energies in eV). The reciprocal sum runs over the positive hemisphere with
  prefactor \(4\pi/V\) (LAMMPS-equivalent).

## Slab Ewald with open z {#slab-2d-ewald-foothold}

Use a zero-origin orthorhombic box with periodic x and y and open z.
Pass a finite `slab_factor` greater than one to extend the reciprocal
period. For example, the ions below are 12 Å apart along z. With a 10 Å
cutoff they interact only through the reciprocal sum and slab correction.
The physical box stays 24 Å high and the reciprocal period is 72 Å.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(24.0, pbc=[True, True, False])
atoms = molpy.Block()
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("mass", np.ones(2))
atoms.insert("charge", np.array([1.0, -1.0]))
atoms.insert("x", np.array([6.0, 6.0]))
atoms.insert("y", np.array([6.0, 6.0]))
atoms.insert("z", np.array([5.0, 17.0]))
frame["atoms"] = atoms

reciprocal = atv.longrange.KSpaceEwald(0.3, accuracy=1e-9, slab_factor=3.0)
sim = atv.Evaluate(units="metal")
sim.set_neighbor(atv.neighbor.NeighborList(10.0, 0.5))
sim.set_evaluator(atv.longrange.CoulLong(0.3, 10.0))
sim.set_evaluator(reciprocal)
sim.run(frame)
print(frame.meta["energy"], frame["atoms"]["fz"])  # eV and eV/Å
```

The same pair of evaluators works in local `atv.md.MD`. The open axis
does not confine particles. Add walls when the physical model calls for
them. Check convergence with the padding factor as well as with the two
cutoffs, since the padding controls interactions between repeated films.

Read the multiplier from `reciprocal.slab_factor`. Each driver copies the
parameters at registration. Use `reciprocal.set_slab_factor(None)` before
registering it on a new driver for fully periodic 3D Ewald, the default.
The slab option supports local Evaluate and MD only. It cannot supply the
curvature used in configurational temperature or Hessian calculations.

### Method

With a slab factor \(f > 1\), the reciprocal sum uses the extended period
\(L_z' = f L_z\) and volume \(V' = L_x L_y L_z'\), and the \(k=0\) slab
correction of Yeh & Berkowitz is applied (LAMMPS `Ewald::slabcorr`):

\[
E_{\mathrm{slab}}
  = k_e\,\frac{2\pi}{V'}
    \Bigl(
      M_z^2 - Q\sum_i q_i z_i^2 - Q^2 L_z'^2/12
    \Bigr),
\quad
M_z = \sum_i q_i z_i,\quad Q = \sum_i q_i.
\]

The force correction is
\(\Delta F_{z,i} = -4\pi k_e q_i(M_z - Q z_i)/V'\). The in-plane forces
are unchanged by the correction. For a charged film, the second moment
cancels the origin dependence of the squared dipole. Keep the constant
term in the energy and use the extended volume in the neutralizing
background \(-\pi k_e Q^2/(2\alpha^2 V')\). Both energy and forces are
invariant under a common z translation.

**Pin geometry.**

| Quantity | Value |
| -------- | ----- |
| Box | \(12\times 12\times 20\) Å orthorhombic |
| Boundary | Periodic x and y, open z (`p p f`) |
| Charges | 4× \(+1\,e\) at \(z=5\) Å; 4× \(-1\,e\) at \(z=15\) Å on a 6 Å \(xy\) grid |
| Pair | `coul/long` cutoff **5.9 Å** (no same-plane pairs → real-space \(E=0\)) |
| \(\alpha\) (`gewald`) | **0.5** Å⁻¹ fixed |
| KSpace accuracy | \(10^{-6}\) |
| Slab factor | \(f = 3.0\) → \(L_z'=60\) Å, \(V'=8640\) Å³ |
| Dipole | \(M_z = -40\) e·Å |

Only `KSpaceEwald` has a slab factor; the PME and PPPM components do not.
For a sum that is periodic in \(x\) and \(y\) only, without a vacuum layer, use
`cpu::Ewald2D`. Electrode charges are solved by separate Components on
`cpu::md::MD`, never inside `KSpace*`.

### C++ setup for the parallel plates

```cpp
// frame holds the eight plate charges and coordinates in the table.
frame.box = cpu::Box(cpu::Box::orthorhombic(12, 12, 20).cell(), {true, true, false});
const double cutoff = 5.9;
const double alpha = 0.5;
const double accuracy = 1e-6;
const double slab_factor = 3.0;

cpu::Evaluate eval;
eval.set_units("metal");                  // eV, Å; selects the Coulomb constant
eval.set_evaluator(cpu::CoulLong{alpha, cutoff});
{
    cpu::KSpaceEwald recip(alpha, accuracy);
    recip.set_slab_factor(slab_factor);   // LAMMPS kspace_modify slab 3.0
    eval.set_evaluator(std::move(recip));
}
eval.set_neighbor(cpu::NeighborList<>{cutoff, /*skin=*/0.5});
eval.build();
eval.run(frame);
// frame.meta.get(kEnergy) [eV]; forces on kAtom_fx/fy/fz [eV/Å]
```

Headers: `coul_long.h` (real-space long Coulomb), `ewald.h` (`KSpaceEwald` +
`set_slab_factor`), `slab_corr.h` (Yeh–Berkowitz helpers), `evaluate.h`,
`neighbor_list.h`. On classical MD the same components bind via
`cpu::md::MD::set_evaluator` / default force-phase bindings (`CoulLong` +
`KSpaceEwald` as the matched long-range pair).

### Validation (reference: LAMMPS)

Twin: `run 0`, `units metal`, `pair_style coul/long 5.9`, `kspace_style ewald
1e-6`, `kspace_modify gewald 0.5` + `slab 3.0`.

| Quantity | Atomiverse | LAMMPS pin | Tol | Notes |
| -------- | --------------: | ---------: | --- | ----- |
| \(E\) (slab) | same | **63.0848970842656 eV** | rel \(10^{-4}\) or abs \(5\times10^{-3}\) eV | \(E_{\mathrm{LONG}}=E_{\mathrm{TOTAL}}\); \(E_{\mathrm{COUL}}=0\) |
| mean \(F_z\) (+ plane) | same | **+2.51351 eV/Å** | \(10^{-3}\) eV/Å | four \(+e\) atoms at \(z=5\) |
| mean \(F_z\) (− plane) | same | **−2.51351 eV/Å** | \(10^{-3}\) eV/Å | four \(-e\) atoms at \(z=15\) |
| \(E(f=3)-E_{\mathrm{3D}}\) | \(\lvert\Delta E\rvert > 1\) eV | — | guard | no-op slab implementation fails |

The Python checks in `python/tests/test_ewald_slab.py` compare
neutral and charged films at factors 2 and 3 with LAMMPS 22 July 2025,
update 4. They combine the direct reciprocal result with a separate
analytic erfc pair evaluation. The relative tolerance is \(10^{-8}\)
on energy and each nonzero force component. Symmetry zeros use an
absolute tolerance of \(10^{-12}\) eV/Å.

### References

- I.-C. Yeh, M. L. Berkowitz, *J. Chem. Phys.* **111**, 3155 (1999); LAMMPS `Ewald::slabcorr`
- V. Ballenegger et al., *J. Chem. Phys.* **131**, 094107 (2009) (non-neutral extension)
- P. P. Ewald, *Ann. Phys.* **369**, 253 (1921)
