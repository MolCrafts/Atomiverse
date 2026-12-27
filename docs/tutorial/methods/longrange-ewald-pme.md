# Ewald and PME electrostatics

> The regression runner has been removed. Regression commands below are historical; case sources and oracle records are retained as archived evidence, not current executable checks.

Point-charge Coulomb in periodic cells by the Ewald split: a short-range erfc
real-space pair style (`cpu::CoulLong`) plus a reciprocal-space solver
(`cpu::KSpaceEwald` over `longrange::EwaldSum`), bound as the matched
long-range pair on `cpu::Evaluate` or `cpu::md::MD`. For planar geometries the
reciprocal solver carries the public member `cpu::KSpaceEwald::slab_factor`,
which switches on the Yeh–Berkowitz quasi-2D correction (LAMMPS
`kspace_modify slab f`); `slab_factor ≤ 1` (default `0`) keeps pure 3D Ewald.

## A periodic single point in Python

Use the same inverse length `alpha` in both evaluators. The neighbor list
must cover the real-space cutoff. This example uses reduced LJ units and
a neutral pair in a cube with periodic boundaries in all three directions.

```python
import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.longrange import CoulLong, KSpaceEwald
from atomiverse.neighbor import NeighborList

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
sim = Evaluate(device="cpu", units="lj")
sim.set_neighbor(NeighborList(cutoff, 0.3))
sim.set_evaluator(CoulLong(alpha, cutoff))
sim.set_evaluator(KSpaceEwald(alpha, accuracy=1e-12))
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
To check both charged and neutral cells against the archived LAMMPS values,
run `python regressions/longrange/ewald/replay.py` from the source root.
The output pairs the raw virial with the background-adjusted tensor.
Append `--cuda` to compare both devices in double precision. To run the
example on one GPU, use `Evaluate(device="cuda", units="lj")`. Keep the
atom set and charges fixed. When the cell changes, the wave vectors and
weights follow it, but the integer modes stay fixed until the next build.

## Archived slab calculation

The page documents the CPU slab section. The case also registers the CUDA
sections `cuda-ewald-nacl`, `cuda-pme-nacl` and `cuda-pme-half-spectrum` (see
`case.cmake`).

Case: `ctest -R '^longrange/ewald-pme$'` — sources and oracle record in [`regressions/longrange/ewald-pme/`](../../../regressions/longrange/ewald-pme/). One section of the case per `##` heading below: `atv_regressions --case longrange/ewald-pme --section <name>`.

## Common setup

- **Build:** the slab section requires the `KSPACE` and `MD` modules
  (`-DATV_BUILD_MD=ON -DATV_BUILD_KSPACE=ON`; CPU login shell with
  `buildenv-gcc/2026.03-mpich`, as in the top-level build instructions).
- **Oracle:** LAMMPS (`lmp`), develop / patch_30Mar2026-1074-g7f680de296,
  offline pins only — never live LAMMPS (or MetalWalls) inside ctest. Slab
  Ewald exists in LAMMPS, so LAMMPS is the binding oracle even though the
  feature serves the MetalWalls electrode map (E2 foothold physics).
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

## slab-2d-ewald-foothold — Slab (quasi-2D) Ewald, parallel-plate pin {#slab-2d-ewald-foothold}

### Summary

Quasi-2D electrostatics for slab geometries: 3D Ewald on a *z*-extended cell
plus the Yeh–Berkowitz \(k=0\) dipole correction, matching LAMMPS
`kspace_style ewald` with `kspace_modify slab f`. The gate is a parallel-plate
toy (4×\(+e\) / 4×\((-e)\) planes in a \(12\times12\times20\) Å box, \(f=3\))
with energy and mean \(F_z\) pins from an offline LAMMPS `run 0`. Fair wall
ratio \(T_{\mathrm{ATV}}/T_{\mathrm{LAMMPS}} \approx 6.49\) (within 10×).

### Method

When `slab_factor` \(f > 1\), the reciprocal sum uses the extended period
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

Neutral systems drop the \(Q\) terms. Forces: \(F_{z,i}\) receives a term
\(\propto q_i(M_z - Q z_i)\). This approximates non-periodic boundaries in \(z\)
while remaining periodic in \(xy\).

**Pin geometry.**

| Quantity | Value |
| -------- | ----- |
| Box | \(12\times 12\times 20\) Å orthorhombic |
| Boundary (LAMMPS twin) | `p p f` (ATV uses 3D min-image; vacuum + short cutoff make them equivalent here) |
| Charges | 4× \(+1\,e\) at \(z=5\) Å; 4× \(-1\,e\) at \(z=15\) Å on a 6 Å \(xy\) grid |
| Pair | `coul/long` cutoff **5.9 Å** (no same-plane pairs → real-space \(E=0\)) |
| \(\alpha\) (`gewald`) | **0.5** Å⁻¹ fixed |
| KSpace accuracy | \(10^{-6}\) |
| Slab factor | \(f = 3.0\) → \(L_z'=60\) Å, \(V'=8640\) Å³ |
| Dipole | \(M_z = -40\) e·Å |

**Out of scope for this section:** true 2D-only Ewald (no 3D+slab vacuum); PME /
PPPM slab (`kspace_modify slab` on FFT styles); constant-potential electrode
charge solves (BO / CG — the charge is never solved inside `KSpace*`); production
slab MD equilibration or a multi-rank bench of this twin.

### Usage

```cpp
// frame: 8 atoms, charges ±1 e, box 12×12×20 Å (see the section source)
const double cutoff = 5.9;
const double alpha = 0.5;
const double accuracy = 1e-6;
const double slab_factor = 3.0;

cpu::Evaluate eval;
eval.set_evaluator(cpu::CoulLong{alpha, cutoff});
{
    cpu::KSpaceEwald recip(alpha, accuracy);
    recip.slab_factor = slab_factor;   // LAMMPS kspace_modify slab 3.0
    eval.set_evaluator(std::move(recip));
}
eval.set_neighbor(cpu::md::NeighborList<>{cutoff, /*skin=*/0.5});
eval.build();
eval.run(frame);
// frame.meta.get(kEnergy) [eV]; forces on kAtom_fx/fy/fz [eV/Å]
```

Headers: `coul_long.h` (real-space long Coulomb), `ewald.h` (`KSpaceEwald` +
`slab_factor`), `slab_corr.h` (Yeh–Berkowitz helpers), `evaluate.h`,
`neighbor_list.h`. On classical MD the same components bind via
`cpu::md::MD::set_evaluator` / default force-phase bindings (`CoulLong` +
`KSpaceEwald` as the matched long-range pair).

### Validation (oracle: LAMMPS)

Twin: `run 0`, `units metal`, `pair_style coul/long 5.9`, `kspace_style ewald
1e-6`, `kspace_modify gewald 0.5` + `slab 3.0`.

| Quantity | Atomiverse gate | LAMMPS pin | Tol | Notes |
| -------- | --------------: | ---------: | --- | ----- |
| \(E\) (slab) | hard-coded match | **63.0848970842656 eV** | rel \(10^{-4}\) or abs \(5\times10^{-3}\) eV | \(E_{\mathrm{LONG}}=E_{\mathrm{TOTAL}}\); \(E_{\mathrm{COUL}}=0\) |
| mean \(F_z\) (+ plane) | hard-coded match | **+2.51351 eV/Å** | \(10^{-3}\) eV/Å | four \(+e\) atoms at \(z=5\) |
| mean \(F_z\) (− plane) | hard-coded match | **−2.51351 eV/Å** | \(10^{-3}\) eV/Å | four \(-e\) atoms at \(z=15\) |
| \(E(f=3)-E(f=0)\) | \(|\Delta E| > 1\) eV | — | guard | no-op slab implementation fails |

Unit tests for `slab_factor` live in `tests/cpu/longrange/test_slab_corr_ewald.cpp`.

### Performance

Fair wall (not ctest). Geometry as above; `OMP_NUM_THREADS=1`; **2000** force
evaluations after warm-up. LAMMPS: `run 2000` with `fix setforce 0` (reported
loop time). ATV: hot-path `CoulLong` + `KSpaceEwald` only (build once; no
Evaluate re-init). The reciprocal sum runs over the positive hemisphere with
prefactor \(4\pi/V\) rather than the full sphere at \(2\pi/V\).

| Twin | \(T_{\mathrm{LAMMPS}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r = T_{\mathrm{ATV}}/T_{\mathrm{oracle}}\) | ≤10× | Caveat |
| ---- | --------------------------: | ----------------------: | -----------------------------------------: | ---- | ------ |
| 8-atom slab, 2000 force evals | **0.205141** | **1.330859** | **6.49** | ✓ | half-sphere Ewald; tiny system (not production slab MD) |

Gate: \(r \le 10\) (`within_10x`: true).

### Limitations

- **Foothold only.** Energy/forces on a minimal parallel-plate toy; not a full
  electrode–electrolyte MD case.
- **Direct Ewald only.** The PME/PPPM slab path is not covered.
- **Boundary model.** ATV does not emulate LAMMPS `boundary p p f` as a
  separate box type; vacuum + cutoff makes the pin equivalent. Users with
  dense slabs must ensure adequate vacuum / \(f\) as in the LAMMPS docs.
- **Speed.** \(r\approx 6.5\) on this micro twin is inside the 10× gate but is
  not a claim of production Ewald throughput.
- **Charge solve is orthogonal.** Constant-potential electrode charges are
  Components on `cpu::md::MD`, never folded into `KSpaceEwald`.
- **No true 2D Ewald** (sum only in-plane) in-tree.

### References

- I.-C. Yeh, M. L. Berkowitz, *J. Chem. Phys.* **111**, 3155 (1999); LAMMPS `Ewald::slabcorr`
- V. Ballenegger et al., *J. Chem. Phys.* **131**, 094107 (2009) (non-neutral extension)
- P. P. Ewald, *Ann. Phys.* **369**, 253 (1921)
- Roadmap: `docs/roadmap/force-fields.md` (Direct Ewald + slab)
