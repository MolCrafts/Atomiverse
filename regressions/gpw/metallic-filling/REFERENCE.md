# Periodic Fermi–Dirac filling

Use the [restricted](../rks/REFERENCE.md#matched-metallic-h₂-and-h₃-records)
and [unrestricted](../uks/REFERENCE.md#matched-metallic-h₃) CP2K 2026.2
records for the external gates. Reproduce them with the existing
`gpw-metallic-forces/capture.py` and its `matched` directory. The 400 Ry
cases use every retained band in both codes. The highest H₂ band has
a small finite population. No truncation estimate is needed. The 100 Ry
gap case remains a known grid discrepancy in energy and forces.

## Public replay

Run this example from the repository root with the Python extension and
benchmark dependencies installed. For the device replay replace
`gpw.GpwDft` with `gpw.CudaGpwDft`. Use a single OpenMP and BLAS thread
for the small cases. The H₁₆ force benchmark uses eight OpenMP threads,
one BLAS thread, and the same 400 Ry grid and k mesh.

```python
import time

import molpy
import numpy as np
from atomiverse import gpw
from benchmarks.scf.hf import BOHR_IN_ANGSTROM, HARTREE_IN_EV

for n in (2, 3, 16):
    if n == 16:
        xyz = np.vstack([
            [[2.4, 3, 3], [3.6, 3.1, 2.9]] + 6 * np.array(offset)
            for offset in np.ndindex(2, 2, 2)
        ])
    else:
        xyz = np.array([[5.5, 6, 6], [6.7, 6.1, 5.9], [9.5, 6, 6]])[:n]
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(12 * BOHR_IN_ANGSTROM)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.ones(n, dtype=np.uint32))
    atoms.insert("mass", np.full(n, 1.008))
    for axis, x in zip("xyz", xyz.T):
        atoms.insert(axis, x * BOHR_IN_ANGSTROM)
        atoms.insert("f" + axis, np.zeros(n))
    frame["atoms"] = atoms
    h = gpw.Kind(1, "DZV-GTH-PADE", "GTH-PADE-q1")
    method = gpw.GpwDft(
        [h], 400, "PADE", k_mesh=(1, 1, 3), tol=1e-10,
        residual_tol={2: 1e-9, 3: 5e-14, 16: 1e-10}[n],
        max_iter=450 if n == 3 else 300,
        degauss_ry=0.08 if n == 3 else 0.30,
        extra_bands={2: 3, 3: 4, 16: 24}[n],
        n_alpha=2 if n == 3 else 0, n_beta=1 if n == 3 else 0,
    )
    method.build(frame)
    start = time.perf_counter()
    forces = method.forces(frame)
    seconds = time.perf_counter() - start
    r = method.last_result
    print(n, seconds, r.iters, r.e_total, r.e_entropy, r.e_fermi, r.n_elec_occ)
    print(r.k_weights, r.f_k, r.f_k_beta, forces * BOHR_IN_ANGSTROM / HARTREE_IN_EV)
    if n != 16:
        print(method.stress(frame) * BOHR_IN_ANGSTROM**3 / HARTREE_IN_EV)
```

Compare each energy, force and normal stress at FP64 relative tolerance
10⁻⁹. H₃ at the historical 10⁻⁹ Ha commutator tolerance meets the external
energy and force gates but misses this inter-backend derivative gate.
The tighter residual above resolves the weak spin splitting on both
backends. Below 10⁻¹⁰ Ha the occupation solve tightens the absolute
count tolerance to the larger of one tenth the numerical residual
threshold in Hartree and 16 machine epsilons per electron, capped at
10⁻¹⁰ electrons. Bisection still stops on count, including on a plateau.
The two spin channels share one root. Store the accepted density before
rediagonalizing the final unextrapolated KS matrices for occupations and
energy-weighted densities. Evaluate −TS with the density assessed by
the SCF energy criterion.

## CP2K 2026.2 observations

With `CP2K_DATA_DIR` pointing to the directory containing BASIS_SET,
BASIS_MOLOPT and GTH_POTENTIALS, run `cp2k.psmp -i INPUT` in a scratch
directory for each input below. Paths are relative to
`tools/cp2k_oracle/inputs/`. The H₁₆ case is a timing input and its free
energy is a cross-check. All 32 bands participate at each k point.

```text
gpw-metallic-forces/h16_fd.inp
ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]             -9.781188138327224
gpw-metallic-stress/na_bcc_fermi_dirac_stress.inp
ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]            -92.765938272127087
STRESS| Numerical stress tensor [bar]
STRESS|      x       -5.01677864941E+06  -4.23954324785E+01  -4.23944158592E+01
STRESS|      y       -4.23954324785E+01  -5.01677864561E+06  -4.23957768173E+01
STRESS|      z       -4.23944158592E+01  -4.23957768173E+01  -5.01677864590E+06
gpw-uks-metallic-stress/na_bcc_uks_smear_stress.inp
ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]            -92.765938272127499
STRESS| Numerical stress tensor [bar]
STRESS|      x       -5.01677864384E+06  -4.23946290213E+01  -4.23920054878E+01
STRESS|      y       -4.23946290213E+01  -5.01677864791E+06  -4.23953832872E+01
STRESS|      z       -4.23920054878E+01  -4.23953832872E+01  -5.01677864633E+06
```

Use the sodium settings and gates in the sibling references. CP2K uses
four grids and four extra bands. Its pressure is a stress-class comparison
only. The single-grid GPW check strains each cell edge and its coordinates
by ±0.002, then compares the negative free-energy difference divided by
0.004 times the original volume with the corresponding normal stress.
Each BCC site maps to itself under inversion modulo a lattice vector.
A polar force then equals its negative. Check that each spin density
also preserves inversion on the integration grid before projecting
the forces to zero. A displaced site breaks this condition.
