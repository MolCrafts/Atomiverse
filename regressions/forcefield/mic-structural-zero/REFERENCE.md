# Triclinic minimum images with an unchanged displacement

## Reproduce the external controls

From the repository root, use OpenMM Reference 8.6.1.dev-b399af4
(revision b399af4725573963b46d6c1083fdcf7a37615857) for the first command
and an Atomiverse installation with molpy, potentials, Evaluate and
Minimize for the second.

```bash
python -B tools/openmm_oracle/pin_cell_relax.py tools/openmm_oracle/inputs/mic_structural_zero.json > regressions/forcefield/mic-structural-zero/openmm.jsonl
python -B regressions/forcefield/mic-structural-zero/check.py
```

The 21 lines reproduce the original fully tilted controls from
`c66c804ad:regressions/minimizer/triclinic-cell-relax/openmm.jsonl`.
Each line includes the prescribed geometry, energy and endpoint forces.
Line 1 (`xy+`, step 0) has columns (16,0,0), (2,20,0), (1,3,24) Å
and positions (8,8,8), (9,9,8) Å. The first endpoint displacement
$d=r_i-r_j=(-1,-1,0)$ Å already has minimum length $r=\sqrt{2}$ Å.
OpenMM prints 2.3578643762690508 eV and
(−3.071067811865476, −3.071067811865476, 0) eV/Å on the first atom,
with opposite force on the second. Line 2 tests the same zero after shear.

OpenMM's `ReferenceCalcHarmonicBondForceKernel::execute` in
`platforms/reference/src/ReferenceKernels.cpp` uses the interactions in
`SimTKReference/ReferenceBondForce.cpp` and `ReferenceHarmonicBondIxn.cpp`.
`ReferenceForce::getDeltaRPeriodic` subtracts multiples of c, b, then a,
rounding each component by $\lfloor d_i/H_{ii}+1/2\rfloor$.
For $U=K(r-r_0)^2$, the OpenMM half-prefactor convention gives
$k=200K\times96.48533212331002$ kJ/mol/nm². Differentiation gives
$F_i=-2K(r-r_0)d/r$ and the pair virial $F_i d^T$.

The checker calls Evaluate on each prescribed upper triangular cell.
It also starts Minimize from each initial cell with budgets from zero
through the recorded step. It rotates OpenMM forces back with the
positive-diagonal QR of the deformed cell. For planar strains the
deformation leaves the inactive Cartesian axis fixed, so only the active
plane needs QR. The prescribed bond images determine the analytic virial
and the next affine strain. Energy, forces and geometry use relative
tolerance 1e-9, virial 1e-8, all with zero absolute tolerance.
This checks specific force evaluations, not general relaxation convergence.

## Public dimer example

```python
import molpy
import numpy as np
from atomiverse import Evaluate
from atomiverse.potentials import bond

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.from_lengths_tilts([16, 20, 24], [2, 1, 3])
atoms = molpy.Block()
for key, values in zip("xyz", ([8, 9], [8, 9], [8, 8]), strict=True):
    atoms.insert(key, np.array(values, dtype=float))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in zip(("atomi", "atomj", "type_id"), (0, 1, 0), strict=True):
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds
Evaluate(units="metal").set_evaluator(bond.Harmonic([2.0], [2.5])).run(frame)
np.testing.assert_array_equal(frame["atoms"]["fz"], [0, 0])
print(frame.meta["energy"])
```

## Independent closest-image check

Sequential reduction can miss a closer vector in a skew cell.
For a candidate at least as good as the origin,
$\|d-Hn\|\leq\|d\|$ implies $\|Hn\|\leq2\|d\|$ and hence
$|n_i|\leq2\|d\|\|(H^{-1})_{i,:}\|$. For the new bounded fixtures in
`tests/cpu/frame/test_box.cpp` this bound is below four on every axis.
The test enumerates all 729 triples in that cube. For a translated
input it centers the cube at the added shift. At an exact tie it
checks the minimum squared norm and the nearest-plane choice separately.

The reduced basis $QR$ differs from $H$ by invertible integer column
operations. Thus a zero total translation in the reduced basis means
the original Cartesian input is already the answer. For any nonzero
integer vector $m$, its last nonzero coordinate $j$ gives
$\|Rm\|\geq|R_{jj}|$. The triangle inequality certifies the origin for
$2\|d\|<\min_i |R_{ii}|$. The implementation uses a conservative quarter
of the minimum diagonal as radius, comparing squared lengths in constant
time. For each signed cell column $v$, the same bound certifies $d-v$
directly in Cartesian coordinates. These six constant-cost checks preserve
exact zeros across a face and avoid projection for short residuals.
The same test applies to the residual after subtracting the
nearest-plane seed because translating by a lattice vector preserves
the lattice and the orthogonal QR transform preserves lengths. A certified
seed still uses the usual Cartesian reconstruction for nonzero shifts.
Outside the certified regions the existing sphere search tracks the winning shift
using the seed plus the enumerated offset, with constant extra storage.

## CUDA single-point replay

With an FP64 CUDA build, run from the repository root:

```bash
python -B regressions/forcefield/mic-structural-zero/check.py --cuda
```

This evaluates fresh copies of each prescribed geometry on both devices.
The replay checks positions and cell, compares energy and each force to
OpenMM at relative tolerance $10^{-9}$, and checks the analytic virial at
$10^{-8}$. The direct CPU–CUDA comparison uses $10^{-9}$ for energy,
each force and all six virial entries. Absolute tolerance is zero throughout.
The optimization budgets still exercise CPU Minimize only.

CUDA selects $n=\operatorname{nearbyint}(H^{-1}d)$ componentwise and
returns $d$ when $n=0$, otherwise $d-Hn$. This constant-cost lattice
translation avoids a floating-point round trip through fractional space.
It preserves unchanged Cartesian components without clipping small values.
The device test covers signed faces, combined shifts and ties to even.
Fractional rounding agrees with the prescribed images here. It need
not select the shortest image in an arbitrary skew lattice.
