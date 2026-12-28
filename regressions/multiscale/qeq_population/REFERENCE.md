# Fixed-geometry point QEq

## Exact two-site pin

Rappé and Goddard, *J. Phys. Chem.* **95** (1991), 3358–3363,
[doi:10.1021/j100161a070](https://doi.org/10.1021/j100161a070),
constrain the sum of the charges in the energy minimization. Here the
point-charge specialization has an inclusive 2 Å cutoff. In metal units
take K = 14.399645478487882 eV Å/e², χ/K = (4, 7), η/K = (12, 14)
(numerical ratios) and sites (0,0,0), (r,0,0) in Å without periodic images.
Write J = K/r through the cutoff and zero beyond it. Substitute b = Q − a
into E = χ₁a + χ₂b + η₁a²/2 + η₂b²/2 + Jab. Setting the derivative to
zero gives a = [χ₂ − χ₁ + (η₂ − J)Q]/[η₁ + η₂ − 2J].
The curvature is positive for both separations.

Reproduce with exact arithmetic (the script uses J/K as J).

```sh
python3 - <<'PY'
from fractions import Fraction as F
import platform
K=F("8.9875517923e9")*F("1.602176634e-19")*10**10
for Q,J in [(F(1,4),F(1,2)),(0,F(1,2)),(F(1,4),0)]:
 a=(3+(14-J)*Q)/(26-2*J)
 b=Q-a
 E=4*a+7*b+6*a*a+7*b*b+J*a*b
 print(platform.python_version(),float(K),Q,J,a,b,E,float(K*E))
PY
```

Output columns are Python version, K, Q, J/K, a, b, E/K and E in eV.
The first two distances are 2 Å and the last is 3 Å.

```text
3.12.16 14.399645478487882 1/4 1/2 51/200 -1/200 4399/3200 19.79501264370881
3.12.16 14.399645478487882 0 1/2 3/25 -3/25 -9/50 -2.5919361861278185
3.12.16 14.399645478487882 1/4 0 1/4 0 11/8 19.799512532920836
```

## Independent four-site neutral pin

Run `python tools/lammps_oracle/pin_qeq.py` with LAMMPS 22 July 2025
and QEQ. The deck and parameter file are `in.qeq_point` and `param.qeq`
under `tools/metalwalls_oracle/inputs/lammps/qeq-fluctuating-charge/`.
Step zero in atom ID order follows.

```json
{"version": 20250722, "K": 14.399645, "step": 0, "nbuild": 0, "x": [20.0, 20.0, 20.0, 20.0, 20.0, 21.205, 20.943, 20.0, 19.412, 19.057, 20.0, 19.412], "q": [0.04627997081991986, -0.23079557174278414, 0.09225780046143223, 0.09225780046143223], "objective": -0.46731178376705707, "ecoul": -0.2546993119554354, "epair": -0.2546993119554354, "f": [0.0, 0.0, 0.1586064921816367, 0.0, 0.0, -0.23816592194247474, 0.04192554012970256, 0.0, 0.03977971488041902, -0.04192554012970256, 0.0, 0.03977971488041902], "virial": [0.07907156868461918, 0.0, -0.3337708806400537, 0.0, 8.881784197001252e-16, 8.881784197001252e-16]}
```

In LAMMPS `src/QEQ/fix_qeq_point.cpp`, `FixQEqPoint::compute_H` stores
half of 1/r on a full list. In `src/QEQ/fix_qeq.cpp`,
`FixQEq::sparse_matvec` adds both endpoints and `calculate_Q` imposes
neutrality. Thus the replay multiplies χ and η by Atomiverse's K and
compares E/K with the printed objective. The LAMMPS pair energy excludes
the on-site terms.

Atomiverse solves Hs = −χ and Ht = −1 for H with η on the diagonal and
J off diagonal. With u = (Σs − Q)/Σt, q = s − ut has
the requested total. Multiplying Hq = −χ + u1 by qᵀ gives
E = (χᵀq + uQ)/2. For these molecular pins one Cholesky factor
serves both solves, costing O(N³) time and O(N²) scratch space.

For periodic frames without ghost rows, a displacement within the cutoff
spans at most cutoff / face height along each fractional axis. Bins wider
than this bound (or three bins covering the entire axis) let each site
search the adjacent wrapped bins for earlier sites. The same minimum-image
cutoff test gives one edge per interacting pair. If bins prune no cells
or any row sum of J exceeds 0.9η, the solve uses Cholesky. Otherwise
strict diagonal dominance guarantees positive definiteness and the
Jacobi-scaled spectrum lies in [0.1, 1.9]. The MD paired PCG iteration
uses these edges with a relative residual target of 1e-13 in the inverse
hardness norm and checks the recomputed residual at 1e-12. With M edges,
storage and work per iteration are O(N + M). Binning costs O(N) plus
the number of candidate pairs.

Run `python regressions/multiscale/qeq_population/check.py` with the
installed Python package. Each nonzero charge and the full objective
must agree within 1e-9 relative. The charge sum and the exact b = 0
outside the cutoff (a = Q) use 1e-12 e absolute. The replay also requires
rejection of an unregistered type and of the neutral pin for Q = 1/4.

## Stationarity and force replay

For the returned charges form g = χ + Hq. The infinity norm of g minus
its mean, divided by max(‖χ‖∞, ‖Hq‖∞), must be at most 1e-12. A zero
denominator requires exactly zero residual. Moving 1e-4 e between the
first two sites preserves neutrality but must fail stationarity.

The replay copies the published charges to a separate 40 Å MD cell,
then calls `MD.run(frame, 0)` with unshifted `PairCoulCut`. At fixed
total charge, the response term in the derivative is u Σdq = 0.
Compare the pair energy, forces in atom ID order and six virial entries
to step zero multiplied by K/14.399645, within 1e-8 relative. All y
forces and virials involving y vanish by planarity. Reflection in x
cancels the first two x forces and the xz virial. These zeros use
1e-12 absolute in eV/Å or eV. No distance lies at the strict pair cutoff.

## Cold periodic solve

With both Python packages installed, run
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python regressions/multiscale/qeq_population/bulk.py`.
The client alternates five fresh QEq and LAMMPS 20250722 solves on the
distorted 36³ lattice of `benchmarks/perf/md/qeq_bulk.h` in reduced units
(density 0.8, cutoff 2.5, χ = ±2, η = 64). The common hardness certifies
diagonal dominance. Time only the public run calls, including neighbor
construction, with zero initial charges, no history and no pair forces.
The LAMMPS input uses `pair_style zero` and the adjacent oracle parameters
in `tools/metalwalls_oracle/inputs/lammps/qeq-fluctuating-charge/bulk.qeq`.

Both solves specify a limit of 500. For constant hardness, the norm in
LAMMPS `FixQEq::CG` is the relative inverse-hardness residual divided
by √η. Thus 1.25e-14 matches 1e-13. The LAMMPS fix reports the integer
mean matrix products per right-hand side including the initial product.
Atomiverse reports updates for each and checks the recomputed residual
at 1e-12. Outside the timer, the client checks every charge at 1e-9
relative, neutrality at 1e-12 absolute and projected stationarity for both
programs using the 5³ lattice stencil. Three spacings minus the maximum
relative distortion already exceeds the cutoff.

## Single-device replay

Pass `--device cuda` to `check.py` to solve the same populations and
evaluate the independent Coulomb forces on one GPU. Use double precision
for the force replay. For a bulk comparison call `bulk.population("cpu")`
and `bulk.population("cuda")` on alternate runs. Each returns seconds,
Frame charges, paired iteration counts and the objective in reduced units.
The CPU and CUDA charges, objective and nonzero force and virial components
must agree within 1e-9 relative. The zero bounds above still apply.

The CUDA sparse path uses the directed geometric cluster list on a fully
periodic orthorhombic cell. Wrapped cluster copies serve only to find
candidates, with the search radius enlarged by 32 storage epsilons times
the longest edge. A warp counts one site's neighbors from the original
FP64 positions, testing the converted minimum-image distance inclusively.
An exclusive scan reserves one segment per Frame row. A second pass
compacts the same weights into it, independently of pair-force exclusions.
The 90% row-sum certificate permits paired device PCG with a conditional
graph loop and a final independent residual check. Assembly after the
cluster search costs O(candidate pairs + N), each update O(N + M).

For the dense path, including skew cells, a lower-triangle kernel and
one cuSOLVER Cholesky factorization serve both right-hand sides. For skew
cells the reduced QR basis from `cpu::internal::mic_reduce` has adjacent
diagonals satisfying Rᵢᵢ² ≤ 2 Rᵢ₊₁,ᵢ₊₁². Backward rounding bounds the
squared distance by a quarter of the sum of diagonal squares, at most
7 R₂₂² / 4 (indices from zero). Thus the optimal z is at most one integer
from the rounded z. With z fixed the same argument bounds the remaining
squared distance by 3 R₁₁² / 4. Test the three nearest y choices for each
z and round x exactly for each pair. This bounds work even for high shear.
The force replay requests a pressure series to enable the CUDA MD virial.
Factorization failure
rejects an indefinite matrix even when both right-hand sides are orthogonal
to its unstable mode. Only a checked solution replaces the Frame charges.
