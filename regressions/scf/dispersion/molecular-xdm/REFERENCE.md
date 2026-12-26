# Molecular XDM(BJ) on matched restricted orbitals

Premeasurement contract for PySCF 2.15.1 and
[postg](https://github.com/aoterodelaroza/postg) 1c227da0fa5490e44e3b2a5b0c9156d5aaf22cc5.
Use the three neutral singlet decks in tools/postg_oracle/inputs/molecular-xdm
(Bohr), PBE/STO-3G, PySCF grid level 3, SCF thresholds 1e-12 Ha and
1e-10 orbital gradient. Molden [GTO] records the exponents and contractions.
AO order is atom order, O 1s 2s 2px 2py 2pz and H 1s, identity permutation.
Each occupied orbital contributes one electron per spin. Use PBE free volumes,
40 H or 60 O radial points, Lebedev 194, four Becke switches, two-body BJ
with test values a1 = 0.754 and a2 = 1.102 Å (no fit, Z damping or XCDM).

Require 1e-7 relative for moments, volumes, polarizabilities and C6/C8/C10,
1e-10 Ha absolute for correction energy and 1e-9 Ha/Bohr per force component.
Forces and archived force constants hold density-derived parameters fixed.
If exposed, require 1e-8 Ha/Bohr² per force constant. FP64 device comparisons
require 1e-9 relative for every nonzero component and exact agreement at zero.

## External pins

The paired .molden and .txt files retain the wavefunction and postg output
(including the lower triangle of the force constant matrix). Use the
`dispersion energy` line in Hartree, the `dispersion forces` rows in Ha/Bohr
and the preceding atomic and pair tables in atomic units. The SCF energy
printed by postg for Molden input is a placeholder. The header records
PySCF's SCF energy.

| Deck | postg dispersion energy (Ha) |
| --- | ---: |
| water.atom | -5.641228275814E-04 |
| dimer.atom | -1.884764091527E-03 |
| cluster.atom | -3.333695486403E-03 |

## Replay

Use a separate clean postg checkout in `POSTG_SRC`, GNU Fortran, CMake,
OpenMP and Python with PySCF 2.15.1. Run in Bash from the product root.
The adapter uses postg's own modules to write the H and O reference splines,
polarizabilities and PBE volumes locally. Keep that data outside the repository.
Only the offline adapter links postg (GPL-3.0-or-later).

```bash
set -eu
sha=1c227da0fa5490e44e3b2a5b0c9156d5aaf22cc5
test "$(git -C "$POSTG_SRC" rev-parse HEAD)" = "$sha"
b=$(mktemp -d)
t=tools/postg_oracle
r=regressions/scf/dispersion/molecular-xdm
cmake -S "$POSTG_SRC" -B "$b" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build "$b" --target postg --parallel
gfortran -I"$b" "$t/export_atoms.f90" "$b"/CMakeFiles/postg.dir/{atomicdata,param,tools_math}.f90.o -fopenmp -o "$b/export_atoms"
"$b/export_atoms" > "$b/atoms"
# Optional regeneration of the archived pairs
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python "$t/pin_molecular_xdm.py" --postg "$b/postg" --postg-sha "$sha" --inputs "$t/inputs/molecular-xdm" --output "$r"
cmake --preset cpu-unit-hf -DCMAKE_PROJECT_Atomiverse_INCLUDE="$PWD/$r/client.cmake" -B "$b/product"
cmake --build "$b/product" --target molecular_xdm --parallel
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python "$r/check.py" "$b/product/molecular_xdm" "$b/atoms"
```

The pin calls `postg BJ 0.754 1.102 case.molden pbe` for each deck.
The replay rescales each MO row by the normalized/raw contraction ratio
to express the same orbitals in the Atomiverse basis. It checks the same
tolerances after translation and an axis-cycling rotation, including the p
orbitals. The latter preserves the finite angular rule. It checks net force
and rejects two controls, a1 = 0.8 and replacing the reported molecular
moments with the GPW free-atom moments. The force constants are archived
only. No relaxed derivative is claimed.

## Algorithm

The reference is postg's meshmod.f90 (genmesh and rmesh), param.f90
(frevol and frepol), wfnmod.f90 (readmolden, atomin, propts, bhole,
evalwfn and edisp) and tools_math.f90 (spline). The combination rules
also appear in QE 7.4.1 PW/src/xdm_dispersion.f90, energy_xdm.
QE periodic densities are outside this comparison.

For q = i/(nr+1), use r = s q/(1−q), s = Z^(-1/3), with weight
4πr²s/[(nr+1)(1−q)²] times the normalized angular and Becke weights.
Neutral reference cubics interpolate r²ρ⁰ on the uniform q mesh.
Their absolute densities give the independent Hirshfeld shares.
One BLAS product per radial shell contracts AO values, three first
derivatives and the Laplacian with the occupied coefficients. Screening
at 1e-15 is per primitive derivative before summing the diagonal.
For per-spin density ρ = Σψ², the kinetic terms cancel exactly, giving
Q = (Σψ∇²ψ + |Σψ∇ψ|²/ρ)/3. Solve the monotone reciprocal equation
(1−2/x) exp(2x/3) = 3Q/[2ρ(πρ)^(2/3)] with bracketed Newton updates.
At Q = 0, x = 2. Use b = x exp(−x/3)/[2(πρ)^(1/3)] above ρ = 1e-10
and zero below. Integrate squared differences of powers of r and
max(0,r−b) against twice the partitioned spin density, and r³ for volume.
Scale free polarizabilities by the volume ratio. For each pair sum
−Cn/(R^n + RvdW^n) over n = 6, 8, 10 and differentiate only R.
The postg damping conversion uses 0.52917720859 Å/Bohr.

For G points, A atoms, K AOs and L occupied orbitals, quadrature costs
O(G(KL + A²)). Radial tiles have fixed reduction order and bounded
partial sums. Pair diagnostics are recomputed on demand.

### CUDA replay and decomposition

To compare both public clients using the same Frame and determinant,
continue the Bash session above on a CUDA host. The checker compares energy,
all six atomic diagnostics, each pair coefficient and damping radius, and
each force component before running the two negative controls. It repeats
the comparison on translated and rotated geometries.

```bash
cmake --preset cpu-unit-hf -DATV_BUILD_CUDA=ON -DCMAKE_PROJECT_Atomiverse_INCLUDE="$PWD/$r/client.cmake" -B "$b/gpu"
cmake --build "$b/gpu" --target molecular_xdm molecular_xdm_cuda --parallel
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python "$r/check.py" "$b/gpu/molecular_xdm" "$b/atoms" "$b/gpu/molecular_xdm_cuda"
```

CUDA accepts up to 65,535 AOs, subject to available device memory. It
uses FP64 in every precision mode. Device setup gathers the occupied
columns C and uses the shared s/p Gaussian overlap launcher with the
same primitive-normalized STO-3G contractions on both sides. It checks tr(PS) = L and PSP = P with P = CCᵀ. For exponents
α and β the product center is (αA + βB)/(α + β). Equal Cartesian p
directions add the variance 1/[2(α + β)] to the product of displacements.
The radial nodes and inverse interatomic distances are computed once.

Each batch holds up to 8192 points. Independent point and atom lanes
evaluate neutral splines and share distances across Becke products. Four
lanes per point and candidate atom each multiply every fourth partner,
stopping at zero. Warp shuffles combine the four partial products
without storing a point-by-pair array. Cooperative reductions form the
two partition denominators and, after one five-panel FP64 GEMM, the
occupied orbital sums. Each point solves the same bounded hole equation.
Block sums accumulate across batches and reduce to one record per atom.
Each lower-triangular 16 by 16 tile evaluates distinct pairs once.
Atomic additions combine tile energies and opposing row and column forces.
Setup costs O(K³ + A²). For batch size B and M supplied MO columns,
device scratch scales as O(B(K + L + A) + A² + K² + KM).
Only the final atomic records, forces, status and scalar energy return
to the host. Pair diagnostics use the same combination rules on demand.
