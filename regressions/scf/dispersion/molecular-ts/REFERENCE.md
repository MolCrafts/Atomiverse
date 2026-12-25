# Isolated molecular TS on RHF densities

External bounds fixed before measuring are 1e-7 absolute per volume ratio,
1e-7 relative per scaled coefficient, 1e-8 Ha correction and 1e-6 Ha/Bohr
per relaxed force component. Require both four-point stencils to agree to
1e-8 Ha/Bohr. Future FP64 device comparisons require 1e-9 relative with
64 double epsilons absolute at numerical zero in atomic units.

Use neutral singlets, STO-3G RHF, PySCF level 3 signed quadrature,
HORTON fine neutral atoms and libMBD Fermi damping with sR=0.94 and d=20.
Only the damping parameters come from PBE. Coordinates are in Bohr.

## Reproduce the external pins

Run from the repository root with a Python interpreter containing PySCF
2.15.1, HORTON and NumPy 1.26.4. Use one BLAS and OpenMP thread per
worker. CMake needs the Fortran compiler matching the libMBD modules.

```sh
D=tools/pyscf_oracle/mol_ts
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python "$D/pin.py" \
  --horton-python "$HORTON_PYTHON" --mbd-prefix "$MBD_PREFIX" \
  --inputs "$D/inputs" --steps-bohr 0.001 0.0005 --output pins.jsonl
```

The three XYZ decks are isolated molecules in Bohr. Each displacement
rebuilds the molecule, density and quadrature. PySCF RHF runs with
`conv_tol=1e-13` Ha, conventional ERIs, and a limit of 150 cycles.
`pyscf/dft/numint.py:eval_rho` contracts the spin-summed density.
`HirshfeldWPart` uses that explicit grid with `local=False, lmax=3`.
Only its volume ratios enter libMBD.

The conda-forge HORTON package is 2.3.5 py312h25a0e75_1
(tag 2.3.5, ddb4463dbdf97b8efb013dc54c8e3eb61d31823c).
Its module reports 2.3.0. The GPL-3.0-or-later package, including
its reference wavefunctions, stays external. The numerical results in
`cpu/scf/basis_data/ts_neutral.h` are computed spherical averages,
radial derivatives and third moments printed by the driver's first
JSON record. It runs `ProAtomDB.from_refatoms` on the neutral doublet H
and triplet C and O all-electron CCSDT(FULL)/ANO-RCC records described
in HORTON's `data/refatoms/README`, with seed 0 for grid rotations.
Every pin records the SHA-256 digest of each input. The driver uses
`ProAtomRecord.get_moment(3)` and `HirshfeldMixin.do_dispersion` in
`horton/part/{proatomdb,hirshfeld}.py`.

The Fortran client reports **libMBD 0.0.0-89a3cc1**. It calls
`scale_with_ratio` and `mbd_ts.F90:get_ts_energy` with coordinate
and parameter derivatives, using the ratio chain rule from
`mbd.F90:mbd_calc_get_vdw_params_ratios_gradients`.

| Input | Printed correction (Ha) | Maximum stencil difference (Ha/Bohr) |
| --- | ---: | ---: |
| dimer.xyz | -0.0003047472003268664 | 5.584e-11 |
| shift.xyz | -0.0002926058377149582 | 3.360e-11 |
| methanol.xyz | -0.0003636671808463329 | 3.661e-11 |

Each line of `pins.jsonl` gives volume ratios, scaled (α, C6, R),
volume adjoints, fixed-volume forces and both relaxed force estimates.
The row of `energies` for each entry of `shifts` lists the displaced
energies in atom-major xyz order. For each coordinate the force is
[E(+2h) − 8E(+h) + 8E(−h) − E(−2h)]/(12h). The smaller step gives
`force`. PySCF's point counts include zero-weight alignment padding.

## Public replay and analytic derivative

Link `evaluate.cpp` to the HF-enabled `atomiverse` target. Feed one
deck on stdin. The first line contains the correction and total minus
bare RHF energy. Each atom line contains v, α, C6, R, ∂E/∂v, fixed xyz
force, relaxed xyz force and total minus bare xyz force in atomic units.
Check both differences with the correction tolerances above. Compare
fixed forces and adjoints separately at 1e-8 absolute in atomic units.

For each grid point g, interpolate p on HORTON's power-grid index with
cubic Hermite slopes, exponential inner cusp and zero exterior. Add
1e-100 before normalizing and clip the quotient to [0,1] as in
`StockHolderMixin.update_at_weights`. With q = r³/M and w = p/Σp,
v = Σg Wρwq. Scale α, C6 and R by v, v² and the cube root of v.
In the TS combination rule both denominator terms scale as vA vB,
so each pair contributes E = −vA vB C6⁰ f/r⁶. For t = r/[sR(RA+RB)]
and f = 1/[1+exp(d(1−t))], put u = dt(1−f). Then
∂E/∂r = E(u−6)/r and ∂E/∂vA = E[1−u RA/(3(RA+RB))]/vA.

Accumulate the pair adjoints λ before revisiting the grid. The scalar
L = ΣA λA wA qA multiplies d(Wρ). The derivative through each pB is
(aB − ΣA wA aA)/Σp with aA = λA qA for interior weights and zero for
clipped weights. Include dq, moving Becke weights and opposite point
and centre translations for the AOs and radial factors. Accumulate
V = Σg WL χχᵀ. The overlap term in V:dP is −2(CoᵀVCo):Sooˣ.
For g = 2 Cvᵀ(V+Vᵀ)Co, the symmetric nuclear CPHF equation AUˣ = −Bˣ
gives g:Uˣ = −z:Bˣ with one solve Az = g. Negate the resulting energy
gradient to obtain forces.

With G points, N atoms and K AOs, the grid costs O(G(K² + N²))
including Becke response. Only the point list spans G. AO and derivative
buffers span one batch. The isolated pair sum costs O(N²). The dense
RHF response retains O(K⁴) ERIs and the existing CPHF skeleton derivatives.

## Device pair contraction

For supplied volume ratios, partition the atoms into tiles of 16 and
pad the tile count T to odd. Round k pairs tiles k+i and k−i modulo T,
for 0 ≤ i ≤ (T−1)/2. Every pair has a unique midpoint since 2 is
invertible modulo T. At i=0 take only the strict lower triangle.
Each block reduces the two endpoint contributions by row and by
transposed column. Count energy at the first endpoint only. Disjoint
tile ownership within a round and stream ordering between rounds give
a fixed accumulation order without floating-point atomics. The work
is O(N²) with O(N) device storage and constant scratch per block.
This checks the fixed-volume derivative and adjoints independently
of the density and orbital response.
