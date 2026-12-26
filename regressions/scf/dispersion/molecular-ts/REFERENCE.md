# Isolated molecular TS on RHF densities

External bounds fixed before measuring are 1e-7 absolute per volume ratio,
1e-7 relative per scaled coefficient, 1e-8 Ha correction and 1e-6 Ha/Bohr
per relaxed force component. Require both four-point stencils to agree to
1e-8 Ha/Bohr. FP64 device comparisons require 1e-9 relative with
64 double epsilons absolute only for an exactly zero CPU value in atomic units.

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

For supplied volume ratios, a single launch covers the lower triangle
of 16-atom tiles. Tile (i, j) has block index i(i+1)/2 + j for 0 ≤ j ≤ i.
On the diagonal only pairs with a > b contribute, so every unordered pair
is counted once. A block reduces contributions by row and by transposed
column and atomically adds them to both endpoints, counting energy only
at the row endpoint. Work is O(N²) with O(N) device storage and constant
scratch per block. This checks fixed-volume forces and adjoints independently
of the density and orbital response.

## CUDA replay and response

Compile the same client as CUDA with `-DTS_CUDA` and link to the CUDA
HF target. Compare all printed values with the CPU replay using the
FP64 bound above. Subtract the same bare RHF force used to form the
total. Independent parallel reductions of the bare gradient can differ
by several ulps of that gradient, which is much larger than the TS term.
The retained reference uses O(K² + N) additional storage for density,
geometry and bare forces. The replay uses a 1e-13 Ha energy threshold and a
1e-12 CPU orbital residual threshold because energy is stationary in
the orbitals while the volumes are first order in density error. CUDA
RHF also checks the density change at 1e-13. Both sweeps use the signed parent volumes. The reverse
sweep contracts the Becke product derivative as
dW = W Σa (δa,parent − Pa/ΣP) d log Pa, where Pa is the product of
pair switches. Use the same 1e-14 reciprocal cutoff as the CPU grid.
A signed GEMM forms V without taking square roots of weights.

For Kμν,κλ = 4(μν|κλ) − (μκ|νλ) − (μλ|νκ), apply the
singlet orbital Hessian to each trial X as
AX = (εa − εi)X + Cvᵀ [K:(Cv X Coᵀ)] Co. Both exchange permutations
are present, so contracting the unsymmetrized trial gives exactly
G(2(Cv X Coᵀ + Co Xᵀ Cvᵀ)). Solve Az = 4 Cvᵀ V Co by conjugate gradients
with positive orbital gaps as the diagonal preconditioner (unit scaling
otherwise). The device checks the relative residual at 1e-12 and rejects
nonpositive curvature or exhaustion after 400 iterations. A zero right
hand side gives z = 0 while retaining the occupied metric term. At most
two groups of four iterations are in flight. Set
D = −sym(Cv z Coᵀ), where sym averages a matrix with its transpose,
and W = −sym(Cv z εo Coᵀ) + 2 Co Coᵀ (V + K D/4) Co Coᵀ.
The orbital gradient is D:Fˣ − W:Sˣ. Since K D/4 = J(D) − Kexchange(D)/2
for symmetric D, self-adjointness moves the occupied overlap contribution
onto W. The same s/p derivative kernels as RHF contract the skeleton
directly. No coordinate-indexed response tensor is needed. For n AOs the stored AO kernel costs
O(n⁴) memory and each iteration costs O(n⁴) work with O(n²) scratch.
Each grid point uses a block reduction for normalization and groups of
eight lanes per atom for Becke products. Pair derivatives accumulate in
shared memory before the equal and opposite parent update.
