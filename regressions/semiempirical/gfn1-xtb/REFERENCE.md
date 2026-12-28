# semiempirical/gfn1-xtb

The [thermal pins](#native-xtb-680-thermal-pins) cover CPU and CUDA energies,
forces, occupations and charges. The separate [water Hessian case](../gfn2-xtb/gfn-xtb-analytic-hessian.cpp)
compares the CPU finite-difference Hessian with xtb 6.7.1.


## Reference — CH4 GFN1-xTB energy

### Oracle

```text
oracle: xtb
oracle_version: 6.7.1
```

Offline pin only — ctest never launches xtb.

Family-locked: GFN-xTB → **xtb**. Not OpenMOPAC, not DFTB+, not a DFTB3
successor.

### Method

- **Hamiltonian:** GFN1-xTB (Grimme, Bannwarth, Shushkov, *J. Chem. Theory
  Comput.* **13**, 1989 (2017); DOI
  [10.1021/acs.jctc.7b00118](https://doi.org/10.1021/acs.jctc.7b00118)).
- **Binary:** xtb 6.7.1 (EasyBuild `xtb/6.7.1-gcc-2025b-eb` on Arrhenius),
  `xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --acc 0.01`.
- **Twin:** `tools/tb_oracle/inputs/xtb/ch4_gfn1/` (`mol.xyz` + `xtb.out.txt`).
- ATV: `cpu::Evaluate` + `cpu::semiempirical::GFN1`, `with_forces = false`.
  Native static tables, no `libxtb`.

### Geometry

Methane, tetrahedral, \(r(\mathrm{C{-}H}) = 1.09\) Å:

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| C | 0 | 0 | 0 |
| H | \(s\) | \(s\) | \(s\) |
| H | \(s\) | \(-s\) | \(-s\) |
| H | \(-s\) | \(s\) | \(-s\) |
| H | \(-s\) | \(-s\) | \(s\) |

with \(s = 1.09 / \sqrt{3}\). Isolated molecule.

### Pin

xtb 6.7.1 printed (line `TOTAL ENERGY` of `xtb.out.txt`):

| Quantity | Value | Units |
|----------|-------|-------|
| Total energy (xtb) | **−4.274232224875** | Ha |
| Total energy (public ATV) | **−116.30778398** | eV |

Conversion: \(E[\mathrm{eV}] = E[\mathrm{Ha}] \times 27.211386245988\) (ATV
CODATA). xtb components (documentation only):

| Term | Ha |
|------|-----|
| SCC (electronic) | −4.340066348203 |
| → electrostatic | 0.000089060808 |
| repulsion | 0.066288872935 |
| dispersion | −0.000454749608 |
| halogen | 0 |
| **Total** | **−4.274232224875** |

12 AOs (C 2s2p + 4×H 1s2s), 8 electrons, closed shell, 300 K electronic
temperature (integer occupation on this gap). 1-thread wall **0.02 s**.

### Gate

- Assert `|E_ATV − (−116.30778398)| ≤ 0.02` eV.
- The zero-temperature methane pin from xtb 6.8.0 is −116.30778402676677 eV.
  The corrected cubic sign and full molecular dispersion remove the earlier
  10.2 meV discrepancy. The 6.7.1 comparison remains a separate gate.

### Perf (optional, not ctest)

xtb 6.7.1, `OMP_NUM_THREADS=1`: **0.02 s** wall (transcript). ATV 1-thread
Release binary: **0.01 s**. \(T_{\mathrm{atv}}/T_{\mathrm{xtb}} = 0.5 \le 10\).


## Reference — off-eq water GFN1-xTB analytic forces vs xtb

```text
oracle: xtb
oracle_version: 6.7.1
```

### Method

GFN1-xTB nuclear gradient of the Grimme 2017 SCC energy

\[
E = \mathrm{Tr}(P H_0) + \tfrac12 q\,\gamma\,q + \tfrac13 \Gamma q^3
    + E_{\mathrm{rep}} + E_{\mathrm{D3}}
\]

already shipped by `reg_gfn1-xtb-organic`. Forces are the **closed-form**
\(\mathbf{F}=-\nabla E\) (Hellmann–Feynman + Pulay + CN/shell-poly chains +
\(\partial\gamma/\partial R\) + pair repulsion + D3(BJ)).

Reference: Grimme, Bannwarth, Shushkov, *J. Chem. Theory Comput.* **13**, 1989
(2017), DOI 10.1021/acs.jctc.7b00118. **Not** DFTB+; **not** OpenMOPAC;
**not** GFN0/GFN2.

### Offline oracle run

Binary: xtb 6.7.1 (`xtb/6.7.1-gcc-2025b-eb` on the pin host). Command:

```text
XTBPATH=.../share/xtb OMP_NUM_THREADS=1 \
  xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --acc 0.01 --grad
```

Twin: `tools/tb_oracle/inputs/xtb/h2o_gfn1_offeq_grad/`
(`mol.xyz` + `xtb.out.txt` + `gradient.txt`). Nothing is executed at ctest
time. xtb prints \(\nabla E\) [Eh/a0]; ATV stores \(F=-\nabla E\) [eV/Å]
with CODATA \(a_0\) via `units::kHartreePerBohrInEvPerAngstrom`.

| Quantity | Value | Unit |
| -------- | ----- | ---- |
| Total energy | **−5.768641651774** | Eh |
| \(\|\nabla E\|\) | 0.004979646520 | Eh/a0 |
| Wall (xtb, 1 thread) | 0.004 | s |

#### xtb \(\nabla E\) [Eh/a0] (`gradient` file)

| Atom | \(\partial E/\partial x\) | \(\partial E/\partial y\) | \(\partial E/\partial z\) |
| ---- | ------------------------- | ------------------------- | ------------------------- |
| O | −3.4089559688772e−3 | −1.1077217607051e−3 | ~0 |
| H1 | +6.9083433839239e−4 | −7.6331225483940e−4 | ~0 |
| H2 | +2.7181216304849e−3 | +1.8710340155445e−3 | ~0 |

### Geometry

Gas-phase water, charge 0, singlet, **off equilibrium** so \(|F|\neq 0\).
Cubic box 20 Å (isolation only).

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| O    | 0.00  | 0.00  | 0.00  |
| H    | 0.96  | 0.00  | 0.00  |
| H    | −0.24 | 0.93  | 0.00  |

### Pins

| Quantity | Value | Unit | Tol |
| -------- | ----- | ---- | --- |
| \(E\) | **−5.768641651774** | Eh | \(5\times10^{-3}\) eV |
| \(F_{O,x}\) | **+0.175295563850** | eV/Å | \(5\times10^{-3}\) |
| \(F_{H2,y}\) | **−0.096212437395** | eV/Å | \(5\times10^{-3}\) |

\(F = -\nabla E \times\) `units::kHartreePerBohrInEvPerAngstrom`.

The two 6.7.1 component gates are retained. Compare every component against
the 6.8.0 pins below. The versions disagree on the oxygen y derivative.

### Perf

xtb wall **0.004 s** (1 thread). ATV wall **0.64 ms** →
\(T_{\mathrm{atv}}/T_{\mathrm{xtb}}\approx 0.16\le 10\). Analytic path is one
SCC + one gradient (replaces 18 energy solves).

## Native xtb 6.8.0 thermal pins

The earlier 6.7.1 sections above are historical. Retain their gates on methane
energy (0.020 eV), water energy (0.005 eV) and the two selected water forces
(0.005 eV/Å). The full water gradient differs between oracle versions.
For example, the archived 6.7.1 oxygen y derivative is −0.0011077217607051
Eh/Bohr. The 6.8.0 CLI at 300 K gives −0.0049719742959864 Eh/Bohr.
This difference alone accounts for about 0.20 eV/Å. Do not infer its cause
from a finite difference of the engine.

`thermal-pins.jsonl` records the native xtb 6.8.0 (103e542) C API 20000
results in input order, including all spin-summed occupations, eigenvalues,
atomic charges (positive for electron loss), free energies and Cartesian gradients. Source decks
are in `tools/tb_oracle/inputs/xtb/gfn1_fermi`. With the matching executable
on PATH and its data available to xtb, run from the repository root

```sh
python tools/tb_oracle/pin_gfn1_fermi.py --library "$XTB_LIB/libxtb.so.6.8.0" \
  --inputs tools/tb_oracle/inputs/xtb/gfn1_fermi \
  --temperatures-k 0 300 10000 20000 --charge 0 --uhf 0 \
  --accuracy 0.0001 --max-iter 500 \
  --output regressions/semiempirical/gfn1-xtb/thermal-pins.jsonl
```

Pass the absolute shared library filename to `--library`. For a CLI cross-check
copy one deck to mol.xyz in an empty directory and run
`xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --etemp 10000 --acc 0.0001 --grad --norestart --iterations 500`.
The printed SCF and wavefunction thresholds are 1e-10 Eh and 2e-9 e.
Requested zero is clamped to 1e-6 K by the API, within integer filling.
Stretched H2 at 10000 K gives −0.897315183412981 Eh with the lowest two
occupations 1.3477966137448116 and 0.6520776755292621 e.

### Calculation and comparison

The references are xtb v6.8.0 `src/scc_core.f90` (scc, fermismear, dmat,
electro), `src/scf_module.F90` (scf), `src/xtb/thirdorder.f90` and
`src/xtb/gfn1.f90` (initHamiltonian, initCoulomb, initDispersion).
Use electron excess rather than positive charge internally, so both the
cubic energy and its potential use the negated atomic Γ. Use the complete
molecular D3(BJ) reference set for C and N as well as H and O.

Factor the overlap once per geometry. On CPU use S = LLᵀ and solve
(L⁻¹HL⁻ᵀ)U = Uε. Recover C = L⁻ᵀU only through the last orbital of
nonzero occupation, including the fractional tail. This gives HC = SCε
and CᵀSC = I while avoiding full dense products with S⁻¹ᐟ².
For N basis functions and K populated columns, measure the lower bandwidth
b of L once per geometry. In LᵀC = U each row depends on at most the next
b rows. Back substitution in panels of p rows therefore costs O(NK(b + p))
with a dense solve inside each panel. Only exact zeros are skipped. Dense
factors use one triangular solve.
CPU charge mixing retains up to min(16, max(6, floor(√M))) residuals
for M shells. This gives the normalized Pulay solve more charge modes
before dropping old vectors, with O(M depth²) Gram work bounded by
O(M²). Singular histories still shrink and the stopping test is unchanged.
The long-range Coulomb term depends on the net charge of each atom.
For each shell residual r, let m be the mean residual on its atom.
Both backends give Pulay the residual r + (1 − β)(r − m). The resulting
linear relaxation is β on net charge and 1 − (1 − β)² on neutral shell
redistribution, equivalent to two damping steps towards a fixed target.
Both factors are positive and at most one. This O(M) preconditioner
preserves the fixed point and leaves the stopping test and accepted
populations on the original, unscaled map. The device reads the paired
shell in the existing residual kernel before forming the Gram row.

CUDA uses symmetric orthogonalization.
At each SCC iteration solve for the chemical potential with unit orbital
weights and spin degeneracy two, refining the count by safeguarded Newton
steps. For T > 0.1 K use f = 1/(1 + exp((ε − μ)/kT)), n = 2f.
At lower T fill pairs in ascending energy order. Form P = C diag(n) Cᵀ,
and, only for forces, W = C diag(nε) Cᵀ from the accepted solution.
On CPU, scale each active column of C by √n and use a symmetric rank-k
update for P, mirroring the lower triangle. For W use signed nε scaling
and GEMM to retain negative energies. Both cost O(N² times active orbitals).
For a Gaussian primitive pair with reduced exponent μ = αβ/(α + β),
skip the overlap and its derivative when μ maxᵢ Δxᵢ² > 746. The common
one-dimensional exponential then rounds to zero in binary64. This leaves
the electrostatic and dispersion interactions intact. The dense eigensolve costs O(N³).
The free energy is the internal energy plus
2kT Σ [f ln f + (1 − f) ln(1 − f)]. At stationarity the variation
from changing occupations is μ dN = 0. Use −Tr(W dS) in the gradient
and convert to forces by multiplying by −27.211386245988 × 1.8897261245650618.

Link `thermal.cpp` against atomiverse with C++20 and run
`python check_thermal.py /path/to/client` in this directory. This exercises
all sixteen cases via Evaluate in metal units. The client reuses the method
after displacement and repeats each calculation without forces, using the
default constructor for the zero-temperature repeat. With `-` the checker
reads one line per pin in file order starting with GFN1, followed by free
energy (eV), flattened forces (eV/Å), occupations, charges, Tr(PS), S/kB,
internal energy (eV) and shell residual (e).

For binary entropy h, |h(f) − h(g)| ≤ h(|f − g|). The occupation gate
bounds |f − g| by 0.5 × 10⁻⁵, so the entropy bound B in units of kB is
2 times the orbital count times h(0.5 × 10⁻⁵). Use the pinned occupations
to reconstruct U with absolute bound 10⁻⁴ eV + kBT B. Independently verify
U = A + TS to 10⁻¹⁰ eV using the method diagnostics.

Absolute tolerances are 1e-4 eV for A, 1e-4 eV/Å
per force component, 1e-5 e per occupation and charge, 1e-9 e for each
electron total, and a finite shell residual in [0, 1e-11) e. At 0 K,
methane must also match the xtb 6.8.0 free energy within 2e-11 eV. Enforcing integer filling
or omitting entropy fails methane free energy at 10000 K. Using integer W
alone fails the first hydrogen x force there.

### Device filling and density units

For a fixed sorted spectrum, a cooperative grid solves for the dimensionless
chemical potential relative to the HOMO. Each Newton step reduces
Σᵢ(fᵢ − 𝟙ᵢ≤N/2) and Σᵢ fᵢ(1 − fᵢ) together, bisecting if the step
leaves the bracket. The residual is half the spin-summed count error.
With x = |ε − μ|/(kT), each orbital contributes
2[ln(1 + exp(−x)) + x/(1 + exp(x))] to S/kB. Filling costs O(N)
per iteration. Scaling every column before dense GEMM keeps all occupied
tails and costs O(N³) for each of P and W. For symmetric P and S,
one reduction per shell over corresponding columns computes
Σᵢ∈shell Σⱼ Pⱼᵢ Sⱼᵢ − n₀ in O(N²) total work. These fixed-input
units do not establish a device SCC energy or force result.

### Device SCC contractions at fixed density

The shell potential for input excess q is Vᵢ = (γq)ᵢ + Γₐ Qₐ²,
where Qₐ sums the two shell excesses of atom a in the H/C/N/O tables.
For AO indices μ and ν on shells i and j the Hamiltonian is
Hμν = H₀μν + Sμν (Vᵢ + Vⱼ)/2. Retain that potential for derivatives.
Evaluate the electronic energy with the **output** excess and density,
using Tr(PH₀) + qᵀγq/2 + Σₐ Γₐ Qₐ³/3. Report charges −Qₐ and subtract
kBT times the dimensionless entropy for the electronic free energy.
Repulsion and dispersion are separate geometry terms.

One block reduces each γ row. For energy, the same reduction includes
one AO column of P and H₀, with additional blocks for the remaining
columns. Only the first shell contributes the atomic cubic energy.
Each block atomically adds its partial energy. For N orbitals and M shells
this takes O(N² + M²) work and O(1) extra global reduction storage. Fixed-density comparisons
exercise these contractions independently of device convergence or forces.

### Device geometry and gradient at fixed electronic state

The device calculation uses the same normalized contracted s and p primitives
as the CPU path, including the projected second hydrogen s shell. For a
primitive pair with exponents α and β, let d = A − B, t = α + β and
μ = αβ/t. The Gaussian product integral is
(π/t)³ᐟ² exp(−μ d²). A p component multiplies this by −βdᵢ/t on A or
αdⱼ/t on B. For two p components the polynomial is their product plus
δᵢⱼ/(2t). Differentiate the polynomial and Gaussian together. Store the
transposed overlap derivative with opposite sign by translation invariance.
Only force requests need this derivative matrix.

As in xtb 6.8.0 `scf_module.F90` (`build_SDQH0`, `build_dSDQH0`),
form H₀ from the coordination-shifted levels, shell scale and overlap.
For each interatomic AO pair the gradient includes
2[Pμν dH₀μν + (Pμν(Vᵢ+Vⱼ)/2 − Wμν)dSμν]. The factor two accounts for
the symmetric entry. A separate reduction gives the level response
dA/dCNₐ = −Σᵢ∈ₐ kCNᵢ Σⱼ scaleᵢⱼ Σμ∈ᵢ,ν∈ⱼ Pμν Sμν.
Combine both centers' responses with the radial coordination derivative,
the shell polynomial derivative, dγ/dr = −rγ³ and repulsion. One block
per atom sums its own derivatives, avoiding atomic updates. For the bounded
H/C/N/O contractions the work and matrix storage are quadratic in AO
count, with one additional response scalar per atom.

The fixed-state comparison uses the CPU accepted P, W, V and shell excess
at each pinned geometry and temperature. Compare each gradient component
at 1e-9 relative or 1e-12 Hartree/Bohr for roundoff near zero. Both sides
exclude D3 here. This comparison isolates geometry and differentiation.
### Public device calculation

Link `thermal.cu` with the same library in a CUDA build and run
`python check_thermal.py /path/to/thermal_cuda /path/to/thermal_cpu`. The two clients share
the input, displacement, force-disabled and failed-trial checks.
Compare energy and every force component with the corresponding FP64 CPU
result to 1e-9 relative, including exact agreement when the CPU gives zero.

Four immutable element rows include the projected H 2s contraction. A device
prefix sum assigns the AO ranges. The overlap eigendecomposition gives
X = U diag(λ⁻¹ᐟ²) Uᵀ once per geometry. A conditional CUDA graph iterates
Xᵀ H X, filling, P and shell excess while the maximum residual equals or exceeds
the requested tolerance. A sticky error terminates the graph and prevents
publication. The bordered Anderson system uses the CPU shell-count bound
for the residual history and drops the oldest on a singular pivot. A larger
subspace can reduce the number of dense diagonalizations. This costs O(N³) per step and
O(N²) storage. The accepted P, input potential and eigenpairs survive
until the gradient is complete.

For molecular BJ use the same simple-dftd3 reference rows as the CPU.
For each center normalize exp(−4(CN − CNref)²) after subtracting the
largest exponent. The derivative of a weight is the weight times its
logarithmic slope minus the weighted mean slope inside the same product.
Contract the ordered pairs at half weight for energy and full weight
for the gradient on each center. The final pass adds both centers’
coordination responses. The independent cutoffs are 25 Bohr for CN and
50 Bohr for pairs. Work is quadratic in atoms with linear extra storage.
This implements the two-body observable of xtb 6.8.0
`src/disp/dftd3.f90::d3_gradient` with the GFN1 damping parameters.

### Cartesian symmetry of isolated molecules

For each combination of Cartesian sign reversals about the center of
the bounding box, require a same-species partner for every nucleus with
exact coordinates under both the operation and its inverse. At a site
fixed by the operation, a reversed gradient component equals its own
negative. Remove only roundoff there (64 FP64 epsilons in Hartree/Bohr,
the scale used by the RHF reflection projector). This preserves a resolved
symmetry-breaking electronic response. The site check costs O(atoms²).
In methane, half turns about the x and y axes fix the carbon and together
reverse all three components. In planar water the xy reflection fixes
all nuclei and reverses z. The FP64 force comparison includes these zeros.

### Resident symmetric solve

For matrices beyond the one-warp cuSOLVER Jacobi primitive, a cooperative
grid rotates disjoint pairs of columns in round-robin order. Each round
updates 2 × 2 tiles of A ← Rᵀ A R and column pairs of U ← U R. Grid
barriers separate rounds. The grid size follows the number of column
elements up to the device residency limit, with grid-stride loops beyond
it. Each sweep costs O(N³) work with O(N²) scratch. Orthogonal similarity
preserves the eigenvalues. The device compares the off-diagonal Frobenius
norm to eight FP64 epsilons times the original norm. Through order 215,
the grid keeps the rotation table in shared memory and uses a CUB radix
sort for eigenpairs. Larger two-index matrices use global scratch for
rotations and rank the diagonal with column index as a tie breaker.
For these matrices a pivot of magnitude at most τ/(2N), where τ is the
Frobenius stopping threshold, selects the identity rotation. Two identity
rotations leave their tile untouched. Skipped entries remain in the matrix
and count toward the full convergence check. If all N(N−1) off-diagonal
entries satisfy this bound, their combined norm is below τ/2.

For fixed-geometry GFN1 evaluations in mixed and single precision,
Evaluate supplies the original FP64 positions and restores them on exit.
Even the mixed pair of FP32 coordinates and corrections can lose low bits
of a host position. The retry test checks exact preservation.

At each geometry the first SCC solve starts in the symmetric inverse
square root of the overlap S. Subsequent solves use the previous orbitals
C to reduce Jacobi sweeps as the Hamiltonian stabilizes. With G = Cᵀ S C,
one Newton correction gives X = C (3I − G) / 2. The overlap error
Xᵀ S X − I is quadratic in G − I, so roundoff does not accumulate to
first order. Diagonalizing Xᵀ H X and back-transforming with X solves the
same generalized eigenproblem H C = S C ε in the full orbital space.
The correction costs three O(N³) matrix products and reuses the existing
O(N²) scratch. The Jacobi and SCC stopping criteria stay unchanged.

## Integer open shells

`spin-pins.jsonl` contains native xtb 6.8.0 (103e542) API 20000 results.
Run from the repository root with xtb on PATH and XTB_LIB set to the
absolute path of libxtb.so.6.8.0. Keep the native iteration log separate
from the JSON output.

```bash
set -eu
out=regressions/semiempirical/gfn1-xtb/spin-pins.jsonl
group=$(mktemp)
trap 'rm -f "$group"' EXIT
: > "$out"
for spec in neutral-doublet:0:1 cation-doublet:1:1 neutral-triplet:0:2; do
    IFS=: read -r deck charge uhf <<< "$spec"
    python tools/tb_oracle/pin_gfn1_fermi.py --library "$XTB_LIB" \
        --inputs "tools/tb_oracle/inputs/xtb/gfn1_spin/$deck" \
        --temperatures-k 0 --charge "$charge" --uhf "$uhf" \
        --accuracy 0.0001 --max-iter 500 --output "$group"
    cat "$group" >> "$out"
done
python regressions/semiempirical/gfn1-xtb/check_spin.py
```

Following xtb src/scf_module.F90 (scf) and src/scc_core.f90 (occu,
scc and dmat), u = multiplicity − 1 is the native unpaired count.
The first (N − u)/2 orbitals have occupation two and the next u have
occupation one. Both spins share C, so the total density is
P = C diag(f) Cᵀ and the energy-weighted density is W = C diag(f ε) Cᵀ.
One diagonalization per iteration suffices. The contractions cost
O(A² k) for A basis functions and k occupied orbitals. Fixed occupations
give zero entropy and no occupation derivative in the gradient.

NO has a degenerate singly occupied and empty π pair even off axis.
Compare spin-summed observables, never the orientation of an eigenvector.
Bent NH₂ and distorted H₂O⁺ give independent gapped doublets. Both
degenerate O₂ frontier orbitals are singly occupied. Bent CH₂ tests
promotion and H₂ has no beta electrons.

Both calculations request 0 K and allow 500 iterations. Native accuracy
0.0001 gives thresholds of 1e-10 Eh and 2e-9 e. Atomiverse requires
maximum shell residual below 1e-11 e. The replay checks energy within
1e-4 eV, every signed force (negative gradient) within 1e-4 eV/Å,
each charge and occupation within 1e-5 e and electron totals within
1e-9 e. Integer occupations and zero entropy must also match exactly.
The same command replays the thermal archive including the methane gate.

### Molecular range conventions and cluster replay

For spin and singlet calculations use xtb 6.8.0
`src/scf_module.F90::scf` at accuracy 0.0001. Screen Gaussian products
when αβR²/(α+β) exceeds 25 in both overlap and gradient. Truncate
repulsion and both coordination numbers at 25 Bohr. Keep the full
Klopman–Ohno interaction.
Following `src/disp/cutoff.f90::smooth_cutoff`, multiply the pair energy by
s = x³(10 − 15x + 6x²), with x = clamp((50 − R)/0.05, 0, 1) in Bohr.
The radial force is sF − E ds/dR. The coordination response scales by s.
This adds constant work per pair and no extra workspace.

To reproduce the 381-atom doublet, place the six atoms in
`gfn1_formamide.h` at each translation 9(i,j,k) Å for i,j,k from 0 to 3,
i varying fastest. Replace the final molecule by the neutral NH₂ doublet
deck at (27,27,27) Å. Use the pin command above with charge 0, uhf 1 and
the same 0 K limits. For the 288-atom singlet control place 48 formamides
at (12i,0,0) Å with uhf 0. Adding the same NH₂ at (576,0,0) Å gives the
291-atom doublet control. Compare all three through `GFN1.forces(frame)`
with the same vector checks as the small cases.

### CPU charge predictor and size sweep

The CPU predictor reduces early diagonalization work for weakly coupled
groups. It cuts the AO matrix at atom boundaries where every crossing
overlap has magnitude at most 0.01. It uses the partition only when no
block exceeds half the AO dimension and the LAPACK work array fits in
the density buffer.

For each block solve \(H_b C_b = S_b C_b \epsilon_b\) with LAPACK DSYGVD.
The shell shifts in \(H_b\) include all atoms. Sort the combined spectrum,
fill once for the whole molecule and scatter the occupations back to form
\(P_b=C_b\,\mathrm{diag}(f_b)C_b^T\). This costs
\(O(n^2 + \sum_b n_b^3)\) per estimate for \(n\) AOs and block sizes
\(n_b\). The predictor ends below a shell residual of 1e-9 e or after
half the iteration budget, capped at one maximum mixer history. Clear the
mixer history at the transition. Only the full Hamiltonian and overlap
can pass the original SCC test and supply the energy and gradient.
The approximation affects the starting charges for refinement.

With Atomiverse installed, xtb 6.8.0 on PATH and its matching libxtb.so
on the library path, run from the repository root.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GFORTRAN_UNBUFFERED_ALL=y \
  python benchmarks/compare/gfn1-spin/compare.py
```

The speed case is a bonded zigzag CₙH₂ₙ₊₁ doublet at 300 K. Start with
64, 128 and 256 carbons and increase by 128 until either force call
takes at least 120 seconds. Use the last size below that limit for
alternating measurements. Check the public energy call against the
force call and compare both with the xtb single point. The xtb time
includes XYZ parsing and result extraction. The two programs use
different SCC residual definitions as printed in the settings.

For separate controls the script uses the archived formamide and NH₂ coordinates at 0 K.
It adds the radical after 12, 24, 48 and 96 formamides spaced 12 Å
apart, then runs the compact doublet above. Each pair of force calls
uses the spin replay gates above. Discard the warmup pair for each size.

### Thermal open shells

Reproduce `thermal-spin-pins.jsonl` with xtb 6.8.0 (103e542) on PATH
and LIBXTB pointing to its libxtb.so.6.8.0. Run from the repository root.

```sh
for spec in 'doublet 1 0' 'triplet 2 0' 'cation 1 1'
do
    set -- $spec
    python tools/tb_oracle/pin_gfn1_fermi.py --library "$LIBXTB" \
        --inputs "tools/tb_oracle/inputs/xtb/gfn1_spin/$1" \
        --temperatures-k 0 300 10000 20000 --charge "$3" --uhf "$2" \
        --accuracy 0.0001 --max-iter 500 --output "$1.jsonl"
done
cat doublet.jsonl triplet.jsonl cation.jsonl > thermal-spin-pins.jsonl
python regressions/semiempirical/gfn1-xtb/check_spin.py
```

In xtb 6.8.0 `src/scc_core.f90::fermismear` uses
`xtb_mctc_constants::kB`. Its value in Eh/K can also be checked from
the two lowest H₂⁺ levels with nonzero occupations at 20000 K using
(ε₂ − ε₁) / [T log((1/f₂ − 1)/(1/f₁ − 1))] = 3.166808578545117e-6.
Use this width for both open-shell Fermi levels and the entropy term.
The singlet convention is unchanged. At fixed spin counts the two
chemical potential terms μσ dNσ vanish and the entropy derivative
cancels the change of occupations. Thus the same P and signed W
contractions give free-energy forces. Each additional chemical potential
iteration costs O(A) with one extra vector for the alpha occupations.
The predictor fills the sorted union of all blocks before scattering.

Require absolute errors at most 1e-7 Eh in free energy, 1e-6 Eh/Bohr
per signed force and 1e-6 e per charge. Retain the occupation, trace
and SCC gates above. The C API returns spin sums, so test the individual
entropy contributions on degenerate spectra and check U = A + TS on
the public results. A paired singlet on the triplet CH₂ deck must fail.

For intermediate Mulliken populations, let b be the largest |i−j| with
nonzero overlap Sᵢⱼ. Only those entries within the band contribute to
Σⱼ Pᵢⱼ Sⱼᵢ. For narrow bands, multiply panels of C√f against their
neighbouring rows, retaining all active columns k. This costs
O(n k (b + panel width)) per iteration. Wide bands retain dense SYRK.
The converged density is always complete because derivatives can be
nonzero even where the overlap vanishes.
