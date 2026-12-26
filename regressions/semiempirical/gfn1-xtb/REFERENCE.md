# semiempirical/gfn1-xtb

One case; every section below is run by `atv_regressions --case semiempirical/gfn1-xtb` and keeps its own oracle record.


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
- Measured ATV residual at this geometry: **10.2 meV** (0.375 mEh). The 20 meV
  floor covers remaining kernel residuals (D3 C6 interpolation vs xtb's
  internal D3, Stewart primitive screening vs xtb `intcut`, Anderson vs
  Broyden) on a ~116 eV total. Tighten once a later force slug forces the
  kernels bit-identical.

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

**Tolerance rationale.** Measured on the pin host (Release, `OMP_NUM_THREADS=1`):
\(|E_{\mathrm{ATV}}-E_{\mathrm{pin}}|=2.77\) meV,
\(|F_{O,x}-F_{\mathrm{pin}}|=1.87\times10^{-3}\) eV/Å,
\(|F_{H2,y}-F_{\mathrm{pin}}|=1.81\times10^{-3}\) eV/Å,
analytic vs energy FD \(<10^{-9}\) eV/Å at \(h=10^{-4}\) Å.

\(F_{O,y}\) / \(F_{H1,y}\) vs xtb sit at **~0.20 eV/Å** — the same GFN1 kernel
hole as the CH4 energy residual (D3 C6 interpolation, Stewart primitive
screening vs xtb `intcut`, Anderson vs Broyden). Those components still match
ATV energy FD, so they are not a gradient defect. The pin uses the
well-matching Cartesian components; the FD identity is the gradient gate.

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

Factor the overlap once per geometry with symmetric orthogonalization.
At each SCC iteration solve for the chemical potential with unit orbital
weights and spin degeneracy two, refining the count by safeguarded Newton
steps. For T > 0.1 K use f = 1/(1 + exp((ε − μ)/kT)), n = 2f.
At lower T fill pairs in ascending energy order. Form P = C diag(n) Cᵀ,
and, only for forces, W = C diag(nε) Cᵀ from the accepted solution.
Signed column scaling followed by GEMM costs O(N² times active orbitals)
and permits negative ε. The dense eigensolve costs O(N³).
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
electron total, and 1e-11 e for the shell residual. Enforcing integer filling
or omitting entropy fails methane free energy at 10000 K. Using integer W
alone fails the first hydrogen x force there.

### Device filling and density units

For a fixed sorted spectrum, one block solves for the dimensionless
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
A final reduction sums the partial energies. For N orbitals and M shells
this takes O(N² + M²) work and O(N) scratch. Fixed-density comparisons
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
A full thermal force comparison still requires device SCC and dispersion.
