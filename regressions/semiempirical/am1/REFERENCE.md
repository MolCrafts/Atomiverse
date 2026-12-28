# semiempirical/am1

One case; every section below is run by `atv_regressions --case semiempirical/am1` and keeps its own oracle record.


## Reference — AM1 water absolute energy / ΔHf vs OpenMOPAC

```text
oracle: mopac
oracle_version: MOPAC 7.00 (public domain), archived transcript
```

First **absolute OpenMOPAC pin** on the Atomiverse NDDO surface. Everything
that shipped before this gated AM1/RM1 against *itself* (analytic force vs its
own re-SCF finite difference, ΔHf inside a ±8 kcal/mol window, RM1-vs-AM1
discrimination) — nothing would have caught a systematic parameter or integral
defect that shifted the absolute energy.

### Method

AM1 (Austin Model 1), NDDO/MNDO functional form with Gaussian core-core
corrections — Dewar, Zoebisch, Healy & Stewart, *J. Am. Chem. Soc.* **107**,
3902–3909 (1985). Closed-shell RHF, `cpu::semiempirical::AM1`.

Oracle family lock: NDDO → **OpenMOPAC only**. DFTB+ is a forbidden pin source
for this row (`docs/developer/tb-method-loop.md`).

### Offline oracle run

The historical pin is a *published* MOPAC transcript, transcribed verbatim to
`tools/tb_oracle/inputs/mopac/am1-water/mopac_am1_water.out.txt` with the
reconstructed deck beside it.

Source: MOPAC 7.00 (public domain) run of `AM1 PRECISE EF T=48H` on water,
published at <https://www.cup.uni-muenchen.de/ch/compchem/energy/MOPAC_output.html>
(H. Zipse, LMU München computational-chemistry course archive, page dated
2004-11-29). The transcript prints its own parameter provenance —
`H: (AM1): M.J.S. DEWAR ET AL, J. AM. CHEM. SOC. 107 3902-3909 (1985)`, ditto
O — so the numbers and the citation are the same artifact.

### Geometry — and why *this* geometry

**A published AM1 ΔHf belongs to the AM1-optimized structure.** It cannot be
pinned at an arbitrary geometry, and the SE-only build has
`ATV_BUILD_MINIMIZER=OFF`, so the case cannot re-optimize either. The
convention chosen here is: **pin at the optimized internal coordinates printed
by the same run that printed the energy** — geometry and energy from one
self-consistent transcript, no cross-source splicing.

C2v, O at origin, H1 on +x, H2 in the xy plane (MOPAC's own frame):

| Structure | r(O–H) [Å] | ∠HOH [°] | r(H–H) [Å] | Role |
| --------- | ---------- | -------- | ---------- | ---- |
| **AM1 optimum** | 0.961267 | 103.53103 | 1.510121 | main pin |
| input | 1.000000 | 105.00000 | 1.586707 | off-stationary pin |

Cartesian coordinates of the optimum, as the case constructs them:

| Atom | x [Å] | y [Å] | z [Å] |
| ---- | ----- | ----- | ----- |
| O | 0.0000000 | 0.0000000 | 0 |
| H | 0.9612670 | 0.0000000 | 0 |
| H | −0.2249095 | 0.9345854 | 0 |

(MOPAC printed −0.2249 / 0.9346 to 4 decimals — same structure.)
Cubic 30 Å box, isolation only. Charge 0, singlet.

Two consequences make the optimized-geometry convention a **sharper** gate, not
a weaker one:

1. **Stationarity is itself testable.** MOPAC stopped at
   `RMS GRADIENT = 0.00141` kcal/mol/Å ≈ 6×10⁻⁵ eV/Å. If ATV's AM1 is the same
   functional, that structure must be a minimum of *ATV's* energy too. The case
   asserts it (max|F| ≤ 5×10⁻³ eV/Å) — a gradient-level agreement check
   independent of the energy pin, which none of the existing AM1 regressions
   make. Measured: **8.5×10⁻⁴ eV/Å**, against 1.65 eV/Å at the un-optimized
   input geometry (a 330× separation, asserted so the gate cannot go vacuous).
2. **Coordinate truncation cannot masquerade as an error.** At a minimum the
   energy is quadratic, so the ≤5×10⁻⁷ Å / ≤10⁻⁵° rounding of the printed
   coordinates perturbs E at second order. Measured curvature along r is
   ≈ 91 eV/Å²; a parabolic fit puts ATV's own minimum 3.8×10⁻⁵ Å from the pinned
   r, worth 7×10⁻⁸ eV. Six orders of magnitude below the tolerance.

The **input-geometry pin** (MOPAC `CYCLE 1 HEAT`, a non-stationary point)
removes the remaining objection that agreement might depend on the gradient
vanishing. It does not: the residual is the same size at both geometries.

### Pins

| Quantity | Geometry | MOPAC | ATV | Δ | Tol |
| -------- | -------- | ----- | --- | - | --- |
| `TOTAL ENERGY` | optimum | **−348.56254** eV | −348.56316283 | −6.2×10⁻⁴ eV | 2×10⁻³ eV |
| `FINAL HEAT OF FORMATION` | optimum | **−59.24079** kcal/mol | −59.255061 | −1.43×10⁻² | 0.05 kcal/mol |
| `NET ATOMIC CHARGE` O | optimum | **−0.3827** e | −0.38271 | −1×10⁻⁵ e | 2×10⁻⁴ e |
| `NET ATOMIC CHARGE` H | optimum | **+0.1914** e | +0.19135 | −5×10⁻⁵ e | 2×10⁻⁴ e |
| max‖F‖ (stationarity) | optimum | RMS grad 0.00141 kcal/mol/Å | 8.51×10⁻⁴ eV/Å | — | ≤ 5×10⁻³ eV/Å |
| `CYCLE 1 HEAT` | input | **−57.64871** kcal/mol | −57.664384 | −1.57×10⁻² | 0.05 kcal/mol |
| max‖F‖ (non-vacuity) | input | — | 1.65 eV/Å | — | > 0.5 eV/Å |

ATV values measured on the CPU reference host (x86_64 epyc, GCC 14.3,
OpenBLAS), **bit-identical at `OMP_NUM_THREADS=1` and `8`**.

`ΔHf = (E_tot − Σ_A EISOL_A)·23.061 + Σ_A ΔHf_atom(A)` [kcal/mol]
(<https://openmopac.net/Manual/calc_of_hof.html>), so the ΔHf pin gates the SCF
energy **and** the thermochemistry constants; pinning the total energy
separately says which of the two moved. The constants are checked directly by
`tests/cpu/semiempirical/test_am1_thermochemistry.cpp`
(`EISOL(H) = −11.396427` eV, `EISOL(O) = −316.09952` eV,
`ΔHf_atom(H) = 52.102`, `ΔHf_atom(O) = 59.559` kcal/mol) — all equal to MOPAC's
to every printed digit, which is why the ΔHf residual (1.43×10⁻²) is exactly
the energy residual times 23.061 (6.2×10⁻⁴ × 23.061 = 1.43×10⁻²) and nothing
more.

### Tolerance rationale

The residual is **6.2×10⁻⁴ eV** (0.014 kcal/mol), which is 120× the
transcript's 5-decimal print precision. That is not noise, so it was traced
rather than absorbed.

**Cause: the physical-constant convention.** ATV's NDDO integrals use CODATA-2018
(`nddo_hcore.cpp:21-22`, `nddo_two_electron.cpp:18-19`,
`nddo_overlap.cpp:17` — `a₀ = 0.529177210903` Å, 1 Ha = `27.211386245988` eV,
so e²·k = 14.3996455 eV·Å). MOPAC froze `a₀ = 0.529167` Å, 1 Ha = `27.21` eV
and `e²·k = fpc_9 = 14.399` eV·Å — a 4.5×10⁻⁵ relative difference, and one
MOPAC does not even apply self-consistently (0.529167 × 27.21 = 14.398634,
not 14.399).

Measured, not assumed: rebuilding ATV with **MOPAC's frozen constants**
substituted for CODATA moves this energy from −348.56316 to **−348.56243** eV,
i.e. the residual collapses from 6.2×10⁻⁴ to 1.1×10⁻⁴ eV and ΔHf from
−59.25506 to **−59.23816** (residual 2.6×10⁻³ kcal/mol). **82 % of the gap is
the constant convention**; the ~10⁻⁴ eV remainder is oracle-side (MOPAC's own
internally inconsistent constants, its numerically re-derived AD/AQ/AM
multipole additives, and the 0.00141 kcal/mol/Å residual gradient of the
published structure).

ATV keeps CODATA — it is the project-wide convention (`core/units.h`) and is
physically correct; MOPAC's constants are a 1980s freeze. So the tolerance must
admit the offset while staying far below any defect class this gate exists to
catch:

| | Scale | vs `2×10⁻³` eV tolerance |
| --- | ----- | --- |
| Observed residual (constant convention) | 6.2×10⁻⁴ eV | 3.2× headroom |
| Thread-count / BLAS variation | 0 (bit-identical 1 vs 8 threads) | — |
| Transcript print precision | 5×10⁻⁶ eV | 400× tighter than the tolerance |
| **Wrong NDDO parameter set** (RM1 at the same geometry) | 3.005 eV | **1500× the tolerance** |
| **Wrong parameter set**, in ΔHf (RM1: −38.80 kcal/mol) | 20.4 kcal/mol | **410× the 0.05 tolerance** |

RM1 is the sharpest available in-tree probe of the gate: it is the *same*
functional form with reparameterized values, i.e. exactly the defect class a
parameter-transcription error would produce, and it lands 1500 tolerances away.

Charge tolerance `2×10⁻⁴` e is set by the transcript, which prints charges to 4
decimals (half-ULP 5×10⁻⁵, which is precisely the observed H residual). The
stationarity tolerance `5×10⁻³` eV/Å is 6× the measured residual and 330× below
the off-optimum gradient the case also asserts — it cannot pass by accident.

**No tolerance here was widened to make a check pass.** The energy/ΔHf
tolerances were set from the constant-convention offset *after* it was measured
and explained; the charge and stationarity tolerances were set from the
transcript's own precision.

### Perf

No fair wall comparison is claimed for this historical transcript. The archived
MOPAC run reports `COMPUTATION TIME = .000 SECONDS` on 2003 hardware — both are
below the resolution of a meaningful comparison for a 3-atom molecule.

### Gaps

- **`ELECTRONIC ENERGY` / `CORE-CORE REPULSION` are not pinned separately**
  (−493.26959 / +144.70704 eV in the transcript). `AM1Result` exposes only the
  total; the decomposition is reachable only through `AM1::state()`, which
  returns the internal `NDDOScfState`
  (`include/atomiverse/cpu/semiempirical/am1_solver.h:9,60` includes and
  re-exports `internal/nddo_solver.h`). docs/developer/project-contract.md lists that internal-type leak
  as scheduled-for-deletion debt, so this case does **not** consume it. Pinning
  the decomposition — which would localize a defect to the one- vs two-electron
  side — needs a public accessor on `AM1Result` first.
- **Koopmans IP not pinned** (12.46417 eV) — `AM1Result` exposes no orbital
  energies. Same fix, same row.
- **Dipole not pinned** (1.860 D total, point-charge 1.094 + hybrid 0.767) —
  no AM1 dipole on the public surface.
- **Constant convention.** ATV is CODATA, MOPAC 7.00 is frozen 1980s constants;
  this floor applies to the historical transcript, not modern OpenMOPAC.
  The independently executed 23.2.5 fixtures below use matching modern constants.
- **Geometry taken from the transcript, not re-optimized.** `ATV_BUILD_MINIMIZER`
  is OFF in the SE-only build, so the case cannot verify ATV's *own* AM1
  optimum coincides with MOPAC's beyond the stationarity + curvature argument
  above.


## Reference — AM1 water force

### Method

AM1 (Austin Model 1), Dewar et al., *J. Am. Chem. Soc.* **107**, 3902 (1985).

### What is checked

1. **Public API path:** `cpu::Evaluate` + nested `cpu::semiempirical::AM1`
   (the evaluate phase requests forces) writes a negative bound total energy [eV] and non-zero
   nuclear forces [eV/Å] on a slightly distorted water geometry; net force ≈ 0.
   The net-force gate is a plumbing check, not a physics one: the solver accumulates
   equal-and-opposite pair contributions (translational invariance), so a
   non-zero net would mean accumulation or write-back lost a component.
2. **Heat of formation:** MOPAC-style
   `ΔHf = (E_tot − Σ eisol)·23.060547830619029 + Σ E_atom` [kcal/mol] near the AM1 water
   regime (~−59 kcal/mol; expt. −57.8). See openmopac calc_of_hof.
3. **SCF gradient identity:** the published forces — analytic pair-integral
   derivatives contracted with the converged density — match a
   *re-converged* central finite difference of the total energy
   (step `5×10⁻⁴` Å) to `5×10⁻³` eV/Å. That agreement is the point: at SCF
   convergence the density-response term of `dE/dR` vanishes, and NDDO's
   orthonormal (zero-differential-overlap) basis contributes no
   basis-derivative "Pulay" term, so the fixed-density derivative is the whole
   gradient. Re-solving the SCF at each displaced geometry is the independent
   check of that claim.

This is a force/self-consistency gate, not a thermochemistry pin of ΔHf.

### Geometry

O at origin; H at (1.05, 0, 0) and (−0.26, 1.0, 0) Å (intentionally off
equilibrium so residual forces are measurable).


## nddo-sharp-discriminator — RM1 CO₂ / CO vs OpenMOPAC PARAM survey

```text
oracle: mopac
oracle_version: OpenMOPAC PARAM survey tables (github.com/openmopac/param @ 9859905,
                Apache-2.0); cross-checked against openmopac.net PM7/PM6-D3H4
                accuracy table (RM1 error column, 2021-03-11 dump)
family_oracle: mopac
```

NDDO family lock: **OpenMOPAC only**. No DFTB+ number appears in this case.
CTest never executes an oracle binary; live outputs are archived offline below.

### Why this case exists

`reg_rm1-water-mopac-energy` pins RM1 ΔHf(H₂O) = −57.86 kcal/mol against
experiment −57.80 (0.06 kcal/mol). That gate can pass if the code merely
reproduces *thermochemistry of water*, not RM1. Carbon dioxide and carbon
monoxide are the survey rows where RM1 is **12.5 kcal/mol** from experiment.

### Method

**RM1** — G. B. Rocha, R. O. Freire, A. M. Simas and J. J. P. Stewart,
*J. Comput. Chem.* **27**, 1101–1111 (2006). Same public shape as the water
pin: `cpu::semiempirical::RM1`, members, `run(frame)`.

A MOPAC ΔHf belongs to the **method's own** stationary geometry (OpenMOPAC
`data/README.md`). This case relaxes the unique C–O distance on the RM1
surface (linear CO₂ / diatomic CO) with a 1-D pattern search over `RM1::run`.

### Pin

OpenMOPAC PARAM survey `Analysis/Survey organic/RM1.heats` @ `9859905`:

```text
 Formula        Molecule                              Heat of Formation   Diff. Ref.
                                                       Exp.     Calc.
 CO            Carbon monoxide                       -26.42    -13.87    12.55     5
 CO2           Carbon dioxide                        -94.05    -81.55    12.50     5
```

`RM1.geos` (experimental column first, RM1-calculated second):

```text
 CO            Carbon monoxide     C-O    1.128   1.138
 CO2           Carbon dioxide      C-O    1.162   1.173
```

| Quantity | Published RM1 | Source | Tol |
| -------- | ------------- | ------ | --- |
| ΔHf(CO₂, relaxed) | **−81.55** kcal/mol | `RM1.heats` L829 | ±0.05 kcal/mol |
| r(C–O) CO₂ | **1.173** Å | `RM1.geos` L225 | ±0.005 Å |
| ΔHf(CO, relaxed) | **−13.87** kcal/mol | `RM1.heats` L548 | ±0.05 kcal/mol |
| r(C–O) CO | **1.138** Å | `RM1.geos` L167 | ±0.005 Å |

**Discriminator (binding):** `|ΔHf_RM1(CO₂) − (−94.05)| > 10 kcal/mol`. If a
future RM1 table accidentally tracked experiment, this case must fail — the
point is to pin the *method*, not JANAF.

Cross-check (errors, not the pin): openmopac.net accuracy table, CO₂ row,
RM1 error = +12.50 kcal/mol on ΔHf_exp = −94.05 → calc = −81.55.

### Twin

`tools/tb_oracle/inputs/mopac/rm1-co2/` — reconstructed `RM1` decks at the
experimental start geometry. The pin numbers are the PARAM survey, not a
transcript of those decks on this host.

### Tolerance rationale

PARAM survey prints two decimals (0.01 kcal/mol). The NDDO constant-convention
floor vs a live MOPAC run is ~0.02 kcal/mol (see `am1-water-mopac-energy`).
This case pins a *published survey table*, not a MOPAC 7.00 energy in eV, so
±0.05 kcal/mol is the gate (five times the print precision, twice the
convention floor). Geometry: survey prints 0.001 Å; ±0.005 Å covers the 1-D
search termination.

### Gaps

No fair ATV↔MOPAC timing comparison is recorded for the survey geometries.
Independent full-force pins are described below.


## se-analytic-hessian

**oracle:** literature (structural)
**oracle_version:** n/a — FD Hessian identity + linear H₂ mode count

### Method

`cpu::vib::Hessian` + `cpu::semiempirical::DFTB2` (MioSketch, forces on) on H₂
at 0.74 Å. Unblocks SE-loop VIB policy for electronic SE force sources.

### Gates

- Hessian 6×6, finite, symmetric to 1e-8 eV/Å²
- Linear rotor → 1 vibrational mode, ω > 100 cm⁻¹, n_imaginary = 0

### Gaps

Absolute cm⁻¹ not compared to DFTB+/experiment (foothold is API + structural).


## Executed OpenMOPAC 23.2.5 — AM1/RM1 energy, charges and full forces

The existing `am1-water-mopac-energy` section also checks six neutral,
closed-shell fixtures: distorted water, tilted CO and nonplanar ammonia with
both AM1 and RM1. These are actual runs of the unmodified official release,
with modern constants (no `OLDCON`). Source commit, binary hashes, input decks,
raw AUX/output and extraction instructions are in
[`live-23.2.5`](../../../tools/tb_oracle/inputs/mopac/live-23.2.5/README.md).
No oracle executable is required by the regression.

| Quantity | Absolute tolerance | Basis |
| --- | ---: | --- |
| Total energy | 1e-6 eV | DISP kcal/mol print rounding ≤2.17e-7 eV |
| Heat of formation | 1e-6 kcal/mol | High-precision AUX, separately checked |
| Atomic charge | 1e-7 e | Tight SCF and high-precision AUX population output |
| Every Cartesian force | 1e-5 eV/Å | Independent oracle gradient qualification |

The shared [Python regression](../python_nddo_checks.py) also checks the
first converged iteration for these six cases and the six [MNDO and PM3
pins](../../../tools/tb_oracle/inputs/mopac/mndo-pm3-23.2.5/pins.json).
Run each of `am1/python_nddo.py`, `mndo/python_nddo.py` and `pm3/python_nddo.py`
with `--device cpu` or `--device both` from `regressions/semiempirical`.

For each method and geometry, a cold solve with a 1000-step cap gives
the first count k where both max|ΔP| ≤ 1e-10 and |ΔE| ≤ 1e-12 eV.
The initial energy change is infinite. Fresh solves at k−1 must exhaust
the budget without accepting a density, while k and k+1 must return at k
and satisfy the same physical pins. A one-step retry after success must
also fail and retain the accepted density. Each backend supplies its own k
because SCF acceleration changes the trajectory. OpenMOPAC supplies the
physical observables only.

Link [nddo_first_stop.cpp](../nddo_first_stop.cpp) against the same
`atomiverse` target as the regression under test (compile as CUDA for a
CUDA build). Run the executable without arguments. Its Check observer
records the density residual and recomputes the absolute energy change
from consecutive energies, including infinity on the first step. It checks
that the first qualifying record, trace length and reported count agree.
CUDA delivers passive Check records asynchronously after the solve. A first-check
device guard must suppress further physical iterations and publication in standalone
and nested calls. The device admits the response and pair forces only for
a converged verdict. Nested results become visible at parent retrieval.

The CUDA client also mounts each method in Evaluate. With loose physical
thresholds the second iteration qualifies. A stop guard must reject the
first iteration without committing a density, and a fifth-iteration
requirement must delay success to iteration five. Both host-only variants
must be rejected at setup before committing a density.
The device policy receives its index by value,
so this case submits one graph iteration at a time, with at most two
submissions outstanding. Ordered votes disable the graph entry and any
further votes after the first terminal decision. Without extra criteria
the graph loops internally until the SCF criterion or budget stops it.

The CUDA graph solves the lower triangle of F in FP64 with
`cusolverDnXsyevBatched`, forms P′ = 2 Cocc Coccᵀ, reduces
max|P′−P| over all entries and copies P′ back to the fixed input address.
It then builds F(P′) and evaluates E = ½ Tr[P′(H + F(P′))] + Enuc.
This is the same restricted occupied-space projector and energy as the CPU
method. For n orbitals the dense solve and product cost O(n³) per iteration,
with O(n²) matrix storage. A device decision rejects failed or nonfinite
iterations before testing convergence and then exhaustion. Accepted and
pending densities remain outside the captured buffers.

CUDA 13.0 synchronizes inside the batched solve above order 512, which
invalidates stream capture. For larger Fock matrices, a nested device loop
uses block Jacobi diagonalization. Each round pairs disjoint block columns
in a round-robin schedule. Hold one block fixed and number the other
blocks modulo their odd count m. Round r visits the anti-diagonal
i + j = r (mod m), pairing the fixed block with the unique center
2i = r (mod m). Each pair therefore appears exactly once per sweep.
Advancing the sum by one visits consecutive anti-diagonals, changing
how rotations propagate between blocks without changing the stopping
test or cost per sweep. cuSOLVER DsyevjBatched diagonalizes
the 32 × 32 principal submatrices directly by Jacobi rotations, avoiding
tridiagonal reduction and secular equation solves for each small pivot.
Sorting sends the lower 16 levels to the lower numbered block. For the resulting block rotation Q, update A ← Qᵀ A Q and
V ← V Q. Start with V = I on a new workspace or after a failed solve.
Otherwise use the preceding polar-corrected eigenvectors as V. Form
A = Vᵀ F V in the pairing scratch space with two O(n³) products. This
orthogonal change of basis preserves the spectrum and starts closer to
diagonal when F changes little. Each sweep still visits every pair.
The graph rejects failed pivots and failure to reduce the maximum
off-diagonal entry to 1e-15 eV in 32 sweeps. Sort the diagonal and gather
the matching eigenvectors, discarding padding above the spectrum. One
polar step V ← V (3I − Vᵀ V) / 2 removes first-order orthogonality error.
This yields the same occupied-space projector with O(n³) work per sweep
and O(n²) workspace.

For a nearly diagonal A, use the occupied-space idea of
`NDDODiagonalizer::pseudo_diagonalize_packed`. Require each off-diagonal
row sum ≤ 1e-4 eV and each diagonal at least 0.5 eV on its assigned
side of the frontier midpoint. The Gershgorin intervals then separate
the occupied and virtual clusters. Start T_ai = A_ai / (A_ii − A_aa).
For Y = A [I; T], twice add (Y_v − T Y_o)_ai / (A_ii − A_aa) to T_ai.
Accept only if the recomputed maximum absolute residual is ≤ 1e-15 eV.
The columns [I; T] then span the lower invariant subspace. Apply the
rotation [I, −Tᵀ; T, I] followed by the same polar step (orthogonality
error fourth order in T). The force response uses the diagonal estimates
as preconditioners. These O(n³) products reuse the pairing buffers.
On rejection the device runs full Jacobi on the untouched A and V.

For the block Jacobi path, use six-vector Pulay extrapolation as in
`NDDOSolver::extrapolate_fock_`. Form the residual R = FP − (FP)ᵀ for
each physical projector and minimize ‖Σ cᵢ Rᵢ‖² subject to Σ cᵢ = 1.
Only the next diagonalization uses Σ cᵢ Fᵢ. The energy and stopping
criteria still use the physical density and F(P). Eliminating the newest
weight c₀ gives a system of at most five equations with Gram matrix
of Rᵢ − R₀ and right side ⟨R₀ − Rᵢ, R₀⟩. A device Cholesky solve
selects the newest matrix alone for dependent differences. History
starts afresh on each call and costs 12 n² doubles. Forming FP costs
O(n³), and the fixed-depth history update and Gram products cost O(n²).

For incomplete pivots the padding diagonal is 2 ‖F‖∞ + 1 eV, above
every eigenvalue by the row sum bound. A fixed 1e10 eV padding lost
7.37e-7 eV in the lowest eigenvalue of the 513-row second-difference
matrix. Replay the graph on that matrix and on order 768 with diagonal
2 and adjacent entries −1. For j = 1,…,n compare the sorted spectrum to
2 − 2 cos(jπ/(n+1)) within 1e-11, each unit vector residual divided by
4 below 1e-11 and max|VᵀV − I| below 1e-12. A nonfinite diagonal must
set the device error on replay. Replay with zero coupling also checks a
fully degenerate spectrum without assuming a unique eigenbasis.

From the repository root, run
`python -m regressions.semiempirical.nddo_large` with a CUDA-enabled Python
build. It uses `make_frame(128)` and `CONTROLS` from the NDDO forces benchmark
and calls each method’s `run(frame)` and `forces(frame)` on fresh instances.
The 384 atoms give 768 orbitals. Check convergence and the reported iteration count
for all eight calls. Compare each energy and all 1152 force components per
method against the CPU call at 1e-9 relative with no absolute allowance.

Before Pulay extrapolation, for the 384-atom force replay the CPU iteration counts in method order
AM1/RM1/MNDO/PM3 were 19/18/17/17. CUDA took 32/34/29/35.
Maximum componentwise relative errors were 1.11e-10, 5.66e-10,
3.26e-10 and 1.29e-10 respectively (rounded up). These are observations,
not iteration targets. Parallel reductions can change the first qualifying
energy difference between runs.

On the twelve fixtures, the CUDA cold counts for NH₃, CO and water were
37/28/28 (AM1), 38/27/31 (RM1), 36/26/27 (MNDO) and 41/25/29 (PM3).
The Python comparison uses the absolute CPU twin limits from
`nddo_mopac_cuda.cuh` of 1e-8 eV for energy, 1e-6 kcal/mol for heat of
formation, 1e-8 e for each charge and 1e-7 eV/Å per force component.
The first-stop replay requires 1e-9 relative agreement with CPU on energy
and every force component, including exact zeros, at density threshold
1e-10 and energy threshold 1e-12 eV. A separate cold replay repeats all
checks with density threshold 1e-14. Before the force correction, water
and ammonia missed the first force gate for all four methods. The largest
relative error was about 8.04e-7 for PM3 ammonia.

Energy is stationary at the solution, but the gradient has a linear
dependence on orbital error. For the force contraction only, cancel the
occupied-virtual residual with the first-order rotation
κ_ai = −(Cᵥᵀ F(P) Cₒ)_ai / (ε_a − ε_i). CPU uses the existing
`NDDODiagonalizer::pseudo_diagonalize_packed` and reorthonormalizes after
each update. CUDA holds the last eigensystem fixed and iterates
P ← 2 D Dᵀ with D = Cₒ + Cᵥ κ in a separate conditional graph. The
omitted normalization is second order in κ. Each rotation costs O(n³)
work and O(n²) storage. Neither path changes the SCF verdict or history.
Use the correction only for gaps ≥ 0.5 eV and a nonincreasing maximum
density update, initially ≤ 1e-5, reaching ≤ 1e-14 within 24 rotations.
Otherwise retain the SCF projector. The pair derivatives are unchanged.

The response Fock build combines nuclear attraction with two-center
Coulomb repulsion before accumulating distant pairs. For the s/p model
the attraction from atom B is −Z_B (ij|ss_B), so contract J[P − Z] with
Z on each atomic s diagonal. Keep exchange at P/2 and the on-site
Coulomb term at P. CPU restores the on-site J[Z] once in its core matrix.
CUDA contracts the two-center terms into zeroed atomic blocks before
adding the on-site terms. This avoids cancellation between large sums
without changing the SCF Fock matrix or the asymptotic cost.

The force kernel queues its result without waiting. Publication checks the
device error before writing any charge, energy or force. Mounted solvers add their iteration counts to the active profiling
site on the device. The parent retrieves the final status and last solve’s
iteration count at its retrieval boundary.

These isolated molecular methods do not provide system stress.

MOPAC's printed gradient is a fixed-density pair finite difference, not an
analytic derivative. Its error was qualified using 324 independently
re-converged MOPAC single points and two Richardson refinements: maximum
refinement difference 2.28e-9 eV/Å, native-gradient discrepancy 7.85e-7 eV/Å.
No ATV value was used to set this error budget. AUX gradients are converted
with `F = -gradient / 23.060547830619029`.

Observed CPU maxima over these six fixtures: energy 2.10e-7 eV, charge
1.25e-8 e, force 7.86e-7 eV/Å. This establishes CHNO full-force evidence for
these molecular fixtures; broader element, spin and periodic coverage is not
implied. Independently executed CUDA coverage follows below.

The same `am1-water-mopac-energy` section now runs with `--device=both`.
CUDA grades energy, heat of formation, charges and every Cartesian analytic
force against these six external fixtures using the same external tolerances.
Direct CPU/CUDA differences must additionally stay below 1e-8 eV, 1e-8 e and
1e-7 eV/Å. Both use density residual 1e-10 and energy change 1e-12 eV, with
both required for convergence. The CUDA path covers FP64 neutral closed-shell
CHNO molecules without a cell.

The CUDA section checks standalone `forces()` overwrites energy, charges and
forces; energy-only mutable/const `run()` clears the method's force result and
preserves the Frame's existing force columns. Full force vectors rotate with
the geometry while translation leaves energy and charges unchanged. Default
Evaluate directly mounts AM1/RM1 and adds the method's energy/forces to an
independent contribution already present. Molecular methods do not declare
stress support; the common nested adapter applies capability vetoes rather
than requesting unavailable stress from default Evaluate.

Coordinate/identity edits, budgets, build and force-solve failures, same-parent
retry and component lifecycle remain covered. Initial/trial solves are checked
both before a first accepted guess and after an accepted guess exists. Three
subsequent normal geometry steps must match an unprobed method's iteration
count, energy and full force vector; an injected failure also leaves the
accepted guess intact. The six-fixture public-force, CPU comparison and
Evaluate checks pass on GH200 in the SE-only build. Compute-sanitizer memcheck
reports zero errors for the complete section and NDDO primitive tests;
two-center primitive racecheck reports zero hazards. Full-solve
transfer/allocation profiling remains separate acceptance work.

A closing lifecycle check injects a component destruction error after that
component has released its state. Both methods must then recover using the
same object for standalone `forces()` and a new Evaluate parent, retaining
external energy, charge and full-force agreement. Cleanup must not destroy
the freed component twice. A standalone `shutdown()` must propagate the
original destruction exception after cleanup and permit same-object `forces()`
recovery. Leaving a standalone method's scope must finish cleanup without
propagating the user's destruction exception or terminating the process.
These exception-path checks pass on GH200 together with the external numerical
checks, including complete-section memcheck with zero errors. The section
runs within its 60-second budget; cleanup recovery uses the same numerical
tolerances as normal evaluation.

When `ATV_HAS_MD` is enabled, the same section additionally runs AM1 and RM1
water with physical atomic masses and deterministic initial velocities. It
compares `MD::run(frame, 0)` energy, charges and forces with standalone
`forces()`, then compares a CUDA 2+2 step continuation with one four-step run
and CPU Velocity Verlet at the same 0.01 fs timestep. Bounds are 1e-10 Å for
coordinates, 1e-10 Å/fs for velocities, 1e-8 eV for energy, 1e-8 e for charges
and 1e-7 eV/Å for forces. This is a short composition check, not a long NVE
conservation or chaotic-trajectory claim.

When `ATV_HAS_MINIMIZER` is enabled, native CUDA Minimize mounts each method
directly. Zero iterations must prepare the same energy/charges/forces as
standalone `forces()` without committing an initial electronic guess. Three
small steepest-descent steps (`alpha=0.01`) must lower energy; the final energy
and full force vector must match standalone evaluation at that final geometry
to 1e-8 eV and 1e-7 eV/Å. This does not claim geometry convergence. Each
conditional leg prints PASS when executed or SKIP with its disabled module.
Both AM1 and RM1 pass these MD and Minimize checks in the combined GH200 build,
including initial forces, CUDA chunk equivalence, the four-step CPU comparison,
energy decrease and standalone reevaluation of the minimizer's final geometry.
The complete external-plus-composition section stays within its 60-second
budget. This acceptance is limited to the short trajectories and three descent
steps specified above; long-time NVE drift, timestep convergence and completed
geometry optimization remain separate checks.

The CPU force section also exercises direct/nested publication, accumulation,
changed controls, failed solves and retry. CPU AM1/RM1 initial-force and trial
solves leave the accepted electronic guess unchanged: six subsequent normal
steps match an unprobed method in iteration count, energy and full forces.
QM/MM parent-context and accepted-history checks are exercised in the existing
`multiscale/oniom` case. CUDA Evaluate trial-history checks are described above;
optimizer trial acceptance beyond these short composition legs remains
separate integration work.


## Fixed-duration NVE and time-step refinement

`nddo-nve` starts from the same executed OpenMOPAC distorted-water geometry
(O at the origin, H at `(0.96,0,0)` and `(-0.24,0.93,0.1)` Å). The initial
potential energy is checked against that method's external pin at `1e-6 eV`.
Masses are O=16 and H=1 amu, matching the earlier composition fixture.
H velocities are `(0.01,0.002,0)` and `(-0.003,0.008,0.001)` Å/fs; the O velocity
balances their total momentum. No random initialization, thermostat, periodic
cell or momentum-removal operation is used.

Both trajectories last **10 fs**: Velocity Verlet steps `0.1 fs` and `0.05 fs`
(100 and 200 steps). Both use neutral closed shells, FP64, a 400-iteration SCF
budget, density residual `1e-10` and energy residual `1e-12 eV`. `run(frame,0)`
prepares the initial forces and energy before the first half kick. Samples are
at identical physical times every `0.5 fs`, including zero; a failed SCF or
incomplete step budget fails the trajectory.

The conserved quantity is potential `kEnergy` plus `kKinetic`, in eV.
At every sample kinetic energy must also match an independent host calculation
`0.5 * 103.6427 * sum(m*v²)` to `1e-12 eV`. The acceptance limits were fixed
before trajectory runs: each trajectory's **maximum sampled** absolute energy
deviation must be at most `1e-3 eV` per molecule (a 1 meV absolute accuracy
budget), and halving the time step must reduce it to at most `0.4` of the coarse
value. Velocity Verlet's leading error is quadratic in the step size (ideal
ratio `0.25`); the larger ceiling admits higher-order corrections, without a
post hoc fitted noise floor. No normalization by the much larger total binding
energy is used. RMS and signed endpoint deviations are printed as diagnostics.

This tests a short trajectory spanning roughly a water stretching period;
it is neither a long-time stability claim nor a trajectory golden generated by
Atomiverse. The external initial Hamiltonian/force evidence remains separate.
The maximum refers to the specified sampled times, not every step or the
continuous trajectory. When both backends run, matching-time energy and short
final-trajectory comparisons supplement each backend's independent conservation
and refinement checks; they do not require long chaotic trajectories to coincide.

CPU/CUDA matching-time total and kinetic energy tolerances are `1e-6 eV`.
At 10 fs the short-trajectory comparison uses `1e-8 Å` positions,
`1e-9 Å/fs` velocities, `1e-7 e` charges, `1e-5 eV/Å` forces and `1e-6 eV`
potential energy. These supplement each backend's conservation test and the
existing external full-force fixtures. Exactly constant sampled energy is
rejected for this excited fixture, rather than presented as a zero refinement
ratio. Drivers are destroyed before moving or destroying their bound Frames.

## Unrestricted AM1 radicals (external)

OpenMOPAC 23.2.5, source 052691223d19935a89f0fe18cd12301bd83e4201.
See [decks and raw output](../../../tools/tb_oracle/inputs/mopac/uhf-23.2.5/).
DISP TOTAL ENERGY in kcal/mol gives CH₂ triplet (4α,2β) −3505.37106,
CH₃ doublet (4α,3β) −3871.38750 and NH₂ doublet (4α,3β) −5371.79070.
AUX supplies HEAT_OF_FORMATION, ATOM_CHARGES, GRADIENTS and both density
matrices. Divide the energy and negated gradients by 23.060547830619029.

Fixed absolute limits including zeros are 1e-6 eV total, 1e-6 kcal/mol heat,
1e-7 e per population and charge and 1e-5 eV/Å per Cartesian force.
Require the integer occupations above and projector traces within 1e-10 e.
Use 1e-10 density and 1e-12 eV energy convergence. FP64 backend comparisons
require 1e-8 eV, 1e-8 e and 1e-7 eV/Å absolute caps and additionally 1e-9
relative to each nonzero CPU energy and force component.

In the orthogonal AO basis, OpenMOPAC SCF/iter.F90 uses fock2 and helect
per spin with common P = Pα + Pβ, Fσ = H + J[P] − K[Pσ] and electronic
energy ½ Σσ Tr[Pσ(H+Fσ)]. Stationarity eliminates orbital response. Summing
the two orderings within each unique AO pair ab and cd gives the ERI
derivative weight m_ab m_cd (P_ab P_cd − ½ Σσ (Pσ_ac Pσ_bd + Pσ_ad Pσ_bc)),
with m = 1 on diagonal and 2 otherwise. Equal spin densities P/2 give
the restricted exchange coefficient ¼. Add Tr[P dH] and the nuclear derivative
once, then negate. This analytic contraction costs constant work per atom
pair for the fixed s/p basis. OpenMOPAC forces/dcart.F90 instead differences
fixed-density pair energies at ±5e-5 Å with PRECISE.

Replay with `python regressions/semiempirical/am1/python_uhf.py --device cpu`.
The two commutators are concatenated for a single Pulay Gram matrix, so the
same coefficients mix both Focks. Only physical Focks enter the energy.

The CUDA replay uses the same command with `--device cuda`. It also runs
the CPU method on fresh copies of the inputs, with matching cold and
warm starts, and checks both the absolute and relative limits above.

CUDA forms the two occupied projectors directly by trace-correcting
purification (Niklasson, Phys. Rev. B 66, 155115, 2002). For each symmetric
spin Fock F, the largest absolute column sum b bounds every eigenvalue
in [−b, b]. Start with X = (I − F/b)/2, or I/2 for zero F. This maps
lower energies to larger eigenvalues without changing the eigenvectors.
Apply X² when the trace exceeds the required occupation and 2X − X²
otherwise. Both polynomials preserve the ordering on [0, 1] and fix 0
and 1. Within 1e-12 of the target trace the polynomials alternate to
control roundoff. Empty and full spins give zero and identity directly.

Each warp reduces one lower-triangle entry and writes both symmetric positions.
The seed and each square accumulate their updated diagonal entries atomically
into separate spin traces in the idle eigensolver buffer. The next kernel
reads the completed traces to choose the polynomial or check occupations. Up to forty dependent
polynomial steps reuse the orbital and trial planes in O(n³) work and O(n²)
storage. After 28 steps a device conditional skips the remaining twelve
only when both spins pass the same checks used at step forty.
The device accepts the result only if every entry of X² − X is within
2e-15 of zero and each trace is within 1e-13 of its occupation. Otherwise,
including for unresolved gaps, a conditional graph solves both original
Focks with FP64 cuSOLVER XsyevBatched and forms Pσ = Cocc,σ Cocc,σᵀ by
GEMM. The 32-AO limit keeps both solves on the small-matrix path.

The density residual is the largest elementwise change across P,
Pα and Pβ. For each spin a block reduces Σₖ(FᵢₖPₖⱼ − FⱼₖPₖᵢ)
directly into the lower triangle of the Pulay history. This computes
FP − (FP)ᵀ without storing FP. The one-center kernel initializes both
Focks from H in one launch. For diagonal entries only diagonal density
products contribute. For off-diagonal entries only the two orderings
of the same orbital pair contribute by the s/p integral selection rules.
This takes O(n²) work including the H copy. Block reductions accumulate just the new Gram row
against the six stored error pairs in a circular history. A device pivot
solve with one lane per bordered matrix column restarts from the newest Focks on
singularity. Each rotated pair integral supplies both spin contractions. Mixing follows the physical energy reduction. Both spin planes contribute
block sums to the idle spectrum buffer. A warp combines them before adding
the nuclear term once, with O(n²) work for the two traces.
Diagonalization and matrix products cost O(n³) per iteration for n AOs.
History costs O(n²) space with fixed depth. For A atoms, CUDA UHF rotates the
geometry-dependent integrals once per solve and stores 100 doubles per
distinct atom pair. Each iteration contracts the same tiles with the new
densities in O(A²) work. Even a warm start rebuilds the tiles since the
coordinates can change between calls.

The first iteration satisfying both thresholds freezes the densities,
energy and iteration count. A CUDA conditional graph repeats the
four Driver stages while the device reports neither convergence nor failure
and the iteration count remains below the budget. Capture takes place once
per solve because a successful commit rotates the density pointers.
The solver needs no host scratch. Inactive steps supply identity matrices to the
library operations. A sticky failure or an exhausted budget prevents
publication and history commit. One warp differentiates each unique pair
with the spin-resolved exchange weight above.

The CUDA triplet constructor check applies to RM1 and to AM1 outside
FP64. In FP64, neutral standalone AM1 must accept multiplicity 3 for
the pinned CH₂ triplet. The constructor rejects charged triplets.
Only the Frame supplies the electron count, so the replay checks that
`run` rejects triplet H (too few electrons) and triplet CH₃ (odd electron
count). It also checks that mounting the valid CH₂ triplet in
`Evaluate` fails because unrestricted AM1 requires a standalone solve.

The unrestricted replay is independent of the closed-shell cases in
`python_nddo.py`. It checks both `forces()` and `run()` on fresh methods and
Frames, then compares warm energies, warm forces and forces after recovery
from a one-iteration failure. For every OpenMOPAC
case, two iterations must fail from a cold start and suffice for both a
warm energy and warm forces. Moving the first atom by +0.05 Å along x must
exhaust the same budget. Restoring the original geometry must then recover
the pinned forces within two iterations using the accepted spin densities.
The backend comparison includes heat within 1e-6 kcal/mol and populations
within 1e-8 e. A zero CPU force component requires an exact CUDA zero.

For the H doublet and
H₂ triplet (0.9 Å), α spans the whole basis and β is empty, so P = I and
each H has population one within 1e-10 e. For isolated H, Coulomb and
exchange cancel, leaving the AM1 hydrogen 1s parameter −11.396427 eV
and zero force (absolute tolerances 1e-10 eV and 1e-10 eV/Å).

The 13-atom aminoalkoxy doublet (28 AOs, 16α and 15β) gives
−23528.03640 kcal/mol in OpenMOPAC 23.2.5. Its deck adds PULAY to the
same SCF controls. Without PULAY the C atom at x = 3.756 Å has a z force
that differs from the refined energy derivative by about 1.82e-5 eV/Å.
With PULAY all 39 components agree with independently displaced,
reconverged OpenMOPAC heats within 9.38e-8 eV/Å
(see `gradient-qualification.json` beside the pins).

For unrestricted calculations both backends cap the requested density
tolerance at 1e-13. Near stationarity energy errors are quadratic in
orbital rotations, while force errors remain first order. Resolving the
projectors more tightly prevents a small energy change from ending the
iteration while small force components still depend on the SCF history.

The 14-atom aminoperoxy doublet in `inputs/aminoperoxy.mop` extends the
aminoalkoxy deck by one oxygen at (6.096, 0.885, 0) Å. Its 32 orbitals
hold 19 α and 18 β electrons. OpenMOPAC 23.2.5 prints −30841.40333 kcal/mol
with the same PULAY controls. All 42 gradient components agree with
Richardson extrapolation of the displaced heats within 2.13e-7 eV/Å.
The displacements are ±0.001, ±0.0005 and ±0.00025 Å along each axis.

Run the matching fresh and reused density benchmarks from a build with
`ATV_BUILD_BENCHMARKS=ON`. Replace `.cpu` with `.cuda` for the device case.

```sh
bin/atv_perf run --case semiempirical.nddo-uhf.cpu --variant peroxy-cold --size 3 --threads 1
bin/atv_perf run --case semiempirical.nddo-uhf.cpu --variant peroxy-warm --size 3 --threads 1
```

For an iteration audit, append `ITER PL` to the first line of a copy of
the deck. Read `NO. OF ITERATIONS` in OUT. The AUX cycle count measures
SCF calls. In OpenMOPAC `src/SCF/iter.F90`, unrestricted unequal occupations
set PLTEST to 0.001 independently of SCFCRT. The energy test uses heat
changes in kcal/mol with a rounding floor. These controls differ from
Atomiverse's spin and total density tests and eV energy threshold, so
the two timings cannot establish equal-threshold performance.

## Python AM1 NVE against OpenMOPAC 23.2.5

Use OpenMOPAC for the native AM1 Hamiltonian. The comparison uses the
same distorted water, keywords and energy convention as the initial pin.
At each sampled geometry, compare U(t)−U(0) within 1e-6 eV and each force
component within 1e-5 eV/Å. The AUX extractor divides the printed total
energy and negated Cartesian gradients by 23.060547830619029 kcal/mol per eV.
Over 42 records the maximum errors were 3.711e-7 eV and 4.177e-7 eV/Å.
The samples test the potential and forces along the path. OpenMOPAC does
not advance the trajectory.

Replay from the repository root with the native Python package installed.
To regenerate the independent single points, set MOPAC to the OpenMOPAC
23.2.5 executable and run the last command. The archive includes each
input deck and its hash, the binary hash and the extracted AUX values.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="${TMPDIR:-/tmp}"
python -B regressions/semiempirical/am1/python_bomd.py \
    --reference tools/tb_oracle/inputs/mopac/live-23.2.5/am1-bomd.jsonl \
    --samples "$TMPDIR/am1-samples.jsonl"
python -B tools/tb_oracle/pin_am1_bomd.py --mopac "$MOPAC" \
    --samples "$TMPDIR/am1-samples.jsonl" --output "$TMPDIR/am1-bomd-mopac.jsonl"
```

### SQM compatibility check

From the repository root with the native Python package installed, use
one thread for the replay. The pin command requires the conda AmberTools
installation so it can record the package build alongside the executable hash.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="${TMPDIR:-/tmp}"
python -B regressions/semiempirical/am1/python_bomd.py --samples "$TMPDIR/am1-samples.jsonl"
python -B tools/sqm_oracle/pin_am1_bomd.py --sqm "$AMBERHOME/bin/sqm" \
    --samples "$TMPDIR/am1-samples.jsonl" --output "$TMPDIR/am1-bomd-sqm.jsonl"
python -B regressions/semiempirical/am1/python_bomd.py \
    --reference tools/sqm_oracle/outputs/am1-bomd-sqm.jsonl
```

The first command checks the two fixed-duration trajectories above. The last
command uses `AM1(sto6g=True)` and `MD.run(frame, 0)` to recompute energies
and forces at the native trajectory coordinates. It checks the same 42 sample times
and positions (1e-10 Å coordinate tolerance), all nine force components
(1e-5 eV/Å each) and the potential changes from the common origin (1e-6 eV).
The pin generator reads only coordinates and times. It runs the original
`tools/sqm_oracle/inputs/am1-water/sqm.in` once at zero and replaces only
coordinates thereafter. Each JSON line preserves the complete deck, hashes,
cycle count, total SCF energy and three printed gradient lines.

The Python trajectory uses metal units, multiplying Å/fs by 1000 for the
Frame and dividing fs by 1000 for Velocity Verlet. The independent kinetic
check uses the unrounded physical factor
`(1e-3 / 6.02214076e23) * 1e10 / 1.602176634e-19` for amu (Å/fs)² in eV.
The archived 103.6427 is rounded. In the current code the default LJ
conversion is unity, so a literal replay of that C++ scale would not describe
these physical velocities. The initial OpenMOPAC 23.2.5 energy
−348.56200724457074 eV and forces passed at 1e-6 eV and 1e-5 eV/Å.
Maximum sampled drifts at 0.1 and 0.05 fs were 1.01556438e-5 and
2.53708976e-6 eV respectively, with ratio 0.249821.

AmberTools 26.0 (SQM 19, build cuda_None_nompi_py312h6f73be3_101)
printed the following at time zero.

```text
 Total SCF energy    =      -8038.16227920 kcal/mol  (     -348.56087243 eV)
QMMM: Atm      1:     3.97153242963652   -1.90982990151728   -0.20535805392657
```

As in `tools/sqm_oracle/README.md`, multiply the printed gradient by
−1/23.061. Oxygen Fx is −0.1722185694 eV/Å versus −0.1703189427 for
OpenMOPAC. Comparing native Slater overlaps directly against SQM over the two trajectories the maximum force error was
0.0025677221 eV/Å and the maximum error in U(t)−U(0) was 6.5307353e-5 eV.
Subtracting the initial energy cannot reconcile these geometry-dependent
differences. The native analytic Slater overlap and SQM STO-6G expansion
also differ in how their derivatives enter the force. For algorithm context
see AmberClassic 76b00b2e9d7dc41ab1ce7c7aa2fe52b3608ec002,
`src/sqm/qm2_h1elec.F90`, `qm2_scf.F90` and
`qm2_get_qm_forces.F90` (functions named after the files). This reference
revision is independent of the installed binary.

The SQM option uses 0.529177249 Å/Bohr and 27.21 eV/Hartree, including
the monopole, dipole and quadrupole screening parameters. For each 1s,
2s or 2p shell pair it contracts the 36 normalized Gaussian primitive
pairs of Stewart's STO-6G expansion (JCP 52, 431, 1970). For exponents
$a,b$ scaled by the respective squared Slater exponents, let
$t=1/(a+b)$, $n=2t\sqrt{ab}$ and $R=B-A$ in Bohr. The s overlap is
$n^{3/2}\exp(-abt|R|^2)$. The Gaussian product center gives factors
$2\sqrt a\,btR_i$ for p on A and $-2\sqrt b\,atR_j$ for p on B.
For two p functions the factor is $n(\delta_{ij}-2abtR_iR_j)$.
The existing NDDO derivative type differentiates these same expressions.
The shell work per atom pair is bounded, so the overlap stage is quadratic
in atom count before distance screening.

With matched conventions the maximum errors against the archived SQM 19
samples are 8.68e-9 eV in potential changes and 4.72e-11 eV/Å in forces.
The native replay continues to use the OpenMOPAC pins.
