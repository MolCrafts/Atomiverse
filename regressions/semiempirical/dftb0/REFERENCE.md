# semiempirical/dftb0

The standalone public client is `dftb0-analytic-forces.cpp`. The older runner commands below describe historical evidence.


## Reference — H₂ non-SCC DFTB0 energy vs DFTB+ (mio-1-1)

```text
oracle: dftb+
oracle_version: 24.1
```

### Method

Non-SCC DFTB / **DFTB0** (band structure of H⁰ + pair repulsive; no SCC):

1. Slater–Koster H⁰ / S from the transcribed mio-1-1 H–H grid
   (`basis_data/dftb_mio_hh_sk.h`, read through
   `internal/mio_hh_table.h` — the same grid, interpolation and Bohr/Hartree
   convention the SCC path uses)
2. Generalized eigen \(H_0 C = S C \varepsilon\)
3. Closed-shell occupation \(n_\mathrm{occ} = n_e/2\)
4. \(E = \sum_i 2\varepsilon_i + E_\mathrm{rep}\), with \(E_\mathrm{rep}\) the
   mio-1-1 H–H repulsive spline

Reference method: DFTB0 / non-SCC DFTB — Elstner et al., *Phys. Rev. B* **58**,
7260 (1998), DOI 10.1103/PhysRevB.58.7260 (the zeroth-order band-structure +
repulsive term of that paper, before the second-order charge-fluctuation
expansion). **Not** OpenMOPAC; **not** xtb.

### Why an SCC oracle run pins a non-SCC method

The offline oracle transcript is a **DFTB2 (SCC)** DFTB+ run. It is a valid
DFTB0 oracle *for this system only*, and by construction rather than by
assumption:

- H₂ is homonuclear, so the two atomic sites are related by symmetry and the
  Mulliken charge fluctuations vanish exactly: \(\Delta q_A = \Delta q_B = 0\).
- The DFTB2 second-order energy is
  \(E_\mathrm{2nd} = \tfrac12 \sum_{AB} \gamma_{AB}\,\Delta q_A \Delta q_B\),
  which is then identically **zero**, and the SCC shift
  \(\sum_B \gamma_{AB}\Delta q_B\) added to H⁰ is likewise zero, so the
  converged Hamiltonian *is* H⁰ and the converged eigenvalues *are* the
  non-SCC eigenvalues.
- DFTB2 therefore reduces exactly to \(E = \sum_i 2\varepsilon_i +
  E_\mathrm{rep}\) — the DFTB0 expression — and the DFTB+ total is a DFTB0
  total.

The oracle transcript states this independently: its `detailed.out`
decomposition is band \(-0.6807883427\) H + repulsive \(+0.0058374104\) H +
SCC \(0\) H (Δq = 0), summing to the pinned total. ATV's own DFTB2 path
reproduces it with converged \(|\Delta q| = 4\times10^{-16}\,e\).

This licence is **specific to homonuclear diatomics**. A heteronuclear DFTB0
pin needs its own non-SCC DFTB+ run.

### Offline oracle run

Carried by the sibling regression
`regressions/semiempirical/dftb2/` (same oracle binary,
same parameter set, same geometry); inputs at
`tools/tb_oracle/inputs/dftbplus/h2_mio_scc/`. Nothing is executed at ctest
time — the numbers below are transcribed constants.

| Quantity | Value | Unit |
| -------- | ----- | ---- |
| Total energy | −0.6749509324 | Ha |
| Total energy | **−18.36635052** | eV |
| Band energy \(\sum_i 2\varepsilon_i\) | −0.6807883427 | Ha |
| Repulsive | +0.0058374104 | Ha |
| SCC (second-order) | 0 (Δq = 0) | Ha |
| Conversion | 1 Ha = 27.211386245988 eV | — |

### Data

In-tree static tables, nothing parsed at build/test/run time:
`basis_data/dftb_mio_hh_sk.h` (H–H, transcribed DFTB.org mio-1-1 `H-H.skf`)
and the H onsite \(E_s\) / Hubbard U rows in `basis_data/dftb_mio_tables.h`
(also mio-1-1). Unsupported Z throws at lookup — no fallback.

### Geometry

Gas-phase H₂, bond along \(x\), \(R = 0.74\) Å (and \(R = 3.0\) Å for
non-flatness). Cubic box 30 Å (isolation only). Charge 0, singlet.

| Atom | x    | y | z |
|------|------|---|---|
| H    | 0.00 | 0 | 0 |
| H    | 0.74 | 0 | 0 |

### Pins

| Quantity | Value | Unit | Tol |
| -------- | ----- | ---- | --- |
| \(E(R=0.74\,\text{Å})\) | **−18.36635052** | eV | \(1\times10^{-3}\) eV |
| \(|E(0.74)-E(3.0)|\) | \(> 10^{-6}\) | eV | pipeline not flat |
| Force skeleton at \(R=0.90\) Å | \(\|F\|^2 > 0\) | eV²/Å² | finite, non-zero |

**Tolerance rationale.** \(1\times10^{-3}\) eV is the sibling DFTB2 pin's
tolerance for the *same* oracle number; gating the same transcript twice at
two different precisions would claim a precision the transcript does not
carry (it is printed to \(10^{-10}\) Ha ≈ \(2.7\times10^{-9}\) eV). It also
sits ~230× below the parameter-fidelity defect this gate exists to catch —
reading mio-*style* sketch H–H parameters instead of the transcribed mio-1-1
grid moved this energy by 0.229 eV — while leaving room for host BLAS /
eigensolver variation. Observed residual on the CPU reference host:
\(|E_\mathrm{ATV} - E_\mathrm{pin}| \approx 3\times10^{-9}\) eV, bit-identical
to the DFTB2 path's own energy at this geometry (both −18.3663505230 eV),
which is the symmetry argument above holding numerically.

### Perf

Offline DFTB+ binary is not available on the build host; fair wall
\(T_\mathrm{atv}/T_\mathrm{oracle}\) not measured here → **perf_exempt**
(the sibling pin records ~0.06 s ATV vs ~0.15 s DFTB+ cold for the same
molecule).


## Reference — DFTB0 analytic nuclear forces vs DFTB+ non-SCC

```text
oracle: dftb+
oracle_version: 24.1
```

### Method

Non-SCC DFTB / **DFTB0**. Energy is the band energy of \(H^0\) plus the
pair repulsive,

\[
E = \sum_i 2\varepsilon_i + E_\mathrm{rep}.
\]

Forces are the closed-form gradient of that energy at the non-SCC density
(Hellmann–Feynman + Pulay + repulsive). There is no Hubbard \(\gamma\), no
\(\Delta q\), and no SCC shift on the overlap. The pair walk is one
minimum image, the same geometry the energy uses. Not a \(6N\) finite
difference.

Reference: Elstner et al., *Phys. Rev. B* **58**, 7260 (1998),
DOI 10.1103/PhysRevB.58.7260, the zeroth-order band + repulsive piece,
before the second-order charge fluctuation. Force-module boundary:
Hourahine et al., *J. Chem. Phys.* **152**, 124101 (2020),
DOI 10.1063/1.5143190. **Not** OpenMOPAC. **Not** xtb.

### Offline oracle run

DFTB+ **24.1**, mio-1-1, `SCC = No`, `PrintForces = Yes`. Nothing is
executed at ctest time. Inputs and archived `detailed.out` transcripts:

| Case | Path |
| ---- | ---- |
| H₂, \(R = 0.74\) Å | `tools/tb_oracle/inputs/dftbplus/dftb0-analytic-forces/h2_074/` |
| H₂, \(R = 0.90\) Å | `tools/tb_oracle/inputs/dftbplus/dftb0-analytic-forces/h2_090/` |
| off-eq H₂O | `tools/tb_oracle/inputs/dftbplus/dftb0-analytic-forces/h2o/` |
| tilted CO | `tools/tb_oracle/inputs/dftbplus/dftb0-analytic-forces/co/` |

H₂ at 0.74 Å is also the homonuclear reduction of the SCC transcript in
`h2_mio_scc/` (Δq = 0). The numbers below are from a fresh **non-SCC**
run, not from that reduction. Water and CO are heteronuclear: an SCC run
is a different Hamiltonian and is not a DFTB0 pin.

Conversion, from `core/units.h`: 1 Ha = 27.211386245988 eV,
1 Ha/Bohr = 51.42206747467393 eV/Å. DFTB+ prints forces in atomic units
(`Maximal derivative component: … au`).

The force/charge section expresses the archived GEN coordinates in the same
atomic units before evaluating ATV: multiply each archived Å coordinate by
`units::kBohrInAngstrom / 0.529177249`. DFTB+ 24.1 uses the latter Bohr→Å
constant in its [versioned constants module](https://github.com/dftbplus/dftbplus/blob/24.1/src/dftbp/common/constants.F90#L23-L27).
This is an input-unit conversion; the archived energies, forces and charges
are unchanged. The separate historical H₂ energy section retains its original
nominal Å coordinates. Finite differences use displacements in ATV Å.

Without this conversion, tilted CO compares slightly different bond lengths:
the charge differs by 1.74e-7 e and the energy by 8.30e-7 eV. At identical
atomic-unit coordinates these differences are 2.4e-9 e and 7.2e-10 eV. No
tolerance is widened. The charge gate is 1e-7 e; the transcript rounds to eight
decimals (at most 5e-9 e rounding error).

The same `Atomic gross charges (e)` output blocks supply these charge pins:

| System | Atomic order | Charges [e] |
| --- | --- | --- |
| Water | O, H1, H2 | −0.78403315, 0.39237282, 0.39166033 |
| CO | C, O | 0.17210262, −0.17210262 |

Supplemental checks cover const input, energy-only force preservation,
overwrite versus nested accumulation, atom-count/species rebuilds, invalid
input and retry, and rotation/translation covariance. These checks supplement
the external energy, charge and full-force pins above; they are not new oracles.

#### H₂, \(R = 0.74\) Å (cubic isolation 30 Å)

| Quantity | Transcript | Unit |
| -------- | ---------- | ---- |
| Total energy | −0.6749509324 | Ha |
| \(F_{1x}\) | −0.001976354621 | Ha/Bohr |
| \(F_{2x}\) | +0.001976354621 | Ha/Bohr |

The published eV figure **−18.36635052 eV** (`reg_dftb0-h2`) must not move.

#### H₂, \(R = 0.90\) Å

| Quantity | Transcript | Unit |
| -------- | ---------- | ---- |
| Total energy | −0.6630166170 | Ha |
| \(F_{1x}\) | +0.065975227977 | Ha/Bohr |
| \(F_{2x}\) | −0.065975227977 | Ha/Bohr |

#### Off-equilibrium water (Å)

| Atom | Z | x | y | z |
| ---- | - | - | - | - |
| O | 8 | 0.00 | 0.00 | 0.00 |
| H | 1 | 1.05 | 0.00 | 0.00 |
| H | 1 | −0.26 | 1.00 | 0.00 |

| Quantity | Transcript | Unit |
| -------- | ---------- | ---- |
| Total energy | −4.0964033746 | Ha |
| \(F_\mathrm{O}\) | (0.039206443065, 0.036588999897, 0) | Ha/Bohr |
| \(F_\mathrm{H1}\) | (−0.048418613962, −0.000229747051, 0) | Ha/Bohr |
| \(F_\mathrm{H2}\) | (0.009212170898, −0.036359252846, 0) | Ha/Bohr |

#### Tilted CO (ppσ / ppπ and a transverse component)

| Atom | Z | x | y | z |
| ---- | - | - | - | - |
| C | 6 | 0.00 | 0.00 | 0.00 |
| O | 8 | 1.20 | 0.15 | 0.00 |

| Quantity | Transcript | Unit |
| -------- | ---------- | ---- |
| Total energy | −5.0270725023 | Ha |
| \(F_\mathrm{C}\) | (0.183901804021, 0.022987724205, 0) | Ha/Bohr |
| \(F_\mathrm{O}\) | (−0.183901804021, −0.022987724205, 0) | Ha/Bohr |

### Pins (hard-coded gates)

| Gate | Tol |
| ---- | --- |
| Total energy vs the Ha transcript × `kHartreeInEv` | \(1\times10^{-6}\) eV |
| Each force component vs the Ha/Bohr transcript × `kHartreePerBohrInEvPerAngstrom` | \(1\times10^{-5}\) eV/Å |
| Analytic \(F\) vs central FD of the same energy (\(h = 10^{-4}\) Å) | \(1\times10^{-5}\) eV/Å |
| \(\lvert\sum_i F_i\rvert\) | \(1\times10^{-8}\) eV/Å |
| Published H₂ 0.74 eV pin −18.36635052 | \(1\times10^{-6}\) eV |

**Tolerance rationale.** The transcript prints energy to \(10^{-10}\) Ha
(\(\approx 3\times10^{-9}\) eV) and forces to \(\sim10^{-12}\) Ha/Bohr
(\(\approx 5\times10^{-11}\) eV/Å). The \(10^{-6}\) eV / \(10^{-5}\) eV/Å
gates sit above that print precision and above the central-difference
floor of `MioSkTable::grid_derivative` (\(h = 10^{-5}\) Å on the hopping
interpolant). They are not fitted to an ATV residual. A factor-of-two or
a sign error in the Pulay contraction is eV/Å, not \(10^{-5}\).

A wrapped H₂ (atoms at 0.20 Å and 7.60 Å in an 8 Å cube) is an ATV
min-image identity only: DFTB+ `C` geometry does not wrap. It gates
\(F = -\nabla E\) and \(\sum F = 0\), not an absolute oracle number.

### Gaps

- No cell stress, no k-mesh, no lattice-sum images beyond the single
  minimum image the energy already uses.
- Closed shell, integer occupation, H/C/N/O only.
- The SK radial derivative is still a finite difference of the interpolant
  (`dftb-sk-analytic-derivative`); this slug does not change that.

### Perf

Warm DFTB+ 24.1 single point, `OMP_NUM_THREADS=1`, process wall
(five repeats, 2026-10-09): H₂ \(R=0.90\) Å median **0.03 s**, water
median **0.04 s**. Cold start of the binary was 0.92 s and is not the
comparison.

ATV `Evaluate::run`, same thread count, Release, in-process chrono in
`reg_dftb0-analytic-forces`: first H₂ launch **0.014 s** (runtime init),
later H₂ **< 0.1 ms**, water **0.0010 s**, CO **0.0003 s**.

\(T_\mathrm{atv}/T_\mathrm{dftb+} = 0.014/0.03 = 0.45\) using the cold
ATV launch against the warm DFTB+ process (the slower reading). Warm
repeats are ~0.03. **Within 10×.** Not `perf_exempt`.

### Observed (2026-10-09, Release, 1 thread)

Not a retune of the gates. Max |ΔE| vs the Ha transcript was
\(8.3\times10^{-7}\) eV (CO). Max |ΔF| stayed under the
\(1\times10^{-5}\) eV/Å gate (H₂ 0.74 Å, ~2×10⁻⁶ eV/Å). FD identity
max residual \(1.0\times10^{-6}\) eV/Å (wrapped H₂). H₂ 0.74 Å energy
−18.3663505230 eV, |Δ| 3×10⁻⁹ eV from the published pin.

## DFTB+ 26.1 non-SCC pins

Build the standalone C++20 client against the `atomiverse` target with
`SEMIEMPIRICAL` and `EVALUATE` enabled. Its `main` takes no arguments.
It checks the public CPU `run`, `forces` and metal-unit `Evaluate` paths.
The absolute gates above apply even to printed zeros. Charges use 1e-7 e.
The nominal 0.74 Å check retains its separate 1e-3 eV gate.

For each case name below, use the same GEN and HSD inputs as the 24.1
section. With the offline environment configured, run

```bash
bash tools/tb_oracle/run_dftbplus_pin.sh \
  "tools/tb_oracle/inputs/dftbplus/dftb0-analytic-forces/$case_name" mio
```

The solver banner and these excerpts from `detailed.out` identify the new
pins. Energies are in Ha, charges in e and forces in Ha/Bohr. All values
agree with the earlier transcript at printed precision. The Bohr conversion
above also applies to this release.

```text
h2_074
|  DFTB+ release 26.1 (conda build nompi 101)
Electronic solver:           Relatively robust
 Atomic gross charges (e)
 Atom           Charge
    1      -0.00000000
    2       0.00000000
Total energy:                       -0.6749509324 H          -18.3663 eV
Non-SCC calculation
Total Forces
    1     -0.001976354621     -0.000000000000     -0.000000000000
    2      0.001976354621     -0.000000000000     -0.000000000000

h2_090
|  DFTB+ release 26.1 (conda build nompi 101)
Electronic solver:           Relatively robust
 Atomic gross charges (e)
 Atom           Charge
    1       0.00000000
    2      -0.00000000
Total energy:                       -0.6630166170 H          -18.0416 eV
Non-SCC calculation
Total Forces
    1      0.065975227977     -0.000000000000     -0.000000000000
    2     -0.065975227977     -0.000000000000     -0.000000000000

h2o
|  DFTB+ release 26.1 (conda build nompi 101)
Electronic solver:           Relatively robust
 Atomic gross charges (e)
 Atom           Charge
    1      -0.78403315
    2       0.39237282
    3       0.39166033
Total energy:                       -4.0964033746 H         -111.4688 eV
Non-SCC calculation
Total Forces
    1      0.039206443065      0.036588999897     -0.000000000000
    2     -0.048418613962     -0.000229747051      0.000000000000
    3      0.009212170898     -0.036359252846      0.000000000000

co
|  DFTB+ release 26.1 (conda build nompi 101)
Electronic solver:           Relatively robust
 Atomic gross charges (e)
 Atom           Charge
    1       0.17210262
    2      -0.17210262
Total energy:                       -5.0270725023 H         -136.7936 eV
Non-SCC calculation
Total Forces
    1      0.183901804021      0.022987724205      0.000000000000
    2     -0.183901804021     -0.022987724205     -0.000000000000

```

SHA-256 of the mio-1-1 files used by these four cases

```text
a1af8e00eac30f9bda0b883c3db053a611f1de77ce2045ebc32fa6f65391c26a  H-H.skf
b6d5e6fcfc5388599b53560880f15e10aebe3c1e518f63d39593b6e0f94ea6e3  H-O.skf
e1a11aece87fdddafbfe0f9f5c52fa48b083e630ab78d314840c38088f8097aa  O-H.skf
eace60d806b8c77325e595495a2a472feacf7157482bfb9a6ef8785f888938cf  O-O.skf
1b990957516c534f41aaf5a3e75cb834dcf1f86d63a0f4d414bb4abd782b02be  C-O.skf
e7d9c56fd32963f44c9a3af5ad1620995f946280cfe8e55c728868e906bb727f  O-C.skf
f0aebd8b7d2d4bd3710e9ecdbbe9174c515aab9cc3a739b15205861d222d2fc6  C-C.skf
```

The algorithm follows DFTB+ `dftb/nonscc.F90` (buildH0, buildS),
`dftb/slakoeqgrid.F90` (SlakoEqGrid_interNew_),
`dftb/repulsive/splinerep.F90` (TSplineRep_getValue),
`dftb/densitymatrix.F90` (fullDensityMatrix_real, fullEnergyDensityMatrix_real),
`dftb/populations.F90` (mullikenPerAtom) and `dftb/forces.F90`
(derivativeNonSccEuclidian). The CPU method forms the two occupied-column
products \(P=2C_oC_o^T\) and \(W=2C_o\operatorname{diag}(\epsilon_o)C_o^T\)
after one generalized eigensolve. It contracts \(P\) with overlap rows
on each atom to subtract its population from neutral valence. Only forces
need the signed weights in \(W\). With a bounded orbital count per atom,
pair assembly and force contraction cost \(O(N^2)\). The dense solve and
occupied products cost \(O(N^3)\) time with \(O(N^2)\) storage.

### Public Python replay

The `dftb0` method in `benchmarks/semiempirical/bench_dftb0.py` covers
`h2_074`, `h2_090`, `h2o`, `co` and `chno128`. Use the DFTB+ 26.1 Python
package with `DFTBPLUS_LIBRARY` pointing to its shared library and
`ATV_DFTBPLUS_SK_MIO` to the mio-1-1 directory. The library log reports the input
parser version. To identify the solver, the adapter requires a single
`release 26.1` marker in the shared library before recording its hash
and release. Builds without that marker cannot supply this reference.
The three rows select
different outputs from the same workload. For a combined comparison run
this from the repository root with both packages importable. To replay the
CUDA entry point, replace `participants["atv.cpu"]` with
`participants["atv.cuda"]` and use the same decks and component bounds.

```python
from benchmarks.framework.comparison import compare_values
from benchmarks.semiempirical.bench_dftb0 import SPEC, atv_adapter, oracle_adapter

row = SPEC.rows[0]
participants = {p.id: p for p in row.participants}
for system in row.systems:
    actual = atv_adapter(row, system, participants["atv.cpu"], 1)()["observables"]
    reference = oracle_adapter(row, system, participants["dftbplus"], 1)()["observables"]
    for target in SPEC.rows:
        check = target.checks[0]
        key = check.observable
        result = compare_values(actual[key], reference[key], check.atol, check.rtol)
        print(system.id, key, result)
        assert result["pass"]
```

The library receives GEN coordinates in Bohr. Its energy must match the
archived Hartree column within the rounding of the last printed digit.
Negating the gradients gives forces. The executable and library follow
DFTB+ 26.1 `dftbplus/main.F90` (`processGeometry`, `getDensity`,
`processOutputCharges`, `getEnergyWeightedDensity`, `getGradients`) and
`math/eigensolver.F90` (`hegvr_dreal`). To check a fresh executable pin,
pass the complete stdout of the pin command above and the GEN atom count
to `tools.tb_oracle.dftb0.transcript`. Compare all three arrays in atomic
units with `archived(case_name, count)` from the same module.

The standalone Atomiverse call publishes all three outputs with one
`forces(frame)`. OpenMP assigns both directed blocks of each pair to one
worker and contiguous output ranges of each compensated density pass to
independent workers. Each inner sum retains its order. The two matrix
products run outside these parallel regions. For timing, warm both
adapters and alternate calls on the 320-orbital cluster, counting the
combined call once. Both methods diagonalize the complete spectrum once
and have no SCC iterations or convergence thresholds.

### CUDA replay of the non-SCC pins

Compile `dftb0-analytic-forces.cpp` as CUDA C++20 against a CUDA-enabled
`atomiverse` with semiempirical methods and Evaluate enabled. Its backend
selection applies to `run`, `forces` and the two-source Evaluate check.
The DFTB+ inputs, printed numbers, units and absolute tolerances above are
unchanged. The separate FP64 CPU comparison uses relative error ≤ 1e-9
on energy, charges and individual force components, with absolute error
≤ 1e-9 for numerical zeros (CPU magnitude below 1e-10).

The device assembly follows `MioSkTable::grid_value` and
`MioSketchPair::add_block` with the same ordered mio grids. A warp owns
one upper-triangle atom pair. Ten lanes interpolate two sets of five
channels (ss, sp, ppσ, ppπ and reverse sp). Up to sixteen lanes write
AO products and their transposes. In the force pass these lanes contract
the radial derivatives and the derivatives of the direction cosines
directly with P and W. The radial difference step remains 1e-5 Å.
The warp stores one three-vector per bond. Each atom sums its incident
vectors in fixed order with opposite signs at opposite endpoints.

A copy of the overlap is factored as S = LLᵀ. Triangular solves form
A = L⁻¹H⁰L⁻ᵀ. For AU = Uε the coefficients C = L⁻ᵀU satisfy
H⁰C = SCε and CᵀSC = I. Up to 32 orbitals the solver uses batched
cuSOLVER Jacobi. Above 32 orbitals a cooperative grid pairs four-column
panels in a round-robin schedule. Each warp computes one 8×8 factor
using seven disjoint pivot matchings. The rotation threshold starts at
1 eV and falls tenfold per sweep to 1e-14 eV. Deferring weak pivots
keeps more factors equal to the identity during early sweeps, so their
matrix and eigenvector updates can be skipped. The convergence test
always uses 1e-14 eV, including during these early sweeps.
Missing columns have identity rotations. Together the factors define
a block orthogonal Q in the current panel order. The pivot warp updates its diagonal tile.
For each off-diagonal tile a warp computes \(Q_r^T(A_{rc}Q_c)\) in shared memory
and writes both symmetric tiles. Parallel row strips update U ← UQ.
Together these apply A ← QᵀAQ, preserving the eigensystem. Each sweep
tests the symmetric off-diagonal entries on device. A block per column
ranks the final diagonal with ties broken by column index.
Failure after
64 sweeps, a failed factorization, a residual above
1e-9 (1 + |(H⁰C)ᵢⱼ|) in eV or a metric error above 1e-10 per entry
prevents publication. The occupied columns yield P = 2CCᵀ and
W = 2CεCᵀ, including the sign of each eigenvalue. The result is the
same non-SCC band sum, repulsion, Mulliken population and nuclear
gradient as in the CPU derivation above. Storage and pair work are
quadratic in basis size. Dense products and each Jacobi sweep are cubic.

### Refinement for weak forces

In six aligned waters separated by 3.1 Å the inner layers have opposing
intermolecular forces. Some net components are only about 3.4e-8 eV/Å.
Independent eigensolvers leave enough roundoff in the occupied projector
to obscure the 1e-9 relative comparison. Both force paths therefore
correct the projector once, keeping the eigensolver and occupations.

Let C contain all eigenvectors, O its occupied columns and E the diagonal
occupied energies. Compute R = Cᵀ(H⁰O − SOE) and T = OᵀSO − I using
compensated dot products for the cancelling terms. For occupied rows i
set Xᵢⱼ = −Tᵢⱼ/2 and Yᵢⱼ = Rᵢⱼ + εᵢXᵢⱼ. For virtual rows a set
Xₐⱼ = Rₐⱼ/(εⱼ − εₐ) and Yₐⱼ = εⱼXₐⱼ. Gaps at or below 1e-10 eV
in magnitude retain the solver's subspace with zero mixing correction.

The first-order expansion of 2(O + CX)(O + CX)ᵀ gives P. For W the
left factor becomes OE + CY. The occupied correction cancels the
metric defect because X + Xᵀ = −T in that block. The weighted block
changes by R − ET, from expanding the inverse metric on both sides
of OᵀH⁰O. The virtual correction cancels the projected eigenpair
residual. Two dense products form CX and CY. The final compensated
contractions omit second-order terms. Cost remains cubic with quadratic
storage. Energy-only calls still use the ordinary occupied product.

On CUDA, a block scan compacts the active columns of H⁰ and S for each
strip of 32 rows. A column is omitted only if both matrices vanish throughout
the strip. All occupied states reuse its list, so the quadratic scan reduces
the compensated residual work to O(n × occupied states × mean list length)
without approximating small matrix entries.

The CPU projects the residual with DGEMM and reflects one compensated
triangle of T because S is symmetric. For forces, both backends contract
only diagonal entries and upper density blocks within the Slater–Koster
cutoff (whole row tiles on CPU). Each in-range block includes angular
zeros whose derivatives can be nonzero. Mulliken populations read that
same triangle by symmetry and omit zero overlap terms. This reduces the
final contraction to O(number of retained entries × occupied orbitals)
without truncating eigenvectors or changing the dense solve.

### CHNO128 non-SCC cluster

Run the public client from the repository root. The
[GEN and HSD](../../../tools/tb_oracle/inputs/dftbplus/dftb0-analytic-forces/chno128)
preserve the 16-urea geometry and C H N O ordering of the independent
comparison (128 atoms, 320 orbitals). Run the same
`tools/tb_oracle/run_dftbplus_pin.sh` with this directory and `mio`.
[DFTB+ 26.1 excerpts](chno128.txt) contain the solver and full gross charge
and force tables from detailed.out. Use the Hartree energy, elementary
charges and Hartree/Bohr forces with the conversions and tolerances above.
The 80 Å cell keeps the cluster away from periodic images. This case
checks the transcript and net force. The small molecules check central
differences. Ordered mio-1-1 SHA-256 values follow.

```text
a1af8e00eac30f9bda0b883c3db053a611f1de77ce2045ebc32fa6f65391c26a  H-H.skf
02b7936366a337cf3511a4f4d16c4b7670bf4495a074506f8aada3fc56b4e529  H-C.skf
7dcebfc475df1037d474b4a1173654bbad4c8131bbdec838d0486fc3d15b4787  H-N.skf
b6d5e6fcfc5388599b53560880f15e10aebe3c1e518f63d39593b6e0f94ea6e3  H-O.skf
87eefb7b80ee99344a7985e039c9be42622548d3a2ab557b6d1c224c27a513f7  C-H.skf
f0aebd8b7d2d4bd3710e9ecdbbe9174c515aab9cc3a739b15205861d222d2fc6  C-C.skf
8f48a007d0aced4de63d46122a124a7303b2dde7cbffeabe4be46ad5caf79c68  C-N.skf
1b990957516c534f41aaf5a3e75cb834dcf1f86d63a0f4d414bb4abd782b02be  C-O.skf
a1cb4bd99b5c6e53f6321ff4334546be05f4bb8464ff1f97569b8d58ff65de4a  N-H.skf
a156f7fc7b5ab7658be3f6a5c3fba6d1154f23e58811ddb7b4d24aedd8841c36  N-C.skf
dc362deb2a9c18fc97e4d6820e828ac836a9ed4f1e432ed0c31eb1b436760d35  N-N.skf
1ac7d9625780fb93de3b5ea860a0717c17b0e2f2f92dd3f313db63c118a94c6d  N-O.skf
e1a11aece87fdddafbfe0f9f5c52fa48b083e630ab78d314840c38088f8097aa  O-H.skf
e7d9c56fd32963f44c9a3af5ad1620995f946280cfe8e55c728868e906bb727f  O-C.skf
813d9a3ca47c8fb5022687a4cf251457ad1f308b7d9baef681735f1af847fc74  O-N.skf
eace60d806b8c77325e595495a2a472feacf7157482bfb9a6ef8785f888938cf  O-O.skf
```
