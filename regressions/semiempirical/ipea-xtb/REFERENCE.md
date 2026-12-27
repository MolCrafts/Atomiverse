# semiempirical/ipea-xtb

## Polar molecules and methane controls, xtb 6.8.0

The [versioned records](xtb-6.8.0.jsonl) contain the input coordinates,
commands, convergence counts, energy components, atomic charges and raw gradients. Regenerate
them from the repository root with the xtb 6.8.0 executable on PATH and
`XTB_SHARE` pointing to its `share/xtb` directory.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python tools/tb_oracle/pin_ipea.py \
  --parameters "$XTB_SHARE/param_ipea-xtb.txt" \
  --inputs tools/tb_oracle/inputs/xtb --acc 0.01 --include-methane --include-vipea
python regressions/semiempirical/ipea-xtb/polar.py
```

The first command prints JSON Lines and checks SHA-256
`08a39b7854b915501d8ba87b7d3330f28932f293479a0dc52b502f039c19f122`
before selecting IPEA as the GFN1 parameter file. The second uses the
archived output with public Python `single_point`. Both waters, ammonia,
formaldehyde, a pair of waters and both methane geometries must agree to
0.05 eV and 0.001 eV/Å on **each signed component**. The normal forces of
the separated planar waters isolate the 49.975 Bohr dispersion switch
(absolute tolerance 1e-7 eV/Å). Convert gradients with
\(F=-g\times27.211386245988\times1.8897261245650618\).
The Frame stores \(q_A=-X_A\) from the converged ground state before
either vertical solve reuses the shell populations. Check the sum against
the molecular charge within 1e-9 e on every call. Compare each atom in
the gradient cases with xtb's eight-decimal `charges` file within 2e-6 e,
allowing ten times the 2e-7 e RMS SCC threshold for the shell sum and
different stopping norms.
The methane IP and EA windows remain 0.15 eV each. The independent
6.7.1 Hessian, frequency and displaced-methane checks below still apply.

### Energy and force conventions

In xtb 6.8.0, `src/scc_core.f90` (`mpopsh`, `qsh2qat`, `buildIsotropicH1`)
and `src/xtb/thirdorder.f90` (`addShift`, `getEnergy`) use charge.
For excess shell population \(x_i=-q_i\) and atomic sum \(X_A\), the
electrostatic energy is \(x^T\gamma x/2-\sum_A\Gamma_A X_A^3/3\).
Its derivative \(V_i=(\gamma x)_i-\Gamma_A X_A^2\) enters the Hamiltonian
and the overlap derivative \([P_{\mu\nu}(V_i+V_j)/2-W_{\mu\nu}]dS_{\mu\nu}\).
There is no explicit coordinate derivative of the cubic coefficient.
The oxygen shell polynomial in `src/xtb/hamiltonian.F90` uses 0.64 Å
(`src/param/atomicrad.f90`). Coordination uses 0.63 Å
(`src/param/covalentradd3.f90`). No fitted coefficient changes.

The contracted s reference has a small normalization error from tabulated
rounding. Project the extra s shell with the coefficient
\(\langle s|s'\rangle / \langle s|s\rangle\) and renormalize.
The contractions and Hückel factors depend only on species and shell.
Cache them once and use the same factors for energies and derivatives.
For the unit Klopman–Ohno exponent, the distinct-center derivative is
\(-\gamma_{ij}^2\), using the symmetric matrix from the SCC solve.

As in `src/scf_module.F90`, the primitive exponent cutoff is 25.
The molecular D3 workspace contracts pairs up to 49.95 Bohr with a
25 Bohr coordination cutoff. Over the last 0.05 Bohr, the pair energy
and its coordination derivatives are multiplied by
\(w=x^3(10-15x+6x^2)\), \(x=(50-r)/0.05\), with the product rule
for the radial derivative (`src/disp/cutoff.f90`, `smooth_cutoff`).
The dispersion and repulsion terms cancel from vertical energy differences.

For each geometry factor \(S=LL^T\) once. Diagonalizing
\(L^{-1}HL^{-T}\) yields \(U\), so \(C=L^{-T}U\) solves the generalized
problem. Only occupied columns enter \(P=CnC^T\) and \(W=Cn\epsilon C^T\).
The CUDA SCC loop initializes \(X=L^{-T}\) by triangular solve against
the identity, following the factored overlap convention in xtb 6.8.0
(`src/mctc/lapack/eigensolve.F90`, `mctc_lapack_dsygvd_fact_subspace`).
It then diagonalizes \(X^T H X\) by device Jacobi rotations and uses
\(C=XU\). For the next iteration it sets \(X=C(3I-C^T S C)/2\).
This Newton correction squares the order of the orthogonality error
while retaining a nearly diagonal Hamiltonian as the charges converge.
The original overlap stays available for populations and gradients.

The dense solve costs cubic time and quadratic storage in the AO count.
Pair work is quadratic in the atom count. The shell maximum residual must
be below `scc_tol` and the energy change below 1e-8 Hartree.
The native timing case `semiempirical.ipea-forces.cpu` takes a water count
as its size, with the distorted monomers on a 4 Å grid.

## Isolated NVE trajectories, xtb 6.8.0

[The deck](bomd.json) applies asymmetric initial velocities to five of the
static geometries above, translated by 10 Å along each axis. At 0.05 and
0.1 fs the [archive](bomd-xtb-6.8.0.jsonl) records step zero and four full
steps. Each record includes the independent geometry and velocity. After
step zero it also includes a fresh xtb gradient at the exact geometry
visited by public Python MD. Only pin generation and timing require xtb.
After shell-pair contraction changed floating-point rounding, xtb 6.8.0
recomputed the gradients at the updated MD coordinates. All 50 independent
trajectory records and the geometry checks remain unchanged.

From the repository root, with Atomiverse and molpy installed, replay with

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case_dir=regressions/semiempirical/ipea-xtb
export PYTHONPATH="$PWD:$PWD/$case_dir:${PYTHONPATH:-}"
python "$case_dir/bomd.py"
```

To regenerate the records and time distorted water clusters, use the same
environment and the xtb installation described above.

```bash
python "$case_dir/bomd.py" --pin --parameters "$XTB_SHARE/param_ipea-xtb.txt" > bomd-xtb-6.8.0.jsonl
python benchmarks/compare/ipea-bomd-xtb/time_md.py "$XTB_SHARE/../.."
```

The timing client checks the explicit IPEA calculator in libxtb against
the static CLI pins before alternating five runs per program. Each run
uses five cold energy-gradient evaluations for four steps. Both solvers
require an energy change below 1e-8 Eh. At accuracy 0.01 xtb uses an RMS
charge residual below 2e-7 e. Atomiverse keeps its stricter maximum shell
residual below 1e-8 e. The [comparison](../../../benchmarks/compare/ipea-bomd-xtb/README.md)
reports iteration counts and raw durations only. The two charge criteria
differ, so these samples cannot qualify a speed comparison.

For step length \(h\) in ps and masses in u, let
\(a=h\kappa/(2m)\), where \(\kappa=10^{-4}e_{\rm SI}N_A/10^{-3}\).
The independent update costs linear work per step beyond the xtb gradients.
Newton's equation gives two half impulses separated by free drift,

\[
v_* = v_n+aF_n,\quad r_{n+1}=r_n+h v_*,\quad
v_{n+1}=v_*+aF_{n+1}.
\]

The replay checks both impulses using the observed displacement divided by
\(h\), with velocity roundoff allowance \(16\epsilon\max(1,\|r_0\|_\infty)/h\).
At every visited geometry the absolute limits are 0.05 eV and 0.001 eV/Å
per signed component, tightened to 1e-7 eV/Å along z for the separated
water pair. Each kick increases the velocity error bound by roundoff plus
\(a\) times the component limit and the absolute difference between the two
xtb forces. Drift increases the position bound by \(h\) times the current
velocity bound. Continuous, one-step, 2+2 and fresh Frame restarts must
agree within 1e-12 in metal units. Polar water must reject a one-iteration
SCC budget. Recovery starts from the last complete state.

## Historical methane records

The following measurements and removed runner commands describe the older
implementation before the charge sign, oxygen radius and molecular D3 repairs.

## CH4 IPEA-xTB energy

```text
oracle: xtb
oracle_version: 6.7.1 (compiled 2026-06-09)
```

### Method

IPEA-xTB (Ásgeirsson, Bauer, Grimme, *Chem. Sci.* **8**, 4879 (2017), DOI
[10.1039/c7sc00601b](https://doi.org/10.1039/c7sc00601b)). GFN1 Hamiltonian
reparametrized for IPs/EAs, with extra \((n+1)s\) functions.

Family-locked numerical oracle: **xtb** (never OpenMOPAC / DFTB+).

Native static in-tree tables. No `libxtb` wrap.

Same tetrahedral CH4 as the GFN1 organic pin, so the two Hamiltonians are
discriminated on one geometry (GFN1 −4.274232224875 Eh; IPEA **−4.670476737294
Eh**).

### Geometry

Methane, tetrahedral, \(r(\mathrm{C{-}H}) = 1.09\) Å. Archived xtb 6.7.1
transcript `tools/tb_oracle/inputs/xtb/ch4_ipea/xtb.out.txt`. Input twin
`mol.xyz`. \(s = 1.09/\sqrt{3}\).

IPEA is selected by pointing `XTBPATH` at a directory whose
`param_gfn1-xtb.txt` is a copy of `param_ipea-xtb.txt` (xtb then prints the
`I P E A - x T B` banner). Command:

```text
XTBPATH=<twin xtbpath> xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --sp
OMP_NUM_THREADS=1
```

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| C | 0 | 0 | 0 |
| H | \(s\) | \(s\) | \(s\) |
| H | \(s\) | \(-s\) | \(-s\) |
| H | \(-s\) | \(s\) | \(-s\) |
| H | \(-s\) | \(-s\) | \(s\) |

Cubic box 20 Å (isolated). Transcript: 13 AO, 8 electrons, HOMO–LUMO
7.751 eV.

`--vip` is a multi-step ΔSCC IP with an empirical shift; it is **not** this
energy pin.

### Pin

| Quantity | Value | Unit | Tol |
| -------- | ----- | ---- | --- |
| \(E_{\mathrm{tot}}\) | **−4.670476737294** | Eh | — |
| \(E_{\mathrm{tot}}\) | −4.670476737294 × `units::kHartreeInEv` | eV | \(0.05\) eV |

xtb summary (same transcript):

| Piece | Eh |
| ----- | -- |
| SCC | −4.766828456418 |
| isotropic ES | 0.001132006161 |
| repulsion | 0.096806468732 |
| dispersion | −0.000454749608 |
| halogen | 0 |
| **total** | **−4.670476737294** |

Measured ATV residual at this geometry (Release, dual-gate after rebase
onto `dev` @ `e276a49d`): **8.90 meV** (`E = −127.08124904` eV vs pin
`−127.09014645` eV). The 0.05 eV window is the same kernel-residual floor
as `reg_gfn1-xtb-organic` (D3 CN vs xtb ncoord, Stewart contraction vs
`intcut`, Anderson vs Broyden).

Wall (xtb, 1 thread): 0.005 s (xtb clock) / 0.02 s (`/usr/bin/time`).

### Gates

- Finite, non-zero total energy [eV] on `frame.meta[kEnergy]`
- SCC residual < `scc_tol`
- Hard-coded energy pin vs table (tol \(0.05\) eV)

### Perf

Fair 1-thread wall of `reg_ipea-xtb-small` (Release, `OMP_NUM_THREADS=1`):
ATV **0.01 s**, xtb 6.7.1 clock **0.005 s**.
\(T_{\mathrm{atv}}/T_{\mathrm{xtb}} = 2.0 \le 10\). Not `perf_exempt`.

### Gaps

- Analytic forces: landed as `reg_ipea-xtb-forces` (this energy pin stays energy-only)
- Elements beyond H/C/N/O
- Open-shell / `--vip` ΔSCC IP+EA (cation/anion)
- Polar-molecule residual vs water (E3 / charge; not this pin)
- ALPB, PBC, sTDA


## Reference — off-eq CH4 IPEA-xTB analytic forces vs xtb

```text
oracle: xtb
oracle_version: 6.7.1 (compiled 2026-06-09)
```

### Method

IPEA-xTB nuclear gradient of the Ásgeirsson 2017 SCC energy

\[
E = \mathrm{Tr}(P H_0) + \tfrac12 q\,\gamma\,q + \tfrac13 \Gamma q^3
    + E_{\mathrm{rep}} + E_{\mathrm{D3}}
\]

already shipped by `reg_ipea-xtb-small`. Forces are the **closed-form**
\(\mathbf{F}=-\nabla E\) (Hellmann–Feynman + Pulay + CN/shell-poly chains +
\(\partial\gamma/\partial R\) + pair repulsion + D3(BJ)). Same GFN1
gradient shape, IPEA numbers: \(g_{\exp}=1\), extra \((n+1)s\) on C/N/O,
no H–H / N–H pair \(k\).

Reference: Ásgeirsson, Bauer, Grimme, *Chem. Sci.* **8**, 4879 (2017), DOI
10.1039/c7sc00601b. **Not** DFTB+; **not** OpenMOPAC; **not** GFN1/GFN2.

Off-eq **water** is not this pin. Polar Δq still carries a ~0.5 eV kernel
hole vs xtb (named in `reg_ipea-xtb-small` Gaps). Analytic \(F\) on water
is gated by ATV energy FD in `test_cpu_xtb_ipea`. This product pin uses
the same CH4 that already matches xtb to 8.90 meV, with one C–H stretched.

### Offline oracle run

Binary: xtb 6.7.1 (`xtb/6.7.1-gcc-2025b-eb` on the pin host, compiled
2026-06-09). IPEA is selected by pointing `XTBPATH` at a directory whose
`param_gfn1-xtb.txt` is a copy of `param_ipea-xtb.txt` (xtb prints
`I P E A - x T B`). Command:

```text
XTBPATH=... OMP_NUM_THREADS=1 \
  xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --acc 0.01 --grad
```

Twin: `tools/tb_oracle/inputs/xtb/ch4_ipea_offeq_grad/`
(`mol.xyz` + `xtb.out.txt` + `gradient.txt`). Nothing is executed at ctest
time. xtb prints \(\nabla E\) [Eh/a0]; ATV stores \(F=-\nabla E\) [eV/Å]
with CODATA \(a_0\) via `units::kHartreePerBohrInEvPerAngstrom`.

| Quantity | Value | Unit |
| -------- | ----- | ---- |
| Total energy | **−4.662477307157** | Eh |
| \(\|\nabla E\|\) | 0.093201061537 | Eh/a0 |
| Wall (xtb, 1 thread) | 0.004 | s |

xtb pieces (same transcript): SCC −4.745157981515 Eh, electrostatic
0.000977581394 Eh, repulsion 0.083136092009 Eh, dispersion −0.000455417651
Eh.

#### xtb \(\nabla E\) [Eh/a0] (`gradient` file)

| Atom | \(\partial E/\partial x\) | \(\partial E/\partial y\) | \(\partial E/\partial z\) |
| ---- | ------------------------- | ------------------------- | ------------------------- |
| C | −3.5026444745746e−2 | −3.5026444745746e−2 | −3.5026444745746e−2 |
| H1 (stretched) | +4.0716066407528e−2 | +4.0716066407528e−2 | +4.0716066407528e−2 |
| H2 | −1.7357154065799e−3 | −1.9769531276008e−3 | −1.9769531276009e−3 |
| H3 | −1.9769531276008e−3 | −1.7357154065799e−3 | −1.9769531276008e−3 |
| H4 | −1.9769531276008e−3 | −1.9769531276007e−3 | −1.7357154065798e−3 |

### Geometry

Gas-phase methane, charge 0, singlet. Same tetrahedral CH4 as
`reg_ipea-xtb-small` (\(s=1.09/\sqrt{3}\)) except H1 scaled so
\(r(\mathrm{C{-}H1})=1.20\) Å. Cubic box 20 Å (isolation only).

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| C | 0 | 0 | 0 |
| H1 | \(s\cdot 1.20/1.09\) | same | same |
| H2 | \(s\) | \(-s\) | \(-s\) |
| H3 | \(-s\) | \(s\) | \(-s\) |
| H4 | \(-s\) | \(-s\) | \(s\) |

### Pins

| Quantity | Value | Unit | Tol |
| -------- | ----- | ---- | --- |
| \(E\) | **−4.662477307157** | Eh | \(5\times10^{-2}\) eV |
| \(F_{C,x}\) | **+1.801132205114** | eV/Å | \(5\times10^{-3}\) |
| \(F_{H1,x}\) | **−2.093704314111** | eV/Å | \(5\times10^{-3}\) |

\(F = -\nabla E \times\) `units::kHartreePerBohrInEvPerAngstrom`.

**Tolerance rationale.** Measured on the pin host (Release,
`OMP_NUM_THREADS=1`): \(|E_{\mathrm{ATV}}-E_{\mathrm{pin}}|=8.49\) meV
(same kernel hole as eq-CH4 8.90 meV),
\(|F_{C,x}-F_{\mathrm{pin}}|=5.12\times10^{-4}\) eV/Å,
\(|F_{H1,x}-F_{\mathrm{pin}}|=1.86\times10^{-3}\) eV/Å,
analytic vs energy FD \(<2\times10^{-8}\) eV/Å at \(h=10^{-4}\) Å.

The 0.05 eV energy window is the `reg_ipea-xtb-small` kernel-residual floor
(D3 C6 interpolation, Stewart `intcut`, Anderson vs Broyden). The xtb pin
uses the stretched-bond Cartesian components (`F_{C,x}`, `F_{H1,x}`) on
the (111) axis.

Discriminates IPEA from GFN1: eq CH4 GFN1 is −4.274232224875 Eh vs IPEA
−4.670476737294 Eh.

### Perf

xtb wall **0.004 s** (1 thread). ATV wall **1.035 ms** →
\(T_{\mathrm{atv}}/T_{\mathrm{xtb}}\approx 0.26\le 10\). Analytic path is
one SCC + one gradient.

### Gaps

- `--vip` / `--vea` ΔSCC IP/EA (`ipea-xtb-vip`)
- Polar-molecule residual vs water (~0.5 eV; same kernel hole as energy)
- Elements beyond H/C/N/O
- Open shell, PBC, ALPB
- IPEA Hessian (waits on this F)


## CH4 IPEA-xTB vertical IP/EA (ΔSCC)

```text
oracle: xtb
oracle_version: 6.7.1 (compiled 2026-06-09)
```

### Method

IPEA-xTB (Ásgeirsson, Bauer, Grimme, *Chem. Sci.* **8**, 4879 (2017), DOI
[10.1039/c7sc00601b](https://doi.org/10.1039/c7sc00601b)). Vertical
ionization potential and electron affinity as xtb `--vip` / `--vea` /
`--vipea`:

\[
\mathrm{IP}_v = \bigl(E(N-1)-E(N)\bigr)[\mathrm{eV}] - \Delta_{\mathrm{IPEA}},
\qquad
\mathrm{EA}_v = \bigl(E(N)-E(N+1)\bigr)[\mathrm{eV}] - \Delta_{\mathrm{IPEA}}.
\]

\(\Delta_{\mathrm{IPEA}} = 4.8455\,\mathrm{eV}\) is `ipeashift` from
`param_ipea-xtb.txt` (1.78069 × 0.1 × tblite 27.21138505). Ionized SCCs
use Fermi–Dirac occupations at the xtb default \(T_{\mathrm{el}}=300\,\mathrm{K}\)
(restricted; not UHF). Neutral CH4 stays integer double occupation.

Family-locked numerical oracle: **xtb** (never OpenMOPAC / DFTB+).

Native static in-tree tables. No `libxtb` wrap. Same tetrahedral CH4 as
`reg_ipea-xtb-small`. Polar water is not this pin (0.5 eV kernel hole).

### Geometry

Methane, tetrahedral, \(r(\mathrm{C{-}H}) = 1.09\) Å. Archived xtb 6.7.1
transcript `tools/tb_oracle/inputs/xtb/ch4_ipea_vip/xtb.out.txt`. Input twin
`mol.xyz`. \(s = 1.09/\sqrt{3}\).

IPEA is selected by pointing `XTBPATH` at a directory whose
`param_gfn1-xtb.txt` is a copy of `param_ipea-xtb.txt` (xtb then prints the
`I P E A - x T B` banner). Command:

```text
XTBPATH=<twin xtbpath> xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --vipea
OMP_NUM_THREADS=1
```

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| C | 0 | 0 | 0 |
| H | \(s\) | \(s\) | \(s\) |
| H | \(s\) | \(-s\) | \(-s\) |
| H | \(-s\) | \(s\) | \(-s\) |
| H | \(-s\) | \(-s\) | \(s\) |

Cubic box 20 Å (isolated). Neutral: 8 electrons, HOMO–LUMO 7.751 eV,
\(E=\) **−4.670476737294 Eh** (same as `reg_ipea-xtb-small`). Cation (7 e)
occupations \(2.0000 + 1.6667\times 3\) (t2 hole). Anion (9 e)
\(2.0000\times 4 + 1.0000\). Cation total **−4.014341473228 Eh**; anion
**−4.795043035470 Eh**.

### Pin

| Quantity | Value | Unit | Tol |
| -------- | ----- | ---- | --- |
| empirical shift | **4.8455** | eV | — |
| \(\mathrm{IP}_v\) | **13.0088** | eV | \(0.15\) eV |
| \(\mathrm{EA}_v\) | **−1.4559** | eV | \(0.15\) eV |
| \(E(N)\) | −4.670476737294 | Eh | \(0.05\) eV |

The 0.05 eV energy window is the `reg_ipea-xtb-small` kernel-residual
floor (D3 CN vs xtb ncoord, Stewart contraction vs `intcut`, Anderson
vs Broyden; measured 8.90 meV). IP/EA are ΔSCC of a **charged**
species: the same kernel hole is amplified by \(\Delta q=\pm 1\)
(measured 0.103 eV IP, 0.125 eV EA; cation t2 occupations match xtb
\(2+1.6667\times 3\)). The 0.15 eV IP/EA window is that ionized
residual plus margin — not a missing occupation or shift term.

Wall (xtb `--vipea`, 1 thread): 0.005 s (xtb clock) / 0.02 s (`/usr/bin/time`).

### Gates

- Finite N-electron energy on `frame.meta[kEnergy]`
- Finite `IPEA::last_vip()` / `last_vea()` when the flags are set
- Hard-coded IP/EA pins vs table (tol \(0.15\) eV); N-electron energy 0.05 eV

### Perf

Fair 1-thread wall of `reg_ipea-xtb-vip` (Release, `OMP_NUM_THREADS=1`):
ATV **0.01 s**, xtb 6.7.1 `--vipea` clock **0.005 s**.
\(T_{\mathrm{atv}}/T_{\mathrm{xtb}} = 2.0 \le 10\). Not `perf_exempt`.

### Gaps

- Extra-Z tables (`ipea-beyond-chno`)
- Polar-molecule residual vs water
- UHF / `spin-gfn-xtb`
- ALPB, PBC, sTDA


## Reference — CH4 IPEA-xTB FD Hessian vs xtb

```text
oracle: xtb
oracle_version: 6.7.1 (compiled 2026-06-09)
```

### Method

IPEA-xTB nuclear Hessian of the Ásgeirsson 2017 SCC energy, assembled as a
**6N central finite difference of the already-shipped analytic gradient**
(\(h = 10^{-3}\) Å, `cpu::vib::Hessian` + `cpu::semiempirical::IPEA` with
`with_forces = true`). Not a closed-form \(\partial^2 E/\partial R_i\partial R_j\)
kernel; not GFN1/GFN2; not `libxtb`. For polar water see the
separate xtb 6.8.0 single-point pins above.

Reference: Ásgeirsson, Bauer, Grimme, *Chem. Sci.* **8**, 4879 (2017), DOI
10.1039/c7sc00601b. The xtb 6.7.1 transcript identifies a numerical Hessian despite its
“analytical hessian” timing label. Both codes difference analytic gradients.

### Python replay against xtb 6.8.0

From the repository root with xtb 6.8.0 on PATH and `XTB_SHARE` pointing
to its parameter directory, regenerate and replay the single JSON record.

```bash
case_dir=regressions/semiempirical/ipea-xtb
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/tb_oracle/pin_ipea.py \
  --parameters "$XTB_SHARE/param_ipea-xtb.txt" --inputs tools/tb_oracle/inputs/xtb \
  --hessian-only > "$case_dir/xtb-6.8.0-hessian.jsonl"
python "$case_dir/hessian.py"
```

In xtb v6.8.0, `src/hessian.F90::numhess` uses
`src/type/calculator.f90::gradient_derivs_point` for the two gradients
per coordinate. The central difference at ±0.001 Å uses 30 displaced
gradients for methane. Atomiverse differences the negative forces.

Like xtb's equilibrium restart, IPEA saves the converged shell population
differences at the input geometry. For each coordinate \(i\), both
\(R_0 + h e_i\) and \(R_0 - h e_i\) start from \(q(R_0)\) with empty mixer
history. The seed costs one extra SCC solve and one vector of shell values
per run. It reduces repeated orbital diagonalizations without changing the
displaced Hamiltonians, convergence tests or central difference formula.
Vertical ion calculations keep their independent initial populations.

Compare all 225 finite, symmetrized Cartesian entries in atom-major xyz
order to `raw_Eh_bohr2` from `hessian.out` before mass weighting, using the
conversion below and the carbon bound of 0.2 eV/Å² per entry (absolute).
The ordinary `hessian` gives `projected_Eh_bohr2` for provenance.
Require maximum asymmetry ≤ 1e-8 eV/Å². Check the equilibrium single point
and nine sorted physical modes against both versions with the bounds below.
The replay also rejects a 1 eV/Å² error in a symmetric carbon–hydrogen pair.

### Contracted shell overlaps

For the Cartesian s and p shells in IPEA, the Gaussian product theorem
gives the overlap and its analytic derivative with one exponential per
retained primitive pair. Let \(D=A-B\), \(g=\alpha+\beta\),
\(\mu=\alpha\beta/g\) and
\(w=c_a c_b (\pi/g)^{3/2}\exp(-\mu D^2)\).
For each primitive pair, multiply \(w\) by \(-\beta/g\) for a p shell
on A and by \(\alpha/g\) for a p shell on B. Sum these products to get
\(R\). For two p shells also sum the unmodified \(w/(2g)\) to get \(T\).

The overlap is \(R D_i D_j + \delta_{ij}T\), omitting the corresponding
coordinate for each s shell and the diagonal term unless both shells
are p. Differentiate the coordinate factors by the product rule. Each
radial summand contributes its value times \(-2\mu D_k\) to the
derivative with respect to \(A_k\). This evaluates the same Cartesian
integrals in \(O(n_a n_b + m_a m_b)\) work per shell pair for primitive
counts \(n\) and orbital counts \(m\), with the same primitive screening
in the overlap and force calculations.

### Neutral decaglycine

Use `tools/tb_oracle/inputs/xtb/gly10_ipea_hess/mol.xyz` with the same
`ch4_ipea_hess/xcontrol` and IPEA parameter selection below. Run
`xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --etemp 0 --acc 0.01 --iterations 250 --hess --input xcontrol`
with one thread. For the 73 atoms (269 orbitals, 438 displaced gradients),
xtb 6.8.0 (103e542) printed `TOTAL ENERGY -156.620985233505 Eh` after
15 equilibrium iterations. The first and last diagonal entries of
`hessian.out` were 0.7654392572 and 0.0159139073 Eh/bohr².
Use `scc_tol = 2e-7`, `max_scc = 250` and the same 0.2 eV/Å² bound
for every raw Cartesian entry. Regenerate the full reference separately
from the methane record with the same parameter directory.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/tb_oracle/pin_ipea.py \
  --parameters "$XTB_SHARE/param_ipea-xtb.txt" --inputs tools/tb_oracle/inputs/xtb \
  --hessian-only gly10_ipea_hess
```

### Offline oracle run

Binary: xtb 6.7.1 (`xtb/6.7.1-gcc-2025b-eb` on the pin host, compiled
2026-06-09). IPEA is selected by pointing `XTBPATH` at a directory whose
`param_gfn1-xtb.txt` is a copy of `param_ipea-xtb.txt` (xtb prints
`I P E A - x T B`). Command:

```text
XTBPATH=... OMP_NUM_THREADS=1 \
  xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --acc 0.01 --hess
```

Twin: `tools/tb_oracle/inputs/xtb/ch4_ipea_hess/`
(`mol.xyz` + `xtb.out.txt` + `hessian.txt` + `vibspectrum.txt`). Nothing is
executed at ctest time. xtb prints \(H\) [Eh/a0²] and projected ω [cm⁻¹];
ATV stores \(H\) [eV/Å²] with CODATA \(a_0\) /
\(1\,\mathrm{Ha}=27.211386245988\) eV from `units.h`.

| Quantity | Value | Unit |
| -------- | ----- | ---- |
| Total energy | **−4.670476737294** | Eh |
| \(\omega\) (projected, 9 vib) | **1541.68×3, 1705.89×2, 3548.78, 3576.13×3** | cm⁻¹ |
| \(H_{C_x,C_x}\) | **0.6813937129** | Eh/a0² |
| xtb Hessian path | numerical | — |
| Wall (xtb printed, 1 thread) | 0.170 | s |
| Wall (`/usr/bin/time`) | 0.43 | s |

xtb reports Td, \(n_{\mathrm{imag}}=0\), gradient norm \(7.87\times10^{-4}\)
Eh/\(a_0\) (same tetrahedral CH4 as `reg_ipea-xtb-small`). All nine
vibrational eigenvalues are real.

### Geometry

Gas-phase methane, charge 0, singlet. Cubic box 20 Å (isolation only).
Same Cartesian as `reg_ipea-xtb-small` (\(s=1.09/\sqrt{3}\)).

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| C | 0 | 0 | 0 |
| H | \(s\) | \(s\) | \(s\) |
| H | \(s\) | \(-s\) | \(-s\) |
| H | \(-s\) | \(s\) | \(-s\) |
| H | \(-s\) | \(-s\) | \(s\) |

### Pins

\(H[\mathrm{eV}/\mathrm{Å}^2] = H[\mathrm{Eh}/a_0^2]\times
27.211386245988 / (0.52917721092)^2\) (`units::kBohrInAngstrom`).

| Quantity | Value | Unit | Tol |
| -------- | ----- | ---- | --- |
| \(E\) | **−4.670476737294** | Eh | \(5\times10^{-2}\) eV |
| \(\omega\) T2 bend (×3) | **1541.68** | cm⁻¹ | 10 |
| \(\omega\) E bend (×2) | **1705.89** | cm⁻¹ | 10 |
| \(\omega\) A1 stretch | **3548.78** | cm⁻¹ | 10 |
| \(\omega\) T2 stretch (×3) | **3576.13** | cm⁻¹ | 10 |
| \(H_{C_x,C_x}\) | **66.21350** | eV/Å² | 0.2 |

**Tolerance rationale.** Energy floor matches `reg_ipea-xtb-small`
(8.90 meV kernel hole: D3 C6 interpolation, Stewart `intcut`, Anderson vs
Broyden). Frequency / Cartesian-\(H\) tols allow for different displacement steps and IUPAC-2013 vs xtb isotope masses. Structural
gates: 15×15 finite symmetric Hessian, nonlinear rotor, 9 real modes,
\(n_{\mathrm{imag}}=0\).

Measured on the pin host (Release, `OMP_NUM_THREADS=1`):
\(|E_{\mathrm{ATV}}-E_{\mathrm{pin}}|=8.90\) meV,
\(\Delta\omega = 0.36/0.64/1.30/0.26\) cm⁻¹ (T2-bend / E / A1 / T2-stretch;
Td degeneracies unsplit),
\(|H_{C_x,C_x}-H_{\mathrm{pin}}|=1.60\times10^{-2}\) eV/Å².

### Perf

xtb printed wall **0.170 s** (1 thread). `/usr/bin/time` process wall
**0.43 s**. ATV `Hessian::run` wall **10.4 ms** →
\(T_{\mathrm{atv}}/T_{\mathrm{xtb}}\approx 0.061\le 10\) (vs printed wall).

### Gaps

- `--vip` / `--vea` ΔSCC IP/EA (`ipea-xtb-vip`)
- Polar-molecule residual vs water (~0.5 eV; same kernel hole as energy)
- Elements beyond H/C/N/O
- Open shell, PBC, ALPB
- Closed-form \(\partial^2 E/\partial R_i\partial R_j\)

## FP64 ground-state parity

Run `python regressions/semiempirical/ipea-xtb/polar.py --device cuda`.
The seven gradient cases use the same maximum shell residual threshold of
1e-13 e on both methods to resolve the weak normal forces. The public default
remains 1e-8 e. The ionization record runs once on CPU. In addition to the
xtb bounds above, compare energy, each force component and each atomic
charge at 1e-9 relative with zero absolute allowance. Reflection or a
Cartesian half turn fixing an atom requires an odd force component there
to vanish. Both methods apply the same roundoff projection at such sites.

The device calculation uses the GFN1 SCC driver with the IPEA contracted
basis, shell offsets, linear Klopman–Ohno denominator and switched D3
derivative. It forms the symmetric inverse square root of S once and
updates the S-orthonormal orbital basis after each diagonalization.
For gradients, one first-order correction removes occupied-to-virtual
leakage. For occupied i and virtual a the rotation is
\(C_a^T(HC_i-\epsilon_i SC_i)/(\epsilon_i-\epsilon_a)\).
Gaps within the square root of double precision machine epsilon in Hartree
retain the solver basis. The closed-shell identity \(W=PHP/2\) follows
from \(P=2 C_o C_o^T\) and \(C_o^T H C_o=\epsilon_o\). These products
use preallocated dense matrices and cost cubic time and quadratic storage.

For raw timings, set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS
to one, add the repository root to PYTHONPATH and run
`python benchmarks/compare/ipea-polar-xtb/time_point.py --parameters "$XTB_SHARE/param_ipea-xtb.txt"`
with xtb 6.8.0 on PATH. Use `--cuda` instead of the parameter argument to
alternate the two public methods. The default grid has 64 distorted waters.
The CLI time includes process startup. Its RMS criterion differs from the
maximum shell criterion, so these timings alone do not establish equal
convergence cost.
