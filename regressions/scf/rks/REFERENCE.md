# scf/rks

Each archived case keeps its own oracle record.

## Water LSDA grid and total energy

The live case is `rks.lsda.sto3g.energy` in `benchmarks/scf/bench_rks.py`.
Use neutral singlet water from `benchmarks/systems/hf.json`, Cartesian
STO-3G, Slater exchange and VWN5 correlation. Reproduce the external pin
[water_lsda.json](water_lsda.json) from the repository root with

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tools/pyscf_oracle/pin_scf.py rks \
  --geom water --basis sto-3g --xc 'LDA_X,LDA_C_VWN' --conv-tol 1e-12 \
  --rks-grid-diagnostics
```

PySCF 2.15.1 with libxc 7.2.2 printed `"converged": true`,
`"e_tot_ha": -74.73203885387369` and, for the final density,
`"ngrid": 10.000000203604419` and `"exc_ha": -8.875977902713409`.
Compare the numerical count to 1e-8 electrons and both energies to 1e-8 Ha
absolute. The level-3 Treutler–Ahlrichs grid uses NWChem pruning, original
Becke partitioning, Treutler radii adjustment and zero density cutoff.
MINAO, zero damping, DIIS space 8 from cycle 1, a 1e-8 gradient tolerance
and a 200-cycle cap match the live case.

PySCF `dft/numint.py::nr_rks` supplies the integrated count, XC energy
and potential matrix for both MINAO and final total densities. To replay
these fixed inputs on the native STO-3G contractions, let
$D_{ii}=1/\sqrt{S_{ii}}$ for native overlap $S$. PySCF normalizes each
contraction, so $\Phi_{Py}=\Phi_{native}D$. Pass $DP_{Py}D/2$ per spin to
the restricted grid engine and compare $DV_{native}D$ to each pinned
matrix (1e-8 Ha absolute per element). The transformation preserves the
point density. Compare the restricted batch energy densities (Ha/Bohr³)
and potentials (Ha) against `dft/libxc.py::eval_xc` to 1e-12 absolute.

For equal spins only the paramagnetic VWN channel contributes. With
$x=\sqrt{r_s}$ the potential is
$4\epsilon_x/3+\epsilon_c-x\epsilon_c'(x)/6$. This evaluates one channel
per point in linear time. Reuse the cached AO blocks for one final
physical build at the accepted density, including $J[P]$. Following
`dft/rks.py::energy_elec`, the total is
$\mathrm{Tr}(PH)+\mathrm{Tr}(PJ)/2+E_{xc}+E_{nuc}$.


### Device evaluation of the water pin

Use `cuda::scf::RKS` or `atomiverse.scf.CudaRKS` with the settings above.
Compare each of the three scalars to the matching CPU result at 1e-9
relative in FP64 in addition to the absolute PySCF bounds.

The grid follows PySCF `dft/gen_grid.py::get_partition`. Translate one
atomic template per element, multiply lower-triangle Becke switches in
pair order, and filter signed weights at $|w|>10^{-30}$. Within each
128-point tile, prefix ranks give local AO indices for columns with
$\max|\phi|>10^{-14}$. Zero padding gives fixed batch strides. For the
total density $P$ the row dot products of $\Phi P$ with $\Phi$ give
$\rho$. Reduce $w\rho$ and $w\rho\epsilon_{xc}$ separately because
the device LSDA kernel supplies energy per electron. Reduce
$\Phi^T\mathrm{diag}(wv_{xc})\Phi$ over tiles in fixed order for each
upper triangle element, then mirror it. This costs $O(Gn^2)$ for $G$
points and $n$ orbitals. Dense Coulomb contraction costs $O(n^4)$ and
uses the existing column-major ERIs directly as an $n^2$ square matrix.

The restricted grid uses libxc's total-density threshold for VWN5
($\rho \ge 10^{-15}$) and half-density threshold for Slater exchange
($\rho/2 > 10^{-15}$), in electrons per Bohr³. The plane-wave grid
retains its separate vacuum convention.

For CDIIS, divide the residual Gram matrix by its largest diagonal
entry when positive. This scales the quadratic objective by a constant
without changing the minimizing coefficients under $\sum_i c_i=1$.
The LU pivot check then measures dependence relative to the history
instead of rejecting small residuals near convergence. Each of the
$m^2$ assembly threads reads $m$ diagonal entries for history size $m$.

As in PySCF `scf/hf.py::kernel`, check the energy change and orbital
gradient, then diagonalize the physical Fock matrix once more. Require
both tests again at the updated density. The device retains the first
such density and its three physical scalars through the scheduled budget.


## Reference — H₂O / STO-3G restricted BLYP total energy

### Method

Restricted Kohn–Sham (RKS) with the pure GGA functional **BLYP**
(Becke-1988 exchange + Lee–Yang–Parr correlation), minimal STO-3G Gaussian
basis, single-point total electronic + nuclear-repulsion energy on a fixed
water geometry. Driven by the concrete `cpu::scf::RKS` method with
`XCType::BLYP` through the public Frame API.

BLYP is pure semi-local GGA: `hybrid_exchange_fraction(BLYP) = 0` (no exact
HF exchange). Building blocks `b88_exchange_spin` / `lyp_correlation` are
shared with the B3LYP semi-local mix; BLYP is the unit-weight composite
(B88 + LYP), not the hybrid recipe.

### Reference value

**E_BLYP/STO-3G(H₂O) = −75.277447482665 Hartree**

at the pin geometry below (cart=True, conv_tol=1e-12).

Source: offline PySCF **2.14.0** pin (`dft.RKS`, `xc='blyp'`). This is an
external-engine oracle value, not a golden snapshot of Atomiverse's own
output. The STO-3G basis is from W. J. Hehre, R. F. Stewart, J. A. Pople,
*J. Chem. Phys.* **51**, 2657 (1969), doi:10.1063/1.1672392. B88:
A. D. Becke, *Phys. Rev. A* **38**, 3098 (1988). LYP: C. Lee, W. Yang,
R. G. Parr, *Phys. Rev. B* **37**, 785 (1988); B. Miehlich et al.,
*Chem. Phys. Lett.* **157**, 200 (1989).

### Geometry

PySCF oracle preset `water` from `tools/pyscf_oracle/pin_scf.py` [Å]:

| Atom | x | y | z |
|---|---|---|---|
| O | 0.000000 | 0.000000 | 0.117300 |
| H | 0.000000 | 0.757200 | −0.469200 |
| H | 0.000000 | −0.757200 | −0.469200 |

Derived metrics: R(O–H) ≈ 0.9578 Å, ∠H–O–H ≈ 104.48°. The molecule sits in
a 20 Å cubic box (gas-phase; the box only supplies a non-degenerate cell
and does not enter the isolated-molecule SCF).

### Basis / angular convention

- Basis: **STO-3G**
- Angular: **Cartesian** (`cart=True` in PySCF; STO-3G has no d shells, so
  cart/sph is a no-op here but is recorded for protocol consistency)

### Convergence

- Ground-state SCF: `conv_tol = 1e-12` (oracle); Atomiverse uses
  `tol = 1e-10` with default MatchPySCF grid.

### Oracle: PySCF 2.14.0 (offline — nothing in CMake/ctest imports PySCF)

Interpreter: `~/work/.x86_64/bin/python` (pyscf **2.14.0**).

#### Exact command (pin helper)

```bash
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py rks \
  --geom water --basis sto-3g --xc blyp --conv-tol 1e-12
```

#### Pinned JSON excerpt (2026-07-23)

```json
{
  "basis": "sto-3g",
  "cart": true,
  "conv_tol": 1e-12,
  "converged": true,
  "e_tot_ha": -75.27744748266491,
  "geom": "water",
  "method": "rks",
  "pyscf": "2.14.0",
  "xc": "blyp"
}
```

### Tolerance and its rationale

**1 × 10⁻⁶ Ha.** Job gate for this pure-GGA total-energy case: with the
MatchPySCF grid and the same geometry/basis, Atomiverse's native B88+LYP
path is expected to track the PySCF total energy to micro-Hartree. The
window is the regression acceptance band, not a claim of machine-precision
identity of every intermediate.

### What is checked

`cpu::scf::RKS{XCType::BLYP, basis = STO3G}.run(frame)` converges
(`rks.converged()`) and the total energy `rks.energy()` [Hartree] (or
equivalently `frame.meta.get(kEnergy)` [eV] converted via
`units::kHartreeInEv`) lies within 1 × 10⁻⁶ Ha of the pinned
−75.277447482665 Ha. Non-convergence, a non-finite energy, or an
out-of-tolerance value exits non-zero with `got / want / tol`.


## Reference — H₂O / def2-SVP restricted B3LYP total energy (fused-JK path)

### Method

Closed-shell restricted Kohn–Sham **B3LYP** global hybrid on a fixed water
geometry in the def2-SVP Gaussian basis (spherical 5d). The restricted-hybrid
Fock matrix is

\[
F = H_{\text{core}} + J[P] - \tfrac{1}{2}\,\alpha_{\text{hf}}\,K[P] + V_{xc}[\rho],
\qquad \alpha_{\text{hf}} = 0.20,
\]

which is exactly the branch spec **scf-review-06-scf-perf** fuses into a single
`ShellBlockPairList` sweep (`jk_rhf`, one-pass bare J + bare K). This
regression runs TODAY on the two-pass `g_rhf` + `k` path and must keep
reproducing the pinned energy after the fused path lands — the fusion is
algebraically exact (≤1e-12 Ha per-element Fock invariant, ac-003).

def2-SVP places a spherical **d-shell on oxygen**, so the run exercises d-block
exchange quartets — the exact 8-fold permutation multiplicity-unpack the
≤1e-12 fused-JK gate guards against.

Concrete public API (no Config bag, no factory, Frame I/O only):

```cpp
cpu::scf::RKS rks(cpu::scf::BasisSet::Def2SVP, cpu::scf::XCType::B3LYP);
rks.tol = 1e-10;
rks.max_iter = 200;
rks.run(frame);
double e_ha = rks.energy();   // Hartree
```

### Reference value

| Quantity | Value [Hartree] |
|---|---|
| **E_B3LYP total** | **−76.35814183099154** |

### Geometry

PySCF oracle preset `water` from `tools/pyscf_oracle/pin_scf.py` [Å]:

| Atom | x | y | z |
|---|---|---|---|
| O | 0.000000 | 0.000000 | 0.117300 |
| H | 0.000000 | 0.757200 | −0.469200 |
| H | 0.000000 | −0.757200 | −0.469200 |

20 Å cubic box (gas-phase cell only; does not enter the isolated-molecule SCF).

### Basis / angular convention

- Basis: **def2-SVP**
- Angular: **spherical** (`cart=False`; def2 bases are defined with real
  spherical harmonics — 5d on oxygen). Atomiverse `BasisSet::Def2SVP` is
  spherical and runs the c2s sandwich + Fock-build bridge, matching PySCF's
  `cart=False`.

### Convergence / grid

- Oracle SCF: `conv_tol = 1e-12`
- Atomiverse: `tol = 1e-10`, default RKS grid **MatchPySCF** (reproduces
  PySCF's default DFT grid, level = 3).

### Oracle: PySCF 2.14.0 (offline — nothing in CMake/ctest imports PySCF)

Interpreter: `~/work/.x86_64/bin/python` (pyscf **2.14.0**). Captured
**2026-07-24**.

#### Exact command (pin helper)

```bash
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py rks \
  --geom water --basis def2-svp --xc b3lyp --conv-tol 1e-12
```

(`rks` builds `dft.RKS(mol)` with `mf.xc = 'b3lyp'`; def2-SVP ⇒ `cart=False`.)

#### Verbatim twin of the call sequence

```bash
~/work/.x86_64/bin/python - <<'EOF'
from pyscf import gto, dft
mol = gto.M(
    atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
    basis="def2-svp",
    unit="Angstrom",
    cart=False,
    verbose=0,
)
mf = dft.RKS(mol, xc="B3LYP")
mf.conv_tol = 1e-12
e = mf.kernel()
print("E_RKS = %.14f Ha  converged=%s" % (e, mf.converged))
EOF
```

#### Pinned JSON (2026-07-24)

```json
{
  "basis": "def2-svp",
  "cart": false,
  "charge": 0,
  "conv_tol": 1e-12,
  "converged": true,
  "e_tot_ha": -76.35814183099154,
  "geom": "water",
  "method": "rks",
  "nao": 24,
  "natm": 3,
  "ok": true,
  "pyscf": "2.14.0",
  "spin": 0,
  "xc": "b3lyp"
}
```

### Tolerance and its rationale

**|E − (−76.35814183099154)| ≤ 1 × 10⁻⁶ Ha** (ac-006).

Rationale: with the MatchPySCF grid and the same geometry / basis / functional,
Atomiverse tracks the PySCF B3LYP total energy to **micro-Hartree** — the pure
HF def2-SVP link already matches PySCF to 1e-8 Ha (`h2o_rhf_def2svp_sph`), and
the B3LYP grid XC term adds no cross-code drift beyond machine noise on this
grid. **Verified before hard-coding:** the Atomiverse run reproduces the pin at
`|diff| = 1.78e-12 Ha` (2026-07-24, worktree build). The 1e-6 Ha gate is a
conservative honest band; the fused-JK path must reproduce it byte-compatibly
(algebraic identity, not a re-derivation).

### What is checked

`cpu::scf::RKS{XCType::B3LYP}` with `BasisSet::Def2SVP` converges the restricted
hybrid KS reference, reports a finite energy, and matches the hard-coded PySCF
`e_tot_ha` within 1e-6 Ha. Runs ≤ 60 s single-CPU. No live PySCF call / no
subprocess at ctest time.

### Literature pointers (method, not numbers)

- A. D. Becke, *J. Chem. Phys.* **98**, 5648 (1993) — B3LYP hybrid form,
  α_hf = 0.20 (PySCF `xc='B3LYP'` parameterization).
- P. J. Stephens et al., *J. Phys. Chem.* **98**, 11623 (1994) — B3LYP with
  VWN correlation as used in practice.
- F. Weigend, R. Ahlrichs, *Phys. Chem. Chem. Phys.* **7**, 3297 (2005) —
  def2-SVP basis.
- G. B. Bacskay, *Chem. Phys.* **61**, 385 (1981) — direct-SCF J+K assembly.
- Q. Sun et al., *WIREs Comput. Mol. Sci.* **8**, e1340 (2018) — PySCF.


## `cam-b3lyp-h2-sto3g`

H₂ / STO-3G Cartesian closed-shell **CAM-B3LYP** energy foothold.

### Geometry

| Atom | x / Å | y / Å | z / Å |
| ---- | ----- | ----- | ----- |
| H    | 0     | 0     | 0     |
| H    | 0     | 0     | 0.74  |

Same as `tools/pyscf_oracle/pin_scf.py` preset `h2`.

### Oracle

- **Code:** PySCF 2.14.0 + libcint (offline; never imported by ctest)
- **Date:** 2026-08-17
- **Command:**

```bash
python3 - <<'PY'
from pyscf import gto, dft
mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g',
            unit='Angstrom', cart=True, verbose=0)
mf = dft.RKS(mol)
## Same mix as ATV v1: B3LYP semi-local + Yanai (α,β,μ)=(0.19,0.46,0.33)
## on K[1/r] and K[erf(μ r)/r]. LR_HF is erf (libxc/PySCF convention).
mf.xc = ('0.19*HF + 0.46*LR_HF(0.33) + 0.08*LDA_X + 0.72*GGA_X_B88 '
         '+ 0.19*LDA_C_VWN_RPA + 0.81*GGA_C_LYP')
print(mf.kernel())
PY
```

- **Printed energy:** `-1.3067931936345114` Ha
- **Tolerance:** \(1\times 10^{-6}\) Ha

This is **not** stock libxc `cam-b3lyp` (that uses range-separated ITYH
B88 and prints `-1.1561638628742086` Ha on the same geometry). v1 reuses
the existing B3LYP semi-local kernels and only adds the erf-attenuated
exact-exchange operator.

### Product path

`cpu::scf::RKS{XCType::CAMB3LYP}` + `run(frame)`.


## Reference — H₂O / STO-3G restricted B2PLYP double-hybrid total energy

### Method

Restricted Kohn–Sham double hybrid **B2PLYP** (Grimme, *J. Chem. Phys.*
**124**, 034108 (2006), doi:10.1063/1.2148954) on a fixed water geometry in
the STO-3G Gaussian basis:

\[
E_{\mathrm{xc}}
  = (1-a_x)\,E_x^{\mathrm{B88}}
  + a_x\,E_x^{\mathrm{HF}}
  + (1-a_c)\,E_c^{\mathrm{LYP}}
  + a_c\,E_c^{\mathrm{MP2}},
\qquad a_x = 0.53,\quad a_c = 0.27.
\]

Concrete public API (no Config bag, no factory):

```cpp
const auto xc = ATV::cpu::xc::XCType::B2PLYP;
ATV::cpu::scf::RKS rks(ATV::cpu::scf::BasisSet::STO3G, xc);
ATV::cpu::scf::MP2<decltype(rks)> mp2{rks};
mp2.os_scale = mp2.ss_scale = ATV::cpu::xc::hybrid_pt2_fraction(xc);
auto dh = mp2.run(frame);   // dh.e_tot [Ha] = E_KS + a_c * E_MP2
```

- Hybrid KS semi-local part: `0.47 * B88 + 0.73 * LYP` via `evaluate_xc`.
- Exact exchange fraction: `hybrid_exchange_fraction(B2PLYP) = 0.53`.
- PT2 scale: `hybrid_pt2_fraction(B2PLYP) = 0.27`, applied through
  `os_scale` / `ss_scale` so both spin channels share a_c.
- MP2 is the closed-shell canonical RMP2 kernel on the converged KS orbitals
  and orbital energies (same composition as offline PySCF `mp.MP2(mf)`).

### Reference values

| Quantity | Value [Hartree] |
|---|---|
| E_KS (hybrid only) | −75.198832360592 |
| E_MP2 (unscaled) | −0.044726379786 |
| a_c · E_MP2 | −0.012076122542 |
| **E_B2PLYP total** | **−75.210908483134** |

at the pin geometry below (cart=True, conv_tol=1e-12).

Source: offline PySCF **2.14.0** pin. Hosted libxc in this environment does
not register a named `B2PLYP` composite, so the hybrid-KS part is composed as
`0.53*HF + 0.47*GGA_X_B88 + 0.73*GGA_C_LYP` and PT2 is
`a_c * mp.MP2(mf).e_corr` offline. External-engine oracle — not a golden
snapshot of Atomiverse output.

### Geometry

PySCF oracle preset `water` from `tools/pyscf_oracle/pin_scf.py` [Å]:

| Atom | x | y | z |
|---|---|---|---|
| O | 0.000000 | 0.000000 | 0.117300 |
| H | 0.000000 | 0.757200 | −0.469200 |
| H | 0.000000 | −0.757200 | −0.469200 |

20 Å cubic box (gas-phase cell only; does not enter the isolated-molecule SCF).

### Basis / angular convention

- Basis: **STO-3G**
- Angular: **Cartesian** (`cart=True`; STO-3G has no d shells)

### Convergence

- Oracle SCF: `conv_tol = 1e-12`
- Atomiverse: `tol = 1e-10`, default MatchPySCF grid

### Oracle: PySCF 2.14.0 (offline — nothing in CMake/ctest imports PySCF)

Interpreter: `~/work/.x86_64/bin/python` (pyscf **2.14.0**).

#### Exact command (pin helper)

```bash
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py b2plyp \
  --geom water --basis sto-3g --conv-tol 1e-12
```

#### Pinned JSON excerpt (2026-07-23)

```json
{
  "a_c": 0.27,
  "a_x": 0.53,
  "basis": "sto-3g",
  "cart": true,
  "conv_tol": 1e-12,
  "converged": true,
  "e_corr_ha": -0.012076122542341092,
  "e_corr_mp2_ha": -0.044726379786448486,
  "e_corr_pt2_ha": -0.012076122542341092,
  "e_ks_ha": -75.19883236059151,
  "e_tot_ha": -75.21090848313385,
  "geom": "water",
  "method": "b2plyp",
  "pyscf": "2.14.0",
  "xc": "0.53*HF + 0.47*GGA_X_B88 + 0.73*GGA_C_LYP"
}
```

#### Python replay with PySCF 2.15.1

Run `python -B tools/pyscf_oracle/pin_scf.py b2plyp --geom water --basis sto-3g --conv-tol 1e-12`
with one OpenMP and BLAS thread. PySCF 2.15.1 printed these Hartree values
for the same input (`dft/rks.py:get_veff`, then `mp/mp2.py:kernel`).

```json
{"e_ks_ha":-75.19883236059154,"e_corr_os_ha":-0.042201144205103805,"e_corr_ss_ha":-0.002525235581344494,"e_corr_mp2_ha":-0.0447263797864483,"e_corr_ha":-0.012076122542341042,"e_tot_ha":-75.21090848313388}
```

The [Python example](../../../docs/user-guide/python.md) uses
`RKS.b2plyp(frame)` with `tol=1e-12`. Check each energy within 1e-6 Ha
and both identities below within 1e-12 Ha. The electronic Frame holds
the correlated total in eV.

### Tolerance and its rationale

**1 × 10⁻⁶ Ha** on e_ks, e_mp2 (unscaled), a_c·E_MP2, and e_tot. Job gate for
this double-hybrid total-energy case: with the MatchPySCF grid and the same
geometry/basis, Atomiverse is expected to track the composed PySCF B2PLYP
energy to micro-Hartree.

### What is checked

`MP2<RKS>` with `os_scale = ss_scale = 0.27` and
`mp2.run(frame)` converges the hybrid KS reference, reports finite energies, and
matches the pinned e_ks / unscaled MP2 / PT2 / e_tot within 1e-6 Ha.
Reconstructs `e_corr == a_c * (e_corr_os + e_corr_ss)` and
`e_tot == e_ks + e_corr`.

### Performance

Fair wall-time vs offline PySCF (same geom/basis/method class; median of ≥3
runs). Protocol: `tools/pyscf_oracle/fair_bench.py`.

```bash
## OMP_NUM_THREADS=1 for a fair single-thread A/B on this tiny system
export OMP_NUM_THREADS=1 OMP_PROC_BIND=close
export LD_LIBRARY_PATH="$LIBRARY_PATH:$LD_LIBRARY_PATH"
~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
  --method b2plyp --geom water --basis sto-3g --repeat 3 --max-ratio 10 \
  -- ./build/regressions/reg_b2plyp-h2o
```

| T_pyscf median [s] | T_atv median [s] | ratio T_atv/T_pyscf | within_10x |
|---|---|---|---|
| 0.291 | 0.509 | **1.75** | ✓ |

Worktree bench (2026-07-23): `ratio_atv_over_pyscf = 1.7475`, `within_10x = true`.
No optimize pass required (ratio ≤ 10).


## Reference — H₂O RKS-LSDA/STO-3G nuclear Hessian

### Method

Nuclear Hessian of the restricted Kohn–Sham energy via central finite
difference of the **analytic** RKS nuclear forces (`RKS::forces` / KS
gradient with grid-response XC), LSDA (Slater–VWN5) / STO-3G on water.
Public API: `cpu::scf::Hessian<cpu::scf::RKS>{rks}.run(frame)`. Observable is the
dense Cartesian Hessian in eV/Å² (Frame/vib contract).

Full analytic CPKS (PySCF `hessian.RKS` closed form with nuclear XC second
derivatives) is a follow-up; the offline product pin uses the **same
algorithm class** as Atomiverse (FD of analytic RKS gradients), matching
the ROHF Hessian product path. PySCF's analytic `mf.Hessian().kernel()`
differs from this FD twin by \(\lesssim 4\cdot 10^{-2}\) eV/Å² at
\(h=10^{-4}\) Bohr (recorded below for cross-check only).

### Geometry

PySCF oracle preset `water` from `tools/pyscf_oracle/pin_scf.py` [Å]:

| Atom | x | y | z |
|---|---|---|---|
| O | 0.000000 | 0.000000 | 0.117300 |
| H | 0.000000 | 0.757200 | −0.469200 |
| H | 0.000000 | −0.757200 | −0.469200 |

20 Å cubic box (gas phase; the box does not enter the molecular SCF).

### Pinned PySCF oracle (FD of analytic RKS gradients)

PySCF **2.14.0** (`~/work/.x86_64/bin/python`), run 2026-07-23. Central FD
of `mf.nuc_grad_method().kernel()`, step \(h = 10^{-4}\) Bohr, symmetrized,
converted to eV/Å² with Atomiverse CODATA factors
(`kHartreeInEv = 27.211386245988`, `kBohrInAngstrom = 0.529177210903`):

```python
import numpy as np
from pyscf import gto, dft

HA_TO_EV = 27.211386245988
BOHR_IN_A = 0.529177210903
to_ev_a2 = HA_TO_EV / (BOHR_IN_A**2)

mol0 = gto.M(atom="""
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
""", basis="sto-3g", cart=True, unit="Angstrom", verbose=0)
mf0 = dft.RKS(mol0); mf0.xc = "LDA,VWN"; mf0.conv_tol = 1e-12
e0 = mf0.kernel()                       # -74.732038853874 Ha
coords = mol0.atom_coords().copy()
h = 1e-4
H = np.zeros((3, 3, 3, 3))
for A in range(3):
    for i in range(3):
        def g_at(delta, A=A, i=i):
            c = coords.copy(); c[A, i] += delta
            mol = mol0.copy(); mol.set_geom_(c, unit="Bohr"); mol.build(0, 0)
            mf = dft.RKS(mol); mf.xc = "LDA,VWN"; mf.conv_tol = 1e-12
            mf.kernel()
            return mf.nuc_grad_method().kernel()
        gp, gm = g_at(+h), g_at(-h)
        H[A, :, i, :] = (gp - gm) / (2 * h)
flat = np.zeros((9, 9))
for A in range(3):
    for i in range(3):
        for B in range(3):
            for j in range(3):
                flat[3 * A + i, 3 * B + j] = H[A, B, i, j]
flat = 0.5 * (flat + flat.T)
H_ev = flat * to_ev_a2
```

Cross-check (not the product gate): PySCF analytic `mf.Hessian().kernel()`
at the same geometry differs from this FD twin by at most
\(4.34\cdot 10^{-2}\) eV/Å² (max element abs).

Reference energy (not the product gate): \(E_{\mathrm{RKS}} = -74.732038853874\) Ha.

Gated Cartesian elements (eV/Å²) — FD twin pin:

| (row, col) | Value [eV/Å²] |
|---|---|
| \(H_{xx}(0,0)\) | −9.632120712096 |
| \(H_{yy}(1,1)\) | +89.527387528595 |
| \(H_{zz}(2,2)\) | +54.829425918251 |
| \(H_{xx}(0,3)\) | +4.820104284662 |
| \(H_{xx}(0,6)\) | +4.820104284678 |
| \(H_{yy}(1,4)\) | −44.758907247881 |
| \(H_{yz}(1,5)\) | +38.397479554108 |
| \(H_{yy}(1,7)\) | −44.758906500277 |
| \(H_{yz}(1,8)\) | −38.397479301244 |
| \(H_{zz}(2,5)\) | −27.417403943596 |
| \(H_{yy}(4,4)\) | +47.406667576594 |
| \(H_{zz}(5,5)\) | +26.895192808433 |
| \(H_{yy}(7,7)\) | +47.406666805220 |
| \(H_{zz}(8,8)\) | +26.895192389626 |

### Python replay and moving-grid comparison

From the repository root, run the independent pin and the public comparison
with PySCF 2.15.1 and an HF-enabled Python installation.

```bash
python tools/pyscf_oracle/pin_ks_hessian.py --cases water --mode both
python -m benchmarks.compare.ks_hessian --system water --threads 4
```

`hessian_2.14.0.json` transcribes the 14 archived (row, column, eV/Å²)
triples and reference energy above. The energy must agree within
1e-6 Ha. `hessian_2.15.1.jsonl` records two independent PySCF runs.
Both replay modes use `pyscf.tools.finite_diff.kernel` for displacements,
differencing and symmetrization. The archived mode supplies a gradient
scanner that starts each SCF afresh with the default gradient. The matched
calculation uses `mf.nuc_grad_method()` with grid response enabled, level 3 and no density
pruning. Its scanner reuses the preceding solution. The Python call
`scf.Hessian(rks).run(frame)` uses MINAO for the reference and
a fresh MINAO guess at each displacement.

Compare every entry of the 9 × 9 matrix to the live moving-grid result
within 0.02 eV/Å². Require a maximum antisymmetric residual of 1e-8 eV/Å²
and reject a sign-reversed matrix. The benchmark row
`rks.lsda.sto3g.hessian` also exercises ethane.

### Tolerance and its rationale

**2e-2 eV/Å² per gated element.** Atomiverse and the oracle share the same
algorithm class (FD of analytic RKS gradients/forces, \(h = 10^{-4}\) Bohr),
but the KS integration grids are not bit-identical: Atomiverse
`MatchPySCF` builds 33632 points on this water/STO-3G case while PySCF
`level=3` builds 33704. That residual is visible as \(\sim 2\cdot 10^{-3}\)
eV/Å on the analytic forces and propagates through the FD step into
\(\sim 10^{-2}\) eV/Å² on Hessian elements. The product gate is set at
\(2\cdot 10^{-2}\) (2× that floor) so it still catches sign/factor errors
on stiff blocks (\(\sim 10^2\) eV/Å²) without demanding bit-identical grids.
A full CPKS twin of PySCF `hessian.RKS` at 1e-5 eV/Å² is a follow-up.

### Fair wall-time (offline; not ctest)

Fair twin: Atomiverse `RKS::hessian` (18 force evaluations) vs PySCF loop of
18 RKS analytic gradients (same FD skeleton, \(h=10^{-4}\) Bohr). Analytic
`hessian.RKS` is a different algorithm (closed form, median ~0.094 s) and is
**not** the fair wall twin for this product path.

Recorded 2026-07-23 (`OMP_NUM_THREADS=8`, Release build):

| Side | Median wall [s] |
|---|---|
| Atomiverse `reg_rks-hessian-h2o-sto3g` | 3.138 |
| PySCF FD twin (18× RKS + `nuc_grad`) | 1.019 |
| ratio \(T_{\mathrm{atv}}/T_{\mathrm{pyscf,FD}}\) | **3.08** |
| within_10x | **true** |
| PySCF analytic `Hessian().kernel()` (cross-check only) | 0.094 |
| ratio vs analytic kernel (unfair) | 33.4 |

### References

- B. G. Johnson, J. A. Pople, P. M. W. Gill, M. J. Frisch,
  *Chem. Phys. Lett.* **220**, 377 (1994) — analytic DFT second derivatives
  (target closed form; this product ships FD of analytic forces).
- PySCF `hessian.rks` / `grad.rks` — external oracle engines.

### What is checked

`cpu::scf::RKS{XCType::LSDA}` with `basis = STO3G`, `tol = 1e-12` →
`rks.hessian(frame)` returns a 9×9 Hessian in eV/Å². Product gate: gated
elements above within **2e-2 eV/Å²** of the pinned PySCF FD twin; failure
prints got / want / tol and exits non-zero. ≤ 60 s, single node.

## `custom-xc-water` — external XC energy and all force components

- **oracle:** external — PySCF 2.14.0, actual output in
  `tools/pyscf_oracle/inputs/xc-extension/water.json`.
- **input / reproduction:** [external XC example](../../../examples/extensions/xc/README.md),
  `0.8*LDA_X,`, STO-3G Cartesian, grid level 3, SCF tolerance 1e-12 Ha.
- **quantity:** total energy and complete nuclear gradient, pins copied verbatim
  into `examples/extensions/xc/pins.h`, F = −gradient converted to eV/Å.
- **tolerances (declared before ATV run):** 1e-6 Ha energy; 2e-5 Ha/Bohr per
  force component for the independently known grid pruning/response difference.
- **consumer:** external `ScaledSlater` subclass; public headers only, same
  molecular grid/Fock/analytic-force implementation as built-in XC. One CPU thread.

## Water chain PBE0 total energy

The [PySCF 2.15.1 record](water_chain16_pbe0.json) contains the input,
resolved settings and returned energy for `rks.pbe0.def2svp.energy`.
Reproduce it from the repository root with the benchmark dependencies
and PySCF 2.15.1 installed.

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 python -B - <<'PY'
import json
import pyscf
from benchmarks.scf.dft import row, pyscf_adapter

assert pyscf.__version__ == "2.15.1"
r = row("RKS", "PBE0", "energy", ["water_chain16"], basis="def2-SVP")
s = r.systems[0]
p = next(p for p in r.participants if p.id == r.reference)
result = pyscf_adapter(r, s, p, 8)()
print(json.dumps(dict(program="PySCF", version=pyscf.__version__,
                      system=s.model_dump(), model=r.model,
                      energy_hartree=result["observables"]["energy_hartree"],
                      resolved=result["metadata"]["resolved_settings"]), allow_nan=False))
PY
```

PySCF printed `"energy_hartree": -1220.3961811397876` and
`"iterations": 13`. The neutral singlet has 160 electrons and 384 spherical
def2-SVP AOs. The level-3 grid uses Treutler–Ahlrichs radial points, NWChem
pruning, Treutler radii adjustment, original Becke partitioning and zero
small-density cutoff. From MINAO, use eight DIIS vectors starting at cycle
1, no damping, at most 200 cycles, 1e-12 Ha energy and 1e-8 gradient
thresholds. Compare the returned energy after PySCF's extra diagonalization
to 1e-8 Ha absolute. Atomiverse retains the strict full commutator check.

For spin-summed density P, PySCF `dft/rks.py` (`get_veff`, `energy_elec`)
uses H + J − K/8 + Vxc and total energy
Tr(PH) + Tr(PJ)/2 − Tr(PK)/16 + Exc + Enuc. The grid supplies 75% PBE
exchange and full PBE correlation. The 4000 MB budget selects direct J/K
for this chain. The restricted KS build screens density increments at
1e-16 to limit drift in the Coulomb trace. Core, Coulomb and weighted grid
reductions sum eight products pairwise and carry Neumaier compensation
between groups. This takes linear work in the number of products and
constant extra space per thread. It preserves small terms when larger
contributions cancel between successive physical energies.

### Spherical MINAO projection

For the spherical target, transform the Cartesian target index of the
cross overlap with the transpose of the Cartesian-to-spherical matrix
before solving in the target overlap metric. The density trace is
independent of AO normalization. On the unit test water geometry,
PySCF printed `2.15.1 9.986265399988273` for the following calculation.
Compare Tr(PS) within 1e-9 electrons.

```python
import pyscf,numpy as np
from pyscf import gto,scf
m=gto.M(atom="O 0 0 0.117; H 0 0.757 -0.468; H 0 -0.757 -0.468",basis="def2-SVP",cart=False)
p=scf.hf.init_guess_by_minao(m)
print(pyscf.__version__,np.trace(p@m.intor("int1e_ovlp")))
```

## Molecular KS acceptance matrix

From the repository root with PySCF 2.15.1 and the benchmark dependencies installed, run

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 python -m tools.pyscf_oracle.pin_ks
```

Each row and system identify the inputs in `benchmarks/scf/bench_rks.py`,
`benchmarks/scf/bench_uks.py`
and `benchmarks/systems/{dft,hf}.json`. The adapter in `benchmarks/scf/dft.py`
uses MINAO, level 3 quadrature without density removal, energy tolerance
1e-12 Ha and orbital gradient tolerance 1e-8. WB97M omits VV10 and dispersion.
The force vectors are the negative PySCF gradients with full grid response,
in input order. Compare every component within 1e-6 Ha/Bohr and every total
energy within 1e-8 Ha, including force calls. The LSDA water grid diagnostics
use absolute tolerances of 1e-8 electrons and 1e-8 Ha.

To check both spin modes, start in a clean checkout with an HF-enabled Python
build at `$B`. Set `$OUT` to a new absolute directory outside the checkout.
Attestation can relink the extension, so copy it afterwards.

```sh
python -m benchmarks attest-build --build-dir "$B" --out "$OUT/receipt.json"
cp -R python "$OUT/python"
cp "$B"/_atomiverse*.so "$OUT/python/src/atomiverse/"
export PYTHONPATH="$OUT/python/src:${PYTHONPATH:-}"
python - "$OUT" <<'PY'
import sys
from pathlib import Path

from benchmarks.__main__ import catalog_check, methods
from benchmarks.framework.execution import run_campaign
from benchmarks.framework.reporting import report, roadmap_status
from benchmarks.scf.bench_rks import SPEC as RKS
from benchmarks.scf.bench_uks import SPEC as UKS

out = Path(sys.argv[1])
catalog = catalog_check(methods())
selected = [RKS, UKS]
ids = {row.capability for method in selected for row in method.rows}
catalog["capabilities"] = [c for c in catalog["capabilities"] if c["id"] in ids]
for cap in catalog["capabilities"]:
    assert sorted(cap["rows"]) == sorted(cap["cpu_rows"])

bundle = run_campaign(
    selected, tier="acceptance", threads=8, repeats=1, warmup=1, timeout=600,
    build_receipt=out / "receipt.json", out=out / "acceptance",
    root=Path.cwd(), catalog=catalog,
)
report(bundle, out / "acceptance", snapshot=False)
for status in roadmap_status(bundle):
    if status["backend"] == "cpu":
        print(status["capability_id"], status["mark"], status["reason"])
        assert status["mark"] == "✓"
PY
python -m benchmarks validate --input "$OUT/acceptance/results.json"
```

PySCF 2.15.1 output, restricted to the identifiers and observables for this method

```jsonl
{"row": "rks.wb97m.def2tzvppd.energy", "system": "wb97m_water", "energy_hartree": -76.47872177441538}
{"row": "rks.wb97m.def2tzvppd.forces", "system": "wb97m_water", "energy_hartree": -76.47872177441525, "forces_hartree_per_bohr": [[-0.008736238132627916, 0.00038104217315604316, 0.0027763763185764123], [0.010433974493417875, 0.003332010102165217, -0.0025664696903750506], [-0.0016977363608075002, -0.0037130522753230366, -0.00020990662819975192]]}
{"row": "rks.lsda.sto3g.energy", "system": "water", "energy_hartree": -74.73203885387369, "grid_electrons": 10.000000203604417, "grid_xc_hartree": -8.875977902713592}
{"row": "rks.pbe.sto3g.energy", "system": "water", "energy_hartree": -75.22556669754537}
{"row": "rks.pbesol.sto3g.energy", "system": "water", "energy_hartree": -74.96521729694445}
{"row": "rks.revpbe.sto3g.energy", "system": "water", "energy_hartree": -75.29411437973256}
{"row": "rks.rpbe.sto3g.energy", "system": "water", "energy_hartree": -75.31429668996138}
{"row": "rks.pw86pbe.sto3g.energy", "system": "water", "energy_hartree": -75.34113157357292}
{"row": "rks.blyp.sto3g.energy", "system": "water", "energy_hartree": -75.27744748266494}
{"row": "rks.b3lyp.sto3g.energy", "system": "water", "energy_hartree": -75.31252188646765}
{"row": "rks.pbe0.sto3g.energy", "system": "water", "energy_hartree": -75.24570061440456}
{"row": "rks.camb3lyp.sto3g.energy", "system": "water", "energy_hartree": -75.27970067275126}
{"row": "rks.pbe.sto3g.forces", "system": "h2_stretched", "energy_hartree": -1.1352051691613916, "forces_hartree_per_bohr": [[-1.6366301958205767e-18, -1.7322086416303927e-18, 0.09204168999304674], [1.6366301958205763e-18, 1.7322086416303929e-18, -0.09204168999304674]]}
{"row": "rks.pbe.sto3g.forces", "system": "water", "energy_hartree": -75.22556669754545, "forces_hartree_per_bohr": [[1.5866472549076041e-16, 1.6566609195578508e-15, 0.11962207052688711], [-1.1063046839219282e-16, 0.05262093297607917, -0.05981103526344311], [-5.012808283950983e-17, -0.052620932976079615, -0.05981103526344578]]}
{"row": "rks.pbe0.sto3g.forces", "system": "h2_stretched", "energy_hartree": -1.1351795877872861, "forces_hartree_per_bohr": [[-3.134321782031712e-19, 3.2208143277404305e-19, 0.10060382085346686], [3.13432178203171e-19, -3.220814327740426e-19, -0.10060382085346697]]}
{"row": "rks.pbe0.sto3g.forces", "system": "water", "energy_hartree": -75.24570061440456, "forces_hartree_per_bohr": [[6.395196128733881e-17, -3.0600522116230877e-15, 0.09995115547312716], [-8.290033618525148e-17, 0.04233091680996681, -0.049975577736566024], [1.7212678657535735e-17, -0.042330916809962815, -0.04997557773656247]]}
{"row": "rks.camb3lyp.sto3g.forces", "system": "h2_stretched", "energy_hartree": -1.1368725622826465, "forces_hartree_per_bohr": [[-7.585484034887372e-19, 3.469815749737842e-19, 0.1011672516564408], [7.585484034887368e-19, -3.4698157497378406e-19, -0.10116725165644114]]}
{"row": "rks.camb3lyp.sto3g.forces", "system": "water", "energy_hartree": -75.2797006727513, "forces_hartree_per_bohr": [[9.104652242212395e-17, 3.469446951953614e-16, 0.10091729273179606], [1.6229395175300312e-17, 0.04477657660026413, -0.05045864636589692], [-1.1421653038264311e-16, -0.044776576600265905, -0.05045864636589692]]}
{"row": "rks.pbesol.sto3g.forces", "system": "water_asymmetric", "energy_hartree": -74.95612841908854, "forces_hartree_per_bohr": [[-0.052890327671473836, 0.05059528818975689, -0.045415696761442526], [0.07222110137770121, -0.0053807591032351, 0.003386466934255039], [-0.019330773706229376, -0.045214529086525346, 0.042029229827184045]]}
{"row": "rks.revpbe.sto3g.forces", "system": "water_asymmetric", "energy_hartree": -75.28696309012899, "forces_hartree_per_bohr": [[-0.05353884103943385, 0.04606076458884267, -0.04122880299717435], [0.07498644436155666, -0.003804357797803304, 0.0018761726817539959], [-0.02144760332212603, -0.04225640679103959, 0.03935263031542169]]}
{"row": "rks.rpbe.sto3g.forces", "system": "water_asymmetric", "energy_hartree": -75.30738757910967, "forces_hartree_per_bohr": [[-0.053673767582399834, 0.04558372405719169, -0.04078678163750116], [0.07529186253106324, -0.0036030907317479155, 0.0016842054712349341], [-0.02161809494866329, -0.04198063332544244, 0.039102576166266]]}
{"row": "rks.pw86pbe.sto3g.forces", "system": "water_asymmetric", "energy_hartree": -75.33383026620511, "forces_hartree_per_bohr": [[-0.05306983391564468, 0.045715670586129686, -0.04092566055393476], [0.07516238826648469, -0.003978140072207648, 0.0020358064076868576], [-0.022092554350842564, -0.04173753051392337, 0.038889854146249236]]}
{"row": "rks.pbe.def2svp.energy", "system": "water", "energy_hartree": -76.27200096169615}
{"row": "rks.pbe.def2svp.forces", "system": "water", "energy_hartree": -76.27200096169632, "forces_hartree_per_bohr": [[1.8690916078769237e-16, 2.087110943330244e-15, 0.022932255068022656], [-2.1153833993821266e-17, 0.010650141689516612, -0.011466127534013326], [-1.5967413977581363e-16, -0.010650141689517945, -0.011466127534012216]]}
{"row": "rks.pbe.def2svp.forces", "system": "water_asymmetric", "energy_hartree": -76.24668376597091, "forces_hartree_per_bohr": [[-0.021318577671144756, 0.0793487075959014, -0.07256236184709719], [0.018109734744767403, -0.02325258142984965, 0.021005610286820908], [0.0032088429263745777, -0.056096126166055305, 0.051556751560272174]]}
{"row": "rks.pbe0.def2svp.energy", "system": "water", "energy_hartree": -76.2762643652696}
{"row": "rks.pbe0.def2svp.forces", "system": "water", "energy_hartree": -76.27626436526972, "forces_hartree_per_bohr": [[1.4322723386824472e-16, 1.2221457041708783e-15, 0.008160623187188243], [-7.823872467085204e-17, 0.0024304294409516203, -0.00408031159358857], [-6.106530404858509e-17, -0.0024304294409525085, -0.004080311593590791]]}
{"row": "rks.pbe0.def2svp.forces", "system": "water_asymmetric", "energy_hartree": -76.24531945077077, "forces_hartree_per_bohr": [[-0.017463650242445006, 0.09400836267775725, -0.08613779627029094], [0.009823431379443637, -0.029509401426968118, 0.026943645480869693], [0.007640218863001147, -0.06449896125078491, 0.05919415078942114]]}
{"row": "rks.camb3lyp.def2svp.energy", "system": "water", "energy_hartree": -76.3297588141098}
{"row": "rks.camb3lyp.def2svp.forces", "system": "water", "energy_hartree": -76.32975881410977, "forces_hartree_per_bohr": [[-2.2109155478640745e-17, -1.5273026921863411e-15, 0.009991268653463337], [1.60012327414698e-16, 0.004814037150388195, -0.004995634326729226], [-1.4136316421361806e-16, -0.004814037150387307, -0.004995634326729004]]}
{"row": "rks.camb3lyp.def2svp.forces", "system": "water_asymmetric", "energy_hartree": -76.29902804015828, "forces_hartree_per_bohr": [[-0.017939331770627343, 0.09248182882214184, -0.08472224645091764], [0.01208786675035678, -0.029121553177627435, 0.026537666241182256], [0.005851465020268565, -0.06336027564451396, 0.05818458020973649]]}
```

### BLYP moving-grid forces on asymmetric water

Run `OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 python -m tools.pyscf_oracle.pin_blyp`
from the repository root. PySCF 2.15.1 with LibXC 7.2.2 printed the following
values using Cartesian STO-3G, MINAO, CDIIS (space 8), energy tolerance
1e-12 Ha, orbital tolerance 1e-8 and the level-3 Treutler–Ahlrichs grid
with NWChem pruning, original Becke partition and no density removal.
Inputs are the campaign systems `water` and `water_asymmetric`
(the latter in `benchmarks/systems/dft.json`).

```text
water             -75.27744748266494 Ha
water_asymmetric  -75.2710107408096  Ha
forces (Ha/Bohr)
O  -0.054134134209924634   0.042270639918015274  -0.037728545305014016
H   0.07799254831774527   -0.0026082539956735484  0.0007111253235216886
H  -0.02385841410782319   -0.0396623859223435     0.037017419981492994
```

Compare both energies within 1e-8 Ha and each force within 1e-6 Ha/Bohr.
The earlier water pin retains its 1e-6 Ha bound. PySCF's
`dft/rks.py:get_veff` adds Coulomb and `dft/numint.py:nr_rks` contributions
with unit B88 and LYP coefficients. For equal spins each spin density is
half the total and each gradient invariant is one quarter of the total.
The chain rule therefore gives half the sum of density derivatives and
one quarter of the sum of the three invariant derivatives. The pointwise
pins in `tests/cpu/xc/test_xc_functional.cpp` use the project's LibXC
1e-12 absolute or relative channel comparison. Forces negate the full
gradient, including the parent-point and partition-weight terms from
`grad/rks.py:get_vxc_full_response` with `grid_response=True`.
