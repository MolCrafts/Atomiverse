# scf/tddft

See [closed-shell CIS](cis/REFERENCE.md) for the separate PySCF 2.15.1 singlet and triplet pins.

The sections below preserve the oracle records of the retired `scf/tddft` regression case.


## CH2O HF/6-31G* TDA + TDHF/RPA excitation energies — reference values

### Literature basis

- S. Hirata, M. Head-Gordon, *Time-dependent density functional theory
  within the Tamm-Dancoff approximation*, Chem. Phys. Lett. **314**, 291
  (1999). DOI 10.1016/S0009-2614(99)01149-5 — the TDA: drop B, solve the
  Hermitian A X = ωX (on an HF reference this is CIS); real spectrum on any
  reference.
- A. Dreuw, M. Head-Gordon, *Single-reference ab initio methods for the
  calculation of excited states of large molecules*, Chem. Rev. **105**,
  4009 (2005). DOI 10.1021/cr0505627 — TDHF/RPA response formalism
  [[A,B],[−B,−A]](X;Y) = ω(X;Y), length-gauge transition moments and
  oscillator strengths, triplet-instability pathology of full RPA.
- A. Szabo, N. S. Ostlund, *Modern Quantum Chemistry*, §7 (TDHF/RPA and
  CIS; the ω_RPA ≤ ω_TDA variational relation per root follows from the
  Hermitian reduced form (A−B)^{1/2}(A+B)(A−B)^{1/2} Z = ω²Z).
- Formaldehyde is the classic textbook case: the lowest singlet is the dark
  n→π* (¹A₂, dipole-forbidden), and the bright π→π* (¹A₁) transition dipole
  lies along the C=O axis.

### Geometry (identical literals in reg_ch2o_tdhf.cpp)

Standard textbook geometry, planar in the xz plane, O on +z:
r(CO) = 1.203 Å, r(CH) = 1.099 Å, ∠HCH = 116.5°.

```
C 0 0 0
O 0 0 1.203
H  0.9345370953 0 -0.5783091021
H -0.9345370953 0 -0.5783091021
```

(H coordinates: x = ±1.099·sin(116.5°/2), z = −1.099·cos(116.5°/2).)

### Oracle: PySCF 2.14.0 (external run — nothing here reads PySCF)

Interpreter: `~/work/.x86_64/bin/python` (pyscf 2.14.0). 6-31G* is run with
`cart=True` (Pople bases = Cartesian d, engine convention).

Command (verbatim):

```bash
~/work/.x86_64/bin/python - <<'EOF'
import numpy as np, math
from pyscf import gto, scf, tdscf
th = math.radians(116.5/2.0)
hx = 1.099*math.sin(th); hz = -1.099*math.cos(th)
atom = f"C 0 0 0; O 0 0 1.203; H {hx:.10f} 0 {hz:.10f}; H {-hx:.10f} 0 {hz:.10f}"
mol = gto.M(atom=atom, basis="6-31g*", cart=True, unit="Angstrom", verbose=0)
mf = scf.RHF(mol); mf.conv_tol = 1e-12; e = mf.kernel()
print("E_RHF = %.12f" % e)
for name, TD in (("TDA", tdscf.TDA), ("TDHF", tdscf.TDHF)):
    td = TD(mf); td.nstates = 8; td.conv_tol = 1e-10; td.max_cycle = 200
    td.kernel()
    f = td.oscillator_strength()
    print(name, "converged:", td.converged[:3])
    for k in range(3):
        print("  root %d: e = %.12f Ha   f = %.10f" % (k+1, td.e[k], f[k]))
EOF
```

Note: `nstates = 8` with `conv_tol = 1e-10` is used because PySCF's TDHF
Davidson skips the 9.71 eV root when asked for exactly 3 states at
`conv_tol = 1e-12` (root-homing artifact of its solver); the first-3-root
values below are identical (< 1e-12 Ha) between the `nstates = 3, 5, 8`
runs that do converge.

Output (pins):

```
E_RHF = -113.865575118441
TDA converged: [ True  True False]
  root 1: e = 0.171581500059 Ha   f = 0.0000000000
  root 2: e = 0.365672890232 Ha   f = 0.0013120301
  root 3: e = 0.378524177461 Ha   f = 0.2165661719
TDHF converged: [ True  True  True]
  root 1: e = 0.165369739863 Ha   f = 0.0000000000
  root 2: e = 0.356745006619 Ha   f = 0.0008026642
  root 3: e = 0.358521315202 Ha   f = 0.1795988961
```

(The TDA root-3 `converged: False` flag at these settings is another
Davidson bookkeeping artifact: the same three values are reproduced to
< 1e-12 Ha by the fully-converged `nstates = 5, conv_tol = 1e-9` run.)

Assignments (from `td.xy` dominant amplitudes + `td.transition_dipole()`):

| root | dominant excitation | character | f (TDA) | tdm direction |
|------|--------------------|-----------|---------|---------------|
| 1 | HOMO (n_O, b₂) → LUMO (π*, b₁) | ¹A₂ n→π* | 0 (dark) | forbidden |
| 2 | HOMO−2 (σ_CO) → LUMO (π*) | σ→π* | 0.0013 | y (weak) |
| 3 | HOMO−1 (π_CO, b₁) → LUMO (π*, b₁) | ¹A₁ π→π* | 0.2166 | z (C=O axis) |

### Units

Pins are stored in **Hartree** and converted in the regression with the
engine's own `units::kHartreeInEv` (CODATA, 1 Ha = 27.211386... eV), so the
1e-4 eV gate never mixes two different conversion constants. PySCF's
`td.e` is in Hartree natively; its oscillator strengths are the
length-gauge dimensionless f = (2/3)·ω[Ha]·|μ|²[a.u.] — the same formula
the engine implements.

### Gates

- TDA roots 1-3 and TDHF roots 1-3: |ours − pin·kHartreeInEv| < 1e-4 eV.
- ω_RPA ≤ ω_TDA per root (variational property of dropping B).
- n→π* (root 1) dark: f < 1e-3 in both theories.
- π→π* (root 3) bright: |f − pin| < 1e-3, transition dipole along z.
- E_RHF: |ours − pin| < 1e-6 Ha.


## H₂ B3LYP/STO-3G hybrid TDDFT-TDA S₁ — reference values

### Method

Closed-shell **hybrid TDDFT within the Tamm–Dancoff approximation (TDA)** on a
**B3LYP** Kohn–Sham reference. Ground state is RKS/B3LYP; the linear-response
Casida **A** matrix includes the **exact-exchange kernel** contribution of the
hybrid functional (not pure ALDA). Observable: first singlet excitation energy
**S₁ [eV]** (only one singles channel on H₂/STO-3G: 1 occ × 1 virt).

This pin is the oracle twin for the missing hybrid-kernel axis on `RKS::tda`
(roadmap: hybrid TDDFT ○ after full MO-product LSDA ALDA pure TDA closed).
It is **not** a pure-functional ALDA duplicate of `h2_full_grid_alda`.

### Geometry

H₂, r(H–H) = **0.74 Å**, gas-phase (box irrelevant to isolated-molecule SCF).

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| H    | 0.0   | 0.0   | 0.0   |
| H    | 0.0   | 0.0   | 0.74  |

(Equivalent to placing the bond on +x with the same bond length.)

### Basis / angular convention

- Basis: **STO-3G**
- Angular: **Cartesian** (`cart=True` in PySCF; STO-3G has no d shells, so
  cart/sph is a no-op here but is recorded for protocol consistency)

### Convergence

- Ground-state SCF: `conv_tol = 1e-12`
- TDA: default PySCF TDA settings; `nstates = 3` requested (only **1** root
  exists: n_occ=1, n_virt=1 for closed-shell H₂/STO-3G)

### Oracle: PySCF 2.14.0 (offline — nothing in CMake/ctest imports PySCF)

Interpreter: `~/work/.x86_64/bin/python` (pyscf **2.14.0**).

#### Exact command (pin helper)

```bash
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py rks-tda \
  --geom h2 --basis sto-3g --xc b3lyp --nstates 3 --conv-tol 1e-12
```

(`rks-tda` builds `dft.RKS(mol)` with `mf.xc = 'b3lyp'`, then `tdscf.TDA(mf)`.)

#### Verbatim twin of the literature-style call sequence

```bash
~/work/.x86_64/bin/python - <<'EOF'
from pyscf import gto, dft
HA2EV = 27.211386245988  # CODATA; Atomiverse units::kHartreeInEv
mol = gto.M(
    atom="H 0 0 0; H 0 0 0.74",
    basis="sto-3g",
    unit="Angstrom",
    cart=True,
    verbose=0,
)
mf = dft.RKS(mol, xc="B3LYP")
mf.conv_tol = 1e-12
e = mf.kernel()
td = mf.TDA()
td.nstates = 3
td.kernel()
print("E_RKS = %.12f Ha  converged=%s" % (e, mf.converged))
print("S1 = %.12f Ha = %.12f eV  f=%.10f  td_conv=%s"
      % (td.e[0], td.e[0] * HA2EV, td.oscillator_strength()[0], td.converged[0]))
EOF
```

#### Pinned output (2026-07-23)

```
E_RKS = -1.165418410673 Ha  converged=True
S1    =  0.952849832367 Ha = 25.928364822972 eV
f     =  1.100141468478   (length gauge)
td_conv = True
```

JSON from `pin_scf.py rks-tda` (subset):

| Quantity | Value |
|----------|-------|
| `pyscf` | 2.14.0 |
| `xc` | b3lyp |
| `e_tot_ha` | **−1.1654184106731211** |
| `excitation_ha[0]` (S₁) | **0.9528498323673198** |
| `excitation_ev[0]` (S₁) | **25.928364822972057** |
| `oscillator_strength[0]` | 1.1001414684779438 |
| `td_converged[0]` | true |

Ha→eV conversion in the pin helper uses **27.211386245988** (CODATA), matching
Atomiverse `units::kHartreeInEv` so the regression gate does not mix conversion
constants.

### Context (same geom/basis; not gates)

| Theory | S₁ [eV] |
|--------|---------|
| CIS / RHF-TDA | 25.8075 |
| **B3LYP hybrid TDA** | **25.9284** |
| PBE0 hybrid TDA | 26.1374 |
| LSDA pure TDA | 26.4430 |

Hybrid B3LYP sits between pure CIS and pure LSDA TDA on this tiny system, as
expected for a partial exact-exchange kernel.

### Tolerance and rationale

**|ω_S₁ − 25.928364822972 eV| < 0.05 eV** (absolute).

Rationale: hybrid TDDFT response is a new kernel path (exact exchange in **A**);
0.05 eV is a honest ≤60 s public-API end-to-end sanity band for the first
engine implementation, not a milli-eV scientific acceptance test. Ground-state
E_RKS may be checked at a looser band (e.g. 1e-4 Ha) if the regression also
asserts SCF energy; the primary observable for this slug is **S₁ [eV]**.

### What the regression should check (when implemented)

- Public API: concrete KS method with hybrid XC (B3LYP), Frame I/O only —
  no `*Config` bag, no live PySCF.
- `RKS` (or equivalent) converges; hybrid TDA returns at least one singlet.
- S₁ [eV] within **0.05 eV** of the hard-coded pin **25.928364822972**.
- Optional: length-gauge oscillator strength within a generous band of **1.100**.

### Literature pointers (method, not numbers)

- S. Hirata, M. Head-Gordon, *Chem. Phys. Lett.* **314**, 291 (1999) — TDA.
- A. Dreuw, M. Head-Gordon, *Chem. Rev.* **105**, 4009 (2005) — TDDFT response.
- A. D. Becke, *J. Chem. Phys.* **98**, 5648 (1993) — B3LYP hybrid form
  (PySCF `xc='B3LYP'` parameterization).
- Q. Sun et al., *WIREs Comput. Mol. Sci.* **8**, e1340 (2018) — PySCF.


## H₂ B3LYP/STO-3G full RPA TDDFT S₁ — reference values

### Method

Closed-shell **full linear-response TDDFT (RPA / Casida A,B)** on a **B3LYP**
Kohn–Sham reference — **not** the Tamm–Dancoff approximation. Ground state is
RKS/B3LYP; the response uses `tdscf.TDDFT` (PySCF’s full RPA TDDFT with hybrid
kernel / exact-exchange contribution), not `tdscf.TDA`. Observable: first
singlet excitation energy **S₁ [eV]** (only one singles channel on H₂/STO-3G:
1 occ × 1 virt). Length-gauge oscillator strength is recorded optionally.

This pin is the oracle twin for roadmap **full linear-response TDDFT** on
`RKS` (CPU ○). It is **not** a TDA duplicate of `h2-b3lyp-hybrid-tda` (same
geom/basis/XC, different response: A,B vs A-only).

### Geometry

H₂, r(H–H) = **0.74 Å**, gas-phase (box irrelevant to isolated-molecule SCF).

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| H    | 0.0   | 0.0   | 0.0   |
| H    | 0.0   | 0.0   | 0.74  |

(Same geometry as `h2-b3lyp-hybrid-tda`.)

### Basis / angular convention

- Basis: **STO-3G**
- Angular: **Cartesian** (`cart=True` in PySCF; STO-3G has no d shells, so
  cart/sph is a no-op here but is recorded for protocol consistency)

### Convergence

- Ground-state SCF: `conv_tol = 1e-12`
- TDDFT (full RPA): default PySCF `TDDFT` settings; `nstates = 3` requested
  (only **1** root exists: n_occ=1, n_virt=1 for closed-shell H₂/STO-3G)

### Oracle: PySCF 2.14.0 (offline — nothing in CMake/ctest imports PySCF)

Interpreter: `~/work/.x86_64/bin/python` (pyscf **2.14.0**).

#### Exact command (pin helper)

```bash
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py rks-tddft \
  --geom h2 --basis sto-3g --xc b3lyp --nstates 1 --conv-tol 1e-12
```

(`rks-tddft` builds `dft.RKS(mol)` with `mf.xc = 'b3lyp'`, then
`tdscf.TDDFT(mf)` — full RPA Casida **(A,B)**, not TDA.)

#### Verbatim twin of the literature-style call sequence

```bash
~/work/.x86_64/bin/python - <<'EOF'
from pyscf import gto, dft
HA2EV = 27.211386245988  # CODATA; Atomiverse units::kHartreeInEv
mol = gto.M(
    atom="H 0 0 0; H 0 0 0.74",
    basis="sto-3g",
    unit="Angstrom",
    cart=True,
    verbose=0,
)
mf = dft.RKS(mol, xc="B3LYP")
mf.conv_tol = 1e-12
e = mf.kernel()
td = mf.TDDFT()  # full RPA, not TDA
td.nstates = 3
td.kernel()
print("E_RKS = %.12f Ha  converged=%s" % (e, mf.converged))
print("S1 = %.12f Ha = %.12f eV  f=%.10f  td_conv=%s"
      % (td.e[0], td.e[0] * HA2EV, td.oscillator_strength()[0], td.converged[0]))
EOF
```

#### Pinned output (2026-07-23)

```
E_RKS = -1.165418410673 Ha  converged=True
S1    =  0.930044398200 Ha = 25.307797345333 eV
f     =  0.860889120813   (length gauge)
td_conv = True
```

JSON from `pin_scf.py rks-tddft` (subset):

| Quantity | Value |
|----------|-------|
| `pyscf` | 2.14.0 |
| `xc` | b3lyp |
| `e_tot_ha` | **−1.1654184106731211** |
| `excitation_ha[0]` (S₁) | **0.9300443981998157** |
| `excitation_ev[0]` (S₁) | **25.30779734533265** |
| `oscillator_strength[0]` | 0.8608891208128704 |
| `td_converged[0]` | true |

Ha→eV conversion in the pin helper uses **27.211386245988** (CODATA), matching
Atomiverse `units::kHartreeInEv` so the regression gate does not mix conversion
constants.

### Context (same geom/basis/XC; contrast, not gates)

| Theory | S₁ [eV] | f (length) |
|--------|---------|------------|
| CIS / RHF-TDA | 25.8075 | — |
| **B3LYP hybrid full RPA TDDFT** | **25.3078** | **0.861** |
| B3LYP hybrid TDA | 25.9284 | 1.100 |
| PBE0 hybrid TDA | 26.1374 | — |
| LSDA pure TDA | 26.4430 | — |

Full RPA (A,B) lies **below** hybrid TDA (A-only) on this system, as expected
when de-excitation channels are retained. Ground-state E_RKS is identical for
TDA and RPA pins (−1.165418410673 Ha).

### Tolerance and rationale

**|ω_S₁ − 25.30779734533265 eV| < 1e-4 eV** (absolute).

Rationale: job gate for `h2-b3lyp-rpa-tddft` is **1e-4 eV** on S₁. Hybrid
full LR-TDDFT (Casida A/B + α_hf + adiabatic f^xc) must match the PySCF pin
at this band on H₂/STO-3G (n_ov = 1). Ground-state E_RKS may be checked at
1e-4 Ha; the primary observable is **S₁ [eV]**.

### What the regression checks

- Public API: concrete `RKS` with `XCType::B3LYP`, Frame I/O only — no
  `*Config` bag, no live PySCF.
- `RKS` converges; **`RKS::tddft`** (not `tda`) returns at least one singlet
  with `tda == false` and `alda == false`.
- S₁ [eV] within **1e-4 eV** of the hard-coded pin **25.30779734533265**.
- Optional: length-gauge oscillator strength within a generous band of **0.861**.
- Must **not** hard-gate against the TDA pin (25.928 eV) — different theory.

### Performance (fair bench vs PySCF)

Same geom/basis/method class: RKS/B3LYP + full RPA TDDFT (`rks_tddft`).
Median of ≥3 runs; ratio = T_atv / T_pyscf; target ≤ 10.0.

```bash
bash -lc '
  module load buildenv-gcc/2026.03-mpich
  export OPENBLAS_ROOT=$OPENBLASDIR
  export RUSTUP_TOOLCHAIN=stable-x86_64-unknown-linux-gnu
  export LD_LIBRARY_PATH=$LIBRARY_PATH:$LD_LIBRARY_PATH
  ~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
    --method rks_tddft --geom h2 --basis sto-3g --xc b3lyp --nstates 3 \
    --repeat 3 --max-ratio 10.0 -- \
    ./build/regressions/reg_h2-b3lyp-rpa-tddft
'
```

| Field | Value |
|-------|-------|
| `ratio_atv_over_pyscf` | **0.430** |
| `within_10x` | **true** (≤ 10.0) |
| `pyscf_median_s` | 0.172 |
| `atv_median_s` | 0.074 |
| measured | 2026-07-23; `OMP_NUM_THREADS=1` both sides |

### Literature pointers (method, not numbers)

- M. E. Casida, in *Recent Advances in Density Functional Methods*, Part I
  (World Scientific, 1995) — Casida equations (A,B).
- S. Hirata, M. Head-Gordon, *Chem. Phys. Lett.* **314**, 291 (1999) — TDA vs full.
- A. Dreuw, M. Head-Gordon, *Chem. Rev.* **105**, 4009 (2005) — TDDFT response.
- A. D. Becke, *J. Chem. Phys.* **98**, 5648 (1993) — B3LYP hybrid form
  (PySCF `xc='B3LYP'` parameterization).
- Q. Sun et al., *WIREs Comput. Mol. Sci.* **8**, e1340 (2018) — PySCF.


## H₂ PBE/STO-3G full linear-response TDDFT S₁ — reference values

### Method

Closed-shell **full linear-response TDDFT (RPA / Casida A,B)** on a **PBE**
Kohn–Sham reference — **not** the Tamm–Dancoff approximation. Ground state is
RKS/PBE (pure GGA, \(\alpha_{\mathrm{hf}}=0\)); the response uses PySCF
`tdscf.TDDFT` (full RPA with adiabatic semi-local \(f^{\mathrm{xc}}\) on both
A and B), not `tdscf.TDA`. Observable: first singlet excitation energy
**S₁ [eV]** (only one singles channel on H₂/STO-3G: 1 occ × 1 virt).
Length-gauge oscillator strength is recorded optionally.

This pin is the oracle for roadmap **`full-lr-tddft-h2-pbe`** (Casida A/B
beyond TDA on pure KS). It is **not** a TDA duplicate and **not** the B3LYP
hybrid RPA pin (`h2-b3lyp-rpa-tddft`).

### Geometry

H₂, r(H–H) = **0.74 Å**, gas-phase (box irrelevant to isolated-molecule SCF).

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| H    | 0.0   | 0.0   | 0.0   |
| H    | 0.0   | 0.0   | 0.74  |

### Basis / angular convention

- Basis: **STO-3G**
- Angular: **Cartesian** (`cart=True` in PySCF; STO-3G has no d shells, so
  cart/sph is a no-op here but is recorded for protocol consistency)

### Convergence

- Ground-state SCF: `conv_tol = 1e-12`
- TDDFT (full RPA): default PySCF `TDDFT` settings; `nstates = 3` requested
  (only **1** root exists: n_occ=1, n_virt=1 for closed-shell H₂/STO-3G)

### Oracle: PySCF 2.14.0 (offline — nothing in CMake/ctest imports PySCF)

Interpreter: `~/work/.x86_64/bin/python` (pyscf **2.14.0**).

#### Exact command (pin helper)

```bash
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py rks-tddft \
  --geom h2 --basis sto-3g --xc pbe --nstates 1 --conv-tol 1e-12
```

(`rks-tddft` builds `dft.RKS(mol)` with `mf.xc = 'pbe'`, then
`tdscf.TDDFT(mf)` — full RPA Casida **(A,B)**, not TDA.)

#### Verbatim twin of the literature-style call sequence

```bash
~/work/.x86_64/bin/python - <<'EOF'
from pyscf import gto, dft
HA2EV = 27.211386245988  # CODATA; Atomiverse units::kHartreeInEv
mol = gto.M(
    atom="H 0 0 0; H 0 0 0.74",
    basis="sto-3g",
    unit="Angstrom",
    cart=True,
    verbose=0,
)
mf = dft.RKS(mol, xc="PBE")
mf.conv_tol = 1e-12
e = mf.kernel()
td = mf.TDDFT()  # full RPA, not TDA
td.nstates = 3
td.kernel()
print("E_RKS = %.12f Ha  converged=%s" % (e, mf.converged))
print("S1 = %.12f Ha = %.12f eV  f=%.10f  td_conv=%s"
      % (td.e[0], td.e[0] * HA2EV, td.oscillator_strength()[0], td.converged[0]))
EOF
```

#### Pinned output (2026-07-23)

```
E_RKS = -1.152072795159 Ha  converged=True
S1    =  0.937822497995 Ha = 25.519450223124 eV
f     =  0.858369934767   (length gauge)
td_conv = True
```

JSON from `pin_scf.py rks-tddft` (subset):

| Quantity | Value |
|----------|-------|
| `pyscf` | 2.14.0 |
| `xc` | pbe |
| `e_tot_ha` | **−1.1520727951590923** |
| `excitation_ha[0]` (S₁) | **0.937822497995188** |
| `excitation_ev[0]` (S₁) | **25.519450223124366** |
| `oscillator_strength[0]` | 0.8583699347665188 |
| `td_converged[0]` | true |

Ha→eV conversion in the pin helper uses **27.211386245988** (CODATA), matching
Atomiverse `units::kHartreeInEv` so the regression gate does not mix conversion
constants.

#### Contrast: same geom/basis/XC, TDA only (not a gate)

```bash
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py rks-tda \
  --geom h2 --basis sto-3g --xc pbe --nstates 3 --conv-tol 1e-12
```

| Theory | S₁ [eV] | f (length) |
|--------|---------|------------|
| **PBE full RPA TDDFT** | **25.519450223124** | **0.858** |
| PBE TDA | 26.210883282418 | 1.112 |

Full RPA (A,B) lies **below** TDA (A-only) on this system, as expected when
de-excitation channels are retained. Ground-state E_RKS is identical for both
pins (−1.152072795159 Ha).

### Tolerance and rationale

**|ω_S₁ − 25.519450223124366 eV| < 1e-4 eV** (absolute).

Rationale: job gate for `full-lr-tddft-h2-pbe` is **1e-4 eV** on S₁. Pure-GGA
full LR-TDDFT with adiabatic \(f^{\mathrm{xc}}\) must match the PySCF pin at
this band on H₂/STO-3G (n_ov = 1). Ground-state E_RKS may be checked at a
looser band (e.g. 1e-4 Ha) if the regression also asserts SCF energy; the
primary observable is **S₁ [eV]**.

### What the regression should check

- Public API: concrete `RKS` with `XCType::PBE`, Frame I/O only — no `*Config`
  bag, no live PySCF.
- `RKS` converges; **`RKS::tddft`** (not `tda`) returns at least one singlet
  with `tda == false`.
- S₁ [eV] within **1e-4 eV** of the hard-coded pin **25.519450223124366**.
- Optional: length-gauge oscillator strength within a generous band of **0.858**.
- Must **not** hard-gate against the TDA pin (26.211 eV) — different theory.

### Literature pointers (method, not numbers)

- M. E. Casida, in *Recent Advances in Density Functional Methods*, Part I
  (World Scientific, 1995) — Casida equations (A,B).
- S. Hirata, M. Head-Gordon, *Chem. Phys. Lett.* **314**, 291 (1999) — TDA vs full.
- A. Dreuw, M. Head-Gordon, *Chem. Rev.* **105**, 4009 (2005) — TDDFT response.
- J. P. Perdew, K. Burke, M. Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996) — PBE.
- Q. Sun et al., *WIREs Comput. Mol. Sci.* **8**, e1340 (2018) — PySCF.


## H2 full-grid ALDA TDA

### System

H₂ at r = 0.74 Å, STO-3G, RKS-LSDA, closed-shell TDA singlet, full
MO-product ALDA \(f^{\mathrm{xc}}\) on the SG0 (50×110) grid.

### Oracle

External: PySCF 2.14.0, `dft.RKS(mol)` with `mf.xc = "lda,vwn"`
(≡ `XCType::LSDA`, Slater + VWN5), `conv_tol = 1e-12`, then `tdscf.TDA(mf)`,
`nstates = 1`: S₁ = **26.44300291 eV** (1 Ha = 27.211386245988 eV). The same
value is the "LSDA pure TDA" context row of the B3LYP section above.

The earlier self-pin 7.653049 eV was not an oracle: that kernel kept the full
HF exchange of CIS in A and added only the Dirac-exchange part of
\(f^{\mathrm{xc}}\) (no VWN5, wrong spin scaling). Atomiverse now gives
26.44300 eV on the PySCF grid.

### Gate

- `es.alda == true`
- S1 excitation energy [eV] within documented absolute tolerance


## O₂ UKS-LSDA/STO-3G spin-conserving TDA — S/T-manifold roots [eV]

### Method

Open-shell **Tamm–Dancoff TDDFT** on a **UKS/LSDA** reference (triplet O₂,
\(2S=2\)). Ground state is unrestricted Kohn–Sham with Slater exchange + VWN5
correlation (Atomiverse `XCType::LSDA` ≡ PySCF `xc="LDA,VWN"`). Linear response
is spin-conserving Casida **A** (no closed-shell singlet/triplet channel split):

\[
A_{ia\sigma,jb\sigma'}
=
\delta_{\sigma\sigma'}\delta_{ij}\delta_{ab}
(\varepsilon_a^\sigma-\varepsilon_i^\sigma)
+(ia\sigma|jb\sigma')
+(ia\sigma|f^{\mathrm{xc}}_{\sigma\sigma'}|jb\sigma')
\]

with pure DFT \(\alpha_{\mathrm{hf}}=0\) (no exact-exchange subtraction) and
adiabatic spin-resolved \(f^{\mathrm{xc}}\) from the LSDA second derivatives on
the KS grid (PySCF `tdscf.TDA` on `dft.UKS`).

Observable: lowest spin-conserving excitation roots **ω [eV]** (Ms-preserving
excitations of the triplet reference — the open-shell analogue of the S/T
root list on closed-shell TDA).

### Geometry

O₂, r(O–O) = **1.2075 Å**, charge 0, spin \(2S=2\) (triplet).

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| O    | 0.0   | 0.0   | 0.0   |
| O    | 0.0   | 0.0   | 1.2075 |

### Basis / angular convention

- Basis: **STO-3G**
- Angular: **Cartesian** (`cart=True`; STO-3G has no \(d\), cart flag is inert
  but recorded for protocol consistency)
- Occupation: \((n_\alpha, n_\beta) = (9, 7)\)

### Convergence

- Ground-state SCF: `conv_tol = 1e-12`
- TDA: default PySCF TDA; `nstates = 5`

### Oracle: PySCF 2.14.0 (offline — nothing in CMake/ctest imports PySCF)

Interpreter: `~/work/.x86_64/bin/python` (pyscf **2.14.0**).

#### Exact command (pin helper)

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py uks-tda \
  --geom o2 --basis sto-3g --spin 2 --xc LDA,VWN --nstates 5 --conv-tol 1e-12
```

#### Verbatim twin

```bash
~/work/.x86_64/bin/python - <<'EOF'
from pyscf import gto, dft, tdscf
HA2EV = 27.211386245988  # CODATA; Atomiverse units::kHartreeInEv
mol = gto.M(
    atom="O 0 0 0; O 0 0 1.2075",
    basis="sto-3g",
    spin=2,
    unit="Angstrom",
    cart=True,
    verbose=0,
)
mf = dft.UKS(mol)
mf.xc = "LDA,VWN"
mf.conv_tol = 1e-12
e = mf.kernel()
td = tdscf.TDA(mf)
td.nstates = 5
td.kernel()
print("E_UKS = %.12f Ha  S2=%.10f  converged=%s" % (e, mf.spin_square()[0], mf.converged))
for i, w in enumerate(td.e):
    print("root %d  %.12f Ha = %.12f eV  f=%.6e  conv=%s"
          % (i, w, w * HA2EV, td.oscillator_strength()[i], td.converged[i]))
EOF
```

#### Pinned output (2026-07-23)

```
E_UKS = -147.193805922283 Ha  S2≈2.000202  converged=True
root 0  0.280063546008 Ha =  7.620917323839 eV
root 1  0.280854853467 Ha =  7.642449896744 eV
root 2  0.280854872276 Ha =  7.642450408571 eV
root 3  0.308815024999 Ha =  8.403284923812 eV
root 4  0.308815024999 Ha =  8.403284923812 eV
```

| Quantity | Value |
|----------|-------|
| `pyscf` | 2.14.0 |
| `xc` | LDA,VWN |
| `e_tot_ha` | **−147.193805922283** |
| `excitation_ev[0]` | **7.620917323839** |
| `excitation_ev[1]` | **7.642449896744** |
| `excitation_ev[2]` | **7.642450408571** |
| `excitation_ev[3]` | **8.403284923812** |
| `excitation_ev[4]` | **8.403284923812** |

Ha→eV conversion uses **27.211386245988** (CODATA), matching
`units::kHartreeInEv`.

Roots 1–2 and 3–4 are near-degenerate pairs (π-manifold structure of O₂).

### Tolerance and rationale

**|ω_i − pin_i| < 1e-4 eV** (absolute) for the five lowest roots.

Rationale: open-shell UKS-TDA is a new product path (unrestricted Casida **A**
+ spin-resolved ALDA); 1e-4 eV is the job gate for this textbook STO-3G case
and is tight enough to catch kernel-sign / channel-block errors while remaining
honest for grid / SCF residual noise. Ground-state E_UKS may be checked at
~1e-4 Ha as a sanity band; the primary observables are the **excitation
energies [eV]**.

### Literature pointers (method, not numbers)

- S. Hirata, M. Head-Gordon, *Chem. Phys. Lett.* **314**, 291 (1999) — TDA.
- A. Dreuw, M. Head-Gordon, *Chem. Rev.* **105**, 4009 (2005) — TDDFT response.
- Q. Sun et al., *WIREs Comput. Mol. Sci.* **8**, e1340 (2018) — PySCF.


## O₂ UKS-LSDA/STO-3G full linear-response TDDFT — roots [eV]

### Method

Open-shell **full linear-response TDDFT (Casida A/B RPA)** on a **UKS/LSDA**
reference (triplet O₂, \(2S=2\)). Ground state is unrestricted Kohn–Sham with
Slater exchange + VWN5 correlation (Atomiverse `XCType::LSDA` ≡ PySCF
`xc="LDA,VWN"`). Linear response is spin-conserving Casida **A** and **B**
(not TDA):

\[
A_{ia\sigma,jb\sigma'}
=
\delta_{\sigma\sigma'}\delta_{ij}\delta_{ab}
(\varepsilon_a^\sigma-\varepsilon_i^\sigma)
+(ia\sigma|jb\sigma')
+(ia\sigma|f^{\mathrm{xc}}_{\sigma\sigma'}|jb\sigma')
\]

\[
B_{ia\sigma,jb\sigma'}
=
(ia\sigma|bj\sigma')
+(ia\sigma|f^{\mathrm{xc}}_{\sigma\sigma'}|jb\sigma')
\]

with pure DFT \(\alpha_{\mathrm{hf}}=0\) and adiabatic spin-resolved
\(f^{\mathrm{xc}}\) from the LSDA second derivatives on the KS grid (PySCF
`tdscf.TDDFT` on `dft.UKS`). For real MOs the Coulomb/fxc blocks of **A** and
**B** coincide, so \(A-B=\mathrm{diag}(\varepsilon_a-\varepsilon_i)\).

Observable: lowest spin-conserving excitation roots **ω [eV]** (Ms-preserving
excitations of the triplet reference).

This pin is **not** a TDA duplicate (`uks-tda-o2-lsda`); full RPA retains
de-excitation channels and shifts the higher roots.

### Geometry

O₂, r(O–O) = **1.2075 Å**, charge 0, spin \(2S=2\) (triplet).

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| O    | 0.0   | 0.0   | 0.0   |
| O    | 0.0   | 0.0   | 1.2075 |

### Basis / angular convention

- Basis: **STO-3G**
- Angular: **Cartesian** (`cart=True`; STO-3G has no \(d\), cart flag is inert
  but recorded for protocol consistency)
- Occupation: \((n_\alpha, n_\beta) = (9, 7)\)

### Convergence

- Ground-state SCF: `conv_tol = 1e-12`
- TDDFT (full RPA): default PySCF `TDDFT`; `nstates = 5`

### Oracle: PySCF 2.14.0 (offline — nothing in CMake/ctest imports PySCF)

Interpreter: `~/work/.x86_64/bin/python` (pyscf **2.14.0**).

#### Exact command (pin helper)

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py uks-tddft \
  --geom o2 --basis sto-3g --spin 2 --xc LDA,VWN --nstates 5 --conv-tol 1e-12
```

#### Verbatim twin

```bash
~/work/.x86_64/bin/python - <<'EOF'
from pyscf import gto, dft, tdscf
HA2EV = 27.211386245988  # CODATA; Atomiverse units::kHartreeInEv
mol = gto.M(
    atom="O 0 0 0; O 0 0 1.2075",
    basis="sto-3g",
    spin=2,
    unit="Angstrom",
    cart=True,
    verbose=0,
)
mf = dft.UKS(mol)
mf.xc = "LDA,VWN"
mf.conv_tol = 1e-12
e = mf.kernel()
td = tdscf.TDDFT(mf)  # full RPA, not TDA
td.nstates = 5
td.kernel()
print("E_UKS = %.12f Ha  S2=%.10f  converged=%s" % (e, mf.spin_square()[0], mf.converged))
for i, w in enumerate(td.e):
    print("root %d  %.12f Ha = %.12f eV  f=%.6e  conv=%s"
          % (i, w, w * HA2EV, td.oscillator_strength()[i], td.converged[i]))
EOF
```

#### Pinned output (2026-07-23)

```
E_UKS = -147.193805922283 Ha  S2≈2.000202  converged=True
root 0  0.280063546008 Ha =  7.620917323839 eV
root 1  0.280853738712 Ha =  7.642419562717 eV
root 2  0.280853757468 Ha =  7.642420073101 eV
root 3  0.308191621421 Ha =  8.386321248270 eV
root 4  0.308191621421 Ha =  8.386321248273 eV
```

| Quantity | Value |
|----------|-------|
| `pyscf` | 2.14.0 |
| `xc` | LDA,VWN |
| `e_tot_ha` | **−147.193805922283** |
| `excitation_ev[0]` | **7.620917323839** |
| `excitation_ev[1]` | **7.642419562717** |
| `excitation_ev[2]` | **7.642420073101** |
| `excitation_ev[3]` | **8.386321248270** |
| `excitation_ev[4]` | **8.386321248273** |

Ha→eV conversion uses **27.211386245988** (CODATA), matching
`units::kHartreeInEv`.

#### Contrast: same geom/basis/XC, TDA only (not a gate)

| Theory | root 0 [eV] | root 3 [eV] |
|--------|-------------|-------------|
| **UKS full RPA TDDFT** | **7.620917** | **8.386321** |
| UKS TDA | 7.620917 | 8.403285 |

Full RPA leaves the lowest root essentially unchanged and **lowers** roots 3–4
by ~0.017 eV relative to TDA — the regression must not hard-gate against the
TDA pin.

### Tolerance and rationale

**|ω_i − pin_i| < 1e-4 eV** (absolute) for the five lowest roots.

Rationale: open-shell UKS full-LR is a new product path (unrestricted Casida
**A/B** + spin-resolved ALDA); 1e-4 eV is the job gate for this textbook STO-3G
case and is tight enough to catch kernel-sign / B-matrix / channel-block errors
while remaining honest for grid / SCF residual noise. Ground-state E_UKS may be
checked at ~1e-4 Ha as a sanity band; the primary observables are the
**excitation energies [eV]**.

### What the regression should check

- Public API: concrete `UKS` with `XCType::LSDA`, Frame I/O only — no `*Config`
  bag, no live PySCF.
- `UKS` converges (ROKS warm-start optional, same multi-minima caution as
  `uks-tda-o2-lsda`); **`UKS::tddft`** (not `tda`) returns ≥5 roots with
  `tda == false` and `alda == true`.
- Each root [eV] within **1e-4 eV** of the hard-coded pins above.
- Must **not** hard-gate against the TDA root-3 pin (8.403 eV).

### Fair wall twin (offline; not ctest)

```bash
~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
  --method uks_tddft --geom o2 --basis sto-3g --spin 2 --xc LDA,VWN \
  --nstates 5 --repeat 3 -- \
  ./build/regressions/reg_uks-full-lr-o2-lsda
```

| Field | Value |
|-------|-------|
| `ratio_atv_over_pyscf` | **2.937** (median walls: ATV 0.672 s / PySCF 0.229 s; `OMP_NUM_THREADS=1`, repeat 3) |
| `within_10x` | **true** |
| `perf_exempt` | false |

### Literature pointers (method, not numbers)

- M. E. Casida, in *Recent Advances in Density Functional Methods*, Part I
  (World Scientific, 1995) — Casida equations (A,B).
- S. Hirata, M. Head-Gordon, *Chem. Phys. Lett.* **314**, 291 (1999) — TDA vs full.
- A. Dreuw, M. Head-Gordon, *Chem. Rev.* **105**, 4009 (2005) — TDDFT response.
- Q. Sun et al., *WIREs Comput. Mol. Sci.* **8**, e1340 (2018) — PySCF.


## O₂ UHF/STO-3G collinear spin-flip full TDDFT (SF-RPA) — excitation roots [eV]

### Method

**Collinear spin-flip full linear response** (SF-TDHF / SF-RPA) on a high-spin
**UHF** reference (triplet O₂, \(2S=2\)). Ms-decreasing singles
\(i_\alpha \to a_\beta\) (majority→minority) form the response space — same
manifold as SF-TDA (`UHF::sf_tda`). With the collinear HF kernel the Coulomb
term vanishes for pure spin-flip and only exchange remains (Shao, Head-Gordon
& Krylov, *J. Chem. Phys.* **118**, 4807 (2003)):

\[
A_{ia,jb}
=
\delta_{ij}\delta_{ab}
(\varepsilon_a^\beta-\varepsilon_i^\alpha)
-(ij|ab)
\]

\[
B_{ia,jb}
=
-(ib|aj)
\]

Non-Hermitian RPA eigenproblem

\[
\begin{bmatrix}A&B\\-B&-A\end{bmatrix}
\begin{bmatrix}X\\Y\end{bmatrix}
=
\omega
\begin{bmatrix}X\\Y\end{bmatrix}
\]

solved densely (`dgeev`). On this O₂/STO-3G UHF reference \((A-B)\) is
**not** positive definite (lowest eigenvalue ≈ −0.46 Ha), so the Hermitian
Casida reduction used by closed-shell `RKS::tddft` is undefined; the product
path is the non-Hermitian form. Observable: lowest **positive real** SF-RPA
roots **ω [eV]**.

Public path: `UHF::sf_tddft(n_states)` after a converged `UHF::run`.

PySCF **mainline has no product SF-TDDFT**; the offline pin builds the same
\(A,B\) with PySCF UHF MOs + `ao2mo` (`tools/pyscf_oracle/pin_scf.py sf-tddft`).
That script is also the fair-bench twin (`--method sf_tddft`).

### Geometry

O₂, r(O–O) = **1.2075 Å**, charge 0, spin \(2S=2\) (triplet).

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| O    | 0.0   | 0.0   | 0.0   |
| O    | 0.0   | 0.0   | 1.2075 |

### Basis / angular convention

- Basis: **STO-3G**
- Angular: **Cartesian** (`cart=True`; STO-3G has no \(d\), cart flag inert)
- Occupation: \((n_\alpha, n_\beta) = (9, 7)\); SF space \(n_{ov}=9\times3=27\)

### Convergence

- Ground-state UHF: `conv_tol = 1e-12`
- SF-RPA: dense non-Hermitian `dgeev` of the \(2n_{ov}\) RPA matrix; `nstates = 5`

### Oracle: PySCF 2.14.0 integrals (offline — nothing in CMake/ctest imports PySCF)

Interpreter: `~/work/.x86_64/bin/python` (pyscf **2.14.0**).

#### Exact command (pin helper)

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py sf-tddft \
  --geom o2 --basis sto-3g --spin 2 --nstates 5 --conv-tol 1e-12
```

#### Verbatim twin

```bash
~/work/.x86_64/bin/python - <<'EOF'
from pyscf import gto, scf, ao2mo
import numpy as np
HA2EV = 27.211386245988
mol = gto.M(atom="O 0 0 0; O 0 0 1.2075", basis="sto-3g", spin=2,
            unit="Angstrom", cart=True, verbose=0)
mf = scf.UHF(mol); mf.conv_tol = 1e-12; e = mf.kernel()
mo_a, mo_b = mf.mo_coeff; ea, eb = mf.mo_energy; occa, occb = mf.mo_occ
oa = np.where(occa>0)[0]; vb = np.where(occb==0)[0]
no, nv = len(oa), len(vb); nov = no*nv
Co, Cv = mo_a[:, oa], mo_b[:, vb]
ijab = ao2mo.general(mol, (Co, Co, Cv, Cv), compact=False).reshape(no, no, nv, nv)
ibaj = ao2mo.general(mol, (Co, Cv, Cv, Co), compact=False).reshape(no, nv, nv, no)
A = np.zeros((nov, nov)); B = np.zeros((nov, nov))
for i in range(no):
    for a in range(nv):
        p = i*nv + a
        A[p, p] = eb[vb[a]] - ea[oa[i]]
        for j in range(no):
            for b in range(nv):
                q = j*nv + b
                A[p, q] -= ijab[i, j, a, b]
                B[p, q] -= ibaj[i, b, a, j]
A = 0.5*(A+A.T); B = 0.5*(B+B.T)
M = np.block([[A, B], [-B, -A]])
w = np.linalg.eigvals(M)
pos = sorted([float(z.real) for z in w if z.real > 1e-8 and abs(z.imag) <= 1e-8])
print("E_UHF = %.12f Ha  S2=%.10f  A-B_min=%.6f" % (e, mf.spin_square()[0],
      np.linalg.eigvalsh(A-B)[0]))
for i, wi in enumerate(pos[:5]):
    print("root %d  %.12f Ha = %.12f eV" % (i, wi, wi * HA2EV))
EOF
```

#### Pinned output (2026-07-23)

```
E_UHF = -147.633946785450 Ha  S2≈2.003411  converged=True
sf_channel = alpha_to_beta  n_ov = 27  a_minus_b_min ≈ -0.461612
root 0  0.159296979793 Ha =  4.334691644974 eV
root 1  0.262955422319 Ha =  7.155381562193 eV
root 2  0.262955422319 Ha =  7.155381562193 eV
root 3  0.300659727783 Ha =  8.181367981325 eV
root 4  0.300659727783 Ha =  8.181367981325 eV
```

| Quantity | Value |
|----------|-------|
| `pyscf` | 2.14.0 |
| `e_tot_ha` (UHF) | **−147.633946785450** |
| `a_minus_b_min` [Ha] | **−0.461612348195** |
| `excitation_ev[0]` | **4.334691644974** |
| `excitation_ev[1]` | **7.155381562193** |
| `excitation_ev[2]` | **7.155381562193** |
| `excitation_ev[3]` | **8.181367981325** |
| `excitation_ev[4]` | **8.181367981325** |

Ha→eV uses **27.211386245988** (CODATA), matching `units::kHartreeInEv`.

Compared with SF-TDA on the same reference (roots 0.045 / 1.568 / 1.568 /
3.038 / 7.849 eV), full SF-RPA shifts the spectrum: the near-zero multiplet
reconstruction and low TDA roots are no longer the lowest positive RPA poles
once the \(B\) coupling is restored under an indefinite \((A-B)\). Degenerate
pairs remain (roots 1–2 and 3–4).

### Tolerance and rationale

**|ω_i − pin_i| < 1e-4 eV** (absolute) for the five lowest positive SF-RPA roots.

Rationale: job gate for this textbook STO-3G case; tight enough to catch
exchange-sign / \(B\)-index / non-Hermitian assembly errors while remaining
honest for residual SCF / ERI / `dgeev` noise. Ground-state E_UHF may be
checked at ~1e-4 Ha as sanity; primary observables are the **excitation
energies [eV]**.

### Literature pointers (method, not numbers)

- Y. Shao, M. Head-Gordon, A. I. Krylov, *J. Chem. Phys.* **118**, 4807 (2003) — SF-TDDFT/CIS.
- A. Dreuw, M. Head-Gordon, *Chem. Rev.* **105**, 4009 (2005) — TDHF/RPA response review.
- S. Hirata, M. Head-Gordon, *Chem. Phys. Lett.* **314**, 291 (1999) — TDA (SF-TDA sibling).

### Performance

Fair wall-time vs the offline collinear SF-RPA twin (ROHF warm-start → UHF +
dense SF \(A,B\) non-Hermitian RPA; same geom/basis/method class as
`reg_sf-tddft-o2`):

```bash
export OMP_NUM_THREADS=1 OMP_PROC_BIND=close
~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
  --method sf_tddft --geom o2 --basis sto-3g --spin 2 --nstates 5 --repeat 5 \
  -- ./build/regressions/reg_sf-tddft-o2
```

| Side | Median wall [s] (n=5) |
|------|------------------------|
| PySCF twin (ROHF→UHF + SF-RPA) | **0.0412** |
| Atomiverse `reg_sf-tddft-o2` | **0.392** |
| **ratio** \(T_{\mathrm{atv}}/T_{\mathrm{pyscf}}\) | **9.51** (≤ 10.0 ✓) |


## O₂ UHF/STO-3G collinear spin-flip TDA (SF-CIS) — excitation roots [eV]

### Method

**Collinear spin-flip Tamm–Dancoff** (SF-CIS / SF-TDA) on a high-spin **UHF**
reference (triplet O₂, \(2S=2\)). Ms-decreasing singles \(i_\alpha \to a_\beta\)
(majority→minority) form the response space. With the collinear HF kernel the
Coulomb term vanishes for pure spin-flip and only exchange remains
(Shao, Head-Gordon & Krylov, *J. Chem. Phys.* **118**, 4807 (2003)):

\[
A_{ia,jb}
=
\delta_{ij}\delta_{ab}
(\varepsilon_a^\beta-\varepsilon_i^\alpha)
-(ij|ab)
\]

Dense Hermitian solve \(A X = \omega X\). Public path: `UHF::sf_tda(n_states)`
after a converged `UHF::run`.

PySCF **mainline has no product SF-TDA**; the offline pin builds the same
matrix with PySCF UHF MOs + `ao2mo` (`tools/pyscf_oracle/pin_scf.py sf-tda`).
That script is also the fair-bench twin (`--method sf_tda`).

Observable: lowest SF roots **ω [eV]** (includes a near-zero multiplet
component from Ms-reconstruction of the high-spin reference under mild UHF
spin contamination).

### Geometry

O₂, r(O–O) = **1.2075 Å**, charge 0, spin \(2S=2\) (triplet).

| Atom | x [Å] | y [Å] | z [Å] |
|------|-------|-------|-------|
| O    | 0.0   | 0.0   | 0.0   |
| O    | 0.0   | 0.0   | 1.2075 |

### Basis / angular convention

- Basis: **STO-3G**
- Angular: **Cartesian** (`cart=True`; STO-3G has no \(d\), cart flag inert)
- Occupation: \((n_\alpha, n_\beta) = (9, 7)\); SF space \(n_{ov}=9\times3=27\)

### Convergence

- Ground-state UHF: `conv_tol = 1e-12`
- SF-TDA: dense `eigh` of full \(A\); `nstates = 5`

### Oracle: PySCF 2.14.0 integrals (offline — nothing in CMake/ctest imports PySCF)

Interpreter: `~/work/.x86_64/bin/python` (pyscf **2.14.0**).

#### Exact command (pin helper)

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py sf-tda \
  --geom o2 --basis sto-3g --spin 2 --nstates 5 --conv-tol 1e-12
```

#### Verbatim twin

```bash
~/work/.x86_64/bin/python - <<'EOF'
from pyscf import gto, scf, ao2mo
import numpy as np
HA2EV = 27.211386245988
mol = gto.M(atom="O 0 0 0; O 0 0 1.2075", basis="sto-3g", spin=2,
            unit="Angstrom", cart=True, verbose=0)
mf = scf.UHF(mol); mf.conv_tol = 1e-12; e = mf.kernel()
mo_a, mo_b = mf.mo_coeff; ea, eb = mf.mo_energy; occa, occb = mf.mo_occ
oa = np.where(occa>0)[0]; vb = np.where(occb==0)[0]
no, nv = len(oa), len(vb)
Co, Cv = mo_a[:, oa], mo_b[:, vb]
ijab = ao2mo.general(mol, (Co, Co, Cv, Cv), compact=False).reshape(no, no, nv, nv)
A = np.zeros((no*nv, no*nv))
for i in range(no):
    for a in range(nv):
        p = i*nv + a
        A[p, p] = eb[vb[a]] - ea[oa[i]]
        for j in range(no):
            for b in range(nv):
                A[p, j*nv + b] -= ijab[i, j, a, b]
w = np.linalg.eigvalsh(A)
print("E_UHF = %.12f Ha  S2=%.10f" % (e, mf.spin_square()[0]))
for i, wi in enumerate(w[:5]):
    print("root %d  %.12f Ha = %.12f eV" % (i, wi, wi * HA2EV))
EOF
```

#### Pinned output (2026-07-23)

```
E_UHF = -147.633946785450 Ha  S2≈2.003411  converged=True
sf_channel = alpha_to_beta  n_ov = 27
root 0  0.001659121519 Ha =  0.045146996469 eV
root 1  0.057612188548 Ha =  1.567707515056 eV
root 2  0.057612188548 Ha =  1.567707515056 eV
root 3  0.111660939718 Ha =  3.038448959259 eV
root 4  0.288431775262 Ha =  7.848628442263 eV
```

| Quantity | Value |
|----------|-------|
| `pyscf` | 2.14.0 |
| `e_tot_ha` (UHF) | **−147.633946785450** |
| `excitation_ev[0]` | **0.045146996469** |
| `excitation_ev[1]` | **1.567707515056** |
| `excitation_ev[2]` | **1.567707515056** |
| `excitation_ev[3]` | **3.038448959259** |
| `excitation_ev[4]` | **7.848628442263** |

Ha→eV uses **27.211386245988** (CODATA), matching `units::kHartreeInEv`.

Root 0 is the near-zero Ms-reconstruction of the high-spin multiplet (UHF
spin contamination); roots 1–2 are a near-degenerate pair.

### Tolerance and rationale

**|ω_i − pin_i| < 1e-4 eV** (absolute) for the five lowest SF roots.

Rationale: job gate for this textbook STO-3G case; tight enough to catch
exchange-sign / channel-block errors while remaining honest for residual
SCF / ERI noise. Ground-state E_UHF may be checked at ~1e-4 Ha as sanity;
primary observables are the **excitation energies [eV]**.

### Literature pointers (method, not numbers)

- Y. Shao, M. Head-Gordon, A. I. Krylov, *J. Chem. Phys.* **118**, 4807 (2003) — SF-TDDFT/CIS.
- S. Hirata, M. Head-Gordon, *Chem. Phys. Lett.* **314**, 291 (1999) — TDA.
- A. Dreuw, M. Head-Gordon, *Chem. Rev.* **105**, 4009 (2005) — response review.

### Performance

Fair wall-time vs the offline collinear SF-CIS twin (ROHF warm-start → UHF +
dense SF-CIS \(A\); same geom/basis/method class as `reg_spin-flip-tda-o2`):

```bash
export OMP_NUM_THREADS=1 OMP_PROC_BIND=close
~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
  --method sf_tda --geom o2 --basis sto-3g --spin 2 --nstates 5 --repeat 5 \
  -- ./build/regressions/reg_spin-flip-tda-o2
```

| Side | Median wall [s] (n=5) |
|------|------------------------|
| PySCF twin (ROHF→UHF + SF-CIS) | **0.0326** |
| Atomiverse `reg_spin-flip-tda-o2` | **0.311** |
| **ratio** \(T_{\mathrm{atv}}/T_{\mathrm{pyscf}}\) | **9.56** (≤ 10.0 ✓) |

`within_10x = true`. Protocol: median of 5 runs; `OMP_NUM_THREADS=1`.

## Spin-conserving UHF TDA on O₂ and H₂O⁺

External oracle, PySCF 2.15.1. Run these commands from the repository root.
The geometry presets in `tools/pyscf_oracle/pin_scf.py` use Å. The O₂ bond
is 1.207500 along z. Water has O at (0, 0, 0.117300) and H at
(0, ±0.757200, −0.469200).

```bash
python -B tools/pyscf_oracle/pin_scf.py uhf-tda --geom o2 --basis sto-3g --cart --charge 0 --spin 2 --nstates 30 --conv-tol 1e-12
python -B tools/pyscf_oracle/pin_scf.py uhf-tda --geom water --basis sto-3g --cart --charge 1 --spin 1 --nstates 22 --conv-tol 1e-12
```

The complete printed records are [O₂](uhf-tda-o2.json) and
[H₂O⁺](uhf-tda-water.json). Both calculations use MINAO, an SCF gradient
threshold of 1e-10, TDA tolerance 1e-10 and a 200-cycle limit. Request the
entire trial space. PySCF `tdscf/uhf.py:TDA.kernel` returns these positive
roots above 0.001 Ha. Its `transition_dipole` and length-gauge
`oscillator_strength` supply the properties.

| PySCF 2.15.1 | α, β | e_tot_ha | positive_roots | excitation_ha[0] |
| --- | --- | ---: | ---: | ---: |
| O₂ | 9, 7 | -147.6339467854503 | 30 | 0.1483832148153555 |
| H₂O⁺ | 5, 4 | -74.65589871362087 | 22 | 0.08638101598126702 |

The CPU builds each spin block from the last AO index first. With that
index as the rows of T and column-major orbital coefficients C, each
GEMM writes TᵀC directly in the next contraction's layout. Coulomb and
exchange share the last virtual contraction. The β occupied–virtual
half also supplies the right pair of the αβ block. This preserves the
order of asymmetric input integrals and takes 16 contractions instead
of 20 for two populated UHF singles spaces, with O(N⁵) work and O(N⁴)
scratch for N basis functions. LSDA omits exchange.

### H32⁺ full-spectrum benchmark

The [PySCF 2.15.1 record](uhf-tda-h32.json) uses 16 pairs at
(3i, 0, 0) and (3i, 0, d) Å for i = 0 through 15. The first bond is
1.10 Å and the others are 0.74 Å. The doublet has 16 α and 15 β electrons
in 32 Cartesian STO-3G orbitals. Requesting 16 × 16 + 15 × 17 = 511 roots
spans the whole singles space in PySCF's `tdscf/uhf.py:TDA.get_init_guess`.
All 511 roots converged above 0.001 Ha with TDA tolerance 1e-10.
The record retains the determinant, ordered energies, transition dipoles
and strengths. The default output omits the response vectors.

```bash
python -B tools/pyscf_oracle/pin_scf.py uhf-tda --geom h32 --basis sto-3g --cart --charge 1 --spin 1 --nstates 511 --conv-tol 1e-10
```

For principal angles and projectors, append `--amplitudes` to the command
above and use the MO coefficients and amplitudes from that same run.
As in the smaller cases, `amplitudes[root][spin][i][a]` holds the PySCF X
blocks in occupied–virtual order, with α before β. Keep the expanded JSON
separate from the compact pin.

For timing, repeat the original command with
`--conv-tol 1e-13` to match the registered H32⁺ energy threshold.
A small orbital error can move strength between nearby roots while leaving
the total strength nearly unchanged. In particular, compare the individual
strength of root 77 and the projectors of roots 52 and 53 (one-based).

All three runs start from MINAO and allow 200 SCF cycles. The CPU requires
a combined orthogonalized commutator norm below 1e-13. Its two off-diagonal
blocks are transposes up to sign, so PySCF uses an occupied–virtual gradient
threshold of 1e-13/√2. Both omit a separate density test. PySCF's extra
post-convergence cycle is off. CUDA additionally requires a density change
below 1e-13 and uses an orbital bound of √(1e-13). These different stopping
conditions prevent a matched CUDA timing comparison.

PySCF reports −17.329263351082034 Ha, first and last excitation energies
0.10829984283489257 and 1.724611932340799 Ha, and summed oscillator
strength 17.20340541436371. The benchmark uses the energy and strength
tolerances below. Full replay checks individual energies and grouped
properties separately.

### Public replay and method

Link [uhf-tda.cpp](uhf-tda.cpp) against Atomiverse with HF enabled and
run once with `o2` and once with `water`. The CPU client also accepts
`h32` for all 511 roots. Use the `--amplitudes` export above for its subspace checks.
The final ten lines give UHF energy
in Ha, occupations and row-major MO coefficients for each spin (α first),
energies in eV, strengths, dipoles in atomic units, Xα and Xβ. The client
calls `UHF::run(frame)`, then `TDA<UHF>::run(n_states)` and `amplitudes()`.
Only the separate spin-flip replays use an ROHF warm start.

For real integer occupations, order singles by spin, occupied orbital i,
then virtual orbital a. PySCF's `tdscf/uhf.py:get_ab/add_hf_` gives

\[
A_{iaσ,jbτ}=δ_{στ}δ_{ij}δ_{ab}(ε_{aσ}-ε_{iσ})
 +(iσ aσ|jτ bτ)-δ_{στ}(iσ jσ|aσ bσ).
\]

The dense solver uses four successive rectangular contractions per ERI
block, three Coulomb blocks and two same-spin exchange blocks. Symmetry
supplies the other triangle. Diagonalizing A yields the same eigenproblem
as PySCF's `gen_tda_operation` with Y zero. For N basis functions and
D ≤ 512 singles the costs are O(N⁵ + D³) time and O(N⁴ + D²) storage.
Normalize X across both spins, sum their contributions to
\(μ=\sum_{σia} X_{iaσ}\langle iσ|r|aσ\rangle\), and use
\(f=2ω|μ|^2/3\) with ω in Ha.

### Checks

Match occupations and determinants first (absolute energy error below
1e-6 Ha). Convert the native pins with 27.211386245988 eV/Ha. Require
every ordered energy error below 1e-4 eV. Group adjacent pinned energies
within 1e-6 eV, retaining all members. Compare summed strengths within
1e-3 and compare the dipole Gram matrix μᵀμ per group. Rotate each spin
block into the oracle basis with the occupied and virtual submatrices
of C_refᵀ S C_run. Compare principal angles between orthonormalized
subspaces, projector differences and spin-block traces, each below 1e-4.
This preserves arbitrary phases and rotations inside a multiplet.

| Maximum absolute FP64 error against PySCF 2.15.1 across both backends | O₂ (21 groups) | H₂O⁺ (22 groups) |
| --- | ---: | ---: |
| UHF energy (Ha) | 5.69e-13 | 7.11e-14 |
| Excitation (eV) | 1.24e-10 | 5.42e-11 |
| Summed f | 1.40e-11 | 1.43e-12 |
| Dipole Gram (Frobenius, a.u.²) | 1.68e-11 | 3.31e-12 |
| Principal angle (rad) | 1.65e-10 | 2.62e-11 |
| Projector (Frobenius) | 2.46e-10 | 3.71e-11 |
| Spin trace | 4.83e-12 | 2.26e-11 |

### CUDA replay

Compile the same client as CUDA C++20 with HF and CUDA enabled. It runs
both public methods on copies of one Frame and prints six lines before the
CPU record. These contain UHF energy, excitation energies, strengths,
dipoles, Xα and Xβ in the same units and order.
The replay uses the coordinate precision of the CUDA Frame for both
methods. Single mode rounds coordinates to float before either solve.
The Gaussian kernels still use FP64 and the external pins are unchanged.

The FP64 replay requires relative errors below 1e-9 for the UHF energy,
each excitation and each bright group's summed strength. The signed
multiplet sizes in the client encode the PySCF groups above. Negative
sizes identify dipole-forbidden groups (pinned f below 5e-22, with all
bright groups above 1e-3). For these zeros require both strengths and
their difference below 1e-9 in absolute value. The dipole Gram difference
in Frobenius norm and each spin trace difference must also be below 1e-9.

The public client checks rotation-invariant observables. For each backend
it also requires every entry of Xα Xαᵀ + Xβ Xβᵀ to agree with the identity
within 1e-9. This catches a repeated eigenvector even when a degenerate
group retains its total spin weights.
A separate diagnostic replay retrieved converged CUDA orbitals after the solve,
verified identical printed response data and applied the orbital alignment
above with CPU as reference. Both the principal angle in radians and
projector difference must be below 1e-9. Maxima below are rounded up.

| FP64 CUDA vs CPU | O₂ | H₂O⁺ |
| --- | ---: | ---: |
| Excitation (relative) | 8.44e-13 | 7.13e-13 |
| Bright summed f (relative) | 2.10e-11 | 8.70e-11 |
| Forbidden summed f (absolute) | 4.01e-22 | 3.51e-30 |
| Principal angle (rad) | 7.68e-11 | 9.28e-12 |
| Projector (Frobenius) | 1.25e-10 | 1.32e-11 |

Both UHF methods normalize the rounded STO-3G contractions. For the tight
CPU reference the commutator tolerance is 1e-12 Ha. Transition moments
depend on orbital errors to first order, so agreement in total energy
alone cannot establish agreement in oscillator strength.

The response reads the two converged column-major orbital sets and the
AO ERIs on the UHF stream. Each contraction views its input as N rows
and computes TᵀC, rotating the new orbital to the slowest index. Four such
rotations yield (a,i,b,j) for Coulomb or (a,b,i,j) for exchange, fastest
index first. Each lower-triangle element has one writer per contribution.
The two scratch slabs are shared across all five blocks. Within each spin
row the first virtual contraction is common to Coulomb and exchange.
The two Coulomb blocks in the β row also share the second contraction.
Keeping these prefixes reduces the five transforms from 20 to 16 GEMMs
when both spins contribute. The replay checks the lowest root against
the CPU before checking all roots from the same CUDA reference. The dense
eigensolve uses the lower triangle. Only roots above 0.001 Ha enter the
transition calculation. For each unique AO pair, raising the first
Cartesian power gives the integral of r−A with unchanged primitive
coefficients. Adding A times overlap recovers r. Three batched projections
per spin form the stacked D×3 matrix for contraction with X. This retains
the time and storage bounds above.

### Python full RKS response against PySCF 2.15.1

The independent records in [rks-tddft.jsonl](rks-tddft.jsonl) supplement
the PySCF 2.14.0 records above. Generate them from the repository root
with PySCF 2.15.1 and jq, then replay with the HF Python extension.

```bash
for xc in pbe b3lyp; do
    for case in 'h2 1 singlet' 'h2 1 triplet' 'ch4 20 singlet'; do
        set -- $case
        python -B tools/pyscf_oracle/pin_scf.py rks-tddft \
            --geom "$1" --basis sto-3g --cart --charge 0 --spin 0 --xc "$xc" \
            --nstates "$2" --conv-tol 1e-12 --channel "$3" --td-conv-tol 1e-9
    done
done | jq -c . > regressions/scf/tddft/rks-tddft.jsonl
python regressions/scf/tddft/rks-tddft.py
```

The input geometries are the H₂ and tetrahedral methane presets in
`pin_scf.py`. Both use level 3, Treutler radial grids and radii adjustment,
NWChem pruning and no additional density cutoff. PySCF's
`tdscf/rks.py:tddft` selects Casida for PBE and the full
`tdscf/rhf.py:TDHF.kernel` for B3LYP. The native solver diagonalizes
`T(A+B)T` with `T = (A−B)^(1/2)` for these stable references.
Its unit-normalized amplitudes carry a factor √2 in the dipole,
equivalent to PySCF's half-normalized restricted amplitudes.

Require ground energies within 1e-4 Ha, every ordered root within 1e-4 eV
(27.211386245988 eV/Ha), and summed strengths within 0.15 per multiplet.
Group adjacent oracle roots within 1e-7 eV. Compare the Cartesian dipole
Gram matrix within 1e-4 (e·Bohr)² per element to allow rotations of
degenerate eigenvectors. Check the length-gauge strength identity to 1e-12.
H₂ transverse dipoles vanish by axial symmetry (1e-10 e·Bohr), longitudinal
magnitudes agree within 1e-4 e·Bohr and triplets are exactly dark. The H₂
singlets must stay at least 0.05 eV from the archived TDA roots.

#### Dense restricted kernel

As in PySCF's `tdscf/rhf.py:get_ab`, the semilocal contribution contracts
orbital products with the spin-adapted XC kernel. For each grid point let
\(u_s=(\rho_s,\nabla\rho_s)\) and \(v_\alpha=\partial f/\partial u_\alpha\).
For a GGA its gradient component is
\(2v_{\sigma_{aa}}\nabla\rho_\alpha+v_{\sigma_{ab}}\nabla\rho_\beta\).
LDA uses only density. Atomiverse takes central differences of this local
potential along \((e_d,\pm e_d)\) in the two spin channels to obtain column
\(d\) of \(H\), with plus for singlets and minus for triplets. The step in
atomic units is 1e-5 times the per-spin density above the vacuum threshold,
so neither sample crosses the cutoff. Points at or below it contribute zero.

A unit orbital rotation changes these fields by
\(Q_{g,ai}=(\phi_i\phi_a,\nabla(\phi_i\phi_a))\). The chain rule gives
\(K=\sum_g w_g Q_g^T\,\mathrm{sym}(H_g)\,Q_g\), ordered by
\(a n_{\rm occ}+i\). Symmetrizing before contraction permits computing one
triangle. After orbital projection, for G points and P pairs this costs
O(G) local XC evaluations and O(G P²) contraction work. Each worker retains
one P × P partial matrix and O(B P) pair data for a B-point grid block.
The matrix-free solver still differences the integrated potential along
the trial direction. The water unit test compares these independent ways
of applying K in both spin channels.

## Restricted TDA from Python

PySCF 2.15.1 supplies the external reference. The seven lines of
[`rks-tda.jsonl`](rks-tda.jsonl) record the coordinates in Å, Cartesian basis,
spin channel, quadrature, convergence, energies in Ha and eV, transition
dipoles in atomic units and dimensionless oscillator strengths. Regenerate
from the repository root with PySCF installed.

```bash
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
{
  for xc in lda,vwn b3lyp; do
    for spec in 'h2 1 singlet' 'ch4 20 singlet' 'ch4 20 triplet'; do
      set -- $spec
      python tools/pyscf_oracle/pin_scf.py rks-tda --geom "$1" --basis sto-3g \
        --cart --charge 0 --spin 0 --xc "$xc" --nstates "$2" --channel "$3" \
        --conv-tol 1e-12 --td-conv-tol 1e-9 --td-max-cycle 200
    done
  done
  python tools/pyscf_oracle/pin_scf.py rks-tda --geom benzene --basis '6-31g*' \
    --cart --charge 0 --spin 0 --xc lda,vwn --nstates 1 --channel singlet \
    --conv-tol 1e-10 --td-conv-tol 1e-9 --td-max-cycle 300
} | jq -c . > regressions/scf/tddft/rks-tda.jsonl
```

With Atomiverse and molpy installed, run
`python regressions/scf/tddft/rks-tda.py`. PySCF uses level 3 with
`small_rho_cutoff=0`. Map `lda,vwn` to LSDA. For H₂ at 0.74 Å, retain the
SG0 checks against the archived PySCF 2.14.0 singlets (26.44300291 eV
for LSDA and 25.928364822972 eV for B3LYP) and require absolute errors
below 0.05 eV against both versions. Use MatchPySCF and less than 1e-4 eV
absolute error per ordered root for methane (all 20 per spin and functional)
and benzene (LSDA first singlet, 5.402168391636374 eV). Triplets are dark.

PySCF `tdscf/rks.py:TDA` inherits `tdscf/rhf.py:TDA.kernel`. Its
`gen_tda_operation` uses the spin-adapted response of
`scf/_response_functions.py:_gen_rhf_response`. In the notation above,
solve AX = ωX with Y = 0. For singlets A is the diagonal orbital gap
plus 2(ia|jb) − α(ij|ab) and the sum of same- and opposite-spin XC
kernels. Triplets omit the Coulomb term and subtract the opposite-spin
kernel. Convert ω with 27.211386245988 eV/Ha.

Benzene has 102 orbitals and 1701 occupied–virtual pairs. It exercises
the matrix-free Davidson path above 512 pairs. Like PySCF's
`TDA.get_init_guess`, start with all gaps within 0.001 Ha of or below
the last requested gap. Also include the lowest interacting diagonal
entries, one per requested root, because Coulomb repulsion can raise
a frontier excitation above an uncoupled state outside that window.
An isolated seed can converge to an excited
symmetry sector while missing the lowest root. This changes only the
starting subspace. The per-root residual threshold remains 1e-9 Ha.
PySCF tests squared correction norms, so the pin uses a linear-dependence
cutoff of 1e-24 to retain directions down to that residual.

### Eight-water LSDA/STO-3G Davidson restart

The [input](../../../benchmarks/scf/bench_rks_tda.py) takes the first 24 atoms
of `water_chain16` from [hf.json](../../../benchmarks/systems/hf.json).
Run the independent participant from the repository root to regenerate the
reference. Compare each of the eight lowest energies per spin within 1e-4 eV
and the ground-state total within 1e-8 Ha.

```python
import pyscf
from benchmarks.scf.bench_rks_tda import SPEC
from benchmarks.scf.dft import pyscf_adapter

row = SPEC.rows[0]
oracle = next(p for p in row.participants if p.id == row.reference)
run = pyscf_adapter(row, row.systems[0], oracle, threads=8)
print(pyscf.__version__, run()["observables"])
```

PySCF 2.15.1, Cartesian, level 3, no density pruning, both channels converged

```text
energy_hartree = -597.8471072633135
singlet_energy_ev = [9.986709810816853, 9.986828082307989, 9.994114881008999, 9.994412581048643, 9.999343160121029, 9.999551576998064, 10.007657425760637, 10.008318363196478]
triplet_energy_ev = [9.485857990151167, 9.487061145926864, 9.488251712096714, 9.488992394410737, 9.491597751099263, 9.491606245037723, 9.530610022122223, 9.53061002212264]
```

With 640 occupied–virtual pairs, the initial 13 trial vectors and 88
corrections can fill the workspace before convergence. At capacity, retain
the lowest (2k) Ritz vectors for (k) requested roots. For basis (V),
cached products (W=AV) and retained projected eigenvectors (S), replace
the pair by (VS,WS). Since (A(VS)=(AV)S), the restart preserves the
retained response without new kernel evaluations. The two rotations cost
(O(nmk)) for (n) pairs and (m) trial vectors. Continue with the same
1e-9 Ha residual threshold and the original 300-iteration budget.

For density-only XC, the Davidson product uses the same local derivative
as the dense response. As in PySCF `dft/numint.py` (`nr_rks_fxc`), the
reference density and kernel are fixed during the solve. On each grid
block, let \(O,V\) be occupied and virtual orbital values and \(H_g\) the
quadrature weight times the spin-adapted derivative of the alpha potential.
For trial amplitudes \(X_{ia}\), compute

\[
r_g = \sum_a (OX)_{ga} V_{ga}, \qquad
KX = O^T \operatorname{diag}(H_g r_g) V .
\]

Expanding both products gives the same orbital-pair integral as the dense
matrix. The two contractions cost \(O(G n_o n_v)\) per direction for
\(G\) points. Caching the orbitals and derivative takes
\(O(G(n_o+n_v))\) storage and avoids evaluating two perturbed XC potentials
per direction. Gradient-dependent functionals retain the directional
finite difference in the matrix-free solver.

## Python UKS TDA on O₂ and H₂O⁺

The external pin [uks-tda.jsonl](uks-tda.jsonl) contains the two PySCF
2.15.1 outputs in command order. Generate them from the repository root
with one OpenMP and BLAS thread.

```bash
python tools/pyscf_oracle/pin_scf.py uks-tda --geom o2 --basis sto-3g --cart --charge 0 --spin 2 --xc LDA,VWN --nstates 5 --conv-tol 1e-12
python tools/pyscf_oracle/pin_scf.py uks-tda --geom water --basis sto-3g --cart --charge 1 --spin 1 --xc LDA,VWN --nstates 5 --conv-tol 1e-12
```

PySCF's `tdscf/uks.py:TDA` inherits `tdscf/uhf.py:TDA.kernel`.
For LDA,VWN the action in `_gen_tda_operation` adds the Coulomb response
of the total transition density and the two-spin XC response to the
orbital gaps. Atomiverse diagonalizes the corresponding dense matrix.
The two calculations preserve spin and include both spin blocks together.

Run `python regressions/scf/tddft/uks-tda.py` with the HF extension.
The replay uses the same Cartesian geometries (Å), PySCF level 3 quadrature
and SCF energy tolerance of 1e-12 Ha. Check SCF and all five oracle roots
for convergence. For an independent check of PySCF's 0.001 Ha filter,
repeat the commands with `--nstates 30` for oxygen and `--nstates 22` for
water cation, the entire singles spaces. Require all roots to be returned.
The replay requires the lowest unfiltered Atomiverse root to exceed that
threshold before comparing by index, retaining repeated roots.

The O₂ gate stays at 1e-4 eV per root against the five values above.
For H₂O⁺ use 1e-6 Ha per root (27.211386245988 eV/Ha), the SCF residual
scale. Both ground-state energies use the O₂ sanity window of 1e-4 Ha.

Compare all five H₂O⁺ length-gauge oscillator strengths with PySCF to
1e-5 absolute, including the dark second root. For the four bright roots,
estimate first-order mixing from the 1e-6 Ha residual scale divided by
the smallest spacing among these roots (0.0157 Ha). Since the dipole
enters quadratically, twice this fraction times the largest pinned
strength (0.059) gives about 7.5e-6. The energy factor contributes
less than 8e-7 at the lowest excitation (0.078 Ha). Round this estimate
up to 1e-5. An absolute comparison also works at zero.

## Python UKS full response on triplet oxygen

The two records in [uks-tddft.jsonl](uks-tddft.jsonl) are a PySCF 2.15.1
replay of the 2.14.0 oxygen case above, in full-response and TDA order.
Use neutral Cartesian STO-3G O₂ along z at 1.2075 Å, spin 2 (9α, 7β),
LDA,VWN and the level-3 grid. From the repository root, run

```sh
for method in uks-tddft uks-tda; do
  python tools/pyscf_oracle/pin_scf.py "$method" --geom o2 --basis sto-3g \
    --spin 2 --charge 0 --cart --xc LDA,VWN --nstates 5 --conv-tol 1e-12
done
python regressions/scf/tddft/uks-tddft.py
```

PySCF's `tdscf.TDDFT` selects `tdscf.uks.CasidaTDDFT` for pure LSDA.
The Python replay uses MINAO and the same dense A/B solver as the C++
case. Require a converged triplet, ground energy within 1e-4 Ha and each
ordered root within 1e-4 eV (27.211386245988 eV/Ha). The fourth root
must also differ from the TDA control by at least 0.005 eV.
