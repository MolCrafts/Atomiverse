# scf/multireference

One case; every section below is run by `atv_regressions --case scf/multireference` and keeps its own oracle record.


## H2CO CIS(D)/STO-3G — S1 excitation energy pin

Closed-shell **CIS(D)** (doubles correction on RHF TDA/CIS) for the lowest
singlet of formaldehyde / STO-3G. Product API: `CISD<RHF>::run(n_states)` after
`run(frame)`.

Literature / theory:

- M. Head-Gordon, R. J. Rico, M. Oumi, T. J. Lee, *A doubles correction to
  electronic excited states from configuration interaction in the space of
  single substitutions*, Chem. Phys. Lett. **219**, 21 (1994).
  DOI [10.1016/0009-2614(94)00070-0](https://doi.org/10.1016/0009-2614(94)00070-0)
  — spin-orbital eqs. (8), (13), (14):  
  \(\omega^{\mathrm{CIS(D)}}=\omega^{\mathrm{CIS}}+U+V\) with  
  \(V=-\tfrac14\sum_{ijab}(\tilde u_{ij}^{ab})^2/(\Delta_{ij}^{ab}-\omega)\) and  
  \(U=\sum_{ia}b_i^a v_i^a\).
- Parent CIS = RHF-TDA (Hirata & Head-Gordon 1999).

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).
PySCF supplies RHF + TDA amplitudes/integrals; the Head-Gordon CIS(D)
correction is evaluated offline with the same spin-orbital formulas as the
engine (PySCF has no built-in CIS(D) product path).

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂CO (formaldehyde), charge 0, singlet |
| Geometry (Å) | C(0,0,0); O(0,0,1.21); H(0,±0.943,−0.587) — `pin_scf` `h2co` preset |
| Basis | STO-3G |
| Angular convention | `cart=True` (no \(d\) shells; engine-neutral) |
| SCF | RHF, `conv_tol=1e-12` |
| CIS | `pyscf.tdscf.TDA(mf)`, `nstates≥3`, `conv_tol=1e-12` |
| CIS(D) | Head-Gordon 1994 spin-orbital \(U+V\) on each TDA root |
| AO / MO | 12 AO; 8 occupied, 4 virtual spatial MOs |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py cisd \
    --geom h2co --basis sto-3g --nstates 3 --conv-tol 1e-12
```

Equivalent explicit script (Head-Gordon eqs. on PySCF TDA + MO ERI):

```python
import numpy as np
from pyscf import gto, scf, tdscf, ao2mo
HA_TO_EV = 27.211386245988
mol = gto.M(atom="""
C  0.000000  0.000000  0.000000
O  0.000000  0.000000  1.210000
H  0.000000  0.943000 -0.587000
H  0.000000 -0.943000 -0.587000
""", basis="sto-3g", unit="Angstrom", verbose=0)
mf = scf.RHF(mol); mf.conv_tol = 1e-12; e_hf = mf.kernel()
td = tdscf.TDA(mf); td.nstates = 3; td.conv_tol = 1e-12; td.kernel()
## ... build spin-orbital ⟨pq||rs⟩ from ao2mo.full, MP2 a_ij^ab,
## ũ_ij^ab (eq.8), v_i^a (eq.13), ω_CIS(D)=ω+U+V (eq.14);
## PySCF TDA X has Σ X² = 1/2 ⇒ spin-orb b_{iσ}^{aσ} = X_ia
```

### Pinned values

| Quantity | Pin | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −112.353990369522 Ha | 1e-6 Ha (reference) |
| CIS S1 \(\omega\) | 0.157224592070 Ha = **4.278299102174 eV** | 1e-4 eV |
| CIS(D) S1 \(\omega\) | 0.167010118990 Ha = **4.544576854822 eV** | **1e-4 eV** (product gate) |
| Doubles corr. \(U+V\) (S1) | +0.009785526920 Ha ≈ +0.2663 eV | (diagnostic) |

CODATA \(1\,\mathrm{Ha}=27.211386245988\,\mathrm{eV}\)
(`units::kHartreeInEv`) — both sides of the eV gate use the same factor.

On this minimal basis the S1 doubles correction is a small **blue** shift
(\(+0.27\,\mathrm{eV}\)); with larger bases Head-Gordon et al. typically find a
red shift for the valence \(n\to\pi^*\) of CH₂O. The pin is the Head-Gordon
formula evaluated on the PySCF RHF/TDA reference above, not an experimental
band origin.

### Gates (product regression)

- CIS(D) S1: \(|\omega_{\mathrm{ours}}-\mathrm{pin}| < 10^{-4}\,\mathrm{eV}\).
- CIS S1 (parent): same 1e-4 eV gate (sanity that TDA matches the pin root).
- \(E_{\mathrm{RHF}}\): \(10^{-6}\) Ha.


## H2 / STO-3G — unified determinant-CI engine equivalence

`RHF::fci` and `RHF::casci(2,2)` must both reproduce the offline PySCF full-CI
pin AND agree with each other to machine precision. On H2 / STO-3G the full CI
space and the CAS(2e,2o) space are identical, so FCI == CASCI(full space) is
exact. This is the numeric equivalence gate for scf-review-03-posthf-dedup: it
proves that unifying the determinant-CI machinery (formerly forked between
`fci.cpp` and `casscf.cpp`) into one engine changed no number and that both
public entry points route the same engine.

Product API (out-of-library consumer, public headers only):

```cpp
RHF::fci(frame);                       // full CI, drives a fresh RHF
RHF::casci(frame, /*ncas=*/2, /*nelecas=*/2);  // full valence CAS, drives a fresh RHF
```

Literature / theory:

- B. O. Roos, *The Complete Active Space Self-Consistent Field Method and its
  Applications in Electronic Structure Calculations*, Adv. Chem. Phys. **69**,
  399 (1987). DOI [10.1002/9780470142943.ch7](https://doi.org/10.1002/9780470142943.ch7)
- Szabo & Ostlund, *Modern Quantum Chemistry*, Dover (1996), §2.3 (Slater–Condon
  rules), ISBN 0-486-69186-1.
- On the two-electron / two-orbital H2 foothold, CASCI(2e,2o) is **identical** to
  full CI in the basis (and to CCSD / CISD).

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂, charge 0, singlet |
| Geometry (Å) | H(0,0,0); H(0,0,0.74) — `pin_scf` `h2` preset |
| Basis | STO-3G |
| Angular convention | `cart=True` (s only; engine-neutral) |
| SCF | RHF, `conv_tol=1e-12` |
| FCI | `pyscf.fci.FCI(mf)` (full space) |
| CASCI | `pyscf.mcscf.CASCI(mf, ncas=2, nelecas=2)` |
| AO / MO | 2 AO; 1 occupied, 1 virtual spatial MO; ncore=0 |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py casci \
    --geom h2 --basis sto-3g --ncas 2 --nelecas 2 --conv-tol 1e-12
```

Equivalent (FCI == CASCI(full) on this system):

```python
from pyscf import gto, scf, mcscf, fci
mol = gto.M(atom="""
H  0.000000  0.000000  0.000000
H  0.000000  0.000000  0.740000
""", basis="sto-3g", unit="Angstrom", cart=True, verbose=0)
mf = scf.RHF(mol); mf.conv_tol = 1e-12; e_hf = mf.kernel()
e_fci = fci.FCI(mf).kernel()[0]
mc = mcscf.CASCI(mf, 2, 2); e_cas = mc.kernel()[0]
print(e_hf, e_fci, e_cas)   # e_fci == e_cas == -1.137283834488502
```

### Pinned values

| Quantity | Pin | Tolerance |
|---|---|---|
| \(E_{\mathrm{FCI}}\) (total) | −1.137283834488502 Ha | 1e-6 Ha |
| \(E_{\mathrm{CASCI}(2,2)}\) (total) | −1.137283834488502 Ha | 1e-6 Ha |
| \(|E_{\mathrm{FCI}} - E_{\mathrm{CASCI}}|\) | 0 | **1e-12 Ha** (equivalence gate) |

The full-CI total −1.137283834488502 Ha is the offline PySCF 2.14.0 literal
(`mc.e_tot` of `pyscf.mcscf.CASCI`); FCI coincides with CASCI(2,2) to ~1e-14 Ha
on this system.

### Gates (product regression)

- \(|E_{\mathrm{FCI}} - \mathrm{pin}| < 10^{-6}\,\mathrm{Ha}\)
- \(|E_{\mathrm{CASCI}} - \mathrm{pin}| < 10^{-6}\,\mathrm{Ha}\)
- \(|E_{\mathrm{FCI}} - E_{\mathrm{CASCI}}| < 10^{-12}\,\mathrm{Ha}\) (unified-engine equivalence)
- `ncore == 0`, `ncas == 2`, `nelecas == 2`
- runs in < 60 s; no live third-party call.


## H2 CASSCF(2,2)/STO-3G — total energy pin

Closed-shell **CASSCF** with a full valence active space on H₂ / STO-3G.
Product API: `RHF::casscf(frame, /*ncas=*/2, /*nelecas=*/2)` (drives a fresh
RHF, freezes no core, dense FCI in the 2-orbital active space; orbital
optimization has no non-redundant pairs when `ncas = n_mo`).

Literature / theory:

- B. O. Roos, *The Complete Active Space Self-Consistent Field Method and its
  Applications in Electronic Structure Calculations*, Adv. Chem. Phys. **69**,
  399 (1987). DOI [10.1002/9780470142943.ch7](https://doi.org/10.1002/9780470142943.ch7)
- On this two-electron / two-orbital foothold, CASSCF(2e,2o) is **identical** to
  CASCI / full CI in the basis (active–active rotations are redundant; no core
  or virtual outside the active window).

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂, charge 0, singlet |
| Geometry (Å) | H(0,0,0); H(0,0,0.74) — `pin_scf` `h2` preset |
| Basis | STO-3G |
| Angular convention | `cart=True` (s only; engine-neutral) |
| SCF | RHF, `conv_tol=1e-12` |
| CASSCF | `pyscf.mcscf.CASSCF(mf, ncas=2, nelecas=2)`, `conv_tol=1e-12` |
| AO / MO | 2 AO; 1 occupied, 1 virtual spatial MO; ncore=0 |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py casscf \
    --geom h2 --basis sto-3g --ncas 2 --nelecas 2 --conv-tol 1e-12
```

Equivalent:

```python
from pyscf import gto, scf, mcscf
mol = gto.M(atom="""
H  0.000000  0.000000  0.000000
H  0.000000  0.000000  0.740000
""", basis="sto-3g", unit="Angstrom", cart=True, verbose=0)
mf = scf.RHF(mol); mf.conv_tol = 1e-12; e_hf = mf.kernel()
mc = mcscf.CASSCF(mf, 2, 2); mc.conv_tol = 1e-12
e_mc = mc.kernel()[0]
print(e_hf, e_mc, e_mc - e_hf, mc.converged)
```

### Pinned values

| Quantity | Pin | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −1.116759307396426 Ha | 1e-6 Ha |
| \(E_{\mathrm{corr}}\) (CASSCF) | −0.020524527092077 Ha | **1e-6 Ha** |
| \(E_{\mathrm{tot}}\) (CASSCF) | −1.137283834488502 Ha | **1e-6 Ha** (product gate) |

CASSCF(2,2) coincides with CASCI / FCI / CCSD to ~1e-14 Ha on this system
(full valence active space; zero non-redundant orbital rotations).

### Gates (product regression)

- \(|E_{\mathrm{tot,ours}} - \mathrm{pin}| < 10^{-6}\,\mathrm{Ha}\) (primary gate)
- \(|E_{\mathrm{corr,ours}} - \mathrm{pin}| < 10^{-6}\,\mathrm{Ha}\)
- \(E_{\mathrm{RHF}}\): \(10^{-6}\) Ha
- `ncore == 0`, `ncas == 2`, `nelecas == 2`, `converged == true`
- CASSCF energy equals CASCI on the same reference to \(10^{-10}\) Ha

### Performance

Fair wall-time vs PySCF (offline; never ctest):

```bash
export OMP_NUM_THREADS=1
~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
    --method casscf --geom h2 --basis sto-3g --repeat 5 -- \
    ./build/regressions/reg_casscf-h2-sto3g
```

| Field | Value |
|---|---|
| Protocol | median of ≥5 runs; ratio = T_atv / T_pyscf |
| Target | ratio ≤ 10.0 |
| PySCF median wall | 0.2112 s |
| Atomiverse median wall | 0.0092 s |
| **ratio_atv_over_pyscf** | **0.0435** |
| **within_10x** | **true** |
| Bench date | 2026-07-23, login node, OMP_NUM_THREADS=1 |

H₂/STO-3G is startup-dominated; ATV is faster than PySCF on this foothold
(ratio ≪ 1). No performance optimization pass required.


## H2 SC-NEVPT2 / CASSCF(2,2)/STO-3G — correlation pin

Closed-shell **strongly contracted NEVPT2** on a full-valence CASSCF(2,2)
reference for H₂ / STO-3G. Product API:
`NEVPT2<RHF>{rhf}.run(frame, /*ncas=*/2, /*nelecas=*/2)` (drives RHF → CASSCF → SC-NEVPT2).

Literature / theory:

- C. Angeli, R. Cimiraglia, S. Evangelisti, T. Leininger, J.-P. Malrieu,
  *Introduction of n-electron valence states for multireference perturbation
  theory*, J. Chem. Phys. **114**, 10252 (2001).
  DOI [10.1063/1.1361246](https://doi.org/10.1063/1.1361246)
- C. Angeli, R. Cimiraglia, J.-P. Malrieu, *n-electron valence state
  perturbation theory: A spinless formulation and an efficient implementation
  of the strongly contracted and of the partially contracted variants*,
  J. Chem. Phys. **117**, 9138 (2002).
  DOI [10.1063/1.1515317](https://doi.org/10.1063/1.1515317)

On this two-electron / two-orbital foothold, CASSCF(2e,2o) spans **all** MOs
(`ncore = 0`, `nvirt = 0`). Every SC-NEVPT2 perturber class (Sr, Si, Sij, Srs,
Sir, Sijr, Srsi, Sijrs) requires at least one inactive or external index, so
the PT2 correction is **identically zero** and
\(E_{\mathrm{NEVPT2}} = E_{\mathrm{CASSCF}} = E_{\mathrm{FCI}}\).

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂, charge 0, singlet |
| Geometry (Å) | H(0,0,0); H(0,0,0.74) — `pin_scf` `h2` preset |
| Basis | STO-3G |
| Angular convention | `cart=True` (s only; engine-neutral) |
| SCF | RHF, `conv_tol=1e-12` |
| CASSCF | `pyscf.mcscf.CASSCF(mf, ncas=2, nelecas=2)`, `conv_tol=1e-12` |
| NEVPT2 | `pyscf.mrpt.NEVPT(mc).kernel()` (strongly contracted default) |
| AO / MO | 2 AO; ncore=0, ncas=2, nvirt=0 |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-24, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py nevpt2 \
    --geom h2 --basis sto-3g --ncas 2 --nelecas 2 --conv-tol 1e-12
```

Equivalent:

```python
from pyscf import gto, scf, mcscf, mrpt
mol = gto.M(atom="""
H  0.000000  0.000000  0.000000
H  0.000000  0.000000  0.740000
""", basis="sto-3g", unit="Angstrom", cart=True, verbose=0)
mf = scf.RHF(mol); mf.conv_tol = 1e-12; e_hf = mf.kernel()
mc = mcscf.CASSCF(mf, 2, 2); mc.conv_tol = 1e-12
e_mc = mc.kernel()[0]
e_pt2 = mrpt.NEVPT(mc).kernel()
print(e_hf, e_mc, e_pt2, e_mc + e_pt2, mc.ncore)
```

### Pinned values

| Quantity | Pin | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −1.116759307396426 Ha | 1e-6 Ha |
| \(E_{\mathrm{CASSCF}}\) | −1.137283834488502 Ha | 1e-6 Ha |
| \(E_{\mathrm{corr}}\) (SC-NEVPT2 PT2) | **0.0** Ha | **1e-6 Ha** (product gate) |
| \(E_{\mathrm{tot}}\) (NEVPT2) | −1.137283834488502 Ha | **1e-6 Ha** |

`e_corr` is the PT2 correction vs CASSCF (PySCF `mrpt.NEVPT.e_corr`), not
vs HF. On this system it is exactly zero by construction of the active space.

### Gates (product regression)

- \(|E_{\mathrm{corr,ours}} - 0| < 10^{-6}\,\mathrm{Ha}\) (primary gate)
- \(|E_{\mathrm{tot,ours}} - \mathrm{pin}| < 10^{-6}\,\mathrm{Ha}\)
- \(E_{\mathrm{CASSCF}}\), \(E_{\mathrm{RHF}}\): \(10^{-6}\) Ha
- `ncore == 0`, `nvirt == 0`, `ncas == 2`, `nelecas == 2`, `converged == true`
- NEVPT2 total equals CASSCF on the same reference to \(10^{-10}\) Ha

### Performance

Fair wall-time vs PySCF (offline; never ctest):

```bash
export OMP_NUM_THREADS=1
~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
    --method nevpt2 --geom h2 --basis sto-3g --repeat 5 -- \
    ./build/regressions/reg_nevpt2-h2-sto3g
```

| Field | Value |
|---|---|
| Protocol | median of ≥5 runs; ratio = T_atv / T_pyscf |
| Target | ratio ≤ 10.0 |
| PySCF median wall | 0.1725 s |
| Atomiverse median wall | 0.0125 s |
| **ratio_atv_over_pyscf** | **0.0723** |
| **within_10x** | **true** |
| Bench date | 2026-07-24, login node, OMP_NUM_THREADS=1 |

H₂/STO-3G is startup-dominated; ATV is faster than PySCF on this foothold
(ratio ≪ 1). No performance optimization pass required.


## H2O CASSCF(2,2)/STO-3G — total energy pin

Closed-shell **CASSCF(2,2)** on H₂O / STO-3G. Unlike the H₂ full-valence
section, this active space does not span the basis: RHF has 5 occupied
spatial orbitals and STO-3G has 7 MOs, so `ncore = 4` and `nvirt = 1`.
Core–active, active–virtual and core–virtual rotations are non-redundant
and the orbital macro-iteration runs.

Product API: `CASSCF<RHF>{rhf, ncas=2, nelecas=2}.run(frame)`.

Literature / theory: same Roos 1987 review as the H₂ section.

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂O, charge 0, singlet |
| Geometry (Å) | O(0, 0, 0.1173); H(0, ±0.7572, −0.4692) — `pin_scf` `water` preset |
| Basis | STO-3G |
| Angular convention | `cart=True` (no \(d\) shells; engine-neutral) |
| SCF | RHF, `conv_tol=1e-12` |
| CASSCF | `pyscf.mcscf.CASSCF(mf, ncas=2, nelecas=2)`, `conv_tol=1e-12` |
| AO / MO | 7 AO; ncore=4, ncas=2, nvirt=1 |
| PySCF version | 2.14.0 |
| Pinned | 2026-10-23 |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py casscf \
    --geom water --basis sto-3g --ncas 2 --nelecas 2 --conv-tol 1e-12
```

Oracle output lines (`pin_scf.py`, PySCF 2.14.0):

```
"e_hf_ha": -74.96302313846292,
"e_corr_ha": -0.0012536321488170188,
"e_casscf_ha": -74.96427677061173,
"e_tot_ha": -74.96427677061173,
"ncore": 4,
"ncas": 2,
"nelecas": 2,
"nao": 7,
"casscf_converged": true
```

`nvirt = nao - ncore - ncas = 1`. PySCF's 1-step kernel reports two macro
iterations on this input (`|grad[o]|` starts at about 4e-3 and the CASSCF
total is about 5.1e-6 Ha below CASCI on the RHF orbitals).

### Pinned values

| Quantity | Pin | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −74.96302313846292 Ha | 1e-6 Ha |
| \(E_{\mathrm{corr}}\) (CASSCF) | −0.0012536321488170188 Ha | **1e-6 Ha** |
| \(E_{\mathrm{tot}}\) (CASSCF) | −74.96427677061173 Ha | **1e-6 Ha** (product gate) |

### Gates (product regression)

- \(|E_{\mathrm{tot,ours}} - \mathrm{pin}| < 10^{-6}\,\mathrm{Ha}\) (primary gate)
- \(|E_{\mathrm{corr,ours}} - \mathrm{pin}| < 10^{-6}\,\mathrm{Ha}\)
- \(E_{\mathrm{RHF}}\): \(10^{-6}\) Ha
- `ncore == 4`, `ncas == 2`, `nelecas == 2`, `converged == true`
- `iterations >= 2` (the identity first rotation is not the whole solve)
- `kEnergy` [eV] matches \(E_{\mathrm{tot}}\) converted with `kHartreeInEv` to \(10^{-8}\) eV

## Closed-shell full CI

External reference from PySCF 2.15.1 (one thread), Cartesian STO-3G, spin zero, no frozen
orbitals. The standalone public replay is [fci-sto3g.cpp](fci-sto3g.cpp).
He is at the origin. H₂ lies along z from 0 to 0.74 Å. Both water cases use
O (0, 0, 0.1173) and H (0, ±0.7572, −0.4692) in Å.

Run each row with its geometry and charge, adding `--davidson` only for
the second H₂ calculation.

```sh
python tools/pyscf_oracle/pin_scf.py fci --geom "$geom" --charge "$charge" --spin 0 --basis sto-3g --cart --conv-tol 1e-12
```

PySCF's `fci/direct_spin1.py` uses `FCISolver.kernel` with the full
determinant space as the initial space, or Davidson with no initial
subspace for the iterative check. FCI tolerances are 1e-12 Ha for energy
and 1e-11 Ha for the residual. All five calls reported `converged=true`
and `fci_converged=true`. Energies and residuals below are in Hartree.

| geom | charge | M | sector | shape | D | e_tot_ha (RHF) | e_fci_ha | e_corr_ha |
|---|---:|---:|---|---|---:|---:|---:|---:|
| he | 0 | 1 | (1,1) | 1×1 | 1 | -2.807783957539974 | -2.8077839575399737 | 4.440892098500626e-16 |
| h2 | 0 | 2 | (1,1) | 2×2 | 4 | -1.1167593073964253 | -1.1372838344885028 | -0.020524527092077527 |
| h2 (Davidson) | 0 | 2 | (1,1) | 2×2 | 4 | -1.1167593073964253 | -1.1372838344885023 | -0.020524527092077083 |
| water | 0 | 7 | (5,5) | 21×21 | 441 | -74.96302313846287 | -75.01257824109207 | -0.049555102629199155 |
| water | 2 | 7 | (4,4) | 35×35 | 1225 | -73.61405608488658 | -73.73147386626799 | -0.11741778138140546 |

| geom | charge | norm | spin_traces (electrons) | residual_ha |
|---|---:|---:|---|---:|
| he | 0 | 1.0 | 1.0, 1.0 | 0.0 |
| h2 | 0 | 1.0 | 1.0, 1.0 | 6.823133296902813e-16 |
| h2 (Davidson) | 0 | 1.0 | 1.0, 1.0 | 2.422448424882355e-16 |
| water | 0 | 0.9999999999999998 | 4.999999999999997, 4.999999999999997 | 1.5207027749241213e-14 |
| water | 2 | 1.0000000000000009 | 4.000000000000009, 4.00000000000001 | 7.14533387053982e-14 |

The reference contracts the electronic Hamiltonian with `absorb_h1e` and
`contract_2e`, subtracting nuclear repulsion from the total eigenvalue.
Spin traces come from `make_rdm1s`. Atomiverse transforms all four ERI
indices and assembles the symmetric Slater–Condon matrix in the complete
fixed-`M_S` sector, with nuclear repulsion on the diagonal. A two-body
operator connects at most two substitutions, so omitting higher ranks
leaves the same Hamiltonian. With D = C(M,a) C(M,b), dense diagonalization
costs O(D³) time and O(D²) storage. The retained matrix gives
‖Hc − Ec‖₂ / ‖c‖₂. Weighting each spin mask's occupied count by
|cᵢ|² / ‖c‖₂² gives the corresponding population.

Require the exact sector and dimension in the FCI log, residual ≤ 1e-10 Ha,
spin traces within 1e-10 electrons, and total and correlation energies
within 1e-6 Ha. He has exactly zero correlation by the one-determinant
identity. H₂ must also agree with full CASCI within 1e-12 Ha. Reversing
the opposite-spin double substitution sign must fail the water energy
comparison even if the eigenvector passes the residual check.

Replay the Python row from the repository root with PySCF and a CUDA
HF build of Atomiverse in the same interpreter.

```python
from benchmarks.scf.bench_fci import SPEC
from benchmarks.scf.hf import atv_adapter, pyscf_adapter

row, = SPEC.rows
participants = {p.id: p for p in row.participants}
for system in row.systems:
    oracle = pyscf_adapter(row, system, participants["pyscf.cpu"], 1)()["observables"]
    cpu, cuda = [
        atv_adapter(row, system, participants[name], 1)()["observables"]
        for name in ("atv.cpu", "atv.cuda")
    ]
    for check in row.checks:
        key = check.observable
        for actual in (cpu, cuda):
            assert abs(actual[key] - oracle[key]) <= check.atol
        assert abs(cpu[key] - cuda[key]) <= 1e-9 * abs(cpu[key])
    if system.id == "he":
        assert cpu["correlation_energy_hartree"] == cuda["correlation_energy_hartree"] == 0.0
```

The row calls `scf.FCI(rhf).run(frame)`, `scf.CudaFCI(cuda_rhf).run(frame)`
and PySCF's
`fci.FCI(mf, singlet=False)`, which selects `direct_spin1` without symmetry.
All start from the core Hamiltonian. CPU and PySCF use RHF thresholds
of 1e-12 Ha and 1e-8 for the orbital gradient. CudaRHF takes `tol=1e-12`
for energy and density and uses its native 1e-6 orbital residual threshold. PySCF uses all D determinants in
`pspace`. Compare RHF, total and correlation energies at **1e-8 Ha**
absolute tolerance and verify the Frame energy against RHF in eV.
The separate pin above checks normalization within 1e-10 and also
exercises the iterative H₂ solve.

### CUDA full-space replay

With CUDA enabled the same client runs both public methods. Compare each
energy with its CPU counterpart at 1e-9 relative error, including exact
zero for He. For single-precision coordinate storage, also solve the CPU
reference at the stored FP32 coordinates. Keep the original PySCF bounds
for both backends. The Frame retains the reference RHF energy in eV.

For column-major ERIs each contraction computes the transpose of the
M × M³ unfolding times C. Four contractions rotate the transformed axes
back into chemists' order in O(M⁵) work with two M⁴ buffers. Each thread
assembles one determinant pair using joined spin masks. The parity of
occupied bits crossed by each successive substitution gives its sign.
The original Hamiltonian is retained for the residual. Through D = 215
the RHF eigensolver runs on private CI matrices. For larger orders,
cuSOLVER DSYEVDX diagonalizes a copy with index range [1, 1] at final
retrieval because the library returns the eigenpair count on the host.
Reduction to tridiagonal form still costs O(D³) with O(D²) storage, but
only the lowest eigenvector is needed for the independent ‖Hc − Ec‖₂
and population checks above. No determinant is discarded.

### Public Python CASSCF(2,2) replay

External pins from PySCF 2.15.1, in Hartree, including nuclear repulsion.
Use the water and H₂ geometries in `tools/pyscf_oracle/pin_scf.py`.
Run from the repository root with the PySCF interpreter.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for method in casscf casci; do
    for geom in water h2; do
        python -B tools/pyscf_oracle/pin_scf.py "$method" --geom "$geom" \
            --basis sto-3g --cart --charge 0 --spin 0 --ncas 2 --nelecas 2 --conv-tol 1e-12
    done
done
```

| Geometry | Method | e_hf_ha | e_tot_ha | e_corr_ha |
| --- | --- | ---: | ---: | ---: |
| water | casscf | -74.96302313846287 | -74.96427677061176 | -0.001253632148888073 |
| h2 | casscf | -1.1167593073964253 | -1.1372838344885021 | -0.02052452709207686 |
| water | casci | -74.96302313846287 | -74.96427167302302 | -0.0012485345601476183 |
| h2 | casci | -1.1167593073964253 | -1.1372838344885028 | -0.020524527092077527 |

PySCF's `mcscf/mc1step.py:kernel` optimizes nonredundant rotations with
an augmented Hessian. Atomiverse solves the same active CI problem at each
macroiteration and uses a bounded inverse BFGS step on the orbital
gradient \(2(F_{pq}-F_{qp})\). The live comparison sets both orbital
thresholds to 1e-8 Ha. Atomiverse tests the maximum component. PySCF
tests the norm, energy change (1e-12 Ha), density change (3e-8) and
small rotations. The standalone pins above use PySCF's default gradient
threshold of 1e-6 for that energy tolerance.

Use 1e-8 Ha absolute for RHF, total and correlation energies, 1e-12 Ha
for native energy accounting and 1e-8 eV for the correlated Frame total.
Fixed-orbital water CASCI misses the total-energy gate by over 5e-6 Ha.
For H₂, the full-space CASCI and CASSCF totals must agree within 1e-10 Ha.
With both packages available, run this from the repository root.

```python
from benchmarks.scf.bench_casscf import SPEC
from benchmarks.scf.hf import atv_adapter, pyscf_adapter

row, = SPEC.rows
cpu, oracle = row.participants
for system in row.systems:
    result = atv_adapter(row, system, cpu, 1)()
    actual = result["observables"]
    settings = result["metadata"]["resolved_settings"]
    reference = pyscf_adapter(row, system, oracle, 1)()["observables"]
    print(system.id, actual, reference, settings["iterations"], settings["macroiterations"])
    for check in row.checks:
        assert abs(actual[check.observable] - reference[check.observable]) <= check.atol
    total = actual["energy_hartree"]
    if system.id == "water":
        assert settings["ncore"] == 4 and settings["macroiterations"] >= 2
        assert abs(total + 74.96427677061176) <= 1e-8
        assert total < -74.96427167302302 - 1e-8
    else:
        assert settings["ncore"] == 0 and settings["macroiterations"] == 1
        assert abs(total + 1.1372838344885028) <= 1e-10
```

The cycle allocates the rectangular projection, orbital rotation buffers,
determinant strings, dense Hamiltonian and LAPACK workspace before the
first stage. Each CI solve overwrites the Hamiltonian with eigenvectors
and takes the first column as the ground state. A single determinant
needs only its diagonal energy, even when there are no orbital rotations.

#### Partial integral transformation

As in PySCF 2.15.1 `mcscf/mc_ao2mo.py` (`_ERIS`) and
`mcscf/mc1step.py` (`gen_g_hop`), only two active-pair blocks and
the inactive Fock matrix are needed. For active orbitals \(u,v\) and
arbitrary orbitals \(p,q\), these blocks are \((pq|uv)\) and \((pu|qv)\).
When RHF retains a bare Coulomb cache, setup expands each canonical
AO pair once with `ExactJK::unpack_coulomb_cache_row`. The symmetry
\((\mu\nu|rs)=(\nu\mu|rs)\) lets both orders share one row.
For \(n\) AOs and \(P\) nonzero canonical pairs this takes \(O(n^4)\)
reads and \(O(Pn^2)\) storage. It retains RHF screening and introduces
no additional cutoff. Without a cache, setup borrows dense AO rows.

Atomiverse first contracts the last AO index of \((\mu\nu|rs)\)
with \(C_{sv}\). Contracting the result with \(C_{ru}\) or \(C_{\nu u}\)
gives the two blocks with two AO indices left for BLAS to rotate.
The same traversal contracts the core density \(D=C_c C_c^T\) to form
\(B=C^T[h+2J(D)-K(D)]C\). Exactly zero AO pair rows can be omitted
for every rotation. The frozen-core shift is
\(V_{\rm nuc}+\sum_i[(C^ThC)_{ii}+B_{ii}]\).
The active submatrices of \(B\) and the first block supply the CI
Hamiltonian. Both blocks enter the orbital step below.

For \(n\) AOs and \(a\) active orbitals, this costs at most
\(O(n^4a+n^3a^2)\) per rotation with \(O(n^2a^2)\) workspace beyond
the input AO tensor. A unit test compares all three blocks with the
full four-index transform to 1e-12 Ha.

#### Orbital gradient contraction

For core indices \(i,j\), active indices \(u,v,x,y\) and arbitrary
\(p\), let \(B_{pu}=h_{pu}+\sum_i[2(pu|ii)-(pi|ui)]\).
In the spin-summed convention of `src/cpu/scf/casscf.cpp`, substituting
the doubly occupied core into the full density contraction gives

\[
F_{pi}=2B_{pi}+\sum_{uv}\gamma_{uv}[2(pi|uv)-(pu|iv)],\qquad
F_{pv}=\sum_u B_{pu}\gamma_{uv}+\sum_{uxy}(pu|xy)\Gamma_{uvxy}.
\]

External columns vanish. The implementation packs the two terms of the
active columns into a single dot product per element and uses BLAS for
the rectangular blocks. Within each orbital group only diagonal entries
enter the initial preconditioner. For \(n\) orbitals, \(c\) core and \(a\)
active, the contraction costs at most
\(O(n(c^2+ca^2+a^4))\) operations and \(O(n^2+na^3)\) scratch,
excluding the existing MO integrals. This avoids the full four-index
density and five-index loop. The unit check builds full determinant
densities independently and compares every required entry within 1e-12 Ha.

For a larger orbital optimization, use the same water geometry and add
32 helium atoms at \((\pm(3.2+3i),0,0)\) Å for \(i=0,\ldots,15\).
Keep the same CAS(2,2) row parameters with a 150-macroiteration cap in
both programs. Compare all three energies at the same absolute tolerances.

#### Symmetry-stationary core–active rotation

The RHF seed can have a vanishing first derivative along a downhill
direction. At fixed CI coefficients differentiate the contraction above
with \(C_i'=C_q, C_q'=-C_i\) for each core–active pair. The initial
diagonal curvature is \(2(F'_{qi}-F'_{iq})\), the same observable as
the orbital diagonal in PySCF's `mcscf/mc1step.py:gen_g_hop`.
This costs \(O(ca(c+a^2))\). When the most negative diagonal has
magnitude greater than the largest gradient component, start with
0.5 rad along that direction, choosing the sign for descent.
Otherwise use the preconditioned gradient.

For \(m\) independent rotations, update the inverse Hessian with the
accepted generator \(s\) and derivative difference \(y\) in MO pair
coordinates. The inverse BFGS formula
\(B'=(I-\rho s y^T)B(I-\rho y s^T)+\rho ss^T\), with
\(\rho=1/(s^Ty)\), costs \(O(m^2)\) time and storage. Use this update for resolved positive
curvature. In descent mode, cap rotations at 0.5 rad per component
and halve uphill trials from the accepted orbitals. Rejected trials
consume the macroiteration budget and cannot satisfy convergence.
Small negative-curvature steps enter the local model described below.

The 13-atom STO-3G CAS(6,6) calculation is sensitive to the orbital
step size. The original PySCF 2.15.1 run took 30 macroiterations. With
NumPy 2.5.5, SciPy 1.18.1 and OpenBLAS 0.3.34 (Cooperlake), the default
step limit of 0.02 exhausted the 200 macroiterations. Reducing the limit
to 0.005 in PySCF's one-step solver reproduced the same energies in
32 macroiterations. The convergence thresholds above are unchanged.

Run this block from the repository root in a fresh Python process with
one OpenMP and BLAS thread. PySCF reads the step limit when it imports
`mcscf.mc1step`. Check all three energies against the original pins as
well as against each other, since convergence alone can select a different
stationary point.

```python
import pyscf

pyscf.__config__.mcscf_mc1step_CASSCF_max_stepsize = 0.005

from benchmarks.scf.bench_casscf import SPEC
from benchmarks.scf.hf import atv_adapter, pyscf_adapter

row = SPEC.rows[0].model_copy(deep=True)
row.model.update(ncas=6, nelecas=6, max_macro=200)
system = row.systems[1]
system.atomic_numbers.extend([1, 1] + [2] * 8)
system.positions_angstrom.extend([[0, -0.37, 4], [0, 0.37, 4]])
system.positions_angstrom.extend(
    [[sign * (3.2 + 3 * i), 0, 0] for i in range(4) for sign in (-1, 1)]
)
cpu, oracle = row.participants
actual = atv_adapter(row, system, cpu, 1)()["observables"]
result = pyscf_adapter(row, system, oracle, 1)()
reference = result["observables"]
print(pyscf.__version__, result["metadata"]["resolved_settings"]["macroiterations"])
print(actual, reference)
pins = {
    "hf_energy_hartree": -98.5418927329103,
    "energy_hartree": -98.5841911073249,
    "correlation_energy_hartree": -0.04229837441459949,
}
for check in row.checks:
    key = check.observable
    assert abs(actual[key] - reference[key]) <= check.atol
    assert abs(reference[key] - pins[key]) <= check.atol
    assert abs(actual[key] - pins[key]) <= check.atol
```


## SC-NEVPT2 through Python with and without external orbitals

External oracle PySCF 2.15.1, neutral singlets, Cartesian STO-3G, CAS(2,2).
The input geometries in Å are `h2` and `water` in
`tools/pyscf_oracle/pin_scf.py` and `benchmarks/systems/hf.json`.
[nevpt2.jsonl](nevpt2.jsonl) contains both complete output records.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for geom in h2 water; do
    python tools/pyscf_oracle/pin_scf.py nevpt2 --geom "$geom" --basis sto-3g --cart --ncas 2 --nelecas 2 --conv-tol 1e-12
done
PYTHONPATH=. python regressions/scf/multireference/nevpt2.py
```

The last command uses the installed Python package and the public
`scf.NEVPT2(rhf).run(frame, 2, 2)` benchmark participant. Require absolute
errors below 1e-8 Ha independently for the PT2 correction and total.
H₂ has exactly zero correction and the identity with CASSCF holds within
1e-10 Ha. Water has four core orbitals and one external virtual. PySCF
prints −0.03271671780405728 Ha for PT2 and −74.99699348841582 Ha for the
total. The earlier water CASSCF correlation measures a different difference.

### Degenerate external orbitals in acetylene–CO

Use one thread and Cartesian 6-31G*, neutral singlet CAS(4,4), with 12 core
and 48 external orbitals. Replay from the repository root with both packages
available and the thread settings above.

```python
import pyscf
from benchmarks.framework.specification import System
from benchmarks.scf.bench_nevpt2 import SPEC
from benchmarks.scf.hf import atv_adapter, pyscf_adapter

row = SPEC.rows[0].model_copy(deep=True)
row.model.update(ncas=4, nelecas=4, basis="6-31G*", init_guess="minao")
system = System(id="HCCH_CO", label="HCCH_CO", atomic_numbers=[1, 6, 6, 1, 6, 8],
                positions_angstrom=[[0, 0, z] for z in (-1.665, -.60, .60, 1.665, 7., 8.128)])
values = [adapter(row, system, participant, 1)()["observables"]
          for adapter, participant in zip((atv_adapter, pyscf_adapter), row.participants)]
print(pyscf.__version__, values[1])
for check in row.checks:
    assert abs(values[0][check.observable] - values[1][check.observable]) < check.atol
```

PySCF 2.15.1 prints PT2 −0.5229377185299993 Ha and total
−190.07759548498893 Ha using the common axes. The absolute limit remains
1e-8 Ha for each. With arbitrary eigensolver axes, the original PySCF run
printed −0.5229364986196101 Ha and −190.07759426507855 Ha. The difference
comes from Srs, where a rotation changes how the norm and moment are
partitioned among pairs before division.

For each core or virtual eigenvalue cluster spanning at most 1e-10 Ha,
take the first AO coefficient row with at least half the maximum row norm
in the remaining subspace. Align one orbital to this row and repeat in its
orthogonal complement. Row norms are invariant under orthogonal changes of
basis. The projected direction is unique up to sign, which cancels in the
quadratic forms below. Atomiverse uses Householder reflections and PySCF
uses NumPy QR on its own coefficients after `NEVPT.canonicalize`. Neither
program reads the other's orbitals. For a block of size n and cluster of
size d, repeated AO projections cost O(n_AO n d²).

### Determinant evaluation of the eight classes

PySCF `pyscf/mrpt/nevpt2.py` uses `NEVPT.kernel`, `_ERIS`, `_contract4pdm`
and `_norm_to_energy`. The dense determinant implementation evaluates the
same projectors directly. The orbital loop uses a BFGS inverse Hessian
update on the independent rotations, with a maximum rotation of 0.2 rad
per pair. Only the leading index of (pk|ij) needs virtuals in the gradient,
so three AO indices contract into the core and active space first. For Cartesian
orbitals, expand the RHF Coulomb cache and evaluate only the missing
quartets (a discarded shell pair or a Schwarz product below the cutoff).
This visits O(shell pairs²) bounds and restores all eight ERI permutations
without repeating retained integrals. Store (ab|cd) with c ≥ d through
the first two contractions, using n² n(n+1)/2 values for n AOs. Restore
the symmetric pair for the next contraction. In PT2 both the Fock and
canonical orbital transformations unpack one symmetric (ib|cd) matrix
at a time. For m core and active orbitals this takes O(m n³) work per
pass and O(n²) extra space instead of O(m n³). A screened spherical cache still
requires the full working-basis transform.

The generalized Fock contraction reads the last transform directly as
\(I_{strp}=(pr|st)\). Each nonzero \(\Gamma_{rqst}\) adds
\(I_{strp}\Gamma_{rqst}\) to \(F_{pq}\) for every p. This preserves the
sum over r, s and t and needs no transposed copy. For m core plus active
orbitals, n molecular orbitals and z nonzero pair density entries, the
two-electron term takes \(O(m^4 + nz)\) work. Only exact zeros are skipped.

After convergence, diagonalize the inactive and external Fock blocks
separately using the spin-summed CAS density. A complete active space is
invariant under rotations within it, so keep its orbitals and CI vector
together. For each spatial multiset of holes and particles form
\(v=P H\Psi_{CAS}\) with Slater–Condon elements. For each external spin
assignment the remaining active populations fix a dense CI sector.
Keeping all core orbitals occupied in that sector's Hamiltonian supplies
the core potential and constant. Sum \(N=v^T v\) and
\(M=v^T(H_{CAS}-E_{CAS})v\) across spin assignments before division.
The energy is \(-N/(\sum_r\epsilon_r-\sum_i\epsilon_i+M/N)\)
for \(N>10^{-14}\). These projectors cover Sr, Si, Sij, Srs, Sir, Sijr
and Srsi. Sijrs preserves the active state, so its ordered pair sum uses
\((ir|js)[2(ir|js)-(is|jr)]\) over the negative external gap.

For D reference determinants and d determinants in a target sector,
screen the Dd pairs once per sector. The excitation rank is the number of
active spin orbitals occupied only in the bra plus the external particle
count. Core holes remove occupations shared with every ket. The two-body
Hamiltonian connects only ranks up to two, so the same list of L surviving
pairs applies to all spatial patterns and spin assignments in this sector.
For Sijr and Srsi exactly one active electron is created or removed.
For each spin sector let column u of B be the resulting active vector
from orbital u, including its fermionic sign. Project both the identity
and the shifted sector Hamiltonian A once to obtain \(B^T B\) and
\(B^T A B\). For either matrix Q the spin sum per spatial pattern is
\(D^T Q D + X^T Q X + (D-X)^T Q (D-X)\), where D and X are the direct
and exchanged integral vectors over active orbitals. The first two terms
are opposite-spin assignments and the last accounts for equal spins.
A repeated pair allows only one opposite-spin assignment, giving just
\(D^T Q D\). With k active orbitals, projection costs O(d²k + dk²) per
sector and evaluation costs O(k²) per pattern.

For the remaining classes each assignment costs O(L + d²) per pattern. Batches share the O(L + d)
list storage and the d² Hamiltonian. The last CASCI step leaves \((i b|c d)\) with
\(i\) in the core or active space and \(b,c,d\) in the AO basis. With
\(W=C D\) for the spin-summed MO density, accumulate
\(J_{cd}=\sum_{ib}W_{bi}(i b|c d)\) and
\(K_{bd}=\sum_{ic}W_{ci}(i b|c d)\) before diagonalizing the Fock blocks.
Both annihilations in \(H\Psi_{CAS}\) act on core or active orbitals,
so only \((p i|q j)\) is needed with unrestricted \(p,q\). Transform
\(c,d,b\) with the canonical coefficients and rotate the remaining
\(i\) within the core. With m core plus active orbitals and n AO basis
functions this costs O(m² n³) time and O(m² n²) additional storage.
No four-particle density is materialized.

## Public Python CASCI on fixed RHF orbitals

Run `python regressions/scf/multireference/casci.py`. The absolute bound is
1e-8 Ha per energy. The internal H₂ FCI versus CASCI bound stays 1e-12 Ha.
Both inputs are neutral singlets in Cartesian STO-3G with coordinates in Å.
H₂ lies on z at 0 and 0.74. Water has O at (0, 0, 0.1173) and H at
(0, ±0.7572, −0.4692). Freeze zero and four spatial orbitals respectively.
Water excludes one virtual orbital.

Reproduce the pins with PySCF 2.15.1 from the repository root.

```bash
for geom in h2 water; do
  python -B tools/pyscf_oracle/pin_scf.py casci --geom "$geom" --basis sto-3g --cart --charge 0 --spin 0 --ncas 2 --nelecas 2 --conv-tol 1e-12
done
python -B tools/pyscf_oracle/pin_scf.py fci --geom h2 --basis sto-3g --cart --charge 0 --spin 0 --conv-tol 1e-12
```

| PySCF 2.15.1 (Ha) | e_hf_ha | e_cas_ha | e_casci_ha | e_corr_ha |
|---|---:|---:|---:|---:|
| h2 | -1.1167593073964253 | -1.852388173569584 | -1.1372838344885028 | -0.020524527092077527 |
| water | -74.96302313846287 | -1.6638811684638029 | -74.96427167302302 | -0.0012485345601476183 |

H₂ FCI gave `e_fci_ha = -1.1372838344885028` in the four-determinant
(1, 1) sector with residual 6.823133296902813e-16 Ha. Both RHF references
and FCI converged.

PySCF's `mcscf/casci.py` uses `h1e_for_cas` and `CASCI.get_h2eff` to
separate the frozen shift from the active Hamiltonian. Atomiverse transforms
only the first m = ncore + ncas columns. All core and active indices lie
below m, so omitting the external virtuals preserves every term and reduces
the final MO integral storage from nmo⁴ to m⁴ doubles. The shift includes
nuclear repulsion. Subtracting it from the total gives the PySCF active
energy. The Python replay checks RHF, active, total and correlation energies.

When the RHF calculation retains its bare Coulomb cache, CASCI reads its
canonical AO pair rows with the same Schwarz screening as RHF (1e-13).
The two successive pair transforms contract each AO index with the retained
coefficients. Pair symmetry avoids recomputing the other permutations.
This avoids rebuilding the dense AO tensor. A calculation without a cache
uses the materialized integrals instead.

### Water dimer CAS(4,4)

Run from the repository root. The [PySCF 2.15.1 record](water-dimer.jsonl)
includes the geometry, both CI settings, every macro residual, AO labels,
overlaps, spin-summed densities and natural occupations.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -B tools/pyscf_oracle/pin_casscf_water_dimer.py
```

Use the first six atoms of `benchmarks/systems/hf.json`'s `water_chain16`,
neutral singlet, Cartesian STO-3G, no orbital reordering. RHF uses the
one-electron guess, DIIS space 8 from cycle 1, zero damping, 200 cycles,
1e-12 Ha energy tolerance and 1e-8 gradient tolerance. PySCF took nine
RHF cycles. Both CASSCF runs use eight core orbitals, four active orbitals,
two virtuals, 36 determinants, 500 macroiterations at most and the default
0.02 rad step scheduler. Both required four macroiterations.

| PySCF 2.15.1 | RHF (Ha) | Total (Ha) | Correlation (Ha) |
| --- | ---: | ---: | ---: |
| Default CI | -149.92487753901557 | -149.92739078163308 | -0.002513242617510514 |
| Density-resolved CI | -149.92487753901557 | -149.92739078163328 | -0.0025132426177094658 |

The default total repeats the historical -149.92739078163308 Ha exactly.
Keep that pin for the energy checks. For the density, match Atomiverse's
dense eigensolve by tightening PySCF's inner Davidson energy tolerance
to 1e-13 Ha, residual to 1e-11 and linear-dependence cutoff to 1e-24.
The default inner solve repeats the same active density on its last two
steps despite a 3.26e-7 difference from the resolved AO density. Energy
agreement alone cannot resolve the CI vector. The orbital controls and
all comparison bounds are unchanged. PySCF's `mcscf/mc1step.py:kernel`
requires absolute energy change below 1e-12 Ha, initial gradient norm
below 1e-8, active density change below 3e-8 and maximum off-diagonal
rotation below 0.01. The resolved run ended at 2.84e-14 Ha, 2.56e-9,
1.48e-9 and 1.49e-7 respectively, with spin squared 5.62e-25.

#### Following the canonical state

PySCF's `gen_g_hop` and `rotate_orb_cc` solve for a stationary orbital
gradient. The gradient packed here is the negative derivative, twice
the magnitude of PySCF's half-gradient. A positive inverse alone can
descend past the target. At the dimer seed all core-active fixed-CI
diagonals are nonnegative. After relaxing the CI, a small step gives
\(s^T y < 0\), where \(y=g_{old}-g_{new}\) uses accepted gradients.
If \(\|s\|_2\le 0.02\) rad and
\(s^Ty < -\sqrt{\epsilon}\|s\|_2\|y\|_2\), switch to the inverse
symmetric rank-one update for the remaining steps. The radius uses the
PySCF step scale to exclude large initial symmetry-breaking rotations.

\[
r=s-By,\qquad B'=B+rr^T/(r^Ty).
\]

This enforces \(B'y=s\) with either curvature sign. Skip the correction
when \(|r^Ty|\le\sqrt{\epsilon}\|r\|_2\|y\|_2\) for double precision.
Bound each component of \(B'g\) at 0.02 rad by uniform scaling. Allow
uphill steps in this mode because a stationary state can be a saddle.
The update reuses the inverse and secant buffers in \(O(m^2)\) time and
storage for \(m\) rotations. Each macroiteration still solves CI once.
Disabling the signed update gives -149.9466739151645 Ha and a density
error of 0.02794, a different state. Standalone convergence uses the
maximum gradient component below 1e-8 Ha. On this case the last accepted
step gave 5.71e-9 Ha, an energy change of 5.68e-14 Ha and an active
density change of 1.02e-9.

#### Density and energy replay

As in PySCF's `make_rdm1`, form \(P=2 C_c C_c^T+C_a\gamma C_a^T\)
using the final optimized orbitals and spin-summed active density from
`make_rdm12`. For \(n\) AOs and \(c,a\) core and active orbitals, the
products cost \(O(n^2(c+a)+na^2)\) once per result. Both programs use
O 1s, 2s, 2px, 2py, 2pz and H 1s in atom order. The native RHF basis
normalizes primitives. PySCF additionally normalizes contractions.
The second overlap in the pin comes from PySCF with `NORMALIZE_GTO=False`.
Use the diagonal scale verified below and compare the full density in
an orthonormal basis, independent of rotations within the active space.

```python
import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import scf

pin = json.loads(Path("regressions/scf/multireference/water-dimer.jsonl").read_text())
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
z, xyz = zip(*pin["atoms"])
atoms.insert("atomic_number", np.array(z, dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008] * 2))
for key, column in zip("xyz", np.array(xyz).T):
    atoms.insert(key, column.copy())
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)
rhf = scf.RHF("STO-3G", tol=1e-12, max_iter=200)
rhf.init_guess = "hcore"
rhf.conv_tol_grad = 1e-8
rhf.damping = 0.0
rhf.diis_space = 8
rhf.diis_start_cycle = 1
rhf.max_memory_mb = 4000.0
r = scf.CASSCF(rhf, 4, 4, orb_tol=1e-8, max_macro=500).run(frame)
assert r.converged and 1 <= r.iterations <= 500 and r.ncore == 8
for ref in (pin["default_ci"], pin["dense_accuracy"]):
    assert abs(rhf.energy() - ref["e_hf_ha"]) < 1e-8
    assert abs(r.e_casscf - ref["e_tot_ha"]) < 1e-8
    assert abs(r.e_corr - ref["e_corr_ha"]) < 1e-8
assert abs(r.e_casscf - rhf.energy() - r.e_corr) < 1e-12
assert abs(frame.meta["energy"] - 27.211386245988 * r.e_casscf) < 1e-8

ref = pin["dense_accuracy"]
S = np.array(pin["overlap"])
native = np.array(pin["native_overlap"])
d = np.sqrt(native.diagonal() / S.diagonal())
assert np.max(abs(native - d[:, None] * S * d)) < 1e-12
P = d[:, None] * r.density * d
values, U = np.linalg.eigh(S)
X = (U * np.sqrt(values)) @ U.T
assert abs(np.trace(P @ S) - 20) < 1e-12
assert np.linalg.norm(X @ (P - ref["density"]) @ X) < 3e-8
occupations = np.linalg.eigvalsh(X @ P @ X)[::-1][8:12]
assert max(abs(occupations - ref["active_occupations"])) < 3e-8
```

## Stationary CASSCF nuclear gradients

Run `python tools/pyscf_oracle/pin_casscf_gradient.py` from the repository
root with PySCF 2.15.1. The printed records in `casscf-gradient.jsonl` include
the geometries in Å, active spaces, energies and all total derivatives.
The Cartesian STO-3G runs use an exact CI update after each microiteration
to resolve asymmetric water at the requested orbital tolerance. Compare
`-method.forces(frame) * 0.529177210903 / 27.211386245988` componentwise
with the printed gradient in Ha/Bohr at absolute tolerance 1e-6. H₂ has
no orbital rotations, water has core and virtual orbitals and H₁₂ has
four active electrons in four orbitals. Compare energies first because
different stationary solutions can exist.

The contraction follows PySCF grad/casscf.py grad_elec and Gradients.kernel.
Stationarity removes the CI and orbital responses. The one-electron terms
are D:h′ − (O sym(F) Oᵀ):S′ for occupied coefficients O and the full
generalized Fock F. For core density P and total density D, define
B(ij,kl) = DᵢⱼPₖₗ + Pᵢⱼ(Dₖₗ − Pₖₗ). Each first-centre derivative receives
2B(ij,kl) − B(ik,jl) + 2Γ(ij,kl), with Γ the active pair density in the
AO basis, symmetrized within both pairs. The factor two combines four
centres with the energy prefactor one half. Distinct ket shell blocks
contribute both orders. Packing the active products and projecting one
bra at a time uses O(n²a²) shared space and O(n²a⁴ + n⁴a²) work for n
basis functions and a active orbitals, without an AO four-index density.

## State-averaged CASSCF

The absolute gates for each total root energy and the weighted total are
1e-8 Ha. Require both solvers to converge, the weighted identity and electron
trace to within 1e-12, and the overlap-metric density error defined above
below 3e-8. The packed norm of F − Fᵀ must be below 1e-8 Ha, with accepted
energy and active density changes below 1e-12 Ha and 3e-8 respectively.
For a full active space these changes vanish by construction. PySCF
`mc1step.gen_g_hop` packs the antisymmetric generalized Fock once per pair.
The rotation derivative includes both bra and ket and equals twice that
quantity up to orientation. For a one-electron coupling h to a virtual
orbital from an orbital of occupation n these magnitudes are n|h| and 2n|h|.

Generate and replay the [PySCF 2.15.1 records](sa-casscf.jsonl) from the
repository root with one thread in each environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/pyscf_oracle/pin_sa_casscf.py > regressions/scf/multireference/sa-casscf.jsonl
python regressions/scf/multireference/sa-casscf.py
```

The input uses Cartesian STO-3G, the one-electron guess and no symmetry.
The first H of water and of the four-water chain moves +0.18 Å along y.
PySCF `mcscf.addons.state_average_` wraps `direct_spin1` before
`mc1step.kernel`. The roots have spin squared near 0 and 2.
The inner augmented-Hessian Davidson solve uses `ah_lindep=1e-24` and
`ah_conv_tol=1e-22` (residual target 1e-11). A trial with 1e-14 for
the latter left a 3.79e-8 density error on the equal-weight chain even
though both gradients passed. The outer tolerances are unchanged.

For determinant dimension D, one dense O(D³) diagonalization returns all
eigenvectors. Accumulate the spin-summed one- and two-body RDMs of the
requested eigenvectors separately with their weights. This costs one RDM
contraction per populated root and only one extra set of scratch matrices.
Stationarity of each CI solution removes its coefficient derivative, so
one generalized Fock contraction with the averaged RDMs gives the weighted
orbital gradient. A bounded inverse BFGS step uses the weighted energy to
reject uphill trials. For the density check, add twice the Frobenius norm
of the accepted rotation generator to the active density change. This
bounds orbital motion since the eigenvalues of the one-body density lie
between zero and two. The live benchmark extends the displaced chain to
16 waters and checks both root energies as well as the weighted total.

### Three lowest roots of stretched nitrogen

Run `python tools/pyscf_oracle/pin_sa_cas.py > regressions/scf/multireference/sa-cas.jsonl`
with PySCF 2.15.1 and one BLAS thread. Replay with
`python regressions/scf/multireference/sa-casscf.py`. The Cartesian STO-3G
CAS(6,6) sector has 400 determinants. PySCF direct_spin1.pspace supplies
the full Hamiltonian at the optimized orbitals to check the three reported
eigenvalues within 1e-10 Ha. Each total and each ordered root must agree
within 1e-7 Ha and both refreshed gradient norms must be at most 1e-8 Ha.

At 1.10 and 1.40 Å roots three and four coincide to roundoff. Within such a
tie an eigensolver can return a different basis on every call. To project
the previous accepted coefficient vector onto the tied subspace, take its
overlaps a and b with columns v and u and replace the pair by
(av + bu, au − bv) / hypot(a,b) for nonzero overlap. Each rotation costs
linear work in the determinant count, preserves orthogonality and eliminates
the overlap with u. This fixes the arbitrary basis without changing the
ordered spectrum. The density of one member of a degenerate pair is not
unique, so this deck compares energies and stationarity.
