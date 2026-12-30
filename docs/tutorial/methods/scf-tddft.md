# Linear-response TDDFT and spin-flip response

Linear-response time-dependent DFT computes vertical excitation energies from
the Casida response of a converged Kohn–Sham (or Hartree–Fock) reference. ATV
exposes each response flavour as a class template wrapping the converged
ground-state method (`tdhf.h`), returning `ExcitedStatesResult` (`energy_ev`
[eV], `oscillator_strength` (length gauge), and the `tda` / `alda` flags that
record which path ran):

- `cpu::scf::TDA<RKS>{rks}.solve(n, ExcitationChannel::singlet)` — Tamm–Dancoff
  (A only), including hybrid exact-exchange kernels;
- `cpu::scf::TDDFT<RKS>{rks}.solve(n, ExcitationChannel::singlet)` and
  `cpu::scf::TDDFT<UKS>{uks}.solve(n)` — full Casida A/B (RPA);
- `cpu::scf::SfTDA<UHF>{uhf}.solve(n)` and `cpu::scf::SfTDHF<UHF>{uhf}.solve(n)` —
  collinear spin-flip TDA (SF-CIS) and full spin-flip RPA (SF-TDHF).

Parameters are constructor arguments and `set_*` functions of the SCF object
(`RKS{basis, xc}`, `UKS{basis, n_alpha, n_beta, xc}`, `set_convergence`,
`set_max_iter`, `set_grid`). The sections cover CPU only:
closed-shell H₂/STO-3G (B3LYP TDA and RPA, PBE RPA) and triplet O₂/STO-3G
(UKS-LSDA RPA, SF-RPA, SF-TDA).

Historical comparison for spin-conserving response in [`regressions/scf/tddft/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/tddft).

## Common setup

### Theory

Full linear response couples excitations \(\mathbf{X}\) and de-excitations
\(\mathbf{Y}\):

$$
\begin{pmatrix} \mathbf{A} & \mathbf{B} \\ \mathbf{B}^* & \mathbf{A}^* \end{pmatrix}
\begin{pmatrix} \mathbf{X} \\ \mathbf{Y} \end{pmatrix}
= \omega
\begin{pmatrix} \mathbf{X} \\ -\mathbf{Y} \end{pmatrix}.
$$

The Tamm–Dancoff approximation drops **B** and solves
\(\mathbf{A}\,\mathbf{X} = \omega\,\mathbf{X}\). For pure functionals the
kernel \(f^{xc}\) is semi-local (adiabatic); hybrids scale HF-exchange blocks
by \(\alpha_{\mathrm{hf}}\) in **A** (and **B** for RPA). For real MOs and pure
DFT, \(A-B=\mathrm{diag}(\varepsilon_a-\varepsilon_i)\) and the dense path
solves the Hermitian reduction
\((\mathbf{A}-\mathbf{B})^{1/2}(\mathbf{A}+\mathbf{B})(\mathbf{A}-\mathbf{B})^{1/2}\mathbf{Z}=\omega^{2}\mathbf{Z}\)
(`src/cpu/scf/tdhf.cpp`; A/B and \(f^{xc}\) in the private
`internal/orbital_hessian.h`). Full RPA
lies below TDA on these systems when de-excitation is kept.

### Compare singlets and triplets in Python

Use the [closed-shell example](../../user-guide/python.md#closed-shell-excitation-spectra)
to prepare the H₂ Frame. With a global hybrid, the exchange fraction enters
the excitation block even when you omit de-excitations.

```python
from atomiverse.scf import ExcitationChannel, RKS, TDA

mf = RKS("STO-3G", "B3LYP", tol=1e-10)
mf.calc_energy(frame)
response = TDA(mf)
singlet = response.solve(1)
triplet = response.solve(1, ExcitationChannel.triplet)
print(singlet.energy_ev[0], triplet.energy_ev[0])
print(triplet.oscillator_strength[0])  # zero by spin symmetry
```

The singlet is about 25.93 eV. Both results have `tda=True`. Only LSDA
sets `alda=True`. A missing or unconverged reference raises `RuntimeError`.
Local, GGA and global hybrid kernels are supported. `TDA` also accepts
CAM-B3LYP; `TDDFT` rejects range-separated exchange with `ValueError`.

### Systems

- **H₂** (closed shell): \(r(\mathrm{H–H})=0.74\) Å, `Box::cubic(20.0)`.
  One singles channel: \(n_{\mathrm{occ}}=1\),
  \(n_{\mathrm{virt}}=1\), \(n_{\mathrm{ov}}=1\). SCF `tol = 1e-10`,
  `max_iter = 100`.
- **O₂** (triplet, \(2S=2\)): O(0,0,0), O(0,0,1.2075) Å, Z=8, cubic box
  20 Å; \((n_\alpha, n_\beta) = (9, 7)\). UHF/UKS on O₂ has multiple SCF
  minima. The spin-flip examples use MINAO. An alternative starting point
  is a restricted open-shell density
  (same pattern as [ump2-o2-sto3g](scf-mp2.md#ump2-o2-sto3g)):

```cpp
cpu::scf::ROHF rohf(cpu::scf::BasisSet::STO3G, /*n_alpha=*/9, /*n_beta=*/7);
rohf.set_convergence(1e-12);
rohf.set_max_iter(200);
rohf.calc_energy(frame);

using Spin = cpu::scf::SlaterDeterminant::Spin;
cpu::scf::SCFInitialGuess guess;
guess.P_alpha = rohf.determinant().density(Spin::alpha);
guess.P_beta  = rohf.determinant().density(Spin::beta);
guess.has_alpha = guess.has_beta = true;

cpu::scf::UHF uhf(cpu::scf::BasisSet::STO3G, 9, 7);
uhf.set_convergence(1e-12);
uhf.set_max_iter(200);
uhf.calc_energy(frame, &guess);
```

Atomiverse needs a CPU build with `-DATV_BUILD_HF=ON`.

### Oracle

For the spin-conserving cases, see PySCF **2.14.0** in [External References](../appendix-pyscf-oracle.md). Common settings: STO-3G,
Cartesian (`cart=True`; no \(d\) shells, so cart/sph is a no-op), SCF
`conv_tol=1e-12`, Ha→eV 27.211386245988 (CODATA ≡ `units::kHartreeInEv`).
Ground-state energies are compared at \(1\times 10^{-4}\) Ha and oscillator
strengths, where given, at 0.15.

The performance tables give \(r = T_{\mathrm{ATV}}/T_{\mathrm{PySCF}}\) as medians of
three or more runs. The ATV time includes the SCF; these small systems do not
show dense RPA scaling.

### Select core excitations or an orbital energy window

After a closed-shell RKS solve, use `cvs` for core-valence separation or
`rew` for a restricted energy window. This water example selects both
excitations out of the oxygen 1s orbital in two ways.

```python
import molpy
import numpy as np
from atomiverse.scf import ExcitationChannel, RKS, TDDFT

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms

mf = RKS("STO-3G", "PBE", tol=1e-12)
mf.calc_energy(frame)
td = TDDFT(mf)
core = td.cvs(n_states=2, n_core=1)
window = td.rew(n_states=2, min_ev=200.0, max_ev=800.0)
np.testing.assert_allclose(core.energy_ev, window.energy_ev)
print(core.energy_ev, core.oscillator_strength)
print(td.cvs(2, 1, ExcitationChannel.triplet).energy_ev)
```

`TDDFT<RKS>` in C++ takes the same arguments. CVS keeps all virtual
partners of the lowest `n_core` occupied spatial orbitals, breaking energy
ties by orbital index. REW includes both endpoints of the canonical gap
εₐ − εᵢ in eV. The window selects pairs before solving, so a resulting
excitation energy can fall outside it. Both calls leave the ground-state
density intact. Singlet is the default and triplets have zero dipoles and
strengths.

Use finite ordered bounds, a core count from one through the occupied
count, and at least one root up to the number of retained pairs. Empty
windows raise an error. A strict subset of s pairs uses dense matrices with
quadratic storage per thread and cubic diagonalization cost. The orbital
integral transform still uses the full reference. Selecting every pair
uses the ordinary `solve` path.

For a water doublet cation, reuse the geometry above with five alpha
and four beta electrons. The oxygen 1s hole has two alpha and three beta
virtual partners. The beta space includes the empty partner of the
singly occupied alpha orbital.

```python
import atomiverse as atv

ion = atv.scf.UKS("STO-3G", 5, 4, "LSDA", charge=1, max_iter=200)
ion.set_init_guess("minao")
ion.set_convergence(1e-11, 1e-9)
ion.set_grid(99, 770)
ion.calc_energy(frame)
if not ion.converged():
    raise RuntimeError("The water cation did not converge")
td = atv.scf.TDDFT(ion)
core = td.cvs(n_states=5, n_core=1)
band = td.rew(n_states=5, min_ev=200, max_ev=800)
np.testing.assert_allclose(core.energy_ev, band.energy_ev, rtol=0, atol=1e-8)
print(core.energy_ev, core.oscillator_strength)
```

For `TDDFT<UKS>`, select the pairs independently in each spin and keep
the complete ground-state densities in the LSDA kernel. Let \(P\) contain
the selected columns of the identity, ordered by spin, occupied orbital
and virtual orbital. The gap matrix \(D'=P^T D P\) is diagonal.
With \(K'=P^T(J+F_{\rm xc})P\), the projected equations are

\[
 A'=D'+K',\qquad B'=K',\qquad
 \sqrt{D'}(D'+2K')\sqrt{D'}z=\omega^2z .
\]

The mixed block \(P_\alpha^T K_{\alpha\beta}P_\beta\) couples the two
spins. Both contribute to the same transition dipole with amplitudes
\(X+Y=\sqrt{D'/\omega}\,z\). Diagonal gap scaling commutes with selection,
so forming only the retained transition columns gives the projected
spectrum. Filtering full-space roots would keep couplings to excluded pairs.
The dense diagonalization costs \(O(m^3)\) for \(m\) retained pairs.

### Isolated UKS forces

For an isolated root \(I\), [`calc_forces(frame, state=I)`](../../user-guide/python.md#total-forces-on-an-excited-radical)
returns \(-\nabla_R(E_{\rm UKS}+\omega_I)\). The calculation follows
Furche and Ahlrichs, *J. Chem. Phys.* **117**, 7433 (2002). With orbital
gaps \(D\) and \(H=A+B\), pure LSDA has \(A-B=D\). Diagonalizing
\(D^{1/2} H D^{1/2}=U\Omega^2U^T\) gives both amplitudes, normalized
so that \((X+Y)^T(X-Y)=1\) over both spins. The orbital adjoint for
right hand side \(-b\) is \(-D^{1/2}U\Omega^{-2}U^TD^{1/2}b\).
Applying these factors takes quadratic work in the number of singles
after the cubic diagonalization.

The XC derivative includes motion of the atom-centered grid and the
Becke weights. The integrated energy density is \(e+v^Tr+t^T f t\),
where \(r\) is the relaxed difference density, \(t\) the transition
density and \(f\) the spin Hessian of \(e\). This requires third density
derivatives of Slater exchange and VWN5 correlation.

Use a direct, all-electron vacuum calculation with integer occupations,
both spins occupied and at most 512 singles. Modified Hamiltonians,
level shifts, noncanonical occupations, unstable modes and failed
solves raise errors. Each adjacent root must be farther than
\(10^{-7}\) Ha from the selected root. The spectrum alone may contain
degeneracies. The index follows energy order at each geometry, so
check state identity before following a root through a crossing.

### Shared limitations

- Closed-shell RKS singlets and triplets include the adiabatic \(f^{xc}\) kernel.
  Both TDA and full TDDFT use dense solves for up to 512 occupied–virtual
  pairs. Above that threshold, TDA uses matrix-free Davidson and retains
  twice the requested number of lowest Ritz vectors and their matrix
  products at restart.
- Full `TDDFT<RKS>` also solves dense problems for any strict CVS or REW
  subset and for a complete spectrum. Only a partial spectrum in the full
  transition space above 512 pairs uses coupled Davidson. If the union of
  frontier and diagonal seeds exceeds `max(128, 12 * n_states)` vectors,
  Python raises `RuntimeError` to avoid splitting a near-degenerate group.
  Restarts retain both excitation and de-excitation amplitudes for the
  requested roots and nearby states. Both residual norms must fall below
  1e-9 Ha per root.
- Both Davidson solvers count restarts toward the 300-iteration limit.
  TDA requires a residual norm below 1e-9 Ha per root.
- Custom functionals and VV10 throw. Range-separated hybrids throw except
  CAM-B3LYP with `TDA`. UKS response is dense-only.
- Analytic CIS forces and derivative couplings use `TDA<RHF>`.
  Full LSDA response has the [isolated-root force](#isolated-uks-forces).
  Hybrid and spin-flip response do not provide these derivatives.
- See the [excited-state roadmap](../../roadmap/excited-states.md) for backend coverage.

### References

- M. E. Casida, in *Recent Advances in Density Functional Methods*, Part I
  (World Scientific, 1995) — Casida equations (A,B).
- S. Hirata, M. Head-Gordon, *Chem. Phys. Lett.* **314**, 291 (1999) — TDA vs
  full.
- A. Dreuw, M. Head-Gordon, *Chem. Rev.* **105**, 4009 (2005) — TDDFT/TDHF
  response review.
- Q. Sun et al., *WIREs Comput. Mol. Sci.* **8**, e1340 (2018) — PySCF.
- Y. Shao, M. Head-Gordon, A. I. Krylov, *J. Chem. Phys.* **118**, 4807
  (2003) — SF-TDDFT/CIS (spin-flip sections).

## h2-b3lyp-hybrid-tda — Hybrid TDDFT-TDA (B3LYP), H₂ / STO-3G {#h2-b3lyp-hybrid-tda}

Tamm–Dancoff response on a **hybrid** RKS reference: Casida **A** includes the
exact-exchange kernel \(\alpha_{\mathrm{hf}}\) plus semi-local \(f^{xc}\).
Pure ALDA-TDA is not enough for hybrids, because B3LYP mixes HF exchange into
both the ground-state Fock and the response kernel. Related:
[Ch. 6 Hybrid DFT](../ch06-hybrid-dft.md); full RPA on the same reference is
[h2-b3lyp-rpa-tddft](#h2-b3lyp-rpa-tddft).

```cpp
cpu::scf::RKS rks(cpu::scf::BasisSet::STO3G, cpu::xc::XCType::B3LYP);
rks.set_convergence(1e-10);
rks.set_max_iter(100);
rks.calc_energy(frame);
const cpu::scf::ExcitedStatesResult es =
    cpu::scf::TDA<cpu::scf::RKS>{rks}.solve(1, cpu::scf::ExcitationChannel::singlet);
// es.energy_ev[0] [eV]; es.oscillator_strength[0]; es.tda == true
```

### Pins

| Quantity | Pin | Tol |
| -------- | --: | --- |
| \(E_{\mathrm{RKS}}\) (B3LYP) | −1.165418410673 Ha | 1e-4 Ha (agreement ~1e-8) |
| S₁ (TDA) | **25.92836482 eV** (0.952849832367 Ha) | **0.05 eV** |
| \(f\) (length) | 1.100141468478 | 0.15 |

### Performance

| Calculation | \(T_{\mathrm{PySCF}}\) | \(T_{\mathrm{ATV}}\) | \(r\) |
| ---- | ---------------------: | -------------------: | ----: |
| `rks_tda` B3LYP | 3.68 s | 4.66 s | **1.27** |

## h2-b3lyp-rpa-tddft — Hybrid full-LR TDDFT (B3LYP RPA), H₂ / STO-3G {#h2-b3lyp-rpa-tddft}

Closed-shell full Casida **A,B** response on RKS/B3LYP. Unlike hybrid TDA,
de-excitation (**B**) is retained; the exact-exchange fraction
\(\alpha_{\mathrm{hf}}\) scales HF-exchange blocks on **both** A and B, and the
adiabatic semi-local \(f^{xc}\) comes from a finite difference of \(V_{xc}\) on
the KS grid, so `es.tda == false` and `es.alda == false`. The kernel is
spin-adapted per channel (singlet \(f_{\alpha\alpha}+f_{\alpha\beta}\), triplet
\(f_{\alpha\alpha}-f_{\alpha\beta}\)). Closed-shell only: UKS full-LR is
[uks-full-lr-o2-lsda](#uks-full-lr-o2-lsda) (pure LSDA); open-shell hybrids and
spin-flip full TDDFT are not on this path.

```cpp
const cpu::scf::ExcitedStatesResult es =
    cpu::scf::TDDFT<cpu::scf::RKS>{rks}.solve(1, cpu::scf::ExcitationChannel::singlet);
```

### Pins

Oracle: RKS/B3LYP + `tdscf.TDDFT` (full RPA, not TDA), `nstates=3` requested
(1 physical root).

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RKS}}\) [Ha] | **−1.165418410673** | \(1\times 10^{-4}\) Ha | ground-state sanity |
| S₁ [eV] | **25.30779734533265** | **\(1\times 10^{-4}\) eV** | |
| S₁ [Ha] | **0.9300443981998157** | \(\approx 3.7\times 10^{-6}\) Ha | consistency via Ha→eV |
| \(f\) (length) | **0.8608891208128704** | 0.15 | |
| `tda` / `alda` | false / false | — | |

For comparison at the same geometry and basis: CIS/RHF-TDA ≈ 25.81 eV, B3LYP
hybrid TDA ≈ 25.93 eV.

### Performance

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `rks_tddft` B3LYP H₂/STO-3G | 0.172 | 0.074 | **0.430** |

One thread on both sides, median of 3 runs.

### References

- A. D. Becke, *J. Chem. Phys.* **98**, 5648 (1993) — B3LYP hybrid form (PySCF
  `xc='B3LYP'`).

## full-lr-tddft-h2-pbe — Full linear-response TDDFT (PBE), H₂ / STO-3G {#full-lr-tddft-h2-pbe}

Casida **A/B** (RPA) response on pure-GGA RKS (PBE), beyond TDA; \(f^{xc}\) is
semi-local without \(\alpha_{\mathrm{hf}}\). Hybrid TDA:
[h2-b3lyp-hybrid-tda](#h2-b3lyp-hybrid-tda).

```cpp
cpu::scf::RKS rks(cpu::scf::BasisSet::STO3G, cpu::xc::XCType::PBE);
rks.set_convergence(1e-10);
rks.set_max_iter(100);
rks.calc_energy(frame);
const cpu::scf::ExcitedStatesResult es =
    cpu::scf::TDDFT<cpu::scf::RKS>{rks}.solve(1, cpu::scf::ExcitationChannel::singlet);
```

### Pins

Oracle: PySCF `TDDFT` / PBE on H₂ 0.74 Å.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{RKS}}\) | −1.152072795159 Ha | 1e-4 Ha | ground-state sanity |
| S₁ (full LR) | **25.519450223124366 eV** (0.937822497995188 Ha) | **1e-4 eV** | |
| \(f\) (length) | 0.8583699347665188 | 0.15 | |

The PBE-TDA S₁ of the same reference is 26.210883282417658 eV.

### Performance

| PySCF calculation | \(T_{\mathrm{PySCF}}\) | \(T_{\mathrm{ATV}}\) | \(r\) |
| ---- | ---------------------: | -------------------: | ----: |
| `rks_tda` PBE | 5.46 s | 1.45 s | **0.27** |

The PySCF time is for TDA, the Atomiverse time for the full response.

## uks-full-lr-o2-lsda — UKS full-LR TDDFT (Casida A/B), O₂ / LSDA / STO-3G {#uks-full-lr-o2-lsda}

Follow the [Python example](../../user-guide/python.md#spin-conserving-uks-excitations) to converge triplet
oxygen and call `TDDFT(mf).solve(5)`. Look at the fourth root to
distinguish full response (8.3863 eV) from TDA (8.4033 eV). The lowest
root agrees in both calculations.

Open-shell spin-conserving full Casida response on a UKS/LSDA triplet O₂
reference (Slater exchange + VWN5 correlation; `XCType::LSDA` ≡ PySCF
`xc="LDA,VWN"`):

\[
A_{ia\sigma,jb\sigma'}
=
\delta_{\sigma\sigma'}\delta_{ij}\delta_{ab}
(\varepsilon_a^\sigma-\varepsilon_i^\sigma)
+(ia\sigma|jb\sigma')
+(ia\sigma|f^{\mathrm{xc}}_{\sigma\sigma'}|jb\sigma'),
\qquad
B_{ia\sigma,jb\sigma'}
=
(ia\sigma|bj\sigma')
+(ia\sigma|f^{\mathrm{xc}}_{\sigma\sigma'}|jb\sigma'),
\]

with pure DFT \(\alpha_{\mathrm{hf}}=0\) and adiabatic spin-resolved
\(f^{\mathrm{xc}}\) from LSDA second derivatives on the KS grid (PySCF
`tdscf.TDDFT` on `dft.UKS`). The Coulomb/fxc blocks of **A** and **B**
coincide for real MOs, so the Hermitian Casida reduction applies (same path as
`TDDFT<RKS>`). Observable: the five lowest Ms-preserving roots;
`es.tda == false`, `es.alda == true`. Pure LSDA only — no hybrid UKS full-LR.

The reference below uses ROKS → UKS (`XCType::LSDA` and
`GridLevel::Fine` on both) in place of the ROHF → UHF warm-start shown in
Common setup:

```cpp
cpu::scf::UKS uks(cpu::scf::BasisSet::STO3G, 9, 7, cpu::xc::XCType::LSDA);
uks.set_convergence(1e-12);
uks.set_max_iter(200);
uks.set_grid(cpu::scf::GridLevel::Fine);
uks.calc_energy(frame, &guess);                     // guess from ROKS/LSDA
const cpu::scf::ExcitedStatesResult es = cpu::scf::TDDFT<cpu::scf::UKS>{uks}.solve(5);
```

### Pins

Oracle: UKS/LSDA (`LDA,VWN`) + `tdscf.TDDFT`, `nstates=5`.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{UKS}}\) [Ha] | **−147.193805922283** | \(1\times 10^{-4}\) Ha | ground-state sanity; S²≈2.000202 |
| ω₀ [eV] | **7.620917323839** | **\(1\times 10^{-4}\) eV** | |
| ω₁ [eV] | **7.642419562717** | **\(1\times 10^{-4}\) eV** | |
| ω₂ [eV] | **7.642420073101** | **\(1\times 10^{-4}\) eV** | near-degenerate with ω₁ |
| ω₃ [eV] | **8.386321248270** | **\(1\times 10^{-4}\) eV** | |
| ω₄ [eV] | **8.386321248273** | **\(1\times 10^{-4}\) eV** | degenerate with ω₃ |
| `tda` / `alda` | false / true | — | |

Compared with UKS TDA at the same geometry, basis and functional, full RPA leaves
root 0 essentially unchanged and **lowers** roots 3–4 by ~0.017 eV through
**B**:

| Theory | root 0 [eV] | root 3 [eV] |
| ------ | ----------: | ----------: |
| **UKS full RPA TDDFT** | **7.620917** | **8.386321** |
| UKS TDA | 7.620917 | 8.403285 |

### Performance

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `uks_tddft` LSDA O₂/STO-3G | 0.229 | 0.672 | **2.937** |

One thread on both sides; median of 3 runs. The ATV time includes the ROKS
warm-start.

## Full spin-flip response of triplet O₂ {#sf-tddft-o2}

The [oxygen example](../../api/electronic.md#spin-conserving-uhf-excitations)
uses collinear UHF with integer occupations. After ordinary UHF
convergence the physical Fock matrix is diagonalized separately within
each occupied and virtual spin subspace. This preserves the density and
removes the effect of mixing on the orbital gaps, even for an empty spin
channel. For tight UHF tolerances the mixer rescales a small joint DIIS
Gram matrix before solving the bordered system. This preserves small
error differences that its absolute cutoff would otherwise discard. Convergence
still uses the original commutators in Hartree.

With alpha in the majority,
the forward space \(F\) contains \(i_\alpha\to a_\beta\) and the reverse
space \(R\) contains \(j_\beta\to b_\alpha\). Interchange the spins for
a beta majority. Alpha starts the flip on ties. The orbital counts give
\(p=9\times3=27\) forward and \(q=7\times1=7\) reverse pairs for O₂/STO-3G.

The spin-independent Coulomb vertex vanishes between opposite spins.
Exchange in the excitation block conserves the occupied spin and the
virtual spin separately. In chemists' notation,

\[
(A_F)_{ia,kc}=\delta_{ik}\delta_{ac}(\varepsilon_a-\varepsilon_i)-(ik|ac).
\]

Exchanging the spin labels gives \(A_R\). Exchange in the coupling block
requires equal spins on \(i,b\) and on \(a,j\). Thus same-direction coupling
vanishes and the surviving block \(C_{ia,jb}=-(ib|aj)\) is rectangular.
With \(z=(X_F,Y_R)^T\), solve

\[
H z=\omega J z,\qquad
H=\begin{pmatrix}A_F&C\\C^T&A_R\end{pmatrix},\qquad
J=\operatorname{diag}(I_p,-I_q).
\]

For up to 256 forward pairs, `SfTDHF<UHF>::solve` can diagonalize
\(JH\) directly when the integral cache and dense workspace fit.
An empty reverse sector needs only \(A_F\). Otherwise block Davidson
projects \(H\) onto trial columns in separate forward and reverse sectors.
This keeps the projected metric diagonal, with one sign per column.
The projected problem uses the same nonsymmetric eigensolver and pole
selection as the dense problem. Near-zero and complex candidates are
checked before accepting higher poles.

Let \(O,V\) be the forward occupied and virtual coefficient blocks and
\(R,S\) their reverse counterparts. For a trial \((X,Y)\), form

\[
P=OXV^T+SY^TR^T,\qquad
K(P)_{\mu\lambda}=\sum_{\nu\sigma}(\mu\nu|\lambda\sigma)P_{\nu\sigma}.
\]

The forward and reverse products subtract \(O^TK(P)V\) and
\(R^TK(P)^TS\) from their gap terms. Interchanging the two integral
pairs gives \(K(P^T)=K(P)^T\), so a single nonsymmetric exchange build
includes both rectangular couplings. Only the diagonal preconditioner
uses Coulomb builds to obtain \((ii|aa)\). For \(N\) AOs this costs
\(O(N^4)\) per new direction before screening. Storing \(m\) trial
vectors and their products takes \(O((p+q)m)\) space in addition to
the integral engine and \(O(m^2)\) projected problem. Thick restarts
rotate the saved products with the retained vectors. A request for
all poles can require the full space. Iteration stops with an error
after 300 iterations or if no independent correction survives.

For Euclidean unit vectors keep \(z^\dagger Jz>10^{-10}\),
\(\mathrm{Re}\,\omega>10^{-8}\) Ha and
\(|\mathrm{Im}\,\omega|\le10^{-9}\) Ha. This excludes the zero-frequency
spin rotation. After normalizing to unit positive metric, the residual
at the reported real frequency must be below \(10^{-9}\) Ha. Requesting
more physical poles than survive raises an error. No negative frequency
is reflected into the forward spectrum.

## Spin-flip TDA of triplet O₂ {#spin-flip-tda-o2}

`SfTDA<UHF>::solve` uses only \(A_F\), keeping signed roots and
multiplicities. Up to 512 pairs it can diagonalize the dense block.
Otherwise symmetric Davidson applies the forward product above with
\(Y=0\). Both solvers recompute the final residuals with fresh exchange
products and report their norms in `residual_norm_ha`. The lowest root can describe a multiplet
partner near zero or a state below the reference. For example, triplet
H₂/STO-3G at 0.74 Å has a root at −16.503991 eV and an empty reverse space.
Both methods use only HF exchange. The spin-diagonal position operator
gives exactly zero Cartesian transition dipoles and oscillator strengths.

### Reference spectra

PySCF 2.15.1 provides the spinor Hessian through
`tdscf.ghf.get_ab(mf.to_ghf())`. Project its occupied–virtual pairs by
`orbspin` without reoptimizing the orbitals. Use neutral Cartesian STO-3G,
MINAO without symmetry breaking, no density fitting, energy tolerance
\(10^{-11}\) Ha and gradient tolerance \(10^{-10}\). For O₂ at 1.2075 Å,
the UHF energy is −147.633946785450 Ha. These are the first five roots
in eV using 27.211386245988 eV/Ha.

| Method | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SF-TDA | 0.045147 | 1.567708 | 1.567708 | 3.038449 | 7.848628 |
| SF-TDHF | 1.567708 | 1.567708 | 3.038449 | 6.825701 | 6.825701 |

The complete spectra for both spin orientations include 27 and 26 roots
respectively. The absolute tolerance is \(10^{-5}\) eV per root.

See also [spin-flip EOM-CCSD on oxygen](scf-eom-cc.md#eom-sf-ccsd-o2).
