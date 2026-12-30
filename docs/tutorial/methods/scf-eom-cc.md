# Equation-of-motion coupled cluster (EOM-CC)

Equation-of-motion coupled cluster computes excited, ionized, electron-attached
and spin-flipped states as right eigenstates of the similarity-transformed
Hamiltonian \(\bar{H} = e^{-T} H e^{T}\) of a converged ground-state coupled
cluster wavefunction. Each channel is a method on the concrete ground-state
cluster type, which drives the SCF reference itself:
`cpu::scf::CCSD<RHF>::eom_ee_ccsd` / `eom_ip_ccsd` / `eom_ea_ccsd` (closed-shell
excitation, ionization, attachment), `cvs_eom_ip_ccsd` (core ionization),
`cpu::scf::CCSD<UHF>::eom_sf_ccsd` / `eom_ip_ccsd` / `eom_ea_ccsd`
(open-shell spin-flip, ionization and attachment) and `cpu::scf::CC2<RHF>::eom_cc2` (EOM-EE at CC2
amplitudes). Every call runs SCF and the ground-state
amplitudes, refuses a non-converged reference (no silent fallback), then
solves the EOM eigenproblem. CVS-IP restricts the space to configurations
with a core hole.

See the [linked record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/eom-cc) for input geometries
and the reference values.

## Common setup

### Theory shared by all channels

Ground state: cluster operator \(T = T_1 + T_2\) on a reference determinant
\(\lvert\Phi_0\rangle\):

\[
\lvert\Psi_{\mathrm{CC}}\rangle = e^{T}\lvert\Phi_0\rangle,\qquad
\bar{H} = e^{-T} H e^{T}.
\]

The projected commutator \([\bar{H},R_k]\lvert\Phi_0\rangle\) gives
\(\omega_k R_k\lvert\Phi_0\rangle\), with a channel-specific right operator
\(R_k = R_1 + R_2\). Singlet EE-CCSD, restricted IP, CVS-IP and EA use block
Davidson in spatial orbitals. Unrestricted IP and EA use block Davidson in spin
orbitals. CC2 and SF diagonalize dense spin-orbital Jacobians.
The result reports \(\omega\)
in eV via the \(E_{\mathrm{h}}\rightarrow\mathrm{eV}\) conversion in
`core/units.h` (CODATA \(1\,\mathrm{Ha}=27.211386245988\,\mathrm{eV}\),
`units::kHartreeInEv`).

### Result types

Each result (`EOMEECCSDResult` in `eom_ee_ccsd.h`, `EOMIPCCSDResult` in
`eom_ip_ccsd.h`, `EOMEACCSDResult` in `eom_ea_ccsd.h`, `EOMSFCCSDResult` in
`eom_sf_ccsd.h`, `EOMCC2Result` in `eom_cc2.h`) carries `energy_ev` (ascending
roots [eV]), `e_corr_ha` and `e_ccsd_ha` / `e_cc2_ha` [Hartree], the
ground-state iteration count (`ccsd_iterations` / `cc2_iterations`) and
`converged`. The restricted CCSD results also give the normalized
right residual of each root in `residual_norm_ha`. The public C++ methods
are declared in `post_hf.h`.

Closed-shell sections share the same consumer shape (public headers
`atomiverse/cpu/frame/frame.h` + `atomiverse/cpu/scf/methods.h`):

```cpp
cpu::Frame frame(2);   // H(0,0,0), H(0,0,0.74) Å; Z=1; Box::cubic(20)
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
rhf.set_convergence(1e-12);
rhf.set_max_iter(100);

const cpu::scf::EOMEECCSDResult eom =
    cpu::scf::CCSD<cpu::scf::RHF>{rhf}.eom_ee_ccsd(frame, /*n_states=*/1);
// eom.energy_ev[0] [eV]; eom.e_ccsd_ha, eom.e_corr_ha [Ha];
// eom.ccsd_iterations; eom.converged
```

Build with `-DATV_BUILD_HF=ON`. For the Python examples also enable
`-DATV_BUILD_PYTHON=ON`.

### Oracle

PySCF 2.14.0 and 2.15.1; see [External References](../appendix-pyscf-oracle.md). Common settings:
STO-3G with `cart=True` (engine-neutral for these
shells), SCF `conv_tol=1e-12`. Unless stated otherwise, the tolerances are ground-state CC
energy \(10^{-6}\) Ha, EOM roots \(10^{-4}\) eV.

### Shared limitations

- **Energies only** — no left eigenvectors, transition moments / oscillator
  strengths, Dyson orbitals, \(\Lambda\), densities, or analytic EOM
  gradients/Hessians.
- **EOM space** — restricted CCSD solves keep right vectors and their images in
  the Davidson basis. EA and EE also store a dense virtual-pair interaction.
- **Canonical MO integrals** — no DF/CD/F12/local CC or STEOM; full
  MO \(O(N^6)\) ground state.
- No DIP/DEA channels, no EOM-MP2.

### References

- Backends: [excited-state](../../roadmap/excited-states.md) and
  [post-HF](../../roadmap/post-hf.md) roadmaps.
- J. F. Stanton & R. J. Bartlett, *The equation of motion coupled-cluster
  method…*, *J. Chem. Phys.* **98**, 7029 (1993).
  DOI [10.1063/1.464746](https://doi.org/10.1063/1.464746)
- J. Gauss & J. F. Stanton, *J. Chem. Phys.* **103**, 3561 (1995) (Table III
  intermediates; EOM section).
- Z. Wang, Z. Tu & F. Wang, *J. Chem. Theory Comput.* **10**, 5567 (2014)
  (EE \(\sigma\) equations as in PySCF `eom_gccsd`).

## Vertical singlet excitations with EOM-EE-CCSD {#eom-ee-ccsd}

`CCSD.eom_ee_ccsd(frame, n_states=1)` runs fresh molecular RHF and CCSD,
then returns the lowest real singlet excitation energies in ascending order.
Degenerate roots retain their multiplicity. Use exact integrals, correlate
all electrons and leave at least one virtual orbital. Pair natural orbitals
are restricted to ground-state energies even at a threshold of zero.
Call `cc.set_pno_threshold(None)` before using a PNO calculation's CCSD
object for EE, IP or EA. To find the first three vertical excitations of
water in a minimal basis, run

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(30.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms

rhf = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
rhf.set_convergence(1e-11, residual=1e-9)
result = atv.scf.CCSD(rhf).eom_ee_ccsd(frame, n_states=3)
print(result.energy_ev, result.residual_norm_ha)
print(result.e_ccsd_ha, result.e_corr_ha, result.ccsd_iterations)
```

Each entry of `energy_ev` is a gap above the neutral CCSD ground state.
The Frame receives that ground-state total in its own units. An invalid
request or a failed solve raises an exception and leaves the Python Frame
unchanged.

### Spatial singlet space

For \(p=n_o n_v\) occupied–virtual pairs, request between 1 and
\(p+p(p+1)/2\) states. This counts the singles and the lower triangle
of \(R_{ia,jb}=R_{jb,ia}\). Differentiating the projected amplitude residual
\(N(T)-\Delta T\) gives \(JR=\delta N-\Delta R\), where \(\Delta\) is
the occupied minus virtual energy denominator. The solver forms the dressed
integrals once, applies the two ladders in \((ij,ab)\) order and evaluates
the direct and exchange terms in \((ia,jb)\) order. Each application costs
\(O(n_o^4n_v^2+n_o^3n_v^3+n_o^2n_v^4)\). Only the projected Davidson
matrix is diagonalized. A degenerate pair can temporarily appear as a
complex conjugate pair in this matrix. Davidson retains both directions
and tests each at the real part of the excitation energy. If a lower pair
remains unresolved, the solve raises an exception. Every returned root satisfies
\(\lVert JR-\omega R\rVert/\lVert R\rVert\le 10^{-9}\) Ha.

For the water above and formaldehyde with the same settings, the three
gaps agree with PySCF 2.15.1 `EOMEESinglet.kernel` within \(10^{-7}\) Ha
and the correlation energy within \(10^{-8}\) Ha. Both calculations use
Cartesian STO-3G and a CCSD amplitude threshold of \(10^{-10}\).
For N₂ at 1.0977 Å, requests for two, three and four states all start
with the same two singlets at 0.35104911 Ha.

### Two-electron check

H₂, charge 0, singlet; H(0,0,0), H(0,0,0.74) Å; 2 AO,
1 occ + 1 virt spatial MO. For two electrons EOM-EE-CCSD coincides with FCI in
the basis. Oracle: `pyscf.cc.CCSD(mf)` (`conv_tol=1e-12`), then
`mycc.eomee_ccsd_singlet(nroots=1)`.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{CCSD}}\) | **−1.137283834497130 Ha** | **\(10^{-6}\) Ha** | |
| \(\omega_{\mathrm{S1}}\) (singlet EOM-EE) | **26.365966612792256 eV** | **\(10^{-4}\) eV** | |
| \(\omega_{\mathrm{S1}}\) (Ha cross-check) | 0.968931401526066 Ha | — | |

FCI excitation ladder on this basis (eV): 16.504 (triplet),
**26.366 (singlet)**, 44.094 — EOM-EE-CCSD matches FCI for 2e.

## Unrestricted EOM-IP-CCSD {#ueom-ip-ccsd}

The parent may already be charged. Removing one electron from the doublet
water cation at fixed nuclei gives a dication. The first root in this example
is about 26.037 eV.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)
uhf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=200)
uhf.set_init_guess("minao")
uhf.set_convergence(1e-11, residual=1e-8)
cc = atv.scf.UCCSD(uhf)
cc.set_convergence(1e-10)
cc.set_diis(8)
cc.set_max_iter(200)
ip = cc.eom_ip_ccsd(frame, n_states=4)
print(ip.energy_ev, ip.residual_norm_ha, ip.e_ccsd_ha)
```

Each call runs fresh canonical UHF and all-electron UCCSD with exact molecular
integrals. With DIIS enabled, the first Jacobi update from the perturbative
guess enters the history. Extrapolation can begin on the second update.
For slowly relaxing singles, UCCSD preconditions each DIIS proposal with
two extra sweeps of the linearized singles equation. For positive orbital
gaps \(D_{ia}=\epsilon_a-\epsilon_i\) and \(V_{ia,me}=\langle ie\Vert ma\rangle\),
it adds \((B+B^2)\delta t_1\) to the proposal, where \(B=D^{-1}V\).
Both the DIIS weights and the convergence test use the original increments.
The amplitude test uses the packed increment norm and an energy
change below \(10^{-12}\) Ha. Only a successful call writes the parent total
to the Frame in its unit style. The result always gives vertical differences
\(E_k(N-1)-E_{\mathrm{CCSD}}(N)\) in eV and normalized right residuals in Ha.

The one-hole and antisymmetric two-hole–one-particle space splits into
alpha and beta removal sectors. Same-spin holes use one triangular pair.
Reversing a mixed pair changes its sign. The solver retains up to
`n_states` lowest real roots per sector and merges them in ascending order.
Equal roots count separately. This excludes spin changes of \(\pm 3/2\).
The default is one root. Requesting more states than the space holds raises
an error. Every returned residual is below \(10^{-9}\) Ha.

For OH at 0.96966 Å and the cation above, the four lowest roots agree
with PySCF 2.15.1 to \(10^{-5}\) eV absolute in Cartesian STO-3G using
the convergence settings shown above.

## eom-ip-ccsd — EOM-IP-CCSD, H₂O / STO-3G lowest IP {#eom-ip-ccsd}

`CCSD<RHF>::eom_ip_ccsd(frame, n_states)` returns spatial roots
\(\omega_k = E_k(N-1) - E_{\mathrm{CCSD}}(N)\) [eV]. The restricted
1h and ordered 2h–1p amplitudes follow PySCF `eom_rccsd.ipccsd_matvec`.
Equal energies retain their spatial multiplicity.

### System and oracle

H₂O, charge 0, singlet; O(0,0,0.1173), H(0,±0.7572,−0.4692) Å; 7 AO, 5 occ + 2 virt spatial MO. Oracle:
`pyscf.cc.CCSD(mf)` (`conv_tol=1e-12`), `mycc.ipccsd(nroots=3)`.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{CCSD}}\) | **−75.01246170149486 Ha** | **\(10^{-6}\) Ha** | |
| \(\mathrm{IP}_0\) (lowest EOM-IP) | **8.415727034061687 eV** | **\(10^{-4}\) eV** | |
| \(\mathrm{IP}_0\) (Ha cross-check) | 0.309272264117102 Ha | — | |
| \(\mathrm{IP}_1\) | ≈ 10.911018291684588 eV | — | |
| \(\mathrm{IP}_2\) | ≈ 16.62369673430045 eV | — | |

The pin is the PySCF EOM-IP-CCSD root, not an experimental vertical IP; on this
minimal basis IP₀ ≈ 8.42 eV (valence), IP₁ ≈ 10.91 eV, IP₂ ≈ 16.62 eV.

### References

- M. Nooijen & J. G. Snijders, *Coupled cluster approach to the single-particle
  Green's function*, *Int. J. Quantum Chem.* **S26**, 55 (1992).
- Z. Tu, F. Wang & X. Li, *Equation-of-motion coupled-cluster method for
  ionized states…*, *J. Chem. Phys.* **136**, 174102 (2012).
  DOI [10.1063/1.4704893](https://doi.org/10.1063/1.4704893)
- PySCF `eom_rccsd.ipccsd_matvec` (Tu–Wang–Li Eqs. (8)–(9) σ equations).

## Ionization and attachment in Python

Use molecular all-electron RHF with exact integrals. Each call runs a
fresh reference and uses the CCSD object's DIIS setting, tolerance and
iteration limit. The default is one root. For *o* occupied and *v* virtual
orbitals, request up to *o* + *o*²*v* IP roots or *v* + *ov*² EA roots.
A positive attachment energy means that adding the electron costs energy.

```python
import molpy
import numpy as np
from atomiverse import scf

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(30.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([16.0, 1.0, 1.0]))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms

rhf = scf.RHF("STO-3G", tol=1e-12, max_iter=300)
rhf.set_convergence(rhf.tol, residual=1e-10)
cc = scf.CCSD(rhf)
cc.set_convergence(1e-12)
cc.set_max_iter(300)
ip = cc.eom_ip_ccsd(frame, n_states=3)
ea = cc.eom_ea_ccsd(frame, n_states=2)
for result in (ip, ea):
    print(result.energy_ev, result.residual_norm_ha)
    print(result.e_ccsd_ha, result.e_corr_ha, result.ccsd_iterations)
print(frame.meta["energy"])
```

Both methods publish the neutral CCSD total in Frame units. Result energies
are in eV for charged roots and Hartree for neutral totals and correlation.
`residual_norm_ha` gives the norm of each normalized right eigenvector's
residual in Hartree. Successful results have `converged` set to true.

### Core ionization with CVS-EOM-IP-CCSD

For the same water example, `cc.cvs_eom_ip_ccsd(frame, n_core=1, n_states=2)`
selects configurations with a hole in the oxygen 1s shell. The C++ call
is `CCSD<RHF>{rhf}.cvs_eom_ip_ccsd(frame, 1, 2)`. Selecting every occupied
orbital restores the full IP space.

The solver caches Jacobian–vector products and diagonalizes the Jacobian
projected onto the Davidson basis. If the core-hole space fits within
`max(80, 8 * n_states)` vectors, the initial basis spans it in full.
For larger spaces, the solver expands the basis with residual corrections
and restarts when the next expansion would exceed that limit.

Use molecular all-electron RHF with exact integrals and at least one
virtual orbital. A core boundary within 1e-9 Ha of the next occupied
orbital is ambiguous and raises an error. Request one or more roots
(default one). The projected solver raises if it cannot obtain enough
real roots with normalized right residuals at most 1e-9 Ha.

## eom-ea-ccsd — EOM-EA-CCSD, H₂ / STO-3G lowest attachment {#eom-ea-ccsd}

`CCSD<RHF>::eom_ea_ccsd(frame, n_states)` returns spatial roots
\(\omega_k = E_k(N+1) - E_{\mathrm{CCSD}}(N)\) [eV]. The restricted
1p and ordered 2p–1h amplitudes follow PySCF `eom_rccsd.eaccsd_matvec`.
Equal energies retain their spatial multiplicity.

### System and oracle

H₂ as in [eom-ee-ccsd](#eom-ee-ccsd) (2 AO; 1 occ + 1 virt). Oracle:
`pyscf.cc.CCSD(mf)` (`conv_tol=1e-12`), `mycc.eaccsd(nroots=1)`.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{CCSD}}\) | **−1.137283834497130 Ha** | **\(10^{-6}\) Ha** | |
| \(\mathrm{EA}_0\) (lowest EOM-EA) | **18.821245619413340 eV** | **\(10^{-4}\) eV** | |
| \(\mathrm{EA}_0\) (Ha cross-check) | 0.691668019014956 Ha | — | |

Attachment is **unbound** on this basis (positive EA energy relative to the
neutral CCSD; lowest root ≈ 18.82 eV). LUMO Koopmans estimate ~18.26 eV.

### References

- M. Nooijen & R. J. Bartlett, *Equation of motion coupled cluster method for
  electron attachment*, *J. Chem. Phys.* **102**, 3629 (1995).
  DOI [10.1063/1.468591](https://doi.org/10.1063/1.468591)
- PySCF `eom_rccsd.eaccsd_matvec` (Nooijen–Bartlett Eqs. (30)–(31) σ equations).

## Vertical attachment to an open shell

Use the charge and spin populations of the **parent** molecule. At fixed
nuclei the signed attachment energy is \(\omega_k=E_k(N+1)-E_{\rm UCCSD}(N)\).
A negative value means a bound attachment. For example, the lowest root
of the water cation below is about −8.605357 eV.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms

mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=200)
mf.set_init_guess("minao")
mf.set_convergence(mf.tol, residual=1e-8)
cc = atv.scf.UCCSD(mf)
cc.set_max_iter(200)
ea = cc.eom_ea_ccsd(frame, n_states=4)
for omega, residual in zip(ea.energy_ev, ea.residual_norm_ha, strict=True):
    print(f"{omega:.6f} eV   {residual:.2e} Ha")
```

Each call converges a fresh molecular UHF reference and all-electron UCCSD
with exact integrals. The right eigenproblem uses one-particle and
two-particle–one-hole determinants in those orbitals. It includes both
\(\Delta M_s=+1/2\) and \(-1/2\), retaining ties. The daughter orbitals
remain fixed. There is no left solve or triples correction.

`n_states` defaults to one and counts the lowest real roots across both
channels. For occupied and virtual spin counts \(o_s,v_s\), the space has
\(v_\alpha+v_\beta+\sum_s o_s v_s(v_s-1)/2+(o_\alpha+o_\beta)v_\alpha v_\beta\)
determinants. Both occupied and virtual orbitals are required. A request
outside this space or failure to converge enough real roots raises an error.
Each reported residual is the norm of the right eigenvalue equation for a
unit vector, below \(10^{-9}\) Ha. Only a successful call writes the parent
UCCSD total to the Frame in run units.

The first four roots here and for neutral OH at 0.96966 Å agree with
PySCF 2.15.1 to an absolute tolerance of \(10^{-5}\) eV. Both use the
settings above and UCCSD energy and increment tolerances of \(10^{-12}\) Ha
and \(10^{-10}\), respectively, with eight DIIS vectors.

## eom-sf-ccsd-o2 — EOM-SF-CCSD, triplet O₂ / STO-3G {#eom-sf-ccsd-o2}

`CCSD<UHF>::eom_sf_ccsd(frame, n_states, guess*)` runs high-spin UHF (optional
density guess), unrestricted spin-orbital CCSD, then EOM spin-flip with
\(\Delta M_S = -1\) (majority \(\alpha\to\beta\) when
\(n_\alpha\ge n_\beta\)):

\[
\lvert\Psi_{\mathrm{UCCSD}}\rangle = e^{T}\lvert\Phi_{\mathrm{UHF}}\rangle,\qquad
\bar{H} R_k = \omega_k R_k\quad\text{(singles + doubles; SF-selected)}.
\]

The UCCSD step uses the same DIIS setting, amplitude tolerance, energy
criterion and iteration limit as `CCSD<UHF>::calc_energy`. A fully polarized
reference can have zero correlation energy and still admit spin flips.
For example, a hydrogen atom in STO-3G has one spin-flip root at zero eV.
Requesting more roots than the spin-flip space contains raises
`std::invalid_argument`.

ATV builds the dense non-symmetric spin-orbital Jacobian, selects the
**majority SF subspace** (α-occupied → β-virtual channel weight) and reports
the lowest real roots; it targets multiplet reconstruction and SF excitations
from high-spin references (O₂ triplet → \(M_S=0\) singlets/triplets). PySCF
equivalent: `UCCSD.eomsf_ccsd` / `EOMEESpinFlip` (Davidson). UHF→UCCSD only, no GHF
reference; the closed-shell EE path is [eom-ee-ccsd](#eom-ee-ccsd).

### Davidson vs dense ladder

PySCF `eomsf_ccsd(nroots=5)` alone can miss intermediate SF roots (jumps from
~1.59 eV to ~8.81 eV). Requesting `nroots≥10–15` and taking the lowest five
recovers the full low-energy ladder. ATV's dense eigen-solve of the SF-selected
Jacobian matches that full lowest ladder; accuracy pins use PySCF `nroots=15` →
lowest 5.

### Setup

O₂ is multi-minimum at the UHF level, so the example warm-starts UHF from an
ROHF density (same pattern as [ump2-o2-sto3g](scf-mp2.md#ump2-o2-sto3g)); bare
UHF may land on a different SCF minimum:

```cpp
// O₂, r(O–O)=1.2075 Å, Z=8; Box::cubic(20)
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
const cpu::scf::EOMSFCCSDResult eom =
    cpu::scf::CCSD<cpu::scf::UHF>{uhf}.eom_sf_ccsd(frame, /*n_states=*/5, &guess);
```

### System and oracle

O₂, charge 0, triplet (`spin=2` = 2S); O(0,0,0), O(0,0,1.2075) Å; \(n_\alpha=9\), \(n_\beta=7\); 10 spatial AO/MO. Oracle: UHF
(`conv_tol=1e-12`), `pyscf.cc.UCCSD(mf)` (`conv_tol=1e-10`),
`mycc.eomsf_ccsd(nroots=15)` then the **lowest 5** real roots.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{UHF}}\) | −147.633946785450 Ha | \(10^{-6}\) Ha | REFERENCE (SCF context) |
| \(E_{\mathrm{UCCSD}}\) | **−147.741936323434 Ha** | **\(10^{-6}\) Ha** | |
| \(E_{\mathrm{corr}}\) | −0.107989537984 Ha | \(10^{-6}\) Ha | |
| \(\omega_0\) (SF, near-zero multiplet) | **0.004154770937 eV** | **\(10^{-4}\) eV** | |
| \(\omega_1\) | **1.024028019354 eV** | **\(10^{-4}\) eV** | |
| \(\omega_2\) | **1.024028354230 eV** | **\(10^{-4}\) eV** | |
| \(\omega_3\) | **1.586396740693 eV** | **\(10^{-4}\) eV** | |
| \(\omega_4\) | **6.184403293079 eV** | **\(10^{-4}\) eV** | |

The near-zero \(\omega_0\) is multiplet reconstruction under mild spin
contamination.

### Performance

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `eom-sf-ccsd` (O₂/STO-3G, five roots) | 0.317 | 0.988 | **3.12** |

ATV: UHF (ROHF warm-start) + UCCSD + majority-SF dense Jacobian; PySCF
uses `eomsf_ccsd(nroots=5)` Davidson.

### References

- Related: SF-TDA [spin-flip-tda-o2](scf-tddft.md#spin-flip-tda-o2).
- A. I. Krylov, *Chem. Phys. Lett.* **338**, 375 (2001).
  DOI [10.1016/S0009-2614(01)00287-1](https://doi.org/10.1016/S0009-2614(01)00287-1)
- S. V. Levchenko & A. I. Krylov, *J. Chem. Phys.* **120**, 175 (2004).
  DOI [10.1063/1.1630018](https://doi.org/10.1063/1.1630018)
- PySCF: `pyscf.cc.eom_uccsd.EOMEESpinFlip` / `UCCSD.eomsf_ccsd`.

## eom-cc2-h2 — EOM-CC2, H₂ / STO-3G singlet S1 {#eom-cc2-h2}

`CC2<RHF>::eom_cc2(frame, n_states)` solves Christiansen–Koch–Jørgensen CC2
amplitudes — full singles residual, doubles residual truncated to at most
linear in \(T_2\) with a \(T_1\)-dressed Fock (see
[cc2-h2-sto3g](scf-coupled-cluster.md#cc2-h2-sto3g)) — and then diagonalizes
the EOM-EE Jacobian at the converged CC2 amplitudes. This dense
spin-orbital calculation selects singlets by spin exchange in the singles
block. [EOM-EE-CCSD](#eom-ee-ccsd) works directly in the spatial singlet space.

```cpp
const cpu::scf::EOMCC2Result eom =
    cpu::scf::CC2<cpu::scf::RHF>{rhf}.eom_cc2(frame, /*n_states=*/1);
// eom.energy_ev[0] [eV]; eom.e_cc2_ha, eom.e_corr_ha [Ha]; eom.cc2_iterations
```

### System and oracle

H₂ as in [eom-ee-ccsd](#eom-ee-ccsd). Stock PySCF has no top-level `EOMCC2`;
the oracle is `pyscf.cc.rccsd.RCCSD(mf); my.cc2=True` (`conv_tol=1e-12`), then
`mycc.eomee_ccsd_singlet(nroots=1)`.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(E_{\mathrm{CC2}}\) | **−1.129897380985958 Ha** | **\(10^{-6}\) Ha** | |
| \(E_{\mathrm{corr}}\) (CC2) | −0.013138073589533 Ha | \(10^{-6}\) Ha | |
| \(\omega_{\mathrm{S1}}\) (singlet EOM-CC2) | **26.164970973311735 eV** | **\(10^{-4}\) eV** | |
| \(\omega_{\mathrm{S1}}\) (Ha cross-check) | 0.961544948014894 Ha | — | |

Cross-check (same geometry/basis): full EOM-EE-CCSD S1 = 26.3659666 eV; CC2
amplitudes shift the root by ~0.20 eV (S1 ≈ 26.165 eV), so EOM-CC2 is not
FCI-equivalent on this two-electron system.

### Performance

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | -------------------------: | -----------------------: | ----: |
| `eom-cc2` (H₂/STO-3G, one root) | 0.0779 | 0.0234 | **0.300** |

Startup dominates both times.

### References

- O. Christiansen, H. Koch, P. Jørgensen, *The second-order approximate
  coupled cluster singles and doubles model CC2*, *Chem. Phys. Lett.*
  **243**, 409 (1995). DOI
  [10.1016/0009-2614(95)00841-Q](https://doi.org/10.1016/0009-2614(95)00841-Q)
