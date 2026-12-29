# Unrestricted Hartree–Fock (UHF)

Unrestricted Hartree–Fock lets the α and β spin orbitals relax independently,
so open-shell, ionized and non-Aufbau (excited) determinants are described by
one spin-unrestricted Slater determinant. The public entry point is the
concrete method `cpu::scf::UHF{basis, n_alpha, n_beta}` (settings
`set_convergence`, `set_max_iter`, `set_mom`); single-point energies run through
`calc_energy(frame)`, and the ΔSCF excited-state product path is
`UHF::delta_scf(frame, from, to, MomStyle)`.

Record of the comparison with the reference program: [`regressions/scf/uhf/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/uhf).

## Common setup and oracle

The reference values come from PySCF **2.14.0** (`scf.addons.mom_occ_` for MOM /
IMOM); see [External References](../appendix-pyscf-oracle.md). Atomiverse needs a
CPU build with `-DATV_BUILD_HF=ON`.

## Static dipole polarizability

At fixed nuclei, \(\alpha_{pq}\) measures how dipole component \(p\)
changes under a weak static field along \(q\). This example uses the water
radical cation in a doublet state.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([16.0, 1.0, 1.0]))
xyz = np.array([[0.05, 0.02, 0.11], [0.03, 0.80, -0.47], [-0.06, -0.72, -0.51]])
for key, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(key, column.copy())
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

uhf = atv.scf.UHF("STO-3G", 5, 4, charge=1, max_iter=300)
uhf.set_init_guess("minao")
uhf.set_convergence(1e-11, 1e-8)
alpha = uhf.polarizability(frame)
print(alpha[1, 1])  # about 4.15379 atomic units
```

Python runs the reference SCF once and returns an independent \(3\times3\)
array in atomic units. On success it writes the zero-field energy in Frame
units and preserves the forces. In C++ call `uhf.calc_energy(frame)` first,
then `ATV::cpu::scf::Polarizability{uhf}.run()` to reuse that determinant.
After changing the Hamiltonian or occupation rule, converge UHF again
before calling `run()`. This includes switching off X2C, returning to exact
integrals after density fitting, and clearing a MOM reference.

Use a stable real collinear Aufbau determinant with integer occupations,
positive orbital gaps and at least one occupied–virtual pair across the two
spins. The calculation requires an all-electron nonrelativistic molecule in
field-free vacuum with exact Coulomb and exchange. Fitted integrals,
embedding, solvent, occupation locking and propagated orbitals are unsupported.
A failed SCF, nonpositive search curvature or excessive response residual
raises an exception. For diffuse bases, try `uhf.set_diis(12, 1)` before
the call if the SCF stalls.

### Field equations

The position operator \(r_q\) is measured from the center of nuclear charge.
With \(h(F)=h_0+\sum_q F_q r_q\), the overlap stays fixed. Rotating the
occupied and virtual orbitals separately diagonalizes each spin's physical
Fock blocks while preserving its density. Define
\(B_{\sigma q}=C_{v\sigma}^{T} r_q C_{o\sigma}\) and
\(D_{\sigma ai}=\epsilon_{\sigma a}-\epsilon_{\sigma i}\).
For trial amplitudes \(X\), form \(W_\sigma=C_{v\sigma}X_\sigma C_{o\sigma}^T\)
and \(P'_\sigma=W_\sigma+W_\sigma^T\). The coupled equations are

\[
H(X)_\sigma=D_\sigma\odot X_\sigma+
 C_{v\sigma}^T\left(J[P'_\alpha+P'_\beta]-K[P'_\sigma]\right)C_{o\sigma},
\qquad H(U_q)=-B_q .
\]

Only Coulomb couples the spins. Gap-preconditioned conjugate gradients use
the AO contractions directly. The nuclear dipole is field independent, so
\(\alpha_{pq}=-2\sum_{\sigma ai}B_{\sigma p,ai} U_{\sigma q,ai}\).
The two density terms supply the factor of two. Each gap-scaled residual
norm must be at most \(10^{-10}\), and the raw tensor must agree with its
transpose to \(10^{-8}\) a.u. per element.

See J. A. Pople et al., *Int. J. Quantum Chem. Symp.* **13**, 225 (1979),
and Helgaker, Jørgensen and Olsen, *Molecular Electronic-Structure Theory*,
chapter 10.

## References

- A. T. B. Gilbert, N. A. Besley, P. M. W. Gill, *J. Phys. Chem. A* **112**,
  13164 (2008) — MOM. DOI [10.1021/jp801738f](https://doi.org/10.1021/jp801738f)
- G. M. J. Barca, A. T. B. Gilbert, P. M. W. Gill, *J. Chem. Theory Comput.*
  **14**, 1501 (2018) — IMOM. DOI
  [10.1021/acs.jctc.7b00994](https://doi.org/10.1021/acs.jctc.7b00994)
- Roadmap: [Excited states](../../roadmap/excited-states.md) — Delta-SCF / MOM / IMOM

## delta-scf-n2 — ΔSCF (IMOM), N₂ / STO-3G α HOMO→LUMO {#delta-scf-n2}

### Summary

Closed-shell **ΔSCF** vertical electronic excitation on N₂: ground UHF (RHF
warm-start) minus a non-Aufbau UHF re-SCF with **IMOM** occupation locking on a
single α HOMO→LUMO promotion. Use it when a single-determinant excited-state
energy difference is enough, not linear-response CIS/TDDFT roots.
`delta_scf(frame, 6, 7, MomStyle::IMOM)` returns a `DeltaScfResult`
(`e_ground` / `e_excited` [Ha], `delta_e_ev` [eV]). The system is N₂ at the
experimental bond length in STO-3G, pinned against PySCF `scf.addons.mom_occ_`.

### Method

**Reference / target.** Neutral N₂ (\(N=14\) e), closed shell
\((n_\alpha,n_\beta)=(7,7)\). Spatial MOs: 10 AO (STO-3G); ground Aufbau fills
MO indices \(0\ldots6\); the excitation promotes α occupation \(6\to7\)
(HOMO→LUMO, 0-based).

**Vertical gap.**

\[
\Delta E = E_{\mathrm{ex}} - E_{\mathrm{gs}},\qquad
\Delta E\,[\mathrm{eV}] = \Delta E\,[\mathrm{Ha}]\times 27.211386245988
\]

(\(E_{\mathrm{gs}}\): RHF-seeded UHF; \(E_{\mathrm{ex}}\): non-Aufbau UHF with
MOM/IMOM). The same CODATA factor (`units::kHartreeInEv`) is used on both
sides of the comparison.

**Occupation lock (Gilbert–Besley–Gill MOM; Barca–Gilbert–Gill IMOM).**

- The non-Aufbau density is built via `SlaterDeterminant::with_occupation(α, from, to)`.
- Each SCF density stage scores new MOs by projection onto a reference occupied
  subspace and keeps the \(n_{\mathrm{occ}}\) largest-overlap orbitals (not pure
  energy-ordered Aufbau).
- **`MomStyle::IMOM`:** reference subspace **frozen** at the seed (PySCF
  `scf.addons.mom_occ_`).
- **`MomStyle::MOM`:** reference = **previous** iteration’s occupied set
  (live update).

**Approximations / exclusions.**

- Single-determinant mean-field only; no response matrix \(A/B\), no oscillator
  strengths, no ΔSCF analytic gradients / NAC on this surface.
- Spin: UHF Ms=0 single from α promotion on a closed-shell count — the product
  is spin-contaminated (\(\langle S^2\rangle\approx 1.017\) on the pin;
  diagnostic only).
- Textbook minimal basis / one root: not a spectroscopic band assignment.
  The same-geometry STO-3G TDA S1 is ~9.13 eV; the ΔSCF IMOM pin is **8.24694 eV**.

### Implementation

Constructor arguments: `basis`, `n_alpha` / `n_beta`; settings: `set_convergence`,
`set_max_iter`, and `set_mom(style, reference)` for manual MOM runs.

```cpp
// N₂, r=1.0977 Å, Z=7; box cubic 20 Å
cpu::scf::UHF uhf{cpu::scf::BasisSet::STO3G, /*n_alpha=*/7, /*n_beta=*/7};
uhf.set_convergence(1e-12);
uhf.set_max_iter(200);

cpu::scf::DeltaScfResult r =
    uhf.delta_scf(frame, /*from=*/6, /*to=*/7, cpu::scf::MomStyle::IMOM);
// r.e_ground, r.e_excited [Ha]; r.delta_e_ev [eV]; r.converged; r.iterations
// frame.meta energy is left at the excited state after return
```

`delta_scf` sequence (closed shell): RHF warm-start → ground UHF → α
`with_occupation(from,to)` → `set_mom` + another solve under
`MomStyle::IMOM` or `MOM`. Open-shell callers may pass a ground-state
`SCFInitialGuess*`; closed-shell without a guess always RHF-seeds.

| Role | Path |
| ---- | ---- |
| Public API | `uhf.h` (`UHF::delta_scf`) |
| Result type | `delta_scf.h` (`DeltaScfResult`) |
| `MomStyle` | `scf_enums.h` |
| Implementation | `src/cpu/scf/uhf.cpp` (`UHF::delta_scf`); MOM in `src/cpu/scf/stages/density_stage.cpp` |

### Validation (vs PySCF)

| Setting | Value |
| ------- | ----- |
| System | N₂, charge 0, singlet ground |
| Geometry | N (0,0,0); N (0,0,1.0977) [Å] — experimental bond length |
| Basis | STO-3G |
| Angular | Cartesian (`cart=True`; no \(d\) on STO-3G; engine-neutral) |
| Occupation | \((n_\alpha,n_\beta)=(7,7)\); α promote MO 6→7; β Aufbau |
| AO / MO | 10 AO; 7 occupied spatial MOs (14 e) |
| Ground SCF | RHF → UHF warm-start, `conv_tol=1e-12` |
| Excited SCF | UHF + IMOM (`mom_occ_`); same tol |
| Ha→eV | 27.211386245988 (CODATA; `units::kHartreeInEv`) |
| Tolerances | \(\lvert\Delta E-\mathrm{pin}\rvert < 10^{-4}\) eV; energies \(10^{-6}\) Ha; \(E_{\mathrm{ex}}>E_{\mathrm{gs}}\) |

| Quantity | Atomiverse / pin | PySCF pin | Tol | Notes |
| -------- | ---------------: | --------: | --- | ----- |
| \(E_{\mathrm{ground}}\) [Ha] | −107.495893307834 | −107.495893307834 | \(10^{-6}\) Ha | RHF-seeded UHF |
| \(E_{\mathrm{excited}}\) [Ha] | −107.192823826964 | −107.192823826964 | \(10^{-6}\) Ha | UHF-IMOM |
| \(\Delta E\) [Ha] | 0.303069480870 | 0.303069480870 | (derived) | \(E_{\mathrm{ex}}-E_{\mathrm{gs}}\) |
| \(\Delta E\) [eV] | **8.246940703328** | **8.246940703328** | \(10^{-4}\) eV | |
| \(\langle S^2\rangle\) (ex.) | ≈ 1.017 | ≈ 1.017 | diagnostic | spin-contaminated Ms=0 |

### Performance

PySCF at the same geometry and basis, median of three or more runs on one thread.

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r=T_{\mathrm{ATV}}/T_{\mathrm{PySCF}}\) | Caveat |
| ---- | -------------------------: | -----------------------: | ----------------------------------------: | ------ |
| N₂ UHF/STO-3G ΔSCF IMOM (`delta_scf`) | **0.0283** | **0.2217** | **7.83** | ATV path = RHF warm-start + ground UHF + IMOM UHF (**three** SCF loops); PySCF = RHF + `mom_occ_` UHF; micro-system walls are noisy |

### Excited-state Löwdin populations in Python

To see where the promoted electron changes the spin distribution, request
ordinary Löwdin populations on the converged determinant. This example
promotes the fourth occupied alpha orbital of water into its first virtual
orbital. Indices start at zero.

```python
import molpy
import numpy as np
from atomiverse.scf import UHF

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([16.0, 1.0, 1.0]))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

uhf = UHF("STO-3G", 5, 5, tol=1e-12, max_iter=200)
uhf.set_convergence(uhf.tol, residual=1e-9)
uhf.set_lowdin()
root = uhf.delta_scf(frame, 3, 5, style="imom")
print(root.delta_e_ev, root.lowdin_charge, root.lowdin_spin)
```

The call to `set_lowdin()` enables populations for subsequent
`delta_scf` calls. Use `uhf.set_lowdin(False)` to turn them off again. Pass `lowdin=True` or `lowdin=False` to
`delta_scf` to override the setting for one call. Both population fields
are `None` when disabled, which is the default.

Each call starts a fresh ground-state calculation, so you can repeat an
open-shell promotion on the same instance. For atoms with an effective
core potential, the charge uses the nuclear charge minus the number of
replaced core electrons. For example, neutral Rb with def2-ECP has nine
explicit electrons and a net charge of zero.

Oxygen carries about +0.01227 e and an alpha minus beta population of
−0.57439 electrons. The two hydrogens balance both totals. Tighten
the `residual` of `set_convergence` when resolving small population changes. On this root
the default orbital tolerance at `tol=1e-12` leaves about 3 × 10⁻⁷
electrons of uncertainty in the oxygen spin compared with the PySCF pin.
Use `style="mom"` to update the occupied reference each cycle.

### Limitations

- **Scope:** UHF ΔSCF / MOM / IMOM energies and Löwdin populations. No ΔSCF forces,
  NAC, state-averaged SCF, or multi-root automatic search.
- **Spin purity:** a closed-shell α single excitation yields a spin-contaminated
  Ms=0 determinant; not a pure singlet without spin purification / ROKS /
  spin-flip alternatives.
- **Basis / model chemistry:** STO-3G textbook pin; larger bases and
  multi-configuration character need separate validation. Not a substitute for
  CIS/TDDFT/EOM band structure.
- **API surface:** `delta_scf` exists on `UHF` and `UKS`. ROHF and ROKS reject
  MOM.
