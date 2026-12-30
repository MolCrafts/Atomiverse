# Green's-function and RPA methods

For an open shell, see [spin-conserving BSE on UHF](#open-shell-bse).
The closed-shell methods on an RHF reference include
quasiparticle (QP) energies from one-shot spectral or contour-deformation \(G_0W_0\) and from one-shot
second-order Green's function theory (G0F2), neutral excitations from the
Bethe–Salpeter equation on \(G_0W_0\) poles, and the direct-RPA correlation
energy. Each is a class template wrapping an `RHF` that has already run on the
Frame (`RHF::calc_energy(frame)`), mirroring its PySCF counterpart:
`cpu::scf::G0W0<RHF>{rhf}.run()` → `G0W0Result` (`g0w0.h`),
`cpu::scf::BSE<RHF>{rhf}.solve(n_states, tda)` → `BSEResult` (`bse.h`),
`cpu::scf::DirectRPA<RHF>{rhf}.run()` → `DirectRPAResult` (`rpa.h`) and
`cpu::scf::GF2<RHF>{rhf}.solve()` → `GF2Result` (`gf2.h`); implementations in
`src/cpu/scf/{g0w0,bse,rpa,gf2}.cpp`.

The H₂/STO-3G examples cover the \(G_0W_0\) and GF2 QP
gap / IP / EA, the BSE singlet S1 and the dRPA correlation energy.

Record of the comparison with the reference program: [`regressions/scf/green-function/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/green-function).

## Common setup

### System and reference

H₂, \(r(\mathrm{H–H})=0.74\) Å, H at \((0,0,0)\), \((0,0,0.74)\), Z = 1,
`Box::cubic(20.0)`; STO-3G (1 occupied, 1 virtual spatial MO). The H₂ examples
use the same reference, \(E_{\mathrm{RHF}}\) = −1.116759307396 Ha
(tolerance 1e-6 Ha):

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
rhf.set_convergence(1e-12);
rhf.set_max_iter(100);
rhf.calc_energy(frame);

cpu::scf::G0W0Result gw = cpu::scf::G0W0<cpu::scf::RHF>{rhf}.run();
// gw.gap_ev, gw.ip_ev, gw.ea_ev, gw.qp_energy_ha, gw.converged
```

The closed-shell entries require a prior successful `calc_energy()` on a closed-shell
restricted reference and throw otherwise (and, for G0W0 / dRPA / GF2, when
\(n_{\mathrm{occ}}=0\) or \(n_{\mathrm{vir}}=0\)). Mean-field reference values
used across sections: \(\varepsilon_{\mathrm{HOMO}}^{\mathrm{HF}}\) =
−0.578553859832 Ha, \(\varepsilon_{\mathrm{LUMO}}^{\mathrm{HF}}\) =
+0.671143491914 Ha, HF gap 34.005997328943 eV; full dRPA spectrum
\(n_{\mathrm{states}} = n_{\mathrm{occ}}\cdot n_{\mathrm{vir}} = 1\) with
\(\Omega_1\) = 1.570852128278 Ha (42.745063997913 eV).

QP observables (G0W0, GF2):

| Symbol | Definition | Unit |
| ------ | ---------- | ---- |
| \(\varepsilon_p^{\mathrm{QP}}\) | QP orbital energies | Ha |
| gap | \(\varepsilon_{\mathrm{LUMO}}^{\mathrm{QP}} - \varepsilon_{\mathrm{HOMO}}^{\mathrm{QP}}\) | eV |
| IP | \(-\varepsilon_{\mathrm{HOMO}}^{\mathrm{QP}}\) | eV |
| EA | \(\varepsilon_{\mathrm{LUMO}}^{\mathrm{QP}}\) | eV |

### H₂ comparison

The H₂/STO-3G G0W0 and BSE reference values use PySCF **2.14.0** with Cartesian
functions and `conv_tol = 1e-12`. Both timings include RHF and the matching
post-SCF calculation. The tables report the median of five runs on one thread,
with \(r = T_{\mathrm{ATV}}/T_{\mathrm{PySCF}}\).
These two-orbital timings say little about throughput on larger systems.

The [direct-RPA](#direct-rpa-h2-sto3g) reference values for H₂ and water use
PySCF **2.15.1**.

### Shared limitations

- The H₂ and water examples use closed-shell RHF. For open shells,
  [spin-conserving BSE](#open-shell-bse) uses UHF.
- The H₂ and water pins cover STO-3G. Varying the water-chain length tests
  performance within that basis.
- Backends: [excited-states.md](../../roadmap/excited-states.md)

### References

- Hybertsen & Louie, *Phys. Rev. B* **34**, 5390 (1986) (GW quasiparticles),
  DOI 10.1103/PhysRevB.34.5390
- Zhu & Chan, *J. Chem. Theory Comput.* **17**, 727 (2021) — PySCF `gw` (AC
  G0W0 and DF + imaginary-axis `gw.rpa` companions).

## g0w0-h2-sto3g — Spectral G0W0, H₂ / STO-3G {#g0w0-h2-sto3g}

One-shot \(G_0W_0\): Green's function and screened interaction built from the
RHF solution, no self-consistency in \(G\) or \(W\). \(W\) is direct-RPA
screening (no exchange in the RPA kernel, \(\alpha_{\mathrm{hf}}=0\)) on the
full dRPA spectrum. The diagonal correlation self-energy
\(\Sigma_c(\omega)\) is the spectral (frequency-exact) sum over RPA poles, and for
each MO \(p\)

\[
\varepsilon_p^{\mathrm{QP}} = \varepsilon_p^{\mathrm{HF}} +
  \Sigma_{c,pp}(\varepsilon_p^{\mathrm{QP}})
\]

is solved by default to \(10^{-8}\) Ha. It has one root between each two neighbouring
poles of the self-energy. Their pole strengths
\(Z = 1/(1-\Sigma_c'(\omega))\) add up to one, and the reported level is the root
with the largest. When two roots are about equally strong, a small change of the
reference can exchange them; tighten the RHF gradient threshold for such levels
(for example, call `rhf.set_convergence(1e-12, 1e-9)` before
`rhf.calc_energy(frame)`).

### Linearization at the reference energies

For a first-order correction, set `linearized=True`. At each RHF energy
\(\varepsilon_p\), the method evaluates the real correlation self-energy
and its derivative in one pass over all orbitals and screening modes.

\[
Z_p = [1-\operatorname{Re}\Sigma'_{c,pp}(\varepsilon_p)]^{-1},
\qquad
E_p = \varepsilon_p + Z_p\operatorname{Re}\Sigma_{c,pp}(\varepsilon_p).
\]

For mode \(s\) and orbital \(m\), let \(d=\varepsilon_p-\varepsilon_m\pm\Omega_s\)
with plus for occupied orbitals and minus for virtual orbitals.
With squared transition coupling \(w\) and \(\eta=10^{-8}\) Ha, the terms are
\(wd/(d^2+\eta^2)\) and \(w(\eta^2-d^2)/(d^2+\eta^2)^2\), respectively.
The RHF exchange cancels. A nearby pole can make this expansion inaccurate
even when the result is finite. A nonfinite linearization or a denominator
for \(Z_p\) within double-precision machine epsilon of zero raises `RuntimeError`.

### Python example

Use a converged closed-shell RHF reference with integer occupations and
at least one occupied and one virtual orbital. The full screening matrix
and four-index integrals are held in memory.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([1.008, 1.008]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.74]))  # Å
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

rhf = atv.scf.RHF("STO-3G")
rhf.set_convergence(1e-11, 1e-9)
rhf.calc_energy(frame)
if not rhf.converged():
    raise RuntimeError("RHF did not converge")
result = atv.scf.G0W0(rhf).run()
if not result.converged:
    raise RuntimeError("At least one quasiparticle root failed")
print(result.qp_energy_ha, result.gap_ev)  # about [-0.597, 0.690] Ha and 35.008 eV
assert result.z_factors is None
linear = atv.scf.G0W0(rhf, linearized=True).run()
print(linear.qp_energy_ha, linear.z_factors)  # Z ≈ 0.993475 for both orbitals
```

Each call leaves the RHF energy in the Frame. The read-only result lists
`mf_energy_ha` and `qp_energy_ha` in the same orbital order. The dimensionless
`z_factors` follow the same order and describe the slope at the RHF energies.
The HOMO index is `result.n_occ - 1` and the LUMO index is `result.n_occ`.
In eV, `gap_ev` is LUMO minus HOMO, `ip_ev` is minus the HOMO and
`ea_ev` reports the **signed LUMO energy**. A positive value here
denotes an unbound electron.

### Pins

Reference: `gw.gw_exact.GWExact` + `tdscf.dRPA` on the HF density (`dft.RKS` with
`xc='hf'`), not the analytic-continuation `gw.GW` path.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(\varepsilon_{\mathrm{HOMO}}^{\mathrm{G0W0}}\) | **−0.596957673490** Ha | 1e-5 Ha | |
| \(\varepsilon_{\mathrm{LUMO}}^{\mathrm{G0W0}}\) | **+0.689547305573** Ha | 1e-5 Ha | |
| **QP gap** | **35.007583892680 eV** | **1e-4 eV** | |
| IP \(-\varepsilon_H^{\mathrm{QP}}\) | **16.244045825851 eV** | 1e-4 eV | |
| EA \(\varepsilon_L^{\mathrm{QP}}\) | **18.763538066829 eV** | 1e-4 eV | |
| AC gap (`gw.GW`) | 35.007177297967 eV | — | ~0.4 meV off spectral |

For the linearized calculation, PySCF 2.15.1 gives −0.596956895104 and
+0.689546527187 Ha with both Z factors equal to 0.993475372298.
The absolute tolerances are 1e−7 Ha and 1e−6 for Z.

The quasiparticle gap exceeds the RHF gap for this molecule.

### References

- van Setten et al., *J. Chem. Theory Comput.* **11**, 5665 (2015).
- PySCF spectral: Berkelbach et al., `pyscf.gw.gw_exact`.

## Contour deformation for selected orbitals

Use `solve_cd` when you want individual quasiparticle energies. This water
example requests the oxygen core level, HOMO and LUMO in that order.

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
frame.box = molpy.Box.cube(40.0)
rhf = atv.scf.RHF("STO-3G", max_iter=200)
rhf.set_convergence(1e-11, 1e-9)
rhf.calc_energy(frame)
gw = atv.scf.G0W0(rhf)
gw.set_contour(nw=64, eta_ha=0.002)
print(gw.nw, gw.eta_ha)
core, homo, lumo = gw.solve_cd([0, 4, 5])
print(core, homo, lumo)  # about -20.03642, -0.33071, 0.60887 Ha
```

In C++, use `G0W0 gw{rhf};`, `gw.set_contour(64, 0.002);` and
`gw.solve_cd({0, 4, 5})`. Read the settings with `gw.nw()` and
`gw.eta_ha()`. Indices are zero-based.
The returned list follows the requested order and the Frame retains the
RHF energy. Rerun RHF after changing the reference settings.
Start from converged, unfitted closed-shell molecular RHF with integer
occupations and a positive gap. Periodic RHF is excluded because the screening
integrals omit lattice images. All orbitals contribute to screening, which
uses spherical def2-universal-jkfit on supported elements. Exact exchange
cancels the RHF mean-field contribution.

By default the imaginary-axis integral uses 100 mapped Gauss–Legendre
points (scale 0.5 Ha) and a broadening of 0.001 Ha. `set_contour` takes a
positive integer `nw` and a finite positive `eta_ha` in Hartree. The settings
apply to subsequent `solve_cd` calls and leave the spectral `run()` unchanged.
Each secant trial adds residues of the orbital poles strictly
between the trial energy and midgap. This selects a local nonlinear root
near the RHF level and excludes `linearized=True`. The solve raises an
error if a step of at most 1e-11 Ha and a residual of at most 1e-9 Ha
are not reached within 100 iterations.

Near a pole, multiple roots can satisfy the residual test. Roundoff in the
RHF exchange cancellation can then change which root the secant iteration
finds. For example, orbital 12 of six parallel STO-3G waters 4 Å apart
has roots at −0.61477536352 and −0.61491034067 Ha with the default grid.
The first is obtained with exact cancellation. Check grid and broadening
sensitivity when interpreting such levels. See Zhu and Chan,
[JCTC 17, 727 (2021)](https://doi.org/10.1021/acs.jctc.0c00704).

## bse-h2-sto3g — BSE@G0W0, H₂ / STO-3G {#bse-h2-sto3g}

One-shot BSE@G0W0: spectral \(G_0W_0\) QP energies (the
[g0w0-h2-sto3g](#g0w0-h2-sto3g) path) replace mean-field orbital energies in
the Casida matrices, and the particle–hole attraction is the **static**
direct-RPA screened interaction built with QP energies and exact 4-centre MO
ERIs (no DF, no RI; PySCF BSE convention):

\[
\begin{aligned}
W &= v + v\,\Pi\,v,\\
\Pi &= 4\,(D^{-1}-4v_{\mathrm{ph}})^{-1},\\
D^{-1}_{ia} &= \varepsilon_i^{\mathrm{QP}}-\varepsilon_a^{\mathrm{QP}}.
\end{aligned}
\]

Singlet working equations (PySCF `gw.bse` / Hillenbrand–Li–Zhu 2025):

\[
\begin{aligned}
A_{ia,jb} &= (\varepsilon_a^{\mathrm{QP}}-\varepsilon_i^{\mathrm{QP}})
            \delta_{ij}\delta_{ab} + 2(ia|jb) - W_{ij,ab}, \\
B_{ia,jb} &= 2(ia|jb) - W_{ib,aj}.
\end{aligned}
\]

Full BSE solves the Casida RPA problem on \((A,B)\) by dense diagonalization
(\(n_{\mathrm{ov}}=1\) here); BSE-TDA diagonalizes \(A\) only (\(B=0\)).
`BSEResult`: `energy_ev` (ascending \(\omega_{0n}\), eV), `tda`, `channel`
(singlet), `gw` (the underlying `G0W0Result`, e.g. `bse.gw.gap_ev`). Full BSE
is the default (`tda=false`):

```cpp
cpu::scf::BSEResult bse =
    cpu::scf::BSE<cpu::scf::RHF>{rhf}.solve(/*n_states=*/1, /*tda=*/false);
// bse.energy_ev[0] — S1 [eV]; bse.gw.gap_ev — G0W0 QP gap [eV]
```

The RHF path excludes DF/RI BSE, dynamic \(W(\omega)\), triplet /
spin-flip BSE. BSE is not TDDFT/TDHF (different response kernels; see
[scf-tddft.md](scf-tddft.md) for those entry points).

### Singlet intensities on water {#bse-intensities}

The first five singlets of water include a dark state. To compare full
BSE with the Tamm–Dancoff approximation, reuse the converged reference.
BSE requires integer Aufbau occupations. Occupied orbitals must precede
all virtual orbitals so screening and dipoles use the same transitions.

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
frame.box = molpy.Box.cube(40.0)
rhf = atv.scf.RHF("STO-3G", max_iter=200)
rhf.set_convergence(1e-11, 1e-9)
rhf.calc_energy(frame)
solver = atv.scf.BSE(rhf)
for tda in (False, True):
    spectrum = solver.solve(n_states=5, tda=tda)
    print(spectrum.energy_ev, spectrum.oscillator_strength)
    print(spectrum.transition_dipole_au)
```

The lowest full BSE excitation is about 12.775 eV with oscillator strength
0.003125. The second is dark by symmetry. Each row of
`transition_dipole_au` contains the Cartesian components in e·Bohr.
An eigenvector can change sign, so align each entire row by one sign
when comparing isolated states. The dimensionless oscillator strength
is independent of this choice.

For unit-normalized singlet amplitudes \(X^T X-Y^T Y=1\), the length-gauge
transition dipole and oscillator strength are

\[
\boldsymbol\mu=\sqrt{2}\sum_{ia}(X+Y)_{ia}\langle i|\mathbf r|a\rangle,
\qquad f=\tfrac23\omega |\boldsymbol\mu|^2,
\]

where \(\omega\) is in Hartree. TDA sets \(Y=0\). In full BSE the solver
factors \(A-B=CC^T\) and diagonalizes \(C^T(A+B)C\). For a unit eigenvector
\(z\) with eigenvalue \(\omega^2\), it recovers \(X+Y=Cz/\sqrt{\omega}\)
and \(X-Y=(A+B)(X+Y)/\omega\). Both response residuals must be below
1e−9 Ha. The solver rejects unstable modes and nonpositive quasiparticle
gaps. Use a converged molecular RHF reference with integer occupations
and rerun RHF after changing its settings. Each solve evaluates spectral
G0W0 with all direct-RPA poles at RHF gaps, then uses the quasiparticle
gaps in both the BSE diagonal and static screening.

### Pins

Reference: PySCF exact-ERI BSE on spectral G0W0 (`GWExact` + dRPA), not the DF-only
stock `pyscf.gw.bse.BSE(gw.GW(...))` path.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| \(\varepsilon_{\mathrm{HOMO}}^{\mathrm{G0W0}}\) | −0.596957673490 Ha | — | same as G0W0 pin |
| \(\varepsilon_{\mathrm{LUMO}}^{\mathrm{G0W0}}\) | +0.689547305573 Ha | — | |
| G0W0 QP gap | 35.007583892680 eV | **1e-4 eV** | |
| **BSE S1** (full, exact ERI) | **25.956271542931 eV** | **1e-4 eV** | |
| BSE-TDA S1 | 26.809052342076 eV | 1e-4 eV | |
| Density-fitted `gw.bse.BSE` S1 | ~25.954 eV | — | ~2 meV DF error |

Full BSE S1 lies below TDA S1, and both lie below the QP gap.

### References

- Hillenbrand, Li & Zhu, *J. Chem. Phys.* **162**, 174117 (2025) (PySCF BSE).
- *J. Comput. Chem.* **38**, 383 (2017) (molecular BSE / static \(W\)).
- PySCF BSE module: `pyscf.gw.bse` (density-fitted).

## Spin-conserving BSE on UHF {#open-shell-bse}

For a doublet ion, a neutral excitation leaves the charge and spin projection
unchanged. The example requests the three lowest excitations of H₆⁺.
The alpha and beta transitions mix through their Coulomb interaction and
contribute to one dielectric. The roots have no singlet label.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.ones(6, dtype=np.uint32))
atoms.insert("mass", np.full(6, 1.008))
atoms.insert("x", np.repeat([0.0, 3.0, 6.0], 2))
atoms.insert("y", np.zeros(6))
atoms.insert("z", np.array([0.0, 1.10, 0.0, 0.74, 0.0, 0.74]))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

mf = atv.scf.UHF("STO-3G", 3, 2, charge=1, max_iter=300)
mf.set_init_guess("minao")
mf.set_convergence(1e-11, residual=1e-11)
mf.calc_energy(frame)
solver = atv.scf.UBSE(mf)
full = solver.solve(3)
print(full.energy_ev)  # about [2.764507, 3.267094, 10.592601]
print(full.qp_energy_ha)  # alpha and beta rows in original orbital order
print(solver.solve(3, tda=True).energy_ev)
```

In C++, `BSE<UHF>{mf}.solve(3)` returns a `UBSEResult`. Keep the reference
alive while using the solver. Each result owns its data. The solver leaves
the ground-state Frame unchanged.

Use converged real UHF with direct Coulomb, no density fitting and integer
Aufbau occupations. Run `mf.calc_energy(frame)` again after changing the
integral settings, even if you switch back to direct integrals. The solver
rejects stale orbitals until UHF has converged again.
Spectral \(G_0W_0\) uses all orbitals, spherical def2-universal-jkfit factors,
direct RPA and a diagonal secant solve starting at each UHF orbital energy.
The self-energy uses a width of \(3\eta\) with \(\eta=0.005\) Ha.
With the concatenated occupied–virtual factors \(F\) and positive
quasiparticle gaps \(\Delta\), static screening uses
\(E=I+2F\operatorname{diag}(1/\Delta)F^T\).
Only equal spins receive the screened attraction.
TDA omits coupling to de-excitations.

Request between one and \(M=\sum_s n_{\mathrm{occ},s} n_{\mathrm{virt},s}\)
roots. The dense response takes quadratic storage and cubic time in \(M\).
Nonpositive gaps, failed quasiparticle solves and unstable response modes
raise errors. Spin flips and frequency-dependent BSE screening are excluded.

## direct-rpa-h2-sto3g — Direct RPA correlation energy, H₂ / STO-3G {#direct-rpa-h2-sto3g}

Direct RPA as a **standalone correlation energy** — not TDHF excitation RPA
(`TDHF<RHF>`), not TDDFT Casida, not RPAX/SOSEX. Singlet spin-adapted Casida
matrices with **Coulomb only** (\(\alpha_{\mathrm{hf}}=0\)):

\[
A_{ia,jb} = (\varepsilon_a - \varepsilon_i)\,\delta_{ij}\delta_{ab}
  + 2\,(ia|jb),\qquad
B_{ia,jb} = 2\,(ia|jb),
\]

and the Furche plasmon formula on the full spectrum (exact; no frequency
quadrature, no density fitting):

\[
E_{\mathrm{c}}^{\mathrm{dRPA}}
  = \tfrac12\Bigl(\sum_s \Omega_s - \mathrm{Tr}\,A\Bigr),
\]

with \(\Omega_s\) the positive eigenvalues of the Hermitian reduction
\((A-B)^{1/2}(A+B)(A-B)^{1/2}\). This equals the imaginary-frequency integral
\(\frac{1}{2\pi}\int_0^\infty\mathrm{d}\omega\,
\mathrm{Tr}[\ln(1-\chi_0 v)+\chi_0 v]\) in the non-DF limit. The same dRPA
poles feed the [g0w0-h2-sto3g](#g0w0-h2-sto3g) screening.

`DirectRPAResult`: `e_corr` (\(E_{\mathrm{c}}^{\mathrm{dRPA}}\)), `e_tot`
(\(E_{\mathrm{RHF}} + E_{\mathrm{c}}\)), `omega_ha` (\(\Omega_s\) ascending),
`tr_A` (\(\mathrm{Tr}\,A\), plasmon-identity diagnostic) — all Hartree. The
poles are diagnostics; excitations are the TDHF/TDDFT entry points. Not
included: DF-RPA or imaginary-axis Legendre quadrature (stock `gw.rpa.RPA`),
RPAX / SOSEX / ACFDT-RPA (no exchange in the kernel).

```cpp
cpu::scf::DirectRPAResult rpa = cpu::scf::DirectRPA<cpu::scf::RHF>{rhf}.run();
// rpa.e_corr, rpa.e_tot [Hartree]; rpa.omega_ha; rpa.tr_A
```

### Direct RPA in Python

Solve H₂ once and reuse its closed-shell RHF orbitals. The response retains
the RHF object. Each call uses its latest solve and leaves the Frame energy
at the RHF value. If a solve fails or does not converge, run RHF successfully
again before requesting the response.

```python
import molpy
import numpy as np
from atomiverse import scf

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([1.008, 1.008]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.74]))  # Å
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

rhf = scf.RHF("STO-3G", tol=1e-12)
rhf.calc_energy(frame)
if not rhf.converged():
    raise RuntimeError("RHF did not converge")
response = scf.DirectRPA(rhf)
result = response.run()
print(result.e_corr, result.e_tot)  # about -0.020633 and -1.137392 Ha
print(result.omega_ha)  # one pole near 1.570852 Ha
```

The read-only result contains all occupied–virtual pairs, so the dense
response matrix grows quadratically in the number of pairs. Reading
`omega_ha` returns an independent list.

See the [standalone CUDA example](../electronic-excitations.md#direct-rpa-correlation-energy)
for the same observable on H₂.

### Pins

PySCF 2.15.1 supplies the singlet spectrum and an independent frequency
integral using exact Coulomb factors for H₂ and water. The record is
[`scf/green-function/REFERENCE.md`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/green-function/REFERENCE.md). The table gives the H₂ values.

| Quantity | Pin | Tol | Notes |
| -------- | --: | --- | ----- |
| dRPA \(\Omega_1\) | **1.570852128278** Ha (42.745063997913 eV) | 1e-6 Ha | same pole as G0W0 screening |
| \(\mathrm{Tr}\,A\) | **1.612118275776** Ha | 1e-6 Ha | |
| **\(E_{\mathrm{c}}^{\mathrm{dRPA}}\)** | **−0.020633073749** Ha | **1e-6 Ha** | |
| \(E_{\mathrm{tot}}^{\mathrm{dRPA}}\) | **−1.137392381145** Ha | 1e-6 Ha | \(E_{\mathrm{RHF}}+E_{\mathrm{c}}\) |
| Density-fitted (`gw.rpa.RPA`, `nw=100`) | −0.020624247051 Ha | — | ~9e-6 Ha DF residual |
| RMP2 (context) | −0.013138073590 Ha | — | \(E_c^{\mathrm{dRPA}} < E_c^{\mathrm{MP2}}\) |

### Water-chain benchmarks

Build `atv_perf` with `-DATV_BUILD_HF=ON -DATV_BUILD_BENCHMARKS=ON`.
Add `-DATV_BUILD_CUDA=ON` for `scf.rpa-cuda`. From the build directory,
choose `--size` in water molecules (1–32, default 4) and a timing variant.
Both cases use Cartesian STO-3G and compute the full singlet spectrum.

- `warm` times RHF and direct RPA together on each call.
- `response` converges RHF once before timing and reuses its orbitals to
  measure direct RPA alone.

```bash
bin/atv_perf run --case scf.rpa-cpu --variant warm --size 10
bin/atv_perf run --case scf.rpa-cpu --variant response --size 10
bin/atv_perf run --case scf.rpa-cuda --variant response --size 10
```

### H₂ timing (PySCF 2.14.0)

| Calculation | \(T_{\mathrm{PySCF}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) |
| ---- | ------------------------: | ----------------------: | ----: |
| exact MO-ERI plasmon dRPA | 0.0217 | 0.0165 | **0.760** |

ATV = RHF + dRPA plasmon; PySCF = RHF + exact MO-ERI plasmon.

### References

- Furche, *J. Chem. Phys.* **114**, 5982 (2001), DOI 10.1063/1.1353585
- Ren et al., *New J. Phys.* **14**, 053020 (2012)

## gf2-h2-sto3g — One-shot GF2 (G0F2), H₂ / STO-3G {#gf2-h2-sto3g}

Use `atv.scf.GF2(rhf).solve()` after a converged closed-shell RHF calculation.
The solver keeps the reference alive and leaves the Frame at the RHF energy.
It uses all orbitals and requires integer occupations with a gap between
the occupied and virtual orbitals. A failed RHF calculation invalidates
the reference until the next successful solve.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
atoms.insert("mass", np.full(2, 1.008))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 0.74]))
frame["atoms"] = atoms

rhf = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
rhf.set_convergence(1e-11, residual=1e-9)
rhf.calc_energy(frame)
gf = atv.scf.GF2(rhf).solve()
print(gf.ip_ev, gf.ea_ev, gf.gap_ev)
print(gf.pole_energy_ha)
```

The read-only `GF2Result` contains the following quantities.

- `mf_energy_ha` and `qp_energy_ha` list RHF and quasiparticle energies in
  spatial MO order. `n_occ` counts occupied spatial orbitals.
- `pole_energy_ha` lists every Dyson eigenvalue in ascending order, including
  satellites and repeated energies.
- `ip_ev` is minus the removal edge. `ea_ev` uses the **addition energy**
  convention, plus the addition edge. Their sum is `gap_ev`.
- `e_corr` is the one-shot Galitskii–Migdal correlation energy in Hartree,
  equal to canonical MP2 up to the auxiliary cutoff. `e_tot` adds it to RHF.
- `electron_count_error` is the target electron count minus the integrated
  removal weight including spin. `converged` is true only when the absolute
  error is below \(10^{-6}\) electrons.

A failed Dyson eigensolve or a missing physical cut raises `RuntimeError`.
A successful solve returns the full spectrum and energies even when
`converged` is false. For example, H₂ above meets the count tolerance.
The asymmetric H₄ test returns all twenty poles with a signed error of
about −3.22 × 10⁻⁶ electrons. A one-shot calculation can miss the target
because it does not iterate the chemical potential or Fock matrix.

### Constructing and selecting poles

For occupied \(i>j\) and virtual \(a\), define \(A_x=(xi|ja)\),
\(B_x=(xj|ia)\) in the canonical MO basis. Two columns of \(V\) at
\(D_k=\varepsilon_i+\varepsilon_j-\varepsilon_a\) factor the spin sum

\[
2AA^T+2BB^T-AB^T-BA^T =
\tfrac32(A-B)(A-B)^T+\tfrac12(A+B)(A+B)^T.
\]

For \(i=j\) use \(A\) once. Exchange occupied and virtual labels to form the
particle sector. Discard columns with squared norm below \(10^{-11}\).
There is no moment compression. Eliminating the auxiliary block from

\[
H=\begin{pmatrix}\mathrm{diag}(\varepsilon)&V\\
 V^T&\mathrm{diag}(D)\end{pmatrix}
\]

gives the second-order self-energy \(V(\omega I-\mathrm{diag}(D))^{-1}V^T\).
One dense diagonalization gives the complete spectrum. For \(o\) occupied
and \(v\) virtual orbitals the dimension is at most
\(d=(o+v)(1+ov)\), with quadratic storage and cubic diagonalization cost.
Each column residual \(\|Hu_q-\omega_q u_q\|_2\) must be at most
\(10^{-9}\) Ha. The correlation energy sums
\(|V_{ik}|^2/(\varepsilon_i-D_k)\) over occupied orbitals and particle auxiliaries.

The cut lies between adjacent poles where twice the cumulative physical
weight \(Z_q=\sum_{p\in\mathrm{MO}} |U_{pq}|^2\) comes closest to the
electron count. Only poles with \(Z_q\ge 10^{-11}\) enter the assignment.
The HOMO and LUMO use the nearest physical poles below and above the cut.
For each other orbital, choose the largest \(|U_{pq}|^2\) on its side,
breaking ties by proximity to its RHF energy and then by lower pole index.

### Reference values

PySCF **2.15.1**, Cartesian STO-3G and the RHF thresholds above, using
`agf2.ragf2_slow.RAGF2` with `nmom=(None, None)`, unit spin factors and
`weight_tol=1e-11`. The comparison uses `build_se` on `init_gf()` and
`se.eig` on the diagonal RHF Fock matrix. The H₂ example gives the values
below. An asymmetric H₄ test also checks the off-diagonal spin factors,
the non-frontier assignments and all twenty poles.

| H₂ quantity | Value | Absolute tolerance |
| --- | ---: | ---: |
| HOMO (Ha) | −0.591623589738 | 1e-7 |
| LUMO (Ha) | +0.684213221821 | 1e-7 |
| IP (eV) | 16.098898012595 | 1e-5 |
| Addition energy (eV) | 18.618390253572 | 1e-5 |
| Gap (eV) | 34.717288266166 | 1e-5 |
| Correlation energy (Ha) | −0.013138073590 | 1e-7 |
| Total energy (Ha) | −1.129897380986 | 1e-7 |

### References

- Backhouse, Holzmann & Booth, *J. Chem. Theory Comput.* **17**, 3414 (2021)
  (PySCF auxiliary GF2).
- Galitskii & Migdal, *Sov. Phys. JETP* **7**, 96 (1958).
