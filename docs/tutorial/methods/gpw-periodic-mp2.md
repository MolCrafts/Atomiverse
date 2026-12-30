# Periodic correlated methods on GPW (MP2, RPA, GW)

Post-SCF correlation and quasiparticle methods on a converged periodic GPW
Kohn–Sham reference: second-order Møller–Plesset perturbation theory (MP2,
SCS-MP2, UMP2), direct random-phase-approximation correlation energies (dRPA,
URPA) and one-shot spectral \(G_0W_0\) quasiparticle energies (GW, UGW). They
share one machinery: occupied–virtual MO repulsion integrals \((ia|jb)\) built
from pair densities on the GPW density grid with the plane-wave **RI-GPW**
identity, on real Γ-point orbitals or on complex Bloch orbitals of a
Monkhorst–Pack mesh, closed-shell (RKS) or unrestricted (UKS).

The public API is the concrete `cpu::gpw::GpwDft` (`cpu/gpw/gpw.h`):
construct it with one `Kind` per element, the density cutoff [Ry] and the XC
functional; call the setters; `build(frame)` and `calc_energy(frame)`; then make one
post-SCF call on the converged orbitals — `mp2()` → `Mp2Result`
(`cpu/gpw/mp2.h`), `direct_rpa()` → `RpaResult` (`cpu/gpw/rpa.h`) or
`g0w0()` → `G0W0Result` (`cpu/gpw/g0w0.h`). The spin branch follows the SCF
(`set_spin` selects UKS) and the k branch follows `set_k_points`.

## MP2 and direct RPA from Python

Use a converged canonical reference with virtual orbitals and fixed
occupations (no smearing). MP2 and direct RPA reject smeared references because
they partition the orbitals into occupied and empty states. If `calc_energy(frame)` fails,
even during frame validation, correct the input and run to convergence again
before requesting correlation. Call `build(frame)` first if the species changed.

This example is a restricted Γ-point hydrogen calculation.
Coordinates and box lengths enter molpy in Å.

```python
import molpy
import numpy as np
import atomiverse as atv

xyz = np.array([[5.45, 5.15, 4.4], [6.55, 5.65, 4.8]])
bohr = 0.52917721092
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12, 11, 10]) * bohr))
atoms = molpy.Block()
atoms.insert("atomic_number", np.ones(len(xyz), dtype=np.uint32))
atoms.insert("mass", np.full(len(xyz), 1.008))
for axis, values in zip("xyz", xyz.T):
    atoms.insert(axis, values * bohr)
frame["atoms"] = atoms
method = atv.gpw.GpwDft([atv.gpw.Kind(1, "DZV-GTH-PADE", "GTH-PBE-q1")], 320, "PBE")
method.set_convergence(1e-11, residual=1e-11)
method.set_eps_default(1e-10)
method.build(frame)
if not method.calc_energy(frame).converged:
    raise RuntimeError("PBE did not converge")
mp2 = method.mp2(os_scale=1.2, ss_scale=1 / 3)
print(mp2.e_corr_os, mp2.e_corr_ss, mp2.e_corr, mp2.e_total)
rpa = method.direct_rpa()
print(rpa.e_scf, rpa.e_corr, rpa.e_total, rpa.omega_ha)
```

`method.mp2(max_virt=None, ri=True, os_scale=1.0, ss_scale=1.0)`
returns a read-only `atv.gpw.GpwMp2Result` snapshot. It survives later MP2
calls, new SCF solves and deletion of the method. All energies are in
Hartree per primitive cell. The Frame keeps the SCF energy.

- `e_corr_os` and `e_corr_ss` are the unscaled opposite-spin and same-spin
  doubles contributions on the converged KS orbitals. With one occupied
  spatial orbital at real Γ in this example, the same-spin term vanishes.
- `e_corr = os_scale * e_corr_os + ss_scale * e_corr_ss`. Both scales
  must be finite. Use the defaults for ordinary MP2 or set either to zero
  to isolate the other channel. The example uses SCS-MP2 factors.
- `e_total = e_scf + e_corr` includes no singles or exchange replacement.
  This is an energy correction only.

For UMP2, call `method.set_spin(n_alpha, n_beta)` before building.
`n_occ` and `n_virt` count orbitals per k point, summed over both spins
for UMP2. A positive `max_virt` keeps at most that many virtual orbitals
per spin at each point. The default keeps the common available space.
Each spin needs virtual orbitals and a direct gap of at least 1e-6 Ha
where occupied levels are present.

The real Γ path reports `n_kpts == 0` and also accepts `ri=False` for
direct Poisson assembly. For a full mesh, set
`method.set_k_points(atv.gpw.MonkhorstPack((3, 1, 1), time_reversal=False))`
before building. Use equal weights and include all points, including
both members of each time-reversed pair. Explicit sampling requires
`ri=True`, even for a single explicit Γ point. The snapshot reports the
actual mesh size and assembly in `n_kpts` and `ri`.

Water with four occupied and 19 virtual orbitals agrees with
CP2K RI-RPA within 1e-6 Ha at 600 Ry. Keep the SCF grid fixed when
refining the correlation grid to avoid changing the reference orbitals.

After changing the cell, rebuild and rerun the SCF before calling
`mp2()` or `direct_rpa()`. Use fixed occupations throughout. A smeared reference
requires a fresh fixed-occupation solve even if smearing is later disabled.

The read-only `GpwRpaResult` snapshot survives later calls. Energies,
the response trace `tr_A` and sorted positive roots `omega_ha` are in
Hartree. The total adds correlation to PBE without exchange replacement.
Here `n_occ` and `n_virt` count spatial orbitals, `n_kpts == 0` denotes
the Γ path, and `ri` identifies the product RI calculation.

## Silicon cases

[periodic-ri-mp2-si](#periodic-ri-mp2-si) (Γ RI-GPW MP2) and
[periodic-scs-mp2-si](#periodic-scs-mp2-si) (Γ SCS-MP2) are compared with
CP2K 2026.1 `MP2_GPW`. The other sections use the same two silicon cells.

Record of the comparison with the reference program: [`regressions/gpw/periodic-mp2/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/periodic-mp2).

## Common setup

### Calling sequence

Every section follows the same shape; only the settings and the post-SCF call
differ. Geometry is a `cpu::Frame` (positions [Å], Z in `kAtom_atomic_number`,
orthorhombic `box`); basis and pseudopotential come from the lookup
constructors `GaussianBasis(Element, name)` / `GthPotential(Element, name)`,
which throw on an unsupported element or name.

```cpp
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gpw.h"   // GpwDft; includes mp2.h, rpa.h, g0w0.h
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "atomiverse/molpy.hpp"

using namespace ATV;
using namespace ATV::cpu::gpw;

const Kind si{molrs::Element::Si,
              GaussianBasis(molrs::Element::Si, "DZVP-MOLOPT-GTH"),
              GthPotential(molrs::Element::Si, "GTH-PBE-q4")};

// Γ cell: sc-Si₂
constexpr double a = 5.43;                    // cubic cell [Å]
cpu::Frame frame(2);
for (int i = 0; i < 2; ++i) {
    frame.span(kAtom_atomic_number)[i] = 14;
    frame.span(kAtom_x)[i] = frame.span(kAtom_y)[i] =
        frame.span(kAtom_z)[i] = i * a / 4.0;
}
frame.box = cpu::Box::cubic(a);
GpwDft m{{si}, /*cutoff_ry=*/30.0, cpu::xc::XCType::PBE};

// Multi-k cell: bct diamond Si₄ (a_t = a/√2, c = a)
const double at = a / std::sqrt(2.0);
const double frac[4][3] = {{0, 0, 0}, {0.5, 0.5, 0.5}, {0.5, 0, 0.25}, {0, 0.5, 0.75}};
cpu::Frame frame4(4);
for (int i = 0; i < 4; ++i) {
    frame4.span(kAtom_atomic_number)[i] = 14;
    frame4.span(kAtom_x)[i] = frac[i][0] * at;
    frame4.span(kAtom_y)[i] = frac[i][1] * at;
    frame4.span(kAtom_z)[i] = frac[i][2] * a;
}
frame4.box = cpu::Box::orthorhombic(at, at, a);
GpwDft mk{{si}, /*cutoff_ry=*/80.0, cpu::xc::XCType::PBE};

// ... settings (per section), then
m.build(frame);
const GpwResult& scf = m.calc_energy(frame);   // SCF [Ha] on the result, eV on kEnergy
const Mp2Result& r = m.mp2();          // or m.direct_rpa() / m.g0w0()
```

Arguments of the three post-SCF calls:

| Argument | Meaning |
| -------- | ------- |
| `max_virt` | virtual-space cap (per spin for UKS); not given, all kept virtuals |
| `ri` | `true` (default): product RI-GPW \((ia|jb)\); `false`: Poisson-per-pair path (Γ only). Isolated (`set_nonperiodic(true)`) cells always use the Poisson path |
| `os_scale`, `ss_scale` | `mp2()` only: Grimme scales applied to `Mp2Result::e_corr` (default 1.0) |

Each call runs at the geometry the last `calc_energy()` converged on and returns an
owned result valid until the next call of the same method. Guards (throw, no
silent fallback): `std::logic_error` before `build()` or a converged `calc_energy()`,
or when UKS β orbitals are missing; `std::invalid_argument` for OT (it
stores no canonical virtuals), a multi-k reference without stored `C_k` /
`C_k_beta`, multi-k with `ri = false`, an empty virtual space after the
cap, or a vanishing (minimum) HOMO–LUMO gap \(< 10^{-6}\) Ha;
`std::runtime_error` from `direct_rpa()` / `g0w0()` when the dRPA reduction is
ill-conditioned. Build with `-DATV_BUILD_GPW=ON`. Correlation energies are reported in **Hartree** on the
result objects (QP gaps, IP and EA in eV); public Frame single-point energies
stay eV on `kEnergy`. Kernels are private (`cpu/gpw/internal/correlation.h`).

| Path | Role |
| ---- | ---- |
| `cpu/gpw/gpw.h` | `GpwDft::{mp2, direct_rpa, g0w0}` and the settings |
| `cpu/gpw/mp2.h`, `rpa.h`, `g0w0.h` | `Mp2Result`, `RpaResult`, `G0W0Result` value types |
| `src/cpu/gpw/correlation.cpp` | orbitals on the grid, checks and results |
| `src/cpu/gpw/internal/correlation.cpp` | pair densities and \((ia|jb)\), doubles sums, plasmon and spectral kernels for Γ and k points, one and two spins |
| `tests/cpu/gpw/internal/test_correlation.cpp` | unit tests on model orbitals: a k mesh equals its supercell, equal spins equal the closed shell, phase invariance, plasmon roots, RI/Poisson agreement |

### Systems

Two cells serve every section.

**Γ cell — artificial sc-Si₂** (MP2, SCS-MP2, UMP2, dRPA, URPA, G0W0, UGW at Γ):

| Item | Setting |
| ---- | ------- |
| Crystal | artificial sc-Si₂ (diamond-fragment motif), charge 0 |
| Cell | cubic \(a = 5.43\) Å, periodic XYZ, Γ only |
| Positions [Å] | Si \((0,0,0)\); Si \((a/4,a/4,a/4)=(1.3575,1.3575,1.3575)\) |
| Basis / PP | DZVP-MOLOPT-GTH / GTH-PBE-q4 (zion 4) → 8 valence e⁻ → \(n_{\mathrm{occ}}=4\) (UKS \(n_\alpha=n_\beta=4\)); \(n_{\mathrm{virt}} = 22\) on this basis |
| XC | PBE (`XCType::PBE`; RPBE in [ugw-uks-rpbe](#ugw-uks-rpbe)) |
| Cutoff | **30 Ry**, single grid (SCF + `WFC_GPW`) |
| SCF | tol \(10^{-6}\) Ha, mix 0.3, DIIS, **level_shift 0.3 Ha**, `max_iter` 200 |

Γ-only sc-Si₂ is a small-gap crystal (unshifted KS gap \(\approx 0.015\) Ha):
without the level shift the SCF oscillates for hundreds of iterations. The
shift is a convergence aid only — canonical eigenvalues enter every MP2 / RPA /
GW denominator **unshifted** — and the gap is far above the \(10^{-6}\) Ha
degeneracy guard. The cell does not converge on the k-path (which rejects a
nonzero `level_shift`), so the multi-k sections use the physical bct cell.

Closed-shell Si₂ is the π² case: the core-Hamiltonian guess has an exactly
degenerate HOMO, so floating-point noise picks the occupied π combination. A
1e-9 Å displacement of atom 2 flips the converged state between two stationary
points, E_SCF ≈ −7.5955445 Ha and ≈ −7.5955020 Ha
(\(\Delta E \approx 4\times10^{-5}\) Ha), the second after more iterations.

**Multi-k cell — diamond Si, bct 4-atom cell** (multi-k MP2, UMP2, dRPA, URPA, G0W0, UGW; same geometry as `gpw-kpoints-si`):

| Item | Setting |
| ---- | ------- |
| Cell | \(a_t = a/\sqrt{2}\), \(c = a\); \(a = 5.43\) Å |
| Positions (frac) | \((0,0,0)\), \((\tfrac12,\tfrac12,\tfrac12)\), \((\tfrac12,0,\tfrac14)\), \((0,\tfrac12,\tfrac34)\) |
| Basis / PP | DZVP-MOLOPT-GTH / GTH-PBE-q4 → 16 valence e⁻ → \(n_{\mathrm{occ}}=8\) (UKS \(n_\alpha=n_\beta=8\)) |
| XC / cutoff | PBE, **80 Ry**, `eps_default` \(10^{-7}\) |
| k | MP **2×1×1**, `time_reversal = false` → \(N_k = 2\), \(w_k = 1/2\) |
| SCF | DIIS depth 6, tol \(10^{-7}\), mix 0.3, `max_iter` 60, **no** level shift |
| Correlation | `ri = true` (required on multi-k), `max_virt = 2` (per spin for UKS), as CP2K `ADDED_MOS 2` |

```cpp
mk.set_max_iter(60);
mk.set_convergence(1e-7);
mk.set_mixing(0.3);
mk.set_eps_default(1e-7);
mk.set_k_points(ATV::electronic::MonkhorstPack{{2, 1, 1}, /*gamma_centered=*/false, /*time_reversal=*/false});  // equal weights
// post-SCF calls: mk.mp2(/*max_virt=*/2); multi-k needs ri = true, the default
```

Sampled points follow the CP2K `SCHEME MONKHORST-PACK` convention
\(\kappa_d = (2r - N_d - 1)/(2N_d)\), \(r = 1,\ldots,N_d\) (even \(N\) is
Γ-avoiding). The multi-k SCF stores complex Bloch coefficients
`GpwResult::C_k` / `C_k_beta` and eigenvalues `eps_k` / `eps_k_beta`. On this
cell the multi-k PBE SCF converges in 7 iterations to
\(E_{\mathrm{SCF}} = -15.5751660198\) Ha (RKS and closed-shell UKS alike) with a
minimum direct KS gap of 1.561055 eV.

### Shared physics

**RI-GPW \((ia|jb)\).** Pair densities \(\rho_{ia}=\psi_i\psi_a\) (complex
Bloch products \(\psi_i^{k_i}[\psi_a^{k_a}]^*\) on multi-k) are collocated on
the SCF density grid. Occupied–virtual pairs are **neutral**
(\(\int \rho_{ia} = S_{ia} = 0\)), so the periodic Coulomb operator with the
G=0 component dropped is divergence-free:

\[
\tilde\rho_{ia}(\mathbf G) = \mathrm{FFT}[\rho_{ia}],
\qquad
B_{ia}(\mathbf G) = \sqrt{\frac{4\pi}{|\mathbf G|^2}}\,\tilde\rho_{ia}(\mathbf G)
\quad (\mathbf G \neq 0),
\qquad
(ia|jb) = \frac{w}{N_g}\sum_{\mathbf G} B_{ia}^*(\mathbf G)\,B_{jb}(\mathbf G)
\]

(equivalently: IFFT \(V_{ia}\) from \(4\pi\tilde\rho_{ia}/|\mathbf G|^2\) and
real-space quadrature \(\sum_g w\, V_{ia}(g)\,\rho_{jb}(g)\); three-index
memory \(\mathcal O(n_{\mathrm{ov}} N_g)\)). This is the Del Ben–Hutter–
VandeVondele layout (CP2K `&WF_CORRELATION` `METHOD MP2_GPW` + `&WFC_GPW`) with
the plane-wave identity in place of a Gaussian cFIT / `RI_AUX` fit: accuracy is
limited by the density-grid cutoff. The pair density of two k points has the
momentum \(q = k_a - k_i\): its periodic part \(e^{-iqr}\rho_{ia}\) is
transformed, the kernel is \(4\pi/|\mathbf q+\mathbf G|^2\), and only
\(\mathbf q + \mathbf G = 0\) is dropped. Orbitals are normalized in one cell,
so an integral over the crystal of the mesh is \((ia|jb)_k / N_k\): the
correlation energy per cell of an \(N_1\times N_2\times N_3\) mesh is that of
Γ in the supercell. Correlation needs all points of a uniform mesh
(`time_reversal = false`). The Γ Poisson path (`ri = false`) solves
\(\hat\nabla^2 V_{ia} = -4\pi\rho_{ia}\) once per pair with the same kernel and
agrees with RI-GPW to \(10^{-10}\) Ha.

**Reference orbitals.** Correlation is evaluated on **KS (PBE) orbitals** —
MP2@KS, dRPA@KS, \(G_0W_0\)@KS, the standard periodic double-hybrid / RPA
ingredient. A true MP2@HF or EXX-based RPA total energy needs periodic exact
exchange, which GPW does not have.

**dRPA kernel** (shared by RPA and the GW screening). Singlet Coulomb-only
Casida (\(\alpha_{\mathrm{hf}} = 0\)):

\[
A_{ia,jb} = (\varepsilon_a-\varepsilon_i)\,\delta_{ij}\delta_{ab} + 2\,(ia|jb),
\qquad
B_{ia,jb} = 2\,(ia|jb),
\]

with positive roots \(\Omega_s\) of the Hermitian reduction
\((A-B)^{1/2}(A+B)(A-B)^{1/2}\) and the Furche plasmon correlation energy

\[
E_c^{\mathrm{dRPA}} = \tfrac12\Bigl(\sum_s \Omega_s - \mathrm{Tr}\,A\Bigr),
\qquad
E_{\mathrm{total}} = E_{\mathrm{SCF}} + E_c \;(\text{dRPA@KS, no EXX replacement}).
\]

UKS (URPA) uses the composite α→α ⊕ β→β space with spins explicit (no
closed-shell factor 2). Multi-k uses one Casida block per momentum transfer
\(q\) on the closed MP mesh (transitions \(i_k\to a_{k+q}\), Coulomb at \(q\),
G=0 dropped only at \(q=0\)) and
\(E_c = N_k^{-1}\sum_q \tfrac12(\sum_s\Omega_{q,s} - \mathrm{Tr}\,A_q)\).

**Spectral \(G_0W_0\)** (shared by the GW and UGW sections). One-shot: \(G\)
and \(W\) from the converged KS solution, no self-consistency. \(W\) is the
dRPA screening above; the diagonal correlation self-energy
\(\mathrm{Re}\,\Sigma_c(\omega)\) is the frequency-exact sum over RPA poles and
transition densities (same form as the molecular [G0W0](scf-green-function.md#g0w0-h2-sto3g) / PySCF
`GWExact`), without broadening. By default, exact-exchange diagonals \(\Sigma_{x,p}\) use
the Coulomb interaction cut off at the boundary of the crystal of the mesh
(\(N_1\times N_2\times N_3\) cells, Martyna–Tuckerman kernel), so
\(q+G=0\) is finite and the sum converges fast with the mesh. They sum the
occupied orbitals of all \(k\) points, which needs a mesh along the axes of the
cell. \(v_{\mathrm{xc},p}\) is the SCF functional's local
potential on the (BZ-weighted) density. Each MO is solved to
\(10^{-8}\) Ha, **not** in the linearized \(Z\)-factor form:

\[
\omega = \varepsilon_p + \mathrm{Re}\,\Sigma_{c,p}(\omega) + \Sigma_{x,p} - v_{\mathrm{xc},p}.
\]

The equation has one root between each two neighbouring poles of
\(\Sigma_c\). Their pole strengths \(Z = 1/(1-\Sigma_c'(\omega))\) add up to one;
the root with the largest is the quasiparticle and is the one reported. High
virtual orbitals can have no dominant root: their strength is spread over many
satellites.

A finite KS HOMO–LUMO gap (\(\ge 10^{-6}\) Ha) keeps \((A-B)\) non-singular.
Multi-k uses finite-\(q\) inter-\(k\) \(W\); UKS uses same-spin
\(G_\sigma W\), per-spin \(\Sigma_x^\sigma\) and spin-resolved
\(v_{\mathrm{xc}}^\sigma\), and reports the α channel. MT exchange together
with a tiny virtual space can place absolute QP levels above zero, so compare
the **gap**, not the absolute HOMO/LUMO positions.

| `G0W0Result` field | Meaning | Unit |
| ------------------ | ------- | ---- |
| `k_frac` / `k_indices` / `direct_k` | reciprocal coordinates, SCF row indices and direct-gap row | fractional / indices |
| `qp_energy_k_ha` / `mf_energy_k_ha` | all QP / KS energies | Ha |
| `sigma_x_k_ha` / `vxc_k_ha` | all exchange / local XC diagonals | Ha |
| `indirect_gap_ev` | signed gap across the mesh | eV |
| `vbm_k`, `vbm_band`, `cbm_k`, `cbm_band` | occupied maximum and empty minimum | indices |
| `qp_energy_ha` / `mf_energy_ha` | QP / KS orbital energies (every MO of the reported spectrum; report \(k\) = that of the minimum direct QP gap) | Ha |
| `sigma_x_ha` / `vxc_ha` | \(\Sigma_{x,p}\) / \(v_{\mathrm{xc},p}\) | Ha |
| `gap_ev` / `mf_gap_ev` | (minimum direct) QP / KS HOMO→LUMO gap | eV |
| `ip_ev` / `ea_ev` | \(-\varepsilon_{\mathrm{HOMO}}^{\mathrm{QP}}\) / \(\varepsilon_{\mathrm{LUMO}}^{\mathrm{QP}}\) | eV |
| `n_occ` / `n_virt` / `n_kpts` / `ri` / `converged` | counts (UKS: \(n_\alpha\) and \(n_{\mathrm{virt}}^\alpha+n_{\mathrm{virt}}^\beta\)); mesh size (0 at real Γ); RI path; all QP equations solved | — |

`RpaResult` carries `e_corr`, `e_scf`, `e_total`, `tr_A` [Ha], `n_occ`,
`n_virt` (spin-orbital totals for URPA), `ri`, `n_kpts` and `omega_ha` (all
roots, ascending; multi-k roots of all \(q\) blocks concatenated). `Mp2Result`
carries `e_corr`, unscaled `e_corr_os` / `e_corr_ss`, `e_scf`, `e_total`,
`n_occ`, `n_virt`, `ri`, `n_kpts`.

### Reading a k-resolved quasiparticle spectrum

Use a converged, fixed-occupation, canonical reference with a positive
occupied-to-empty gap across the mesh. Supply every point of a uniform
axis-aligned mesh with equal weights and leave `ri=True`. The default
`G0W0Exchange.crystal` truncates exchange as above.
`G0W0Exchange.periodic` drops \(q+G=0\) in exchange as in screening, with
no finite-size correction. It requires a periodic cell. The choice matters
at finite mesh size.

This two-hydrogen example uses one normalized Gaussian per atom. The Frame
takes lengths in Å. The resulting indirect gap is about 26.69 eV and the
minimum direct gap about 27.05 eV for this small basis.

```python
import atomiverse as atv
import molpy
import numpy as np

bohr = 1 / 1.8897261245650618
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(6 * bohr)
atoms = molpy.Block()
atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
atoms.insert("mass", np.full(2, 1.008))
for axis, pos in zip("xyz", ([2.3, 3.7], [3, 3], [3, 3]), strict=True):
    atoms.insert(axis, np.array(pos) * bohr)
frame["atoms"] = atoms
shell = atv.gpw.GaussianBasisSet(1, 0, [1], [0.32], [[1.0]])
kind = atv.gpw.Kind(1, atv.gpw.GaussianBasis(1, "H-s", [shell]), "GTH-PBE-q1")
method = atv.gpw.GpwDft([kind], 550, "PBE")
method.set_eps_default(1e-11)
method.set_convergence(1e-11, 1e-10)
method.set_max_iter(200)
points = [(0, 0, 0), (0, 1 / 3, 0), (0, -1 / 3, 0)]
method.set_k_points(atv.gpw.KPointList(points, [1, 1, 1]))
method.build(frame)
assert method.calc_energy(frame).converged
gw = method.g0w0(exchange=atv.gpw.G0W0Exchange.periodic)
assert gw.converged
shifts_ev = (np.array(gw.qp_energy_k_ha) - gw.mf_energy_k_ha) * 27.211386245988
print(gw.k_frac, shifts_ev)
print(gw.indirect_gap_ev, gw.gap_ev)
print(gw.vbm_k, gw.vbm_band, gw.cbm_k, gw.cbm_band)
```

Python returns an independent snapshot. Read each table as
`[k][band]` in zero-based SCF order, even when corrections reorder bands.
`max_virt` limits screening per spin. Every band up to the common orbital
rank across k points is reported, for α only in UKS. Real Γ has one row at
the origin and retains `n_kpts == 0`. Match fractional coordinates modulo
reciprocal lattice integers one-to-one. Compare shifts of the same KS
orbital within each occupation sector, using overlaps near crossings and
matching whole subspaces at degeneracies.

`direct_k` minimizes the separation of the KS HOMO and LUMO after correction.
The one-dimensional arrays, IP and EA use that row. The signed indirect gap
subtracts the highest occupied QP energy anywhere from the lowest empty one
anywhere, scanning all bands in their original sectors. Exact ties retain
the first row and then the first band. In the example the two nonzero k
points are equivalent valence maxima and Γ is the conduction minimum.

### Reference values

- **CP2K 2026.1** (`cp2k.psmp`, 1 MPI rank × OMP=4), which ctest does not run.
  Inputs: [`periodic-ri-mp2-si.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/periodic-ri-mp2-si.inp),
  [`periodic-scs-mp2-si.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/periodic-scs-mp2-si.inp).
- CP2K `MP2_GPW` assembles \((ia|jb)\) the RI-GPW way, so the two MP2 sections
  compare absolute \(E_{\mathrm{corr}}\) at \(10^{-3}\) Ha.
  \(r = T_{\mathrm{ATV}}/T_{\mathrm{CP2K}}\) uses the same core count.
- The RPA, GW, UMP2 and k-point silicon values are Atomiverse results without a
  CP2K value.
- **Unit tests** on model orbitals: two k points ≡ Γ of the doubled
  cell for MP2 and dRPA (\(10^{-8}\) relative) and for \(G_0W_0\) levels
  (\(10^{-6}\) Ha); two equal spins ≡ closed shell; stored (RI) ≡ direct
  (Poisson) assembly; one pair ≡ the plasmon formula; quasiparticle levels do
  not depend on orbital phases; guards throw.

### Shared limitations

- **@KS references only** — no periodic exact exchange, so no MP2@HF and no
  EXX-based RPA totals.
- **Energy / QP levels only** — no analytic forces or stress for MP2, RPA or GW.
- **Plane-wave RI identity**, not Gaussian cFIT / `RI_AUX` tables.
- **No OT reference** — canonical virtuals need diagonalization.
- **Small test cells**, not materials numbers: sc-Si₂ at 30 Ry and bct Si₄ at
  80 Ry with `max_virt = 2`; production work needs diamond Si₈, higher
  cutoffs, denser meshes and the full virtual space.
- GW: spectral one-shot only — no analytic-continuation or
  frequency-integrated GW, no evGW / qsGW / scGW, no BSE.
- RPA: correlation energies only — not TDHF/TDDFT excitation drivers, not
  RPAX / SOSEX / ACFDT.

### References

- M. Del Ben, J. Hutter, J. VandeVondele, *J. Chem. Theory Comput.* **8**, 4177
  (2012) — RI-GPW MP2 / CP2K `MP2_GPW` (shared \((ia|jb)\) layout).
- C. Møller, M. S. Plesset, *Phys. Rev.* **46**, 618 (1934) — MP2.
- F. Furche, *J. Chem. Phys.* **114**, 5982 (2001), DOI 10.1063/1.1353585 —
  dRPA plasmon formula / Casida reduction.
- X. Ren et al., *New J. Phys.* **14**, 053020 (2012) — RPA in condensed matter.
- M. S. Hybertsen, S. G. Louie, *Phys. Rev. B* **34**, 5390 (1986), DOI
  10.1103/PhysRevB.34.5390 — \(G_0W_0\).
- J. Wilhelm, M. Del Ben, J. Hutter, *J. Chem. Theory Comput.* **12**, 3623
  (2016) — CP2K RI-GW family (frequency-integrated).
- G. Lippert, J. Hutter, M. Parrinello, *Mol. Phys.* **92**, 477 (1997);
  *Theor. Chem. Acc.* **103**, 124 (1999) — GPW / Quickstep.
- J. P. Perdew, K. Burke, M. Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996)
  — PBE.
- S. Goedecker, M. Teter, J. Hutter, *Phys. Rev. B* **54**, 1703 (1996) — GTH.
- M. Krack, *Theor. Chem. Acc.* **114**, 145 (2005) — GTH tables.
- J. VandeVondele, J. Hutter, *J. Chem. Phys.* **127**, 114105 (2007) — MOLOPT.
- Narrative: [GPW chapter](../ch09-gpw.md); molecular correlation
  [chapter](../ch07-correlation.md); molecular examples
  [g0w0-h2-sto3g](scf-green-function.md#g0w0-h2-sto3g),
  [direct-rpa-h2-sto3g](scf-green-function.md#direct-rpa-h2-sto3g),
  [ump2-o2-sto3g](scf-mp2.md#ump2-o2-sto3g); roadmap
  [`docs/roadmap/dft.md`](../../roadmap/dft.md).

## periodic-ri-mp2-si — Γ-point RI-GPW MP2 — sc-Si₂ (PBE reference) {#periodic-ri-mp2-si}

Closed-shell MP2 on the converged Γ-point GPW PBE SCF of the sc-Si₂ cell, with
\((ia|jb)\) from the product RI-GPW path. The code also runs the Poisson
path (`ri = false`, [periodic-mp2-si](#periodic-mp2-si)) on the same
orbitals: same Coulomb operator, product intermediate layout, identical to
\(10^{-10}\) Ha. The correlation energy is compared with CP2K 2026.1
`MP2_GPW`.

### Method

Canonical closed-shell doubles sum with OS/SS decomposition (same convention
as molecular `cpu::scf::MP2Result`):

\[
E^{(2)} = -\sum_{ijab}
  \frac{(ia|jb)\,[\,2(ia|jb) - (ib|ja)\,]}
       {\varepsilon_a + \varepsilon_b - \varepsilon_i - \varepsilon_j}
  = E_{\mathrm{OS}} + E_{\mathrm{SS}}.
\]

Settings: Γ cell, `max_iter` 200, all kept virtuals (no `max_virt`),
OS/SS scales 1.0.

```cpp
m.set_max_iter(200);  // degenerate guess (see Systems)
m.set_convergence(1e-6);
m.set_mixing(0.3);
m.set_level_shift(0.3);  // convergence aid; eps unshifted in MP2
m.build(frame);
const GpwResult& scf = m.calc_energy(frame);

const Mp2Result r_ri = m.mp2();   // all kept virtuals; r_ri.ri == true
const Mp2Result r_can = m.mp2(/*max_virt=*/{}, /*ri=*/false);  // Poisson path, same orbitals; r_can.ri == false
// r_ri.e_corr (< 0) [Ha]; e_corr_os + e_corr_ss == e_corr; e_total == e_scf + e_corr
```

### Validation

CP2K input: same geometry, basis, PP, PBE, 30 Ry (`MGRID` + `WFC_GPW`),
`EPS_SCF 1e-6`, `LEVEL_SHIFT 0.3`, direct \(P\)-mixing \(\alpha=0.3\),
`ADDED_MOS 22`, `METHOD MP2_GPW`.

| Quantity | Atomiverse | CP2K 2026.1 | Tol |
| -------- | ---------: | ----------: | --- |
| \(E_{\mathrm{corr}}\) (RI-GPW) | **−0.2764036784 Ha** | **−0.276087740659 Ha** | **\(1\times 10^{-3}\) Ha** |
| \(E_{\mathrm{corr}}\) OS (CP2K SO) | −0.2378754516 Ha | −0.237578621868 Ha | — |
| \(E_{\mathrm{corr}}\) SS | −0.0385282268 Ha | −0.038509118792 Ha | — |
| \(E_{\mathrm{SCF}}\) (PBE) | −7.5955445131 Ha | −7.595338517019 Ha | — |
| \(E_{\mathrm{total}}\) | −7.8719481915 Ha | −7.871426257678 Ha | — |
| \(E_{\mathrm{corr}}\) (Poisson path) | −0.2764036784 Ha | — | \(1\times 10^{-10}\) Ha from RI |

### Performance

| Item | Value |
| ---- | ----- |
| \(T_{\mathrm{CP2K}}\) (full QS ENERGY, SCF ~3.5 min + `MP2_GPW` ~369 s) | **576.7 s** |
| \(T_{\mathrm{ATV}}\) (SCF + RI MP2 + Poisson cross-check, OMP=4) | **~16–30 s** |
| \(r = T_{\mathrm{ATV}}/T_{\mathrm{CP2K}}\) | **~0.03–0.05** |

The Atomiverse wall includes the second MP2 on the Poisson path.

### Limitations

Γ only for this section (multi-k: [periodic-mp2-kpoints](#periodic-mp2-kpoints));
closed-shell (UKS: [periodic-ump2-si](#periodic-ump2-si)).

## periodic-scs-mp2-si — Γ-point RI-GPW SCS-MP2 — sc-Si₂ (PBE reference) {#periodic-scs-mp2-si}

Spin-component-scaled MP2 on the same orbitals and RI-GPW path as
[periodic-ri-mp2-si](#periodic-ri-mp2-si), with Grimme's scales
(*J. Chem. Phys.* **118**, 9095 (2003)):

\[
E_{\mathrm{corr}}^{\mathrm{SCS}} = c_{\mathrm{OS}}\,E_{\mathrm{OS}} + c_{\mathrm{SS}}\,E_{\mathrm{SS}},
\qquad c_{\mathrm{OS}} = 1.2,\; c_{\mathrm{SS}} = 1/3.
\]

```cpp
const Mp2Result& r = m.mp2(/*max_virt=*/{}, /*ri=*/true, /*os_scale=*/1.2, /*ss_scale=*/1.0 / 3.0);
// r.e_corr_os / r.e_corr_ss stay unscaled; r.e_corr = 1.2 * OS + (1/3) * SS
```

CP2K keywords: `SCALE_S 1.2` (singlet / OS), `SCALE_T 1/3` (triplet /
SS) under `&WF_CORRELATION`; SCF `EPS_SCF 1e-4`, Broyden α = 0.2,
`LEVEL_SHIFT 0.5`, `ADDED_MOS 22` (the small-gap residual plateaus at
~2–4e-5 under diagonalization; energy stable to ~1e-5 Ha versus tighter
attempts).

| Quantity | Atomiverse | CP2K 2026.1 |
| -------- | ---------: | ----------: |
| \(E_{\mathrm{corr}}^{\mathrm{SCS}}\) [Ha] | **−0.2982932842** | **−0.297941206394** |
| \(E_{\mathrm{OS}}\), unscaled [Ha] | −0.2378754516 | −0.23758796717559 |
| \(E_{\mathrm{SS}}\), unscaled [Ha] | −0.0385282268 | −0.03850693735043 |
| \(E_{\mathrm{SCF}}\) [Ha] | −7.5955445131 | −7.596029572060 |

Wall: CP2K 17.81 s, Atomiverse SCF + SCS-MP2 7.55 s (SCF 7.34 + SCS 0.22, 8
threads) → \(r = 0.424\).

## periodic-mp2-si — Γ-point GPW MP2, Poisson path — sc-Si₂ (PBE reference) {#periodic-mp2-si}

The canonical (non-RI) Γ MP2 path, selected with `ri = false` (CP2K
`METHOD DIRECT_CANONICAL` class): collocate \(\rho_{ia}\) on the density grid,
solve the periodic FFT Poisson equation once per pair, and contract with
\(\rho_{jb}\) by grid quadrature,

\[
(ia|jb) = \sum_g w\, V_{ia}(\mathbf r_g)\, \rho_{jb}(\mathbf r_g),
\qquad
\hat\nabla^2 V_{ia} = -4\pi \rho_{ia},
\]

on real lattice-summed AOs \(\chi_\mu(\mathbf r) = \sum_{\mathbf T}
\varphi_\mu(\mathbf r - \mathbf T)\). Exact within the grid resolution for a
tiny cell; cost \(n_{\mathrm{occ}} n_{\mathrm{virt}}\) Poisson solves +
\(\mathcal O(n_{\mathrm{ov}}^2 N_g)\) quadratures. The same doubles sum as
[periodic-ri-mp2-si](#periodic-ri-mp2-si).

```cpp
m.set_level_shift(0.3);
m.build(frame);
m.calc_energy(frame);
const Mp2Result& r = m.mp2(/*max_virt=*/{}, /*ri=*/false);  // Poisson per pair
```

On the Γ cell \(E_{\mathrm{corr}}\) = −0.2764036784 Ha with all 22 virtual orbitals and
−0.1668178392 Ha with `max_virt = 8`.

## periodic-mp2-kpoints — Multi-k RI-GPW MP2 — bct Si₄, MP 2×1×1 {#periodic-mp2-kpoints}

Momentum-conserving closed-shell MP2 on complex Bloch MOs of the multi-k PBE
SCF (CP2K `MP2_GPW` + `&KPOINTS`). Equal-weight sum over the sampled mesh:

\[
E^{(2)} = \frac{1}{N_k}\sum_{k_i k_j k_a}\sum_{ijab}
  \frac{(ia|jb)_{k}\,\bigl[2(ia|jb)_{k}-(ib|ja)_{k}\bigr]}
       {\varepsilon_a^{k_a}+\varepsilon_b^{k_b}-\varepsilon_i^{k_i}-\varepsilon_j^{k_j}}
  = E_{\mathrm{OS}}+E_{\mathrm{SS}},
\]

with \((ia|jb)_k\) the integral over the crystal (one cell and \(1/N_k\)) and
\(k_b\) fixed by crystal-momentum conservation from \((k_i,k_j,k_a)\).
Multi-k requires `ri = true` (no multi-k Poisson path). A vanishing
minimum HOMO–LUMO gap on the mesh throws.

```cpp
mk.build(frame4);
mk.calc_energy(frame4);               // stores C_k / eps_k / k_frac / weights
const Mp2Result& r = mk.mp2(/*max_virt=*/2);   // r.ri && r.n_kpts == 2
```

| Quantity | Atomiverse (OMP=4) |
| -------- | -----------------: |
| \(n_{\mathrm{kpts}}\); \(n_{\mathrm{occ}}\) / \(n_{\mathrm{virt}}\) | 2; 8 / 2 |
| \(E_{\mathrm{SCF}}\) | −15.5751660198 Ha (7 iterations) |
| \(E_{\mathrm{corr}}\) | **−0.0177900575 Ha** |
| \(E_{\mathrm{corr}}^{\mathrm{OS}}\) / \(E_{\mathrm{corr}}^{\mathrm{SS}}\) | −0.0169817407 / −0.0008083169 Ha |
| \(E_{\mathrm{total}}\) | −15.5929560773 Ha |
| Wall (SCF + MP2) | **3.6 s** |

Open shells: [periodic-ump2-kpoints](#periodic-ump2-kpoints).

## periodic-ump2-si — Γ-point GPW UMP2 — sc-Si₂ (UKS PBE reference) {#periodic-ump2-si}

Unrestricted MP2 on a Γ UKS PBE reference with equal-spin occupations
\(n_\alpha = n_\beta = 4\) on the sc-Si₂ cell. This checks an identity: when \(C^\alpha\approx C^\beta\),
**UMP2 ≡ RMP2**. With \(v_{ia,jb}^{\sigma\sigma'}=(i_\sigma a_\sigma|j_{\sigma'} b_{\sigma'})\)
(molecular / PySCF UMP2 convention):

\[
E_{\mathrm{SS}}^\sigma
  =\frac14\sum_{ijab}
   \frac{\big[v_{ia,jb}^{\sigma\sigma}-v_{ib,ja}^{\sigma\sigma}\big]^2}
        {\varepsilon_a^\sigma+\varepsilon_b^\sigma-\varepsilon_i^\sigma-\varepsilon_j^\sigma},
\qquad
E_{\mathrm{OS}}
  =\sum_{ijab}
   \frac{\big(v_{ia,jb}^{\alpha\beta}\big)^2}
        {\varepsilon_a^\alpha+\varepsilon_b^\beta-\varepsilon_i^\alpha-\varepsilon_j^\beta},
\]

\[
E_{\mathrm{corr}} = c_{\mathrm{OS}}\,E_{\mathrm{OS}} + c_{\mathrm{SS}}\,(E_{\mathrm{SS}}^\alpha+E_{\mathrm{SS}}^\beta),
\qquad E_{\mathrm{tot}} = E_{\mathrm{SCF}} + E_{\mathrm{corr}}.
\]

`e_corr_os` / `e_corr_ss` are unscaled; `n_occ` / `n_virt` are spin-orbital
totals \(n_\alpha+n_\beta\) and \(n_{v\alpha}+n_{v\beta}\); `max_virt`
caps each spin. Three tensors are built (αα, ββ, αβ).

```cpp
m.set_spin(4, 4);  // UKS, equal-spin closed shell
m.set_level_shift(0.3);
m.build(frame);
m.calc_energy(frame);
const Mp2Result& r = m.mp2();  // r.n_occ == 8; r.ri == true; r.n_kpts == 0
```

| Quantity | Value [Ha] |
| -------- | ---------: |
| \(E_{\mathrm{corr}}\) (UMP2@UKS) | **−0.2764033349** |
| \(E_{\mathrm{corr}}\) (closed-shell Γ MP2, [periodic-mp2-si](#periodic-mp2-si)) | **−0.2764036784** |

## periodic-ump2-kpoints — Multi-k GPW UMP2 — bct Si₄, MP 2×1×1 {#periodic-ump2-kpoints}

Momentum-conserving UMP2 on complex Bloch MOs of the multi-k UKS PBE SCF
(\(n_\alpha = n_\beta = 8\), multiplicity 1; CP2K `MP2_GPW` +
`&KPOINTS` + `UKS`):

\[
E^{(2)} = N_k^{-1}\sum_{k_i k_j k_a}\sum_{ijab}\frac{\cdots}{\Delta_{ij}^{ab}(k)},
\qquad k_b \equiv k_i + k_j - k_a
\]

(fractional wrap into the sampled set), with complex-modulus spin channels

\[
E_{\mathrm{SS}}^\sigma = \tfrac14\sum_{ijab}\frac{\lvert v_{iajb}^\sigma - v_{ibja}^\sigma\rvert^2}{\Delta},
\qquad
E_{\mathrm{OS}} = \sum_{ijab}\frac{\lvert v_{i_\alpha a_\alpha j_\beta b_\beta}\rvert^2}{\Delta}
\]

(no exchange in OS). With \(C^\alpha \equiv C^\beta\) the channels recover
multi-k RMP2. `max_virt = 2` per spin →
reported `n_virt = 4`.

```cpp
mk.set_spin(8, 8);  // other settings: multi-k cell
mk.build(frame4);
mk.calc_energy(frame4);               // C_k + C_k_beta
const Mp2Result& r = mk.mp2(/*max_virt=*/2);   // r.n_kpts == 2; r.ri
```

| Quantity | Atomiverse (OMP=4) [Ha] | Notes |
| -------- | ----------------------: | ----- |
| \(E_{\mathrm{SCF}}\) (2k UKS PBE) | −15.5751660198 | as RKS multi-k |
| \(E_{\mathrm{corr}}\) | **−0.0177900575** | as [periodic-mp2-kpoints](#periodic-mp2-kpoints) |
| \(E_{\mathrm{corr}}^{\mathrm{OS}}\) / \(E_{\mathrm{corr}}^{\mathrm{SS}}\) | −0.0169817407 / −0.0008083169 | |
| \(E_{\mathrm{total}}\) | −15.5929560773 | |
| Counts | `n_occ = 16`, `n_virt = 4`, `n_kpts = 2` | |
| Wall (SCF + UMP2) | **~3.7 s** | |

## periodic-rpa-si — Γ-point GPW direct RPA — sc-Si₂ (dRPA@PBE) {#periodic-rpa-si}

dRPA correlation energy on the closed-shell Γ PBE reference of the sc-Si₂
cell: the shared Coulomb-only Casida kernel on the \((ia|jb)\) tensor of
[periodic-ri-mp2-si](#periodic-ri-mp2-si), reduced with the Furche plasmon
formula, as the molecular
[direct-rpa-h2-sto3g](scf-green-function.md#direct-rpa-h2-sto3g). The plasmon
energy is exact on the discrete spectrum and equals (non-DF limit) the
imaginary-frequency integral
\(\frac{1}{2\pi}\int_0^\infty\mathrm{d}\omega\,\mathrm{Tr}[\ln(1-\chi_0 v)+\chi_0 v]\).
Full spectrum \(n_{\mathrm{states}} = n_{\mathrm{occ}}\cdot n_{\mathrm{virt}}
= 4 × 22 = 88\).

```cpp
m.set_level_shift(0.3);
m.build(frame);
m.calc_energy(frame);
const RpaResult& r = m.direct_rpa();   // r.e_corr, r.e_total, r.tr_A, r.omega_ha, r.ri
```

| Quantity | Atomiverse |
| -------- | ---------: |
| \(E_{\mathrm{SCF}}\) (PBE, Γ) | **−7.5955445131 Ha** |
| **\(E_c^{\mathrm{dRPA}}\)** | **−0.2658539870 Ha** |
| \(E_c^{\mathrm{dRPA}}\) (`ri = false`) | −0.2658539870 Ha |
| \(E_{\mathrm{total}}\) | −7.8613985002 Ha |
| Tr \(A\) | 70.122803 Ha |
| \(n_{\mathrm{occ}}/n_{\mathrm{virt}}\) | 4 / 22 (\(n_{\mathrm{ov}}=88\)) |
| \(\Omega_{\min}/\Omega_{\max}\) | 0.029896 / 3.347032 Ha |

## periodic-rpa-finite-q — Finite-\(q\) inter-\(k\) RI-GPW dRPA — bct Si₄, MP 2×1×1 {#periodic-rpa-finite-q}

The multi-k dRPA path of `GpwDft::direct_rpa`: for every transfer \(q\) on the
same closed MP mesh as \(k\), the Coulomb-only Casida spectrum of transitions
\(i_{\mathbf k}\to a_{\mathbf{k}+\mathbf q}\) with RI-GPW Coulomb at \(q\),
Furche-reduced and BZ-averaged (shared kernel, Common setup). At \(N_k = 1\)
it collapses to the real Γ plasmon formula of
[periodic-rpa-si](#periodic-rpa-si). Spectrum size

\[
n_\Omega = N_q\,N_k\,n_{\mathrm{occ}}\,n_{\mathrm{virt}} = N_k^2\,n_{\mathrm{ov}},
\]

64 on this cell; `tr_A` is \(\sum_q w_q\,\mathrm{Tr}\,A_q\).

```cpp
mk.build(frame4);
mk.calc_energy(frame4);
const RpaResult& r = mk.direct_rpa(/*max_virt=*/2);   // r.e_corr, r.omega_ha, r.tr_A, r.n_kpts, r.ri
```

| Quantity | Atomiverse |
| -------- | ---------: |
| \(E_{\mathrm{SCF}}\) (2k PBE, 80 Ry) | −15.5751660198 Ha |
| \(E_c\) (\(n_{\mathrm{virt}}=2\)) | **−0.0254642887 Ha** |
| \(n_\Omega\) | **64** (\(=2\cdot2\cdot8\cdot2\)) |
| Wall (SCF + RPA, OMP=4) | ~3 s |

## periodic-urpa-si — Γ-point unrestricted direct RPA (URPA@UKS) — sc-Si₂ {#periodic-urpa-si}

Spin-conserving dRPA on a Γ UKS PBE reference with closed-shell occupations
\(n_\alpha = n_\beta = 4\) (multiplicity 1). Same-spin OV tensors
\(V^{\alpha\alpha}\), \(V^{\beta\beta}\) and cross-spin \(V^{\alpha\beta}\) are
blocks of the Casida matrices, which span the composite α→α ⊕ β→β space with
spins explicit. When \(C^\alpha \approx C^\beta\), **URPA ≡ RKS
dRPA** ([periodic-rpa-si](#periodic-rpa-si)). \(\mathrm{Tr}\,A\) is ≈ 2 × the RKS value when
α=β; `omega_ha` has length \(n_{\mathrm{ov}}^\alpha+n_{\mathrm{ov}}^\beta\).

```cpp
m.set_spin(4, 4);  // UKS closed-shell occupations
m.set_level_shift(0.3);
m.build(frame);
m.calc_energy(frame);
const RpaResult& r = m.direct_rpa();   // r.omega_ha composite α⊕β; r.ri == true
```

| Quantity | Atomiverse |
| -------- | ---------: |
| \(E_c\) (URPA) | **−0.2658538363 Ha** |
| \(E_c\) (RKS dRPA, [periodic-rpa-si](#periodic-rpa-si)) | **−0.2658539870 Ha** |
| \(E_{\mathrm{SCF}}\) (UKS-PBE) | **−7.5955445094 Ha** |
| \(\mathrm{Tr}\,A\) (composite) | 136.534219 Ha |
| \(n_{\mathrm{occ}}\) / \(n_{\mathrm{virt}}\) / \(n_\Omega\) | 8 / 44 / 176 |

Wall (8 OpenMP threads): SCF ≈ 14 s + RI-URPA ≈ 0.7 s.

## periodic-urpa-kpoints — Multi-k unrestricted direct RPA (URPA@UKS) — bct Si₄ {#periodic-urpa-kpoints}

Finite-\(q\) inter-\(k\) spin-conserving dRPA on the multi-k UKS reference
(\(n_\alpha = n_\beta = 8\)): for each transfer \(q\), transitions
\(i_k^\sigma \to a_{k+q}^\sigma\) over the composite α block then β block,
Coulomb at \(q\) via RI-GPW, Furche-averaged over \(q\). With
\(n_{\mathrm{ov}}^\alpha = n_{\mathrm{ov}}^\beta = 8\cdot 2 = 16\) (composite
32) and roots concatenated over all ordered \((k,q)\) pairs,
\(n_\Omega = N_k^2 \cdot 32 = 128\). When \(C^\alpha \approx C^\beta\) the
result matches multi-k RKS dRPA ([periodic-rpa-finite-q](#periodic-rpa-finite-q)).

```cpp
mk.set_spin(8, 8);  // other settings: multi-k cell
mk.build(frame4);
mk.calc_energy(frame4);
const RpaResult& r = mk.direct_rpa(/*max_virt=*/2);   // multi-k URPA
```

| Quantity | Atomiverse (OMP=8) |
| -------- | -----------------: |
| \(E_{\mathrm{SCF}}\) (2k UKS-PBE) | −15.5751660198 Ha |
| **\(E_c\)** (2k URPA, n_virt=2/spin) | **−0.0254642887 Ha** |
| Tr \(A\) (composite BZ average) | 17.053934 Ha |
| \(n_{\mathrm{occ}}\) / \(n_{\mathrm{virt}}\) / \(n_\Omega\) | 16 / 4 / 128 |
| Wall (SCF + URPA) | ~2.7 s |

## periodic-gw-si — Γ-point spectral G0W0 — sc-Si₂ (PBE reference) {#periodic-gw-si}

Closed-shell spectral \(G_0W_0\)@PBE at Γ on the sc-Si₂ cell: dRPA screening
on the RI-GPW \((ia|jb)\) of [periodic-rpa-si](#periodic-rpa-si), spectral
\(\Sigma_c\), MT \(\Sigma_x\), QP equation (Common setup). QP levels
for every MO; primary observable the HOMO–LUMO QP gap.

```cpp
m.set_level_shift(0.3);
m.build(frame);
m.calc_energy(frame);
const G0W0Result& gw = m.g0w0();   // gw.gap_ev [eV], gw.qp_energy_ha [Ha], gw.converged, gw.ri
```

| Quantity | Atomiverse | Notes |
| -------- | ---------: | ----- |
| \(E_{\mathrm{SCF}}\) (PBE, Γ) | **−7.5955445131 Ha** | |
| KS gap | **0.410147 eV** | |
| **QP gap** | **6.649697 eV** | |
| \(\varepsilon_{\mathrm{HOMO}}^{\mathrm{QP}}\) | −0.17163657 Ha | Δ vs KS −0.104464 Ha |
| \(\varepsilon_{\mathrm{LUMO}}^{\mathrm{QP}}\) | +0.07273527 Ha | Δ vs KS +0.124835 Ha |
| IP / EA (QP) | 4.6705 / 1.9792 eV | |

Wall ≈ **24 s** (SCF ≈ 23 + G0W0 ≈ 0.6; 4 OpenMP threads).

## periodic-gw-finite-q — Finite-\(q\) inter-\(k\) spectral G0W0 — bct Si₄, MP 2×1×1 {#periodic-gw-finite-q}

The multi-k path of `GpwDft::g0w0`. For each transfer \(q\) on the same closed
MP mesh as \(k\), the Coulomb-only Casida spectrum of transitions
\(i_k\to a_{k+q}\) (RI-GPW Poisson, complex Bloch; the dielectric of
[periodic-rpa-finite-q](#periodic-rpa-finite-q)) gives \(X+Y\) amplitudes and
spectral transition potentials \(W_s^q\); the self-energy at target \(k\)
contracts intermediate states at \(k-q\) with weight \(1/N_k\). At \(N_k = 1\) with real-valued complex orbitals
it recovers the real Γ spectral path.

```cpp
mk.build(frame4);
mk.calc_energy(frame4);
const G0W0Result& gw = mk.g0w0(/*max_virt=*/2);   // gw.gap_ev, gw.mf_gap_ev, gw.ip_ev, gw.ea_ev; gw.n_kpts == 2
```

| Quantity | Atomiverse |
| -------- | ---------: |
| \(E_{\mathrm{SCF}}\) | **−15.5751660198 Ha** |
| KS min-direct gap | **1.561055 eV** |
| **QP min-direct gap** | **10.332326 eV** |
| \(\varepsilon_{\mathrm{HOMO}}^{\mathrm{QP}}\) / \(\varepsilon_{\mathrm{LUMO}}^{\mathrm{QP}}\) | +0.056105 / +0.435811 Ha |
| Wall (SCF + G0W0, OMP=4) | ~10 s |

## periodic-ugw-si — Γ-point UGW@UKS — sc-Si₂ (spectral G0W0, PBE) {#periodic-ugw-si}

Unrestricted spectral \(G_0W_0\) on a Γ UKS PBE reference with closed-shell
occupations \(n_\alpha = n_\beta = 4\): spin-conserving dRPA over α→α ⊕ β→β
(same ovov tensors as Γ UMP2), same-spin \(G_\sigma W\), per-spin
\(\Sigma_x^\sigma\), spin-resolved PBE \(v_{\mathrm{xc}}^\sigma\); α-channel
report. When \(C^\alpha \approx C^\beta\), **UGW ≡ RGW** to numerical noise
([periodic-gw-si](#periodic-gw-si)). The β spectrum is used in the
screening but not exported as a second block.

```cpp
m.set_spin(4, 4);  // UKS closed-shell occupations
m.set_level_shift(0.3);
m.build(frame);
m.calc_energy(frame);
const G0W0Result& gw = m.g0w0();   // gw.n_occ == n_α; gw.n_virt == n_vα + n_vβ
```

| Quantity | Atomiverse | RKS ([periodic-gw-si](#periodic-gw-si)) |
| -------- | ---------: | ---------: |
| \(E_{\mathrm{SCF}}\) | **−7.5955445094 Ha** | −7.5955445131 Ha |
| KS gap α | **0.410157 eV** | 0.410147 eV |
| **QP gap α** | **6.649720 eV** | 6.649697 eV |

Wall ~14 s (SCF ≈ 13 + UGW ≈ 1; 8 OpenMP threads).

## periodic-ugw-kpoints — Multi-k unrestricted spectral G0W0 (UGW) — bct Si₄ {#periodic-ugw-kpoints}

UGW on the multi-k UKS PBE reference (\(n_\alpha = n_\beta = 8\)) with
finite-\(q\) inter-\(k\) \(W\) on `C_k` / `C_k_beta` (the dielectric of
[periodic-gw-finite-q](#periodic-gw-finite-q), spin-conserving). Report: α
min-direct QP gap over the mesh. `max_virt = 2` per spin → reported
`n_virt = 4`.

```cpp
mk.set_spin(8, 8);  // other settings: multi-k cell
mk.build(frame4);
mk.calc_energy(frame4);
const G0W0Result& gw = mk.g0w0(/*max_virt=*/2);   // gw.n_kpts == 2; gw.gap_ev = min_k direct α QP gap
```

| Quantity | Atomiverse (OMP=8) |
| -------- | -----------------: |
| \(E_{\mathrm{SCF}}\) (2k UKS-PBE) | **−15.5751660198 Ha** |
| KS min-direct gap α | **1.561055 eV** |
| **min-direct QP gap α** | **10.332326 eV** |
| \(n_{\mathrm{occ}}\) / \(n_{\mathrm{virt}}\) / `n_kpts` | 8 / 4 / 2 |
| Wall (SCF + UGW) | **~16 s** |

## ugw-uks-rpbe — Γ-point UGW@UKS-RPBE — sc-Si₂ {#ugw-uks-rpbe}

Γ UGW on the sc-Si₂ cell with the **RPBE** spin GGA in both the UKS SCF and
the UGW \(v_{\mathrm{xc}}^\sigma\) diagonals (shared grid kernel
`xc_grid_rpbe_spin`, `xc_grid_gga.h`), next to closed-shell
\(G_0W_0\)@RPBE. RPBE is
Hammer–Hansen–Nørskov exchange
\(F_x(s) = 1 + \kappa\bigl(1 - e^{-\mu s^2/\kappa}\bigr)\) with PBE
\(\kappa,\mu\) and PBE correlation (libxc `GGA_X_RPBE` + `GGA_C_PBE`) — **not**
Zhang–Yang revPBE. CP2K 2026.1 needs nested `&GGA_X_RPBE` / `&GGA_C_PBE`
blocks; `XC_FUNCTIONAL RPBE` is not a valid enumeration (as in
[gpw-uks-rpbe](gpw-uks.md#gpw-uks-rpbe)).

```cpp
GpwDft m{{si}, 30.0, cpu::xc::XCType::RPBE};   // Hammer RPBE + PBE c (not revPBE)
m.set_spin(4, 4);
m.set_max_iter(200);
m.set_convergence(1e-6);
m.set_mixing(0.3);
m.set_level_shift(0.3);
m.build(frame);
m.calc_energy(frame);
const G0W0Result& gw = m.g0w0();
```

| Quantity | UKS-RPBE | RKS-RPBE |
| -------- | -------: | -------: |
| QP gap | **6.603753 eV** | **6.603716 eV** |
| KS gap | 0.384145 eV | 0.384135 eV |
| \(E_{\mathrm{SCF}}\) | **−7.6173910194 Ha** | −7.6173910268 Ha |

The PBE gap is 6.649720 eV ([periodic-ugw-si](#periodic-ugw-si)). Wall ≈ 22 s (UKS
SCF + UGW + RKS SCF + G0W0, 8 OpenMP threads). Reference: B. Hammer, L. B. Hansen,
J. K. Nørskov, *Phys. Rev. B* **59**, 7413 (1999). Related:
[gpw-uks-o2-gamma](gpw-uks.md#gpw-uks-o2-gamma) (Γ UKS energy),
[gpw-pbesol-si](gpw-rks.md#gpw-pbesol-si).
