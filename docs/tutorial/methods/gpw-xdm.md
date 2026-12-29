# GPW XDM dispersion

Use `atv.gpw.XDM()` for fixed free-atom moments. To compute exchange-hole
dipole moments from converged **valence orbitals**, supply one neutral
reference for each element in the Frame.

## Isolated density-derived energy

This example selects PBE neutral hydrogen data by atomic number. Lengths in
the Frame are in Å. The returned energy includes the correction once.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(6.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([1.008, 1.008]))
atoms.insert("x", np.array([2.8, 3.5]))
atoms.insert("y", np.array([2.7, 3.0]))
atoms.insert("z", np.array([2.3, 2.6]))
frame["atoms"] = atoms

kind = atv.gpw.Kind(1, "DZV-GTH-PADE", "GTH-PBE-q1")
method = atv.gpw.GpwDft([kind], 90, "PBE")
method.set_nonperiodic(True)
method.set_convergence(1e-10, residual=1e-9)
neutral = atv.gpw.XDMReference(1)
method.set_dispersion(atv.gpw.XDM(references=[neutral]))
method.build(frame)
result = method.calc_energy(frame)
print(result.energy_ha, result.e_disp, frame.meta["energy"])  # Ha, Ha, eV
print(result.xdm_atoms[0].m1, result.volume_ratios[0])
print(result.xdm_pair(0, 1).c6)
```

For water include `atv.gpw.XDMReference(8)` as well. To supply your own
data use `XDMReference(z, volume, alpha, spline)`. Both free volume and
polarizability are positive and in Bohr³. Each of the N rows holds four
coefficients for \(r^2\rho^0\) in increasing powers of \(q-i/N\) on
interval \(i\), starting at zero, with \(q=r/(r+Z^{-1/3})\) and r in Bohr.

The correction requires a neutral, isolated H/O system with restricted
integer occupations, PBE, Γ only and unwrapped Martyna–Tuckerman products.
XDM uses the occupied orbitals that define the converged density and leaves
them unchanged. With `method.set_orbital_transformation(True)`, these are
the optimized orbitals. With density mixing, they are the canonical orbitals
of the final Hamiltonian. Forces, stress, dynamics, smearing and frozen
densities are excluded because the moments depend on the occupied orbitals.

Each spin uses one electron per occupied orbital. We integrate on 40 H
or 60 O radial shells with 194 Lebedev directions and four Becke switches.
The Becke partition weights the integration grid. Independently, the
Hirshfeld share of each atom is its neutral density divided by the summed
neutral density. For the Becke–Roussel hole displacement \(b_\sigma\)
[Phys. Rev. A **39**, 3761 (1989)], the moment integrand for atom A is

\[
 h_A\sum_\sigma \rho_\sigma
 \left[r_A^l-\max(0,r_A-b_\sigma)^l\right]^2 .
\]

`xdm_atoms` follows Frame order. Its `m1`, `m2`, `m3` have units Bohr²,
Bohr⁴ and Bohr⁶. The population counts valence electrons, the volume
integrates the third radial moment and the polarizability is the free
value scaled by the volume ratio. `xdm_pair(i, j)` returns `c6`, `c8`,
`c10` in Ha Bohrⁿ and `radius` in Bohr. Diagonal queries are diagnostic.
Only distinct atoms contribute to the isolated two-body BJ sum below.
Calling `set_dispersion(None)` removes the correction.

## Fixed free-atom energy and derivatives

Exchange-hole dipole moment (XDM) pairwise dispersion is an additive London
correction on top of Γ-point GPW PBE. In the **free-atom**
form, the multipole moments \(M_1,M_2,M_3\) and static polarizabilities
\(\alpha\) are tabulated free-atom values — no Hirshfeld volume scaling and no
density-dependent Becke–Roussel hole moments. Because the energy is
geometry-only, it does not change the SCF density; its forces add to the
electronic forces.

`GpwDft::set_dispersion(gpw::XDM{})` selects it (one `Kind` per element
from `GaussianBasis` / `GthPotential`, `cutoff_ry` and `xc` as constructor
arguments; `build(frame)` → `calc_energy(frame)`). Dispersion is reported on
`GpwResult::e_disp` [Hartree] and folded into `energy_ha`; `calc_forces(frame)`
adds \(\mathbf F^{\mathrm{XDM}}\) to the electronic
forces. Driver work binds the configured `GpwDft` through
`cpu::gpw::GPWEvaluator` (pass `compute_forces=true` for forces). The sections below
cover the periodic dispersion energy (`gpw-xdm-ice`) and the analytic ionic
forces (`gpw-xdm-forces`). k-point sampling and `calc_stress(frame)` accept XDM as
well.

Record of the comparison with the reference program: [`regressions/gpw/xdm/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/xdm).

## Common setup

### Method

**Free-atom XDM** with Becke–Johnson combination rules and BJ damping
(Becke & Johnson 2007; postg / QE `PW/src/xdm_dispersion.f90`,
Otero-de-la-Roza & Johnson). Periodic pure real-space lattice sum over image
vectors \(\mathbf{T}\):

\[
\mathrm{fac}=\frac{\alpha_i\alpha_j}{M_{1i}\alpha_j+M_{1j}\alpha_i},\quad
C_6=\mathrm{fac}\,M_{1i}M_{1j},
\]

\[
C_8=\tfrac{3}{2}\,\mathrm{fac}\,(M_{1i}M_{2j}+M_{2i}M_{1j}),
\]

\[
C_{10}=2\,\mathrm{fac}\,(M_{1i}M_{3j}+M_{3i}M_{1j})
+\tfrac{21}{5}\,\mathrm{fac}\,M_{2i}M_{2j},
\]

\[
R_c=\frac{1}{3}\Bigl(\sqrt{C_8/C_6}+(C_{10}/C_6)^{1/4}+\sqrt{C_{10}/C_8}\Bigr),
\quad R_{\mathrm{vdW}}=a_1 R_c+a_2,
\]

\[
E_{\mathrm{disp}}=-\sum_{i\le j}\sum_{\mathbf T}{}^{\prime}
\Biggl[
\frac{C_6}{R^6+R_{\mathrm{vdW}}^6}
+\frac{C_8}{R^8+R_{\mathrm{vdW}}^8}
+\frac{C_{10}}{R^{10}+R_{\mathrm{vdW}}^{10}}
\Biggr].
\]

The prime excludes the singular \(R=0\) self term. Analytic ionic forces come
from the same kernel, \(\mathbf{F}_A^{\mathrm{XDM}} = -\partial
E_{\mathrm{disp}}/\partial \mathbf{R}_A\) [Ha/Bohr], and the total ionic force
is

\[
\mathbf{F}_A
=
\mathbf{F}_A^{\mathrm{HF+Pulay+grid/core}}
+ \mathbf{F}_A^{\mathrm{XDM}}
\]

as for free-atom TS / D3(BJ) / D4 / MBD.

**PBE BJ damping (QE NC-PBE / postg `xdm.param`):**

| Parameter | Value | Unit |
| --------- | ----: | ---- |
| \(a_1\) | 0.4283 | dimensionless |
| \(a_2\) | 2.4690 | Å (= **4.6657338220946531** Bohr, \(\approx 4.66573\) in-tree) |

**Free-atom tables** (in-tree `basis_data/xdm_tables.h`; CRC Handbook 88th Ed.
\(\alpha\); \(M_n\) inverted from literature homonuclear \(C_n\)):

| Z | \(\alpha\) [Bohr³] | \(M_1\) | \(M_2\) | \(M_3\) | \(C_n\) source |
| - | -----------------: | ------: | ------: | ------: | -------------- |
| H | 4.49979 | 2.88859 | 18.4304 | 241.636 | Yan et al., *Phys. Rev. A* **54**, 2824 (1996) |
| O | 5.41216 | 5.74631 | 28.9471 | 262.617 | Chu–Dalgarno, *J. Chem. Phys.* **121**, 4083 (2004) (\(C_6\)); consistent \(C_8,C_{10}\) |

Only H and O are populated; unsupported \(Z\) throws (no fallback).

**Pair cutoff.** Pure real-space orthorhombic lattice sum via
`pair_image_counts` with a cutoff of **50 Å** (94.486 Bohr).

### System

Both sections use the ice-relevant H-bonded water dimer (not a full ice Ih
supercell), matching `gpw-ts-ice` / `gpw-pbe-d3bj-ice`:

| Item | Value |
| ---- | ----- |
| Atom order | O H H O H H |
| Geometry [Å] | O (0,0,0); H (0.758602, 0, ±0.504284); O (3,0,0); H (3.758602, 0, ±0.504284) |
| Cell | ABC **12.0 12.0 12.0 Å**, PERIODIC XYZ (isolated values: same nuclei, no lattice images) |
| XC + disp | PBE + free-atom XDM (QE NC-PBE BJ \(a_1,a_2\)) |
| Basis / PP (short SCF) | `DZVP-MOLOPT-SR-GTH` + `GTH-PBE-q6` (O) / `GTH-PBE-q1` (H) — E_disp and F_XDM are basis-independent |
| Occupations | RKS, 16 valence e⁻ → `n_occ = 8` |
| SCF | cutoff 200 Ry, `max_iter=8`, `tol=1e-6`, mix 0.4 |

The short Γ-RKS SCF reports `e_disp` on `GpwResult` and in `energy_ha`:

```cpp
frame.box = ATV::cpu::Box::cubic(12.0);  // Å; kinds = {O, H}
GpwDft gpw{kinds, 200.0, cpu::xc::XCType::PBE};   // e_disp is geometry-only
gpw.set_max_iter(8);
gpw.set_convergence(1e-6);
gpw.set_mixing(0.4);
gpw.set_dispersion(ATV::gpw::XDM{});
gpw.build(frame);
const auto& res = gpw.calc_energy(frame);   // res.e_disp [Ha]
```

Driver path (forces land on Frame `kAtom_f*` [eV/Å], electronic + XDM):

```cpp
ATV::cpu::gpw::GpwDft dft{kinds, 300.0, ATV::cpu::xc::XCType::PBE};
dft.set_max_iter(200);
dft.set_convergence(1e-7);
dft.set_mixing(0.3);
dft.set_dispersion(ATV::gpw::XDM{});
ATV::cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/true);
```

### Oracle

Stock **CP2K 2026.1** `PAIR_POTENTIAL TYPE` accepts only
`DFTD2|DFTD3|DFTD3(BJ)|DFTD4` — there is no `TYPE XDM`. Canonical full
(density-dependent) XDM oracles are postg / critic2 / Quantum ESPRESSO
`xdm_dispersion`. The reference here is an independent **pure-Python lattice
sum** of the free-atom formula with the same tables; the energies and forces
agree to \(\sim 10^{-16}\) Ha and Ha/Bohr. ctest runs none of these programs. Build
with `-DATV_BUILD_GPW=ON`.

The XDM sum is \(O(N^2\times N_{\mathrm{images}})\) and takes microseconds for this
cell; the SCF dominates the time.

### Shared limitations

- **Free-atom only** — no Hirshfeld / BR density-dependent moments (contrast
  density-scaled TS/MBD via `TS::hirshfeld`, `MBD::hirshfeld`, [gpw-hirshfeld.md](gpw-hirshfeld.md)).
- **H and O tables only**; other \(Z\) throws.
- **Water dimer, not bulk ice Ih.**

### References

- A. D. Becke, E. R. Johnson, *J. Chem. Phys.* **127**, 154108 (2007) — XDM
- A. Otero-de-la-Roza, E. R. Johnson, *J. Chem. Phys.* **136**, 174109 (2012) —
  postg / damping practice; QE NC-PBE \(a_1,a_2\); free-atom tables
- Z.-C. Yan et al., *Phys. Rev. A* **54**, 2824 (1996) — H \(C_n\)
- X. Chu, A. Dalgarno, *J. Chem. Phys.* **121**, 4083 (2004) — O \(C_6\)
- J. VandeVondele et al., *Comput. Phys. Commun.* **167**, 103 (2005) — GPW host
- Narrative GPW: [`docs/tutorial/ch09-gpw.md`](../ch09-gpw.md); roadmap
  [`docs/roadmap/dft.md`](../../roadmap/dft.md) §8 Dispersion

## gpw-xdm-ice — periodic water-dimer dispersion energy {#gpw-xdm-ice}

The periodic free-atom XDM energy of a short `GpwDft` SCF with `XDM` (code under
[Common setup](#common-setup)).

| Quantity | Atomiverse | Python sum | Tol |
| -------- | ---------: | ---------: | --- |
| \(E_{\mathrm{disp}}\) periodic [Ha] | −2.114815761287903×10⁻³ | −2.114815761287903×10⁻³ | \(1\times 10^{-8}\) Ha |
| \(E_{\mathrm{disp}}\) isolated [Ha] | −2.102043599851622×10⁻³ | −2.102043599851622×10⁻³ | \(1\times 10^{-8}\) Ha |

## gpw-xdm-forces — analytic ionic forces {#gpw-xdm-forces}

The analytic XDM forces, isolated and periodic, against the pure-Python sum and
a central finite difference (\(h = 10^{-5}\) Bohr), as in
[`gpw-mbd-forces`](gpw-mbd.md#gpw-mbd-forces) /
[`gpw-ts-forces`](gpw-tkatchenko-scheffler.md#gpw-ts-forces). With
`XDM{}` set, `gpw.calc_forces(frame)` adds these forces to the electronic ones.

### Validation

| Quantity | Tol | Notes |
| -------- | --- | ----- |
| max\|F − F_fd\| [Ha/Bohr] | **1×10⁻⁶** | isolated and periodic |
| \(\|\sum_A\mathbf{F}_A\|\) [Ha/Bohr] | **1×10⁻⁸** | |
| max\|F − F_Python\| [Ha/Bohr] | **1×10⁻¹⁰** | isolated; measured \(\sim 10^{-16}\) |

**Isolated free-atom force sample** [Ha/Bohr] (Python sum and ATV):

| Atom | \(F_x\) | \(F_y\) | \(F_z\) |
| ---- | ------: | ------: | ------: |
| O0 | +1.6875829936003448×10⁻⁴ | 0 | 0 |
| H0 | +6.9736686381575340×10⁻⁵ | 0 | −1.3172272218329521×10⁻⁵ |
| H1 | +6.9736686381575340×10⁻⁵ | 0 | +1.3172272218329521×10⁻⁵ |
| O1 | −1.1378113807647229×10⁻⁴ | 0 | 0 |
| H2 | −9.7225267023356434×10⁻⁵ | 0 | −1.5448899346549854×10⁻⁵ |
| H3 | −9.7225267023356434×10⁻⁵ | 0 | +1.5448899346549854×10⁻⁵ |

The FD tolerance \(1\times 10^{-6}\) Ha/Bohr covers the truncation error of the
central differences; the forces are \(\sim 10^{-4}\) Ha/Bohr on O0.
Frame forces are in eV/Å; `units::kEvPerAngstromInHartreePerBohr` converts Frame
columns.
