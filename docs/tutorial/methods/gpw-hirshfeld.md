# GPW Hirshfeld-scaled MBD@rsSCS

Hirshfeld volume ratios \(v_A = V_A/V_A^{\mathrm{free}}\), partitioned from the
converged GPW valence density, rescale the free-atom polarizabilities, \(C_6\)
coefficients and van der Waals radii of the Tkatchenko–Scheffler family before
the MBD@rsSCS (or TS) dispersion energy is evaluated. The density can come from
a Γ-point or a Monkhorst–Pack multi-k SCF, restricted or collinear
unrestricted; the Hirshfeld partition always uses the **total** valence
density.

The method runs through the concrete `cpu::gpw::GpwDft`: one `Kind` per element
built from the lookup constructors `GaussianBasis` / `GthPotential`, `cutoff_ry`
and `xc` as constructor arguments, then `set_dispersion` with an `MBD` or `TS`
value whose `hirshfeld` is on, `set_k_points`, `set_spin` for UKS, and
the SCF setters; `build(frame)` → `calc_energy(frame)`. Dispersion lands on
`GpwResult::e_disp` [Hartree] and is folded into `energy_ha`; per-atom ratios on
`GpwResult::volume_ratios`. Driver work binds the same configured `GpwDft`
through `cpu::gpw::GPWEvaluator`, which carries no method parameters of its
own. The sections give the dispersion energy of Γ-UKS O₂, a
multi-k RKS water dimer and multi-k UKS O₂. The volumes change when an atom moves,
and that part of the derivative is not implemented, so a force or stress request
with `hirshfeld` on throws.

Record of the comparison with the reference program: [`regressions/gpw/hirshfeld/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/hirshfeld).

## Common setup

### Method

**GPW host (Quickstep family).** Contracted Gaussian AOs; density on a uniform
grid; FFT Poisson Hartree; XC on the grid; GTH pseudopotentials (Lippert,
Hutter, Parrinello 1997).

**Hirshfeld effective volume** (Tkatchenko & Scheffler 2009) on the uniform
orthorhombic GPW density grid:

\[
w_A(\mathbf{r})
  = \frac{\rho_A^{\mathrm{free}}(|\mathbf{r}-\mathbf{R}_A|)}
         {\sum_B\rho_B^{\mathrm{free}}(|\mathbf{r}-\mathbf{R}_B|)},
\quad
V_A = \int w_A(\mathbf{r})\,\rho(\mathbf{r})\,|\mathbf{r}-\mathbf{R}_A|^3\,
  d^3r,
\quad
v_A = V_A / V_A^{\mathrm{free}}.
\]

Free-atom densities use the exponential model of
`cpu/gpw/basis_data/hirshfeld_tables.h`:

\[
\rho_Z^{\mathrm{free}}(r)=A\exp(-\alpha_Z r),\quad
A=N_{\mathrm{val}}\alpha_Z^3/(8\pi),\quad
V_Z^{\mathrm{free}}=60\,N_{\mathrm{val}}/\alpha_Z^3
\]

(oxygen: \(N=6\), \(\alpha=2.2\) Bohr⁻¹). Distances are minimum-image when the
cell is periodic. Open-shell runs partition
\(\rho=\rho_\alpha+\rho_\beta\) (no spin-resolved volumes); multi-k runs
partition the k-summed density \(\rho=\sum_k w_k\rho_k\), once after the SCF
(not per k).

**Density-scaled MBD@rsSCS** (Ambrosetti et al. 2014). Free-atom
\(\alpha_0\) / \(C_6\) / \(R_{\mathrm{vdW}}\) from the libMBD tables scale as

\[
\alpha \propto v,\qquad C_6 \propto v^2,\qquad R \propto v^{1/3},
\]

followed by range-separated self-consistent screening MBD (PBE \(\beta=0.83\)).
With no `MBD::k_mesh` MBD is **isolated** on the nuclear
coordinates — only the volumes come from the (possibly multi-k) density.
Periodic Ewald MBD is [`gpw-mbd-periodic`](gpw-mbd.md#gpw-mbd-periodic).

### API contract

- `MBD{.hirshfeld = true}` → post-SCF volumes + scaled MBD → `e_disp`,
  `volume_ratios`.
- `MBD{}` → free-atom volumes (\(v=1\)); geometry-only
  MBD (same tables as [`gpw-mbd-ice`](gpw-mbd.md#gpw-mbd-ice)).
- `TS{.hirshfeld = true}` → the same volumes in the pairwise TS energy.

### Oracle

Stock **CP2K 2026.1** `PAIR_POTENTIAL TYPE` is only
`DFTD2|DFTD3|DFTD3(BJ)|DFTD4`, so it gives no TS/MBD reference. The free-atom
MBD energy agrees with libMBD ([`gpw-mbd-ice`](gpw-mbd.md#gpw-mbd-ice)); the
Hirshfeld energies below are Atomiverse values. Unit tests check that a free atom
has ratio one and that the volumes of a small cell equal those of its supercell.
Build with `-DATV_BUILD_GPW=ON` (needs FFTW3).

The Hirshfeld partition is one \(O(N_{\mathrm{grid}} N_{\mathrm{atoms}})\) grid
integral after the SCF and MBD is \(O(N^3)\) in the number of atoms, so the SCF
dominates the time.

### Shared limitations

- \(E_{\mathrm{disp}}\) depends on the cutoff, the basis and the SCF tolerance
  through the density.
- **Total-density Hirshfeld only:** \(\rho_\alpha-\rho_\beta\) enters \(v_A\)
  only through the converged total \(\rho\).
- **Geometry hygiene:** off-centre molecules under Martyna–Tuckerman corrupt
  the density tails and thus the volumes; centre isolated molecules.
- Energy only.

### References

- A. Tkatchenko, M. Scheffler, *Phys. Rev. Lett.* **102**, 073005 (2009) — TS / Hirshfeld volumes
- A. Ambrosetti et al., *J. Chem. Phys.* **140**, 18A508 (2014) — MBD@rsSCS
- G. Lippert, J. Hutter, M. Parrinello, *Mol. Phys.* **92**, 477 (1997) — GPW
- G. J. Martyna, M. E. Tuckerman, *J. Chem. Phys.* **110**, 2810 (1999) — MT Poisson
- H. J. Monkhorst, J. D. Pack, *Phys. Rev. B* **13**, 5188 (1976) — k-mesh
- Narrative GPW: [`docs/tutorial/ch09-gpw.md`](../ch09-gpw.md)
- Roadmap: [`docs/roadmap/dft.md`](../../roadmap/dft.md)

## gpw-hirshfeld-uks — Γ-UKS O₂ / PBE / DZVP-MOLOPT-GTH {#gpw-hirshfeld-uks}

Triplet O₂ under Martyna–Tuckerman isolation, Γ-point UKS PBE, same centred
geometry as `gpw-uks-pbe` /
[`gpw-uks-o2-gamma`](gpw-uks.md#gpw-uks-o2-gamma), with post-SCF MBD on the
UKS total density instead of free-atom volumes.

### System and settings

| Item | Value |
| ---- | ----- |
| Molecule | O₂, bond along *z*, centred; \(R(\mathrm{O–O})\) = **1.2075 Å** |
| Coordinates (Å) | O (6, 6, 5.39625), O (6, 6, 6.60375) |
| Cell | **12 × 12 × 12 Å**, `PERIODIC NONE`, Martyna–Tuckerman (`nonperiodic`) |
| Basis / PP / XC | DZVP-MOLOPT-GTH / GTH-PBE-q6 / PBE |
| Cutoff | **200 Ry** |
| Spin | UKS, 12 valence e⁻, multiplicity 3 → **\(N_\alpha=7\), \(N_\beta=5\)** |
| Dispersion | `MBD{.hirshfeld = true}` (isolated MBD) |
| SCF | max_iter 150, tol 1e-6, mix 0.35, DIIS history 10 |

```cpp
constexpr double L = 12.0;   // Å
constexpr double R = 1.2075; // Å
cpu::Frame frame(2);
for (int i = 0; i < 2; ++i) {
    frame.span(kAtom_atomic_number)[i] = 8;
    frame.span(kAtom_x)[i] = 0.5 * L;
    frame.span(kAtom_y)[i] = 0.5 * L;
}
frame.span(kAtom_z)[0] = 0.5 * L - 0.5 * R;
frame.span(kAtom_z)[1] = 0.5 * L + 0.5 * R;
frame.box = cpu::Box::cubic(L);

GpwDft gpw{{Kind{molrs::Element::O,
                 GaussianBasis(molrs::Element::O, "DZVP-MOLOPT-GTH"),
                 GthPotential(molrs::Element::O, "GTH-PBE-q6")}}, 200.0, cpu::xc::XCType::PBE};
gpw.set_spin(7, 5);
gpw.set_max_iter(150);
gpw.set_convergence(1e-6);
gpw.set_mixing(0.35);
gpw.set_diis(10);
gpw.set_nonperiodic(true);
gpw.set_dispersion(ATV::gpw::MBD{.hirshfeld = true});
gpw.build(frame);
const auto& res = gpw.calc_energy(frame);   // res.e_disp [Ha], res.volume_ratios, res.s2
```

### Validation

| Quantity | Atomiverse | Notes |
| -------- | ---------: | ----- |
| \(E_{\mathrm{disp}}\) [Ha] | **−1.0378546×10⁻⁴** | Hirshfeld \(v_A\), CUTOFF 200 Ry |
| \(E_{\mathrm{disp}}\), free atoms [Ha] | −1.1699749×10⁻⁴ | \(v_A=1\); more attractive |
| \(v_A\) (O, O) | 0.6661, 0.6661 | compressed against the free atom |
| \(\langle S^2\rangle\) | 2.0055 | |

### Limitations

- The SCF and the MBD sum are both isolated here (`set_nonperiodic(true)`).

## gpw-hirshfeld-kpoints — multi-k RKS water dimer {#gpw-hirshfeld-kpoints}

Extends Γ-only Hirshfeld ([`gpw-mbd-hirshfeld`](gpw-mbd.md#gpw-mbd-hirshfeld))
to the k-summed density path: multi-k RKS GPW PBE → \(\rho=\sum_k w_k\rho_k\) →
the same Hirshfeld kernel and libMBD tables. With time-reversal fold the
\(2\times2\times2\) mesh yields **4** irreducible k-points on this orthorhombic
cell (`n_kpts = 4`).

### System and settings

| Item | Value |
| ---- | ----- |
| System | Water dimer (same geometry as `gpw-mbd-ice` / `gpw-mbd-hirshfeld` / `gpw-ts-ice`) |
| Geometry [Å] | O (0,0,0); H (0.758602, 0, ±0.504284); O (3,0,0); H (3.758602, 0, ±0.504284) |
| Cell | ABC **12.0 12.0 12.0 Å**, PERIODIC XYZ |
| k-mesh | Monkhorst–Pack **2×2×2**, time-reversal → **4** irreducible k |
| Basis / PP | `DZVP-MOLOPT-SR-GTH` + `GTH-PBE-q6` (O) / `GTH-PBE-q1` (H) |
| XC + disp | PBE + MBD@rsSCS with Hirshfeld \(v_A\) from multi-k \(\rho\) |
| CUTOFF | **200 Ry** |
| Occupations | RKS, 16 valence e⁻ → `n_occ = 8` |
| SCF | max_iter 16, tol \(1\times10^{-6}\), mix 0.4 |

```cpp
GpwDft gpw{{O, H}, 200.0, cpu::xc::XCType::PBE};   // Kind O / H as in the table
gpw.set_max_iter(16);
gpw.set_convergence(1e-6);
gpw.set_mixing(0.4);
gpw.set_dispersion(ATV::gpw::MBD{.hirshfeld = true});
gpw.set_k_points(ATV::electronic::MonkhorstPack{{2, 2, 2}});
gpw.build(frame);
const auto& res = gpw.calc_energy(frame);   // res.n_kpts, res.e_disp [Ha]
```

### Validation

| Quantity | Atomiverse | Notes |
| -------- | ---------: | ----- |
| \(E_{\mathrm{disp}}\) multi-k Hirshfeld-MBD [Ha] | **−1.1478180×10⁻³** | |
| \(E_{\mathrm{disp}}\) Γ Hirshfeld-MBD [Ha] | −1.1478184×10⁻³ | [`gpw-mbd-hirshfeld`](gpw-mbd.md#gpw-mbd-hirshfeld) |
| \(E_{\mathrm{disp}}\) free-atom MBD [Ha] | −1.4928804×10⁻³ | [`gpw-mbd-ice`](gpw-mbd.md#gpw-mbd-ice) |
| \(v_A\) (O H H O H H) | 0.7400, 0.6528, 0.6528, 0.7151, 0.5783, 0.5783 | `volume_ratios`, at Γ |
| \(n_{\mathrm{kpts}}\) | 4 | time-reversal folded |

On the 12 Å molecular cell the multi-k and Γ densities are almost the same, so
\(E_{\mathrm{disp}}\) nearly matches the Γ value. Free-atom MBD is more attractive
(no volume contraction).

### Limitations

- The cell is a water dimer, not bulk ice.

## gpw-hirshfeld-uks-kpoints — multi-k UKS O₂ / PBE / DZVP-MOLOPT-SR-GTH {#gpw-hirshfeld-uks-kpoints}

Multi-k collinear UKS: dual complex Bloch densities \(P_k^\alpha\),
\(P_k^\beta\); the dispersion term partitions the
k-summed total density \(\rho=\sum_k w_k(\rho_k^\alpha+\rho_k^\beta)\) and
scales isolated MBD@rsSCS (`MBD::k_mesh` not set). Triplet O₂ (\(R\) = 1.2075 Å,
centred) on a **10 Å** periodic cube, Monkhorst–Pack **2×2×1** with time
reversal → 2 irreducible k (2×1×1 would fold to Γ). Basis
DZVP-MOLOPT-SR-GTH + GTH-PBE-q6, PBE, CUTOFF 120 Ry, `n_alpha = 7`,
`n_beta = 5`, SCF max_iter 80, tol 1e-6, mix 0.45, DIIS history 10.

```cpp
GpwDft gpw{{O}, 120.0, cpu::xc::XCType::PBE};   // DZVP-MOLOPT-SR-GTH + GTH-PBE-q6
gpw.set_spin(7, 5);
gpw.set_max_iter(80);
gpw.set_convergence(1e-6);
gpw.set_mixing(0.45);
gpw.set_diis(10);
gpw.set_dispersion(ATV::gpw::MBD{.hirshfeld = true});
gpw.set_k_points(ATV::electronic::MonkhorstPack{{2, 2, 1}});
```

### Validation

| Quantity | Atomiverse |
| -------- | ---------: |
| \(E_{\mathrm{disp}}\) [Ha] | **−1.03787×10⁻⁴** |
| \(E_{\mathrm{disp}}\), free atoms [Ha] | −1.1699749×10⁻⁴ |
| \(v_A\) (O, O) | 0.6661, 0.6661 |
