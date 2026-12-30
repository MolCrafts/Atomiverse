# GPW nonlocal vdW correlation (vdW-DF, vdW-DF2, VV10, rVV10, optB88-vdW)

GPW evaluates original VV10 on the periodic density mesh. The Román–Pérez–Soler
(RPS) FFT method handles vdW-DF (DRSLL / DF1), vdW-DF2
(LMKLL / DF2) and revised VV10 (rVV10), each additive on a semi-local host
(PBE; optB88-vdW pairs optimized-B88 exchange + PW92 correlation with DRSLL).
The nonlocal potential \(V_{\mathrm{nl}}=\delta E_c^{\mathrm{nl}}/\delta\rho\)
is added to the KS effective potential at every SCF step, the final
\(E_c^{\mathrm{nl}}\) is evaluated on the converged total density, and analytic
forces carry \(V_{\mathrm{nl}}\) in their veff term.

The method is the concrete `cpu::gpw::GpwDft` with `set_dispersion` of the
`NonlocalCorrelation` value `vdw_df`, `vdw_df2`, `vv10` or `rvv10` (optB88-vdW: `XCType::OptB88VdW` as the `xc`
constructor argument plus `vdw_df`). `calc_energy(frame)` reports
\(E_c^{\mathrm{nl}}\) on `GpwResult::e_disp` [Hartree] and folds it into
`energy_ha`; `calc_forces(frame)` runs the SCF plus analytic forces. Driver work binds
the configured `GpwDft` through `cpu::gpw::GPWEvaluator`. Nonlocal models are
periodic-only and cover closed-shell RKS (Γ and Monkhorst–Pack k, single grid
or REL_CUTOFF multigrid) and collinear UKS (Γ and multi-k; both spins receive
\(V_{\mathrm{nl}}\) of \(\rho_\alpha+\rho_\beta\)). The
[linked record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/vdw-df)
holds more comparisons with CP2K: stress, UKS, and k-point energy and forces.

## Common setup

### Functionals

| Value | CP2K `NON_LOCAL TYPE` | libvdwxc | Formula family | Parameters |
| ---- | --------------------- | -------- | -------------- | ---------- |
| `vdw_df` | DRSLL (vdW-DF1) | `VDWXC_DF1` | Dion \(E_c^{\mathrm{nl}}\) | \(Z_{ab}=-0.8491\) |
| `vdw_df2` | LMKLL (vdW-DF2) | `VDWXC_DF2` | same kernel | \(Z_{ab}=-1.887\) |
| `vv10` | — | — | Original VV10 | \(b=5.9\), \(C=0.0093\) |
| `rvv10` | RVV10 | — | Sabatini revised VV10 | \(b=6.3\), \(C=0.0093\) |

**vdW-DF / DF2** (Dion et al. 2004; Lee et al. 2010):

\[
E_c^{\mathrm{nl}}
  = \tfrac12 \iint \rho(\mathbf r)\,\phi(\mathbf r,\mathbf r')\,\rho(\mathbf r')
    \,\mathrm d\mathbf r\,\mathrm d\mathbf r',
\]

with \(q_0(\rho,|\nabla\rho|^2)\) and the community RPS kernel tables shared by
DF1 and DF2 (libvdwxc 0.5.0 / Quantum ESPRESSO; in-tree float32 tables in
`vdw_df_kernel_data`). The variants differ only in the gradient-correction
prefactor \(Z_{ab}\); soft cutoff \(q_{\mathrm{cut}}\) = 5.0 Bohr⁻¹.

**rVV10** (Sabatini et al. 2013):

\[
E_c^{\mathrm{nl}}
  = \beta\int\rho\,\mathrm d\mathbf r
  + \tfrac12\iint \theta(\mathbf r)\,\phi(\mathbf r,\mathbf r')\,\theta(\mathbf r')\,
  \mathrm d\mathbf r\,\mathrm d\mathbf r'.
\]

Local \(q_0 = w_0/\kappa\) is saturated to the community q-mesh;
\(\theta_\alpha = c\,\rho^{3/4} p_\alpha(q_0)\); \(\phi_{\alpha\beta}(k)\) comes
from the rVV10 kernel table (CP2K `rVV10_kernel_table.dat`, nqs = 20,
nr = 1024, \(r_{\max}\) = 100 Bohr), embedded as float32+zlib
(`rvv10_kernel_data.cpp`) — no runtime file I/O. Defaults (CP2K
`PARAMETERS 6.3 0.0093`; ATV `kRvv10B` / `kRvv10C`):

| Parameter | Value | Unit |
| --------- | ----: | ---- |
| \(b\) | 6.3 | dimensionless (range separation) |
| \(C\) | 0.0093 | a.u. (gradient coefficient) |
| \(q_{\mathrm{cut}}\) | 0.5 | 1/Bohr (soft upper q) |
| \(q_{\min}\) | \(1\times 10^{-4}\) | 1/Bohr (soft lower q) |

### Original VV10

Choose `vv10` to add the [Vydrov and Van Voorhis functional](https://doi.org/10.1063/1.3521275)
to the chosen semilocal host. The example uses PBE, which differs from the
complete exchange and correlation combination in the paper. It places H₂ at
1.4 Bohr in a periodic 12 Bohr cube. The 8 Ry grid is for inspecting the
quadrature. Converge the cutoff before interpreting a binding energy.

```python
import atomiverse as atv
import molpy
import numpy as np

bohr = 1.8897261245650618
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(12 / bohr)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("x", np.array([5.3, 6.7]) / bohr)
for axis in "yz":
    atoms.insert(axis, np.full(2, 6 / bohr))
frame["atoms"] = atoms

kind = atv.gpw.Kind(1, "DZV-GTH-PADE", "GTH-PBE-q1")
method = atv.gpw.GpwDft([kind], 8, "PBE")
method.set_grid(1)
method.set_convergence(1e-10, residual=1e-10)
method.set_dispersion(atv.gpw.NonlocalCorrelation.vv10)
method.build(frame)
result = method.calc_energy(frame)
assert result.converged
print(result.energy_ha, result.e_disp, result.vv10_density.shape)
```

The result keeps the final total valence density `vv10_density` in
electrons/Bohr³ and its derivative `vv10_potential` in Hartree. The read-only
arrays have shape `vv10_shape` in x, y, z order, with z varying fastest.
All three properties are `None` for other models. `e_disp` contains the
nonlocal energy in Hartree, included once in `energy_ha`.

With quadrature weight \(w=\Omega/N\), take the periodic spectral gradient
of the total density \(n\) before retaining \(n\ge10^{-8}\) Bohr⁻³.
Set \(\sigma=|\nabla n|^2\), \(b=5.9\), \(C=0.0093\) and
\(\beta=(3/b^2)^{3/4}/32\). For squared separation
\(D=|\mathbf r_i-\mathbf r_j-\mathbf T|^2\), define

\[
 g_i(D)=\frac{3\pi b}{2}(n_i/9\pi)^{1/6}
       +D\sqrt{4\pi n_i/3+C(\sigma_i/n_i^2)^2},\qquad
 E=\beta w\sum_i n_i-\frac{3w^2}{4}
   \sum_{ij\mathbf T}\frac{n_i n_j}{g_i g_j(g_i+g_j)}.
\]

Both indices run over active sites. Only the inner mesh is repeated. The
self term is exact. The other terms use 14-point interpolation in log
squared distance with spacing 0.32 and separable factors of the Cauchy
kernel \(1/(g_i+g_j)\) with logarithmic pivot spacing 0.55. Each factor
requires one periodic convolution. The stencil sums eight images on either
side of the nearest displacement along each axis. This finite range was
checked for compact densities in 12 and 18 Bohr cubes. Very short cell
edges and diffuse densities may require a larger cell.

The derivative uses both occurrences of each density and combines the
weighted partials on the full mesh as \(V=v_n-\nabla\cdot(2v_\sigma\nabla n)\).
Inactive points can receive a contribution from the divergence. Both spins
see the same potential. The periodic reference uses PySCF 2.15.1
`dft.numint._vv10nlc` with explicit translated inner grids, the same spectral
gradients and one copy of the beta term. It compares the nonlocal energy
and contractions of the potential at a common density.

### Self-consistent evaluation

Following CP2K `qs_dispersion_nonloc` (Soler eq. 10 + spectral divergence of
the gradient flux), with \(|\nabla\rho|^2\) taken spectrally from the GPW FFT
gradient:

1. **Each SCF iteration:** evaluate the selected \(E_c^{\mathrm{nl}}\) and
   \(V_{\mathrm{nl}}\); add \(V_{\mathrm{nl}}\) onto the KS \(V_{\mathrm{eff}}\)
   (UKS: both spins share the total-\(\rho\) potential).
2. **After convergence:** recompute \(E_{\mathrm{disp}}=E_c^{\mathrm{nl}}\) on
   the SC total density → `GpwResult::e_disp`; fold into `energy_ha`.
3. **Forces:** rebuild \(V_{\mathrm{nl}}\) on the SC density and include it in
   the veff piece of `gpw_forces_from_scf` (`GpwDft::calc_forces`).

RPS costs \(O(N_g \log N_g \times n_\alpha)\) with \(n_\alpha = 20\) spline
channels per evaluation, i.e. \(O(N_{\mathrm{SCF}}\times n_\alpha)\) FFT stacks
per self-consistent solve.

Matching CP2K input (additive on the chosen XC, e.g. `&XC_FUNCTIONAL PBE`):

```text
&VDW_POTENTIAL
  POTENTIAL_TYPE NON_LOCAL
  &NON_LOCAL
    TYPE DRSLL          ! or LMKLL / RVV10 (+ PARAMETERS 6.3 0.0093)
  &END NON_LOCAL
&END VDW_POTENTIAL
```

**Sign / interpretation.** Pure \(E_c^{\mathrm{nl}}\) on a molecular density
can be **positive**; dispersion *binding* is recovered in interaction-energy
differences. Pairwise D3 / TS / MBD `e_disp` values and the different nonlocal
forms are not comparable one-to-one in magnitude.

### System

The water examples use the periodic H-bonded water dimer of
[`gpw-pbe-d3bj-ice`](gpw-d3.md#gpw-pbe-d3bj-ice) / `gpw-ts-ice` /
[`gpw-mbd-ice`](gpw-mbd.md#gpw-mbd-ice) (not bulk ice Ih):

| Item | Value |
| ---- | ----- |
| Geometry [Å] | O (0,0,0); H (0.758602, 0, ±0.504284); O (3,0,0); H (3.758602, 0, ±0.504284) |
| Cell | ABC **12.0 12.0 12.0 Å**, PERIODIC XYZ |
| Basis / PP | `DZVP-MOLOPT-SR-GTH` + `GTH-PBE-q6` (O) / `GTH-PBE-q1` (H) |
| Grid | CUTOFF **200 Ry** (single grid unless stated) |
| Occupations | RKS, 16 valence e⁻ → `n_occ = 8` |
| SCF | mix 0.4, tol \(10^{-7}\), max_iter 40 (unless stated) |

```cpp
frame.box = ATV::cpu::Box::cubic(12.0);  // Å; kinds = {O, H}
GpwDft gpw{kinds, 200.0, cpu::xc::XCType::PBE};
gpw.set_max_iter(40);
gpw.set_convergence(1e-7);
gpw.set_mixing(0.4);
gpw.set_dispersion(ATV::gpw::NonlocalCorrelation::vdw_df);  // or vdw_df2, rvv10
gpw.build(frame);
const auto& res = gpw.calc_energy(frame);   // res.e_disp [Ha], included in res.energy_ha
```

Driver path: `ATV::cpu::gpw::GPWEvaluator eval(std::move(dft));` bound on
Evaluate / MD / Minimize; `eval.last_result().e_disp` [Hartree], while the
public Frame energy stays eV on `frame.meta.get(kEnergy)`.

### Reference values

- **Kernels:** **libvdwxc 0.5.0** (`VDWXC_DF1` / `VDWXC_DF2`), compared on a
  16³, L = 8 Bohr grid with \(\rho=e^{-r^2/2}\) at the center and analytic
  \(\sigma\), to 10⁻⁶ Ha (float32 tables give ~10⁻⁷ noise).
- **Full cell:** **CP2K 2026.1**, which ctest does not run.
- Unit tests (`tests/cpu/gpw/internal/test_vdw_df.cpp`) check that the potential
  is the derivative of the energy and that the result does not depend on the
  thread count.

On the 6-atom cell the wall time is dominated by the electronic SCF, not by the
nonlocal kernel.

### Shared limitations

- **Water dimer, not bulk ice Ih** — enough for periodic RPS / density wiring;
  no phonons.
- **One model:** a method holds one dispersion model, pairwise or nonlocal.
- **Periodic only** — `build()` rejects `set_nonperiodic(true)` with a nonlocal
  model.

### References

- M. Dion, H. Rydberg, E. Schröder, D. C. Langreth, B. I. Lundqvist,
  *Phys. Rev. Lett.* **92**, 246401 (2004) — vdW-DF / DRSLL
- G. Román-Pérez, J. M. Soler, *Phys. Rev. Lett.* **103**, 096102 (2009) —
  RPS FFT evaluation
- K. Lee, É. D. Murray, L. Kong, B. I. Lundqvist, D. C. Langreth,
  *Phys. Rev. B* **82**, 081101(R) (2010) — vdW-DF2 / LMKLL
- R. Sabatini, T. Gorni, S. de Gironcoli, *Phys. Rev. B* **87**, 041108(R)
  (2013) — rVV10
- O. A. Vydrov, T. Van Voorhis, *J. Chem. Phys.* **133**, 244103 (2010) —
  original VV10
- J. Klimeš, D. R. Bowler, A. Michaelides, *J. Phys.: Condens. Matter* **22**,
  022201 (2010) — optB88-vdW
- libvdwxc 0.5.0; CP2K Quickstep nonlocal vdW (`qs_dispersion_nonloc`)
- Narrative: [Ch. 9 GPW](../ch09-gpw.md); roadmap
  [`docs/roadmap/dft.md`](../../roadmap/dft.md); pairwise
  siblings [gpw-pbe-d3bj-ice](gpw-d3.md#gpw-pbe-d3bj-ice),
  [gpw-d4-water](gpw-d4.md#gpw-d4-water)

## gpw-vdw-df-ice — PBE + vdW-DF (DRSLL) energy {#gpw-vdw-df-ice}

Γ-RKS PBE + `vdw_df` on the shared water dimer (CUTOFF 200 Ry, single grid).
\(q_0\), \(Z_{ab}\) and the RPS tables match libvdwxc DF1 / CP2K DRSLL.

| Quantity | Atomiverse | Reference | Notes |
| -------- | ---------: | --------: | ----- |
| \(E_{\mathrm{nl}}\), Gaussian density [Ha] | within \(10^{-6}\) | libvdwxc **+0.12367739353586624** | kernel only |
| \(E_{\mathrm{disp}}\) PBE+DRSLL [Ha] | **+0.151905023926** | CP2K **+0.15193559998706** (NGRIDS 1) | self-consistent; see [gpw-vdw-multigrid](#gpw-vdw-multigrid) |

## gpw-rvv10-ice — PBE + rVV10 energy {#gpw-rvv10-ice}

Γ-RKS PBE + `rvv10` on the shared water dimer, compared with CP2K 2026.1
`TYPE RVV10`, both self-consistent.

| Item | Value |
| ---- | ----- |
| XC + nl (CP2K) | PBE + `TYPE RVV10`, PARAMETERS **6.3 0.0093**, SCALE 1.0 |
| CUTOFF / REL_CUTOFF | 200 / 40 Ry (CP2K, multigrid) |

| Quantity | Atomiverse | CP2K | Notes |
| -------- | ---------: | ---: | ----- |
| \(E_{\mathrm{disp}}\) [Ha] | **+6.1149813×10⁻²** | **+6.116467960721×10⁻²** | \(\Delta\) = −1.5×10⁻⁵ Ha |
| \(E_{\mathrm{tot}}\) [Ha] | −34.272755463258 | −34.27712583714492 | OT/grid/DIIS differences |

CP2K wall ≈ 121 s (OMP=8).

## gpw-vdw-scf-potential — self-consistent rVV10 energy + forces {#gpw-vdw-scf-potential}

Same settings as [`gpw-rvv10-ice`](#gpw-rvv10-ice), but through
`GpwDft::calc_forces`: the self-consistent \(E_{\mathrm{disp}}\) is compared with CP2K
2026.1 `TYPE RVV10` (self-consistent by default, `RUN_TYPE ENERGY_FORCE`), and
the analytic \(F_{O0,x}\) (H-bond axis, nonlocal veff included) is checked
against a central finite difference of \(E_{\mathrm{total}}\) with
\(h=5\times10^{-4}\) Bohr (three SCFs: equilibrium + two displaced). The SC
potential is shared by DRSLL, LMKLL and rVV10.

```cpp
GpwDft gpw{kinds, 200.0, cpu::xc::XCType::PBE};   // shared water-dimer settings
gpw.set_max_iter(40);
gpw.set_convergence(1e-7);
gpw.set_mixing(0.4);
gpw.set_dispersion(ATV::gpw::NonlocalCorrelation::rvv10);
gpw.build(frame);
const GpwResult res = gpw.calc_forces(frame);  // one SCF + analytic forces
// frame kAtom_fx [eV/Å] ÷ units::kHartreePerBohrInEvPerAngstrom → Ha/Bohr; |ΔF| ≤ 5e-4
```

| Item | Value |
| ---- | ----- |
| CP2K grid | CUTOFF **200** Ry, REL_CUTOFF 40, NGRIDS 4 (multigrid; ATV single grid) |
| CP2K run | `RUN_TYPE ENERGY_FORCE`, OT + OUTER_SCF, `EPS_SCF 1e-7` |
| CP2K input | [`water_dimer_rvv10_force.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-vdw-scf-potential/water_dimer_rvv10_force.inp) |

| Quantity | Atomiverse | CP2K | Tol | Notes |
| -------- | -------------------: | ----------------: | --- | ----- |
| \(E_{\mathrm{disp}}\) [Ha] | \(+6.1149813\times10^{-2}\) | \(+6.116467960721\times10^{-2}\) | \(1\times10^{-4}\) Ha | single grid vs CP2K multigrid |
| \(E_{\mathrm{tot}}\) [Ha] | −34.272755463258 | −34.27712583714492 | — | |
| \(F_{O0,x}\) analytic vs FD [Ha/Bohr] | \(\|F_{\mathrm{ana}}-F_{\mathrm{FD}}\|\approx 1\times10^{-6}\) | — (ATV FD of \(E_{\mathrm{total}}\)) | \(5\times10^{-4}\) | Non-trivial \(\|F_{\mathrm{ana}}\|>10^{-5}\) |

The residual against CP2K is dominated by single-grid vs multigrid density
(secondary OT/DIIS differences), not the kernel. The force check compares the
analytic force with finite differences of the same energy, not with CP2K forces.

CP2K `ENERGY_FORCE` takes ≈ **121 s** (OMP=8, multigrid OT).

## gpw-vdw-multigrid — DRSLL on the REL_CUTOFF multigrid (NGRIDS 4) {#gpw-vdw-multigrid}

Self-consistent nonlocal vdW on the CP2K-style `CUTOFF`/`REL_CUTOFF` multigrid
product path. CP2K's own default is `NGRIDS 4`, so every stock CP2K vdW input
is a multigrid input; this section combines the SC nonlocal potential
([`gpw-vdw-scf-potential`](#gpw-vdw-scf-potential)) with the multigrid
collocation ([`gpw-uks-multigrid`](gpw-uks.md#gpw-uks-multigrid) /
[`gpw-multigrid-kpoints`](gpw-rks.md#gpw-multigrid-kpoints)) on the water
dimer, PBE + DRSLL, CUTOFF 200 Ry, NGRIDS 4, REL_CUTOFF 40 Ry, versus
CP2K 2026.1 ([`water_dimer_vdw_df_mg.inp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/cp2k_oracle/inputs/gpw-vdw-multigrid/water_dimer_vdw_df_mg.inp)).

### Method

Nonlocal vdW is a functional of the finest-grid density. The SCF
prolongs every level's collocated density spectrally to the finest grid before
Poisson/XC and restricts the finest `veff` back per level (exact adjoint of the
prolongation). \(V_{\mathrm{nl}}\) is evaluated on that fine \(\rho\) and added
into `veff` at the same point as the Hartree and semilocal XC potentials —
**before** the per-level restriction — so the integrated KS matrix stays the
exact gradient of the collocated \(E_H + E_{xc} + E_c^{\mathrm{nl}}\) and the
SCF remains variational on both paths. The final \(E_c^{\mathrm{nl}}\)
re-collocates the SC density through the same per-level products + spectral
prolongation.

```cpp
cpu::gpw::GpwDft gpw{kinds, 200.0, cpu::xc::XCType::PBE};
gpw.set_grid(4, 40.0);  // CP2K NGRIDS (its default is 4)
gpw.set_max_iter(60);
gpw.set_convergence(1e-7);
gpw.set_dispersion(ATV::gpw::NonlocalCorrelation::vdw_df);  // or vdw_df2, rvv10
gpw.build(frame);
const cpu::gpw::GpwResult& r = gpw.calc_energy(frame);  // r.energy_ha, r.e_disp [Ha]
```

The tables compare `set_grid(1, 40.0)` (sg) with `set_grid(4, 40.0)` (mg).

### CP2K 2026.1

| Quantity | CP2K NGRIDS 4 | CP2K NGRIDS 1 |
|----------|----------------------|-------------------------|
| E_tot [Ha] | −34.186333524093456 | −34.186334128002194 |
| Dispersion energy [Ha] | +0.15193559412669 | +0.15193559998706 |

CP2K's own NGRIDS 4 ↔ 1 gap is 6.0e-7 Ha — the multigrid is a cost
optimization, not a physics change.

### Accuracy

ATV: E_tot sg = −34.181978826243 Ha, mg = −34.181976601590 Ha;
E_disp sg = +0.151905023926 Ha, mg = +0.151905018160 Ha.

| Quantity | Measured | Tolerance |
|------|----------|-----------|
| \|E_tot(mg) − E_tot(sg)\| | 2.2e-6 Ha | 2e-5 Ha |
| \|E_disp(mg) − CP2K NGRIDS 4\| | 3.1e-5 Ha | 1e-4 Ha |
| \|E_tot(mg) − CP2K NGRIDS 4\| | 4.36e-3 Ha | 1e-2 Ha |

The offset of E_tot from CP2K is the same on both grid paths (4.36e-3 Ha).

### Speed (OMP=8)

| Run | Wall |
|-----|------|
| CP2K 2026.1 NGRIDS 4 (30 SCF steps) | 24.7 s |
| CP2K 2026.1 NGRIDS 1 | 24.2 s |
| ATV — **both** solves (sg + mg) | 20.6 s |

\(r = T_{\mathrm{ATV}}/T_{\mathrm{CP2K}} \approx 0.83\), charging
both ATV solves against CP2K's single NGRIDS 4 run.

## gpw-optb88-uks-kpoints — multi-k UKS optB88-vdW {#gpw-optb88-uks-kpoints}


Collinear UKS GPW on a Monkhorst–Pack mesh with optB88-vdW: optimized B88
exchange (`GGA_X_OPTB88_VDW`) + PW92 local correlation + self-consistent DRSLL
on the k-summed total density.
\(r = T_{\mathrm{ATV}}/T_{\mathrm{CP2K}} \approx \mathbf{0.73}\).

| Piece | Form |
| ----- | ---- |
| Exchange | optB88 (`XCType::OptB88VdW` → `xc_grid_optb88_vdw_spin`) |
| Local correlation | PW92 LDA only |
| Nonlocal | DRSLL SC \(V_{\mathrm{nl}}\) on \(\rho_\alpha+\rho_\beta\) |
| Final \(E_c^{\mathrm{nl}}\) | `GpwResult::e_disp` [Ha] |

```cpp
ATV::cpu::gpw::GpwDft gpw{{O, H}, 300.0, ATV::cpu::xc::XCType::OptB88VdW};
gpw.set_grid(4, 40.0);
gpw.set_spin(8, 8);
gpw.set_dispersion(ATV::gpw::NonlocalCorrelation::vdw_df);
gpw.set_k_points(ATV::electronic::MonkhorstPack{{2, 1, 1}, /*gamma_centered=*/false, /*time_reversal=*/false});  // 1:1 with CP2K full MP mesh
```

CP2K: water dimer, LSD MULTIPLICITY 1, MP 2×1×1, NGRIDS 4 /
REL_CUTOFF 40, `GGA_X_OPTB88_VDW` + `PW92` + `NON_LOCAL TYPE DRSLL`.

| Quantity | CP2K 2026.1 (`git:5e54ba2`) |
|----------|----------------------------|
| E_tot [Ha] | −34.487914403936173 |
| E_disp [Ha] | +0.15206184094414 |
| wall (1×8 OMP) | 13.29 s |

## gpw-optb88-vdw — Γ optB88-vdW (optB88 exchange + DRSLL) {#gpw-optb88-vdw}


optB88-vdW (Klimeš–Bowler–Michaelides) on the shared water dimer: semi-local
`XCType::OptB88VdW` (optimized B88 exchange + PW92 LDA correlation, no GGA-C)
plus `vdw_df` (DRSLL). Exchange parameters (libxc `GGA_X_OPTB88_VDW`, id 139):

| Parameter | Value | Unit |
| --------- | ----: | ---- |
| \(\beta\) | 0.00336865923905927 | dimensionless |
| \(\gamma\) | 6.98131700797731 | dimensionless |

(Stock B88 uses \(\beta=0.0042\), \(\gamma=6\).) Implementation pieces:
`XCType::OptB88VdW` (`xc_functional.h`), `xc_grid_optb88_vdw` / spin
(`xc_grid_gga.h`).

```cpp
GpwDft gpw{{O, H}, 200.0, cpu::xc::XCType::OptB88VdW};
gpw.set_max_iter(40);
gpw.set_convergence(1e-7);
gpw.set_mixing(0.4);
gpw.set_dispersion(ATV::gpw::NonlocalCorrelation::vdw_df);
```

Matching CP2K input:

```text
&XC_FUNCTIONAL
  &LIBXC
    FUNCTIONAL XC_GGA_X_OPTB88_VDW
  &END LIBXC
  &PW92
  &END PW92
&END XC_FUNCTIONAL
&vdW_POTENTIAL
  DISPERSION_FUNCTIONAL NON_LOCAL
  &NON_LOCAL
    TYPE DRSLL
  &END NON_LOCAL
&END vdW_POTENTIAL
```

CP2K needs a LIBXC build for this input; no Γ CP2K value is recorded. Atomiverse
values:

| Quantity | Value |
| -------- | ----: |
| \(\lvert E_{\mathrm{OptB88}} - E_{\mathrm{PBE}}\rvert\) [Ha] (no nonlocal term) | **0.30182** |
| \(E_{\mathrm{disp}}\) [Ha] (optB88-vdW) | **1.5203197×10⁻¹** |
| \(E_{\mathrm{tot}}\) [Ha] (optB88-vdW) | **−34.483674872067** |
| \(E_{\mathrm{OptB88}}\) semi-local [Ha] | −34.635731145567 |
| \(E_{\mathrm{PBE}}\) semi-local [Ha] | −34.333908068106 |
| SCF iterations (optB88-vdW) | 12 |

\(E_{\mathrm{disp}}\) is close to the PBE+DRSLL value of
[`gpw-vdw-df-ice`](#gpw-vdw-df-ice); only the density differs.

## gpw-vdw-df2-ice — PBE + vdW-DF2 (LMKLL) energy {#gpw-vdw-df2-ice}


PBE host + `vdw_df2` (LMKLL / libvdwxc DF2, \(Z_{ab}=-1.887\)) on the shared
water dimer, CUTOFF 200 Ry; LMKLL is additive nonlocal correlation, not a
replacement for PBE \(E_c^{\mathrm{loc}}\).

```cpp
GpwDft gpw{kinds, 200.0, cpu::xc::XCType::PBE};   // shared water-dimer settings
gpw.set_dispersion(ATV::gpw::NonlocalCorrelation::vdw_df2);
```

| Quantity | Atomiverse | Reference |
| -------- | ---------: | --------: |
| \(E_{\mathrm{disp}}\) [Ha] | **+1.3005222×10⁻¹** | — |
| \(E_{\mathrm{nl}}\), Gaussian density [Ha] | within \(10^{-6}\) | libvdwxc `VDWXC_DF2` \(+1.1428161716669384\times 10^{-1}\) |

Compare with DRSLL ([`gpw-vdw-df-ice`](#gpw-vdw-df-ice)) only via interaction
differences, not raw \(E_{\mathrm{disp}}\).
