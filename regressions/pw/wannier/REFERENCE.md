# pw/wannier

## Restricted Python replay

From the repository root with QE 7.6 and Wannier90 3.1.0 on PATH,
regenerate the external record and then run the PW-enabled Python package.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python tools/qe_oracle/pin_wannier.py --scratch "$TMPDIR/wannier" --output regressions/pw/wannier/qe-wannier90.jsonl
python regressions/pw/wannier/replay.py
```

Use a writable `TMPDIR`. The input combines the ideal Si₂ cell and SCF
template in `tools/qe_oracle/inputs/pw-berry-phase` with the explicit NSCF
mesh, interface deck and localization template in `inputs/pw-wannier`.
Both calculations use the same Si UPF, SLA VWN, 15/60 Ry, a 24³ FFT grid,
eight unshifted k points and four doubly occupied bands. QE's
`PW/src/electrons.f90` (electrons_scf) converges to 1e−10 Ry with mixing
0.3. The Python calculation uses density tolerance 1e−6 and 100 SCF steps.
The QE energy is −15.67138397 Ry. Require absolute error divided by two
at most 1e−5 Ha. The Python replay gave −15.6713839435 Ry.

QE's `PW/src/non_scf.f90` solves on the saved potential.
`PP/src/pw2wannier90.f90` (compute_amn and compute_mmn) exports bond s
projections and wrapped neighbor overlaps. Wannier90 uses the polar factor
of the projection (overlap_project in `src/overlap.F90`) and minimizes the
spread (wann_main in `src/wannierise.F90`). Its four centers and 4.10048303
Å² total are in `qe-wannier90.jsonl`. The Gaussian trials and six-link
weights below differ, so the comparison uses the geometric and localization
gates below. Inversion exchanges each pair of bonded atoms and fixes its
midpoint. For each pair of calculated and ideal centers minimize distance
over periodic images, then minimize the largest distance over all 24
assignments. The Si₂ replay tests geometric localization only.
The skew-cell six-axis stencil cannot reproduce a complete shell.

## Cubic Si8 and Si64 invariant spread

Run from the repository root with QE 7.6 and Wannier90 3.1.0 on PATH.

```bash
python tools/qe_oracle/pin_wannier.py --size 8 --scratch "$TMPDIR/wannier" --output regressions/pw/wannier/cubic.jsonl
python tools/qe_oracle/pin_wannier.py --size 64 --scratch "$TMPDIR/wannier" --output "$TMPDIR/si64.jsonl"
cat "$TMPDIR/si64.jsonl" >> regressions/pw/wannier/cubic.jsonl
python regressions/pw/wannier/replay.py
```

The cubic deck uses a 5.43 Å conventional cell, 16 occupied bands, a
32³ FFT grid and the explicit 2³ mesh in both solves. The generator checks
all 48 directed neighbors and reciprocal translations from the nnkp file.
QE uses a 1e−13 Ry energy threshold and 1e−14 initial diagonalization
threshold because orbital errors enter the invariant spread to first order.
Wannier90 printed ΩI = 22.828892035 Å². The JSON line records the final
centers, energy, forces and full stress.
For Si64 the doubled cell has 128 bands and a 64³ grid. Both QE thresholds
are 1e−15. The QE deck specifies the cell in Bohr using the PW solver’s
1.8897259886 Bohr/Å conversion. The Wannier90 geometry remains in Å.
At these thresholds, separate Å conversions yielded 243.483536478 Å².
With the same Bohr cell Wannier90 printed ΩI = 243.483539318 Å².
The replay scales the descent step inversely with the axial shell weight.
Both Si64 convergence flags were true after 128 localization steps.
The maximum center displacement was 9.33e−9 Bohr and the absolute
invariant spread error was 7.31e−7 Bohr². The maximum absolute errors
were 4.67e−9 Ha in energy, 8.86e−13 Ha/Bohr in force components and
3.25e−7 eV/Å³ in stress components.

As in Wannier90 3.1.0 `wann_omega`, accumulate
\(\Omega_I = \sum_{kb}w_b(J-\|M_{kb}\|_F^2)/N_k\).
Unitary rotations preserve the Frobenius norm. A reversed link is the
adjoint because its reciprocal translation reverses, so three forward
matrix products per k point suffice, with both weights retained.
The overlaps cost \(O(N_k N_G J^2)\). LAPACK SVD supplies the unitary
polar factor and the descent uses the full phase residual including
the center term (Marzari and Vanderbilt 1997, equations 46–52).

Require converged density and localization, unique periodic nearest
centers within 1e−5 Bohr and absolute ΩI error ≤1e−6 Bohr². The energy,
each force and each stress component must agree within 1e−5 Ha,
1e−4 Ha/Bohr and 2e−3 eV/Å³, respectively.

## Reference — Periodic multi-k MLWF (Marzari–Vanderbilt), bulk Si

### Method

Maximally localized Wannier functions on the CPU plane-wave method: restricted
Kohn–Sham LDA SCF, non-self-consistent occupied Bloch states on a
Monkhorst–Pack mesh, neighbor overlap matrices
\(M_{mn}^{(\mathbf k,\mathbf b)}=\langle u_{m\mathbf k}|u_{n,\mathbf k+\mathbf b}\rangle\),
projection initialization onto bond-centered Gaussians, Marzari–Vanderbilt
steepest-descent polish, and Wannier centers from the Berry-phase formula

\[
\mathbf r_n = -\frac1{N_k}\sum_{\mathbf k,\mathbf b}
  w_b\,\mathbf b\,\operatorname{Im}\ln M_{nn}^{(\mathbf k,\mathbf b)}
\]

(Marzari & Vanderbilt, *Phys. Rev. B* **56**, 12847 (1997); Marzari et al.,
*Rev. Mod. Phys.* **84**, 1419 (2012)).

Public path:

```cpp
cpu::pw::PW method{cpu::pw::UpfPseudopotential{"..."}, /*ecut_ry=*/15.0,
                   /*k_mesh=*/2, cpu::scf::XCType::LSDA};  // k_mesh = SCF mesh
cpu::pw::PeriodicWannier mlwf;      // members: k_mesh, max_iter, tol, …
auto r = mlwf.compute(method, frame);
// r.centers[i] [Å], r.spreads[i] [Å²], r.total_spread
```

No public `*Config` bag; no factories.

### Pseudopotential

| Item | Value |
| ---- | ----- |
| File | `tests/data/pw/Si_lda_nc.upf` (in-tree) |
| Family | PseudoDojo ONCVPSP-LDA-SR-noCC v0.4 |

### Literature pin (geometry, parameter-free)

Diamond / zincblende Si has **four** valence MLWFs, one per tetrahedral
Si–Si bond, with centroids at the four bond midpoints of the 2-atom
primitive cell (Marzari & Vanderbilt 1997 §IV; standard Wannier90 Si demo).
With atoms at \(\mathbf 0\) and \((a/4)(1,1,1)\):

\[
\mathbf m \in \frac a8\{(1,1,1),\,(1,-1,-1),\,(-1,1,-1),\,(-1,-1,1)\}.
\]

This geometric statement is basis-independent (ONCV PW vs GTH GPW differ in
spreads, not in the bond-centering of the valence manifold for elemental Si).

### Twin geometry and settings

| Setting | Value |
| ------- | ----- |
| Structure | diamond Si, 2-atom fcc primitive cell |
| Lattice constant \(a\) | 5.43 Å |
| Basis atoms | (0,0,0), \((a/4)(1,1,1)\) |
| SCF \(E_\mathrm{cut}\) | 15 Ry |
| SCF k-mesh | \(2\times2\times2\) |
| MLWF k-mesh | \(2\times2\times2\) (`PeriodicWannier::k_mesh = 2`) |
| XC | `XCType::LSDA` |
| SCF tol | \(10^{-6}\) |
| Projection | bond midpoints, `proj_alpha_ang = 1.0` |
| MV SD | `max_iter = 200`, `tol = 1e-10`, `step = 0.15` |

### Acceptance (hard-coded in `reg_periodic-wannier-si.cpp`)

1. SCF converged; `n_wann == 4`.
2. **Bond-midpoint pin (coarse-mesh):** after optimal bipartite assignment and
   min-image under the simulation cell, every Wannier center lies within
   **0.90 Å** of one tetrahedral bond midpoint (Si–Si bond = 2.35 Å; the
   2×2×2 SMV discretization of the Berry-phase center formula is coarse —
   sub-0.15 Å absolute placement is a denser-mesh productization follow-on).
3. **Localization pin:** \(\Omega_\mathrm{final} < 0.25\,\Omega_\mathrm{init}\)
   (Foster–Boys / MV definition: localization decreases total spread).
4. Spreads finite (no NaN).

### CP2K note

CP2K Quickstep can emit Wannier centers via `&LOCALIZE` / print Wannier
(GTH + MOLOPT). Absolute spreads and gauge differ from ONCV PW; the
bond-midpoint geometry is the shared scientific content. Offline input echo:
`tools/cp2k_oracle/inputs/si_periodic_wannier_note.inp`.

### Measured (2026-07-25, Release, OMP=4)

| Item | Value |
| ---- | ----- |
| SCF energy | −15.671773 Ry |
| \(\Omega_\mathrm{init}\) | 37.68 Å² |
| \(\Omega_\mathrm{final}\) | 3.05 Å² (ratio 0.081) |
| dmax → midpoints | 0.83 Å (< 0.90) |
| ATV wall | ~8 s |

### Historical performance requirement for Si₂ (CP2K)

The exemption applied only to the original host. The current QE/Wannier90
speed requirement applies independently.

| Item | Value |
| ---- | ----- |
| `perf_exempt` | **true** |
| Reason | No CP2K binary / module on the build host for a fair wall twin this shift |
| ATV twin wall (informative) | ~8 s (Release, ecut 15 / k=2 SCF+MLWF) |
| `ratio_atv_over_cp2k` | n/a (exempt) |
| `within_10x` | n/a (exempt; correctness gate only) |

When a CP2K binary is available: time the same geometry with the oracle
input, append \(r = T_\mathrm{atv}/T_\mathrm{cp2k}\) here, require
\(r \le 10\).

## Reference — Collinear spin-polarized multi-k MLWF (Marzari–Vanderbilt), bulk Si

### Method

Maximally localized Wannier functions on the CPU plane-wave method with
**collinear UKS** fixed occupations: spin densities \(\rho_\uparrow,\rho_\downarrow\),
spin XC \(V_{\mathrm{xc},\sigma}\), frozen \(V_{\mathrm{eff},\sigma}\), NSCF
Bloch states on a Monkhorst–Pack mesh **per spin**, neighbor overlaps
\(M_{mn}^{(\mathbf k,\mathbf b)}\), projection initialization onto
bond-centered Gaussians, Marzari–Vanderbilt steepest-descent polish, and
Wannier centers from the Berry-phase formula (independent α / β manifolds).

(Marzari & Vanderbilt, *Phys. Rev. B* **56**, 12847 (1997); Marzari et al.,
*Rev. Mod. Phys.* **84**, 1419 (2012)).

Public path:

```cpp
cpu::pw::PW method{cpu::pw::UpfPseudopotential{"..."}, /*ecut_ry=*/15.0,
                   /*k_mesh=*/2, cpu::scf::XCType::LSDA};  // k_mesh = SCF mesh
method.spin_polarized = true;
method.multiplicity = 1;          // M = N↑ − N↓ = 0
cpu::pw::PeriodicWannier mlwf;    // members: k_mesh, max_iter, tol, …
auto r = mlwf.compute(method, frame);
// r.n_wann_up / r.n_wann_dn; r.centers [Å] = α then β; r.spin[i] ∈ {0,1}
```

No public `*Config` bag; no factories.

### Pseudopotential

| Item | Value |
| ---- | ----- |
| File | `tests/data/pw/Si_lda_nc.upf` (in-tree) |
| Family | PseudoDojo ONCVPSP-LDA-SR-noCC v0.4 |

### Literature pin (geometry, parameter-free)

Diamond Si valence MLWFs sit on the four tetrahedral Si–Si bond midpoints
(Marzari & Vanderbilt 1997 §IV). With closed-shell collinear occupations
\(N_\uparrow=N_\downarrow=4\) (multiplicity 1, 8 valence electrons from 2×Si
\(Z_\mathrm{val}=4\)), **each spin channel** has four bond-centered MLWFs.
With atoms at \(\mathbf 0\) and \((a/4)(1,1,1)\):

\[
\mathbf m \in \frac a8\{(1,1,1),\,(1,-1,-1),\,(-1,1,-1),\,(-1,-1,1)\}.
\]

This geometric statement is basis-independent for elemental Si valence
manifolds (ONCV PW vs GTH GPW differ in spreads, not bond-centering).

### Twin geometry and settings

| Setting | Value |
| ------- | ----- |
| Structure | diamond Si, 2-atom fcc primitive cell |
| Lattice constant \(a\) | 5.43 Å |
| Basis atoms | (0,0,0), \((a/4)(1,1,1)\) |
| SCF \(E_\mathrm{cut}\) | 15 Ry |
| SCF k-mesh | \(2\times2\times2\) |
| MLWF k-mesh | \(2\times2\times2\) (`PeriodicWannier::k_mesh = 2`) |
| XC | `XCType::LSDA` |
| Spin | `spin_polarized = true`, `multiplicity = 1` (\(M=0\)) |
| SCF tol | \(10^{-6}\) |
| Projection | bond midpoints, `proj_alpha_ang = 1.0` |
| MV SD | `max_iter = 200`, `tol = 1e-10`, `step = 0.15` |

### Acceptance (hard-coded in `reg_periodic-wannier-uks.cpp`)

1. SCF converged; `n_wann_up == n_wann_dn == 4`, `n_wann == 8`.
2. **Bond-midpoint pin (per spin, coarse mesh):** after optimal bipartite
   assignment and min-image, every Wannier center of each spin lies within
   **0.90 Å** of one tetrahedral bond midpoint (same SMV discretization
   window as `reg_periodic-wannier-si`).
3. **Localization pin:** \(\Omega_\mathrm{final} < 0.25\,\Omega_\mathrm{init}\)
   (sum over both spins).
4. Spreads finite (no NaN); `spin` labels size 8 with values in \(\{0,1\}\).

### CP2K note

CP2K Quickstep: collinear `LSD` / UKS + `&LOCALIZE` / print Wannier
(GTH + MOLOPT). Absolute spreads and gauge differ from ONCV PW; the
bond-midpoint geometry per spin channel at \(M=0\) is the shared scientific
content. Offline input echo:
`tools/cp2k_oracle/inputs/si_periodic_wannier_uks.note`.

### Performance

| Item | Value |
| ---- | ----- |
| `perf_exempt` | **true** |
| Reason | No fair CP2K PW/NC-UPF wall twin on the build host this shift (Quickstep GTH path is not the same Hamiltonian) |
| ATV twin wall (informative) | ~2× restricted Si MLWF (two spin channels) |
| `ratio_atv_over_cp2k` | n/a (exempt) |
| `within_10x` | n/a (exempt; correctness gate only) |

When a CP2K binary is available: time the same geometry with the oracle
input, append \(r = T_\mathrm{atv}/T_\mathrm{cp2k}\) here, require
\(r \le 10\).
