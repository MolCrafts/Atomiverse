# GPW Tkatchenko–Scheffler dispersion

Tkatchenko–Scheffler (TS) pairwise London dispersion added to Γ-point GPW DFT
on top of PBE, in the free-atom limit (\(V/V_{\mathrm{free}}=1\)). The
correction is geometry-only: it never enters the Kohn–Sham potential, is
reported on `GpwResult::e_disp` [Hartree] and folded into `energy_ha`, and its
analytic ionic forces and cell stress are added to the electronic terms.

`GpwDft::set_dispersion(gpw::TS{})` selects it.
The method runs directly (`gpw.build(frame)`, then `gpw.calc_energy(frame)` for the
energy or `gpw.calc_forces(frame)` for SCF + analytic forces on `kAtom_f*` [eV/Å])
or mounted through `cpu::gpw::GPWEvaluator` on an `Evaluate` / `MD` /
`Minimize` force slot.

The sections cover the periodic dispersion energy (`gpw-ts-ice`), the analytic
ionic forces (`gpw-ts-forces`) and multi-k forces (`gpw-ts-kpoint-forces`).
`calc_stress(frame)` adds the TS stress as well. Build with
`-DATV_BUILD_GPW=ON`.

Record of the comparison with the reference program: [`regressions/gpw/tkatchenko-scheffler/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/tkatchenko-scheffler).

## Method

Tkatchenko–Scheffler free-atom pairwise dispersion (Tkatchenko & Scheffler,
*Phys. Rev. Lett.* **102**, 073005 (2009)), matching libMBD's
`get_ts_energy` / `cmbd_ts_energy` real-space path with **periodic** lattice
sums over image vectors \(\mathbf{T}\):

\[
E_{\mathrm{disp}} = -\sum_{i\le j}\sum_{\mathbf{T}}{}^{\prime}
  C_{6,ij}\,f_{\mathrm{damp}}(R)\,R^{-6},
\]

\[
C_{6,ij}=\frac{2\,C_{6,i}C_{6,j}}
  {(\alpha_j/\alpha_i)\,C_{6,i}+(\alpha_i/\alpha_j)\,C_{6,j}},
\quad
R_{0,ij}=R_{\mathrm{vdW},i}+R_{\mathrm{vdW},j},
\]

\[
f_{\mathrm{damp}}=\bigl(1+\exp[-d\,(R/(s_R R_{0,ij})-1)]\bigr)^{-1}.
\]

The prime excludes the singular \(R=0\) self term. Free-atom \(\alpha_0\),
\(C_6\), \(R_{\mathrm{vdW}}\) come from libMBD `ts_vdw_params` (in-tree
`core/dispersion/internal/ts_tables.h`):

| Z | \(\alpha_0\) [Bohr³] | \(C_6\) [Ha·Bohr⁶] | \(R_{\mathrm{vdW}}\) [Bohr] |
| - | -------------------: | -----------------: | -------------------------: |
| H | 4.5 | 6.5 | 3.1 |
| O | 5.4 | 15.6 | 3.19 |

**PBE-TS parameters (binding):**

| Parameter | Value | Unit / notes |
| --------- | ----: | ------------ |
| \(s_R\) | 0.94 | PBE range scaling |
| \(d\) | 20 | Fermi steepness |
| Pair cutoff (periodic) | **50 Å ≈ 94.486 Bohr** | pure real-space orthorhombic lattice sum, no Ewald |
| Volume ratios | all 1 | free-atom limit |

**Volume ratios.** Optional per-atom \(v = V/V_{\mathrm{free}}\) scale
\(\alpha\leftarrow\alpha_{\mathrm{free}}v\),
\(C_6\leftarrow C_{6,\mathrm{free}}v^2\),
\(R\leftarrow R_{\mathrm{free}}v^{1/3}\). Empty ratios ⇒ free-atom limit
(all \(v=1\)), which every section uses. `TS{.hirshfeld = true}` takes the volumes
from the converged density ([GPW Hirshfeld-scaled MBD](gpw-hirshfeld.md)); it
gives an energy only.

**Lattice sum.** libMBD's Ewald path on the same cell differs from the pure
real-space sum by \({\sim}7\times 10^{-8}\) Ha (long-range \(1/R^6\) tail).

**SCF.** Free-atom TS does not depend on the density. Each section runs a
short Γ-RKS GPW calculation (PBE, `DZVP-MOLOPT-SR-GTH` + `GTH-PBE-q*`), so that
`e_disp` is reported on `GpwResult` and included in `energy_ha`.

## Common setup

| Item | Value |
| ---- | ----- |
| System | Water dimer (ice-relevant H-bond pair; not bulk ice Ih) — the same cell as [gpw-pbe-d3bj-ice](gpw-d3.md#gpw-pbe-d3bj-ice) / [gpw-d4-water](gpw-d4.md#gpw-d4-water) / [gpw-mbd-forces](gpw-mbd.md#gpw-mbd-forces) |
| Geometry [Å] | O (0,0,0); H (0.758602, 0, ±0.504284); O (3,0,0); H (3.758602, 0, ±0.504284) |
| Cell | ABC **12.0 12.0 12.0 Å**, PERIODIC XYZ |
| Basis / PP | `DZVP-MOLOPT-SR-GTH` + `GTH-PBE-q6` (O) / `GTH-PBE-q1` (H) (E_disp / F_TS basis-independent) |
| XC + disp | PBE + free-atom TS (\(s_R=0.94\), \(d=20\), rcut 50 Å) |
| Occupations | RKS, 16 valence e⁻ → `n_occ = 8` |
| Å→Bohr | `units::kAngstromInBohr` |

The same method bound to a driver:

```cpp
// kinds = {O, H} Kind{Element, GaussianBasis, GthPotential}
ATV::cpu::gpw::GpwDft dft{kinds, 300.0, ATV::cpu::xc::XCType::PBE};
dft.set_max_iter(200);
dft.set_convergence(1e-7);
dft.set_mixing(0.3);
dft.set_dispersion(ATV::gpw::TS{});
ATV::cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/true);
// bind on an Evaluate / MD / Minimize force slot
// eval.last_result().e_disp  [Hartree]
// frame.span(kAtom_f*) [eV/Å] includes the TS contribution
```

| Path | Role |
| ---- | ---- |
| `gpw.h` | `GpwDft`, `GpwResult::e_disp`, `set_dispersion` |
| `gpw_evaluator.h` | `GPWEvaluator` (binds the `GpwDft`; `compute_forces`) |
| `internal/ts_dispersion.h` | `ts_pbe`, `TsResult` (private) |
| `core/dispersion/internal/ts_tables.h` | Free-atom libMBD `ts_vdw_params` |
| `src/cpu/gpw/internal/gpw_forces.cpp` | Force assembly, adds the TS part |

A unit test (`tests/cpu/gpw/internal/test_ts_dispersion.cpp`) compares the
analytic TS forces at fixed volume ratios with finite differences.

## Oracle

CP2K 2026.1 stock `PAIR_POTENTIAL TYPE` is only
`DFTD2|DFTD3|DFTD3(BJ)|DFTD4` — there is **no** `TYPE TS`. The reference is **libMBD** (git `88069c6`), the
TS/MBD library that FHI-aims, Quantum ESPRESSO and DFTB+ use, plus a pure-Python
lattice sum for the periodic value. ctest runs neither.

| Quantity | Value [Ha] | Source |
| -------- | ---------: | ------ |
| \(E_{\mathrm{disp}}\) isolated dimer | −5.9764872295816794×10⁻⁴ | libMBD `cmbd_ts_energy` (ATV Å→Bohr factor); ATV agrees to \({\sim}10^{-19}\) Ha |
| \(E_{\mathrm{disp}}\) periodic, real space | −6.099630773386013×10⁻⁴ | Python lattice sum, cutoff 50 Å |
| \(E_{\mathrm{disp}}\) libMBD Ewald | −6.100334450881942×10⁻⁴ | Δ ≈ \(7\times 10^{-8}\) from the missing tail |

The TS sum is \(O(N^2 \times N_{\mathrm{images}})\) and takes microseconds for this
cell; the SCF dominates the time.

## Limitations

- **The cell is a water dimer**, not bulk ice Ih.
- **Pairwise only** — no MBD many-body screening
  ([gpw-mbd-ice](gpw-mbd.md#gpw-mbd-ice) /
  [gpw-mbd-forces](gpw-mbd.md#gpw-mbd-forces)); no vdW-DF nonlocal
  functionals.
- **Pure real-space lattice sum** — not Ewald; the offset from libMBD Ewald is
  \({\sim}7\times 10^{-8}\) Ha on this cell.
- **PBE damping parameters only** (\(s_R=0.94\)).

## References

- A. Tkatchenko, M. Scheffler, *Phys. Rev. Lett.* **102**, 073005 (2009)
  (TS dispersion)
- libMBD (canonical TS/MBD library; free-atom `ts_vdw_params` tables,
  `cmbd_ts_energy`)
- Roadmap: [`docs/roadmap/dft.md`](../../roadmap/dft.md)
- Related GPW dispersion: [gpw-pbe-d3bj-ice](gpw-d3.md#gpw-pbe-d3bj-ice),
  [gpw-d4-water](gpw-d4.md#gpw-d4-water),
  [gpw-d4-forces](gpw-d4.md#gpw-d4-forces),
  [gpw-xdm-forces](gpw-xdm.md#gpw-xdm-forces)
- GPW analytic forces (no disp): [gpw-forces-water](gpw-rks.md#gpw-forces-water)
- GPW narrative chapter: [Ch. 9 GPW](../ch09-gpw.md)

## gpw-ts-ice — periodic water-dimer TS dispersion energy {#gpw-ts-ice}

The periodic **dispersion energy** of the water-dimer cell; `e_disp` is part of
`energy_ha`.

```cpp
frame.box = ATV::cpu::Box::cubic(12.0);  // Å

GpwDft gpw{kinds, 200.0, cpu::xc::XCType::PBE};  // e_disp depends on the geometry only
gpw.set_max_iter(8);
gpw.set_convergence(1e-6);
gpw.set_mixing(0.4);
gpw.set_dispersion(ATV::gpw::TS{});  // replaces any other model

gpw.build(frame);
const auto& res = gpw.calc_energy(frame);
// res.e_disp [Ha]; res.energy_ha includes it
```

### Validation

| Quantity | Atomiverse | Reference | Tol |
| -------- | ---------: | --------: | --- |
| \(E_{\mathrm{disp}}\) periodic, real space [Ha] | −6.099630773386013×10⁻⁴ | −6.099630773386013×10⁻⁴ | \(1\times 10^{-8}\) Ha |
| \(E_{\mathrm{disp}}\) isolated [Ha] | −5.9764872295816794×10⁻⁴ | −5.9764872295816794×10⁻⁴ (libMBD) | \(1\times 10^{-8}\) Ha |

## gpw-ts-forces — free-atom TS ionic forces {#gpw-ts-forces}

The **analytic ionic forces**
\(F_A = -\partial E_{\mathrm{disp}}/\partial R_A\) [Ha/Bohr].
`GpwDft::calc_forces(frame)` with `TS` **adds** these geometry-only forces
to the electronic Hellmann–Feynman / Pulay / grid-core terms. They are checked
against central finite differences of the energy (\(h=10^{-5}\) Bohr) on the
isolated dimer, and \(F(\mathrm{ts})-F(\mathrm{plain})\) of two GPW runs against the
TS part alone.

```cpp
GpwDft gpw{kinds, 200.0, cpu::xc::XCType::PBE};
gpw.set_max_iter(80);
gpw.set_convergence(1e-6);
gpw.set_mixing(0.4);
gpw.set_dispersion(ATV::gpw::TS{});

gpw.build(frame);
const auto& res = gpw.calc_forces(frame);  // SCF + analytic forces → kAtom_f* [eV/Å]
// res.e_disp [Ha], also part of res.energy_ha
// ÷ units::kHartreePerBohrInEvPerAngstrom gives Ha/Bohr
```

### Validation

| Quantity | Tol | Notes |
| -------- | --- | ----- |
| max\|F − F_fd\| [Ha/Bohr] | \(1\times 10^{-6}\) | isolated dimer, FD \(h=10^{-5}\) Bohr |
| \(\|\sum_A\mathbf{F}_A\|\) [Ha/Bohr] | \(1\times 10^{-8}\) | isolated dimer |
| max\|F(ts)−F(plain)−F_geom\| [Ha/Bohr] | \(1\times 10^{-7}\) | periodic cell |

The tolerance \(10^{-6}\) Ha/Bohr is the error of the central differences.
Frame forces are in eV/Å.

## gpw-ts-kpoint-forces — multi-k free-atom TS ionic forces {#gpw-ts-kpoint-forces}


**Monkhorst–Pack multi-k GPW** ionic forces with free-atom TS (`gpw::TS` and a k
mesh, `GpwDft::calc_forces(frame)` or
`GPWEvaluator(std::move(dft), /*compute_forces=*/true)`). The TS forces are those
of Γ ([gpw-ts-forces](#gpw-ts-forces)), added to the k-summed electronic forces:

\[
\mathbf{F}_A^{\mathrm{tot}}
  = \mathbf{F}_A^{\mathrm{k\text{-}HF/Pulay}}
  + \mathbf{F}_A^{\mathrm{TS}},
\quad
\mathbf{F}_A^{\mathrm{TS}}
  = -\nabla_{R_A} E_{\mathrm{disp}}^{\mathrm{TS}}
  \quad (V/V_{\mathrm{free}}=1).
\]

The multi-k stress is `calc_stress(frame)`.

```cpp
cpu::gpw::GpwDft gpw{kinds, 300.0, cpu::xc::XCType::PADE};   // one Kind per element
gpw.set_k_points(ATV::electronic::MonkhorstPack{{1, 1, 2}});
gpw.set_dispersion(ATV::gpw::TS{});
gpw.build(frame);                     // positions [Å], Z in kAtom_atomic_number, box [Å]
const auto& scf = gpw.calc_forces(frame);  // SCF + analytic forces → kAtom_f* [eV/Å]
// scf.e_disp [Ha] is geometry-only TS
```
