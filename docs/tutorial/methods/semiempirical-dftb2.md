# SCC-DFTB2

The archived cases and external records are in
[`regressions/semiempirical/dftb2/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb2).
Run the water trajectory comparison from the repository root with
`python -m regressions.semiempirical.dftb2.bomd` after installing the
MD and semiempirical modules. It reads the stored DFTB+ output.

Self-consistent-charge **DFTB2** (Elstner et al., *Phys. Rev. B* **58**, 7260
(1998)): minimal valence LCAO with two-centre Slater–Koster hoppings and
overlaps, second-order charge self-consistency on Mulliken fluctuations
\(\Delta q_A\) through the Elstner \(\gamma_{AB}\) kernel, and a short-range
pair repulsive; optionally collinear spin polarization (Köhler / DFTB+ spin
channel), D3(BJ) dispersion, DFTB+U, Γ-point or Monkhorst–Pack periodic
sums, analytic nuclear forces and analytic cell stress. The concrete method
is `cpu::semiempirical::DFTB2`. Its constructor fixes the physical system: SK
set, boundary, charge, multiplicity and electronic temperature. The setters
`set_convergence`, `set_max_iter`, `set_mixing`, `set_spin` (spin constants and
+U), `set_k_points`, `set_dispersion`, `set_ewald` and `set_predictor` tune the
calculation. The method is bound into `cpu::Evaluate` at
`evaluate::Phase::evaluate`. `calc_energy(frame)` overwrites energy
[eV] and charges [e], preserving forces; `calc_forces(frame)` also overwrites
forces [eV/Å]. In electronic units, `calc_stress(frame)` returns intensive
stress [eV/Å³] and writes
the extensive virial on `kStress` [eV, Voigt `(xx,yy,zz,xy,xz,yz)`]. Other
unit styles use their own pressure and energy units, and the `last_*()`
results follow the same units. When mounted in Evaluate, the method accumulates the requested energy, force and
supported stress contributions. +U has no cell-stress implementation; direct
`calc_stress(frame)` rejects it. Mulliken data are also read back
through `last_charges()` / `last_mulliken_spin()`. Linear-response
excitations on the same object are on [TD-DFTB](semiempirical-td-dftb.md#td-dftb-h2);
the third-order extension is [DFTB3](semiempirical-dftb3.md#dftb3-water-mio).

Archived sections include
[`dftb2-dftbplus-energy-pin`](#dftb2-dftbplus-energy-pin) (H₂ energy vs
DFTB+), [`dftb2-3ob-organic`](#dftb2-3ob-organic) (CH₄ on 3ob-3-1),
[`dftb2-analytic-forces`](#dftb2-analytic-forces) (H₂O closed-form forces),
[`spin-dftb2-o2`](#spin-dftb2-o2) (O₂ triplet energy and spin) and
[`dftb2-spin-analytic-forces`](#dftb2-spin-analytic-forces) (O₂ open-shell
forces). Other sections have oracle records in the
case `REFERENCE.md`: `h2o_dftb2_mio` (H₂O mio-1-1 energy vs DFTB+ 24.1,
−110.9589675208 eV, tol 1e-4 eV), `dftb2-analytic-stress` (H₂O pair-virial stress
vs strain-FD, 1×10⁻⁸ eV/Å³), `dftb2-ewald-gamma` (8-water 7.0 Å cell, Ewald γ
energy, SCC energy and forces vs DFTB+), `dftb2-scc-guess` (ASPC charge
extrapolation: energy unchanged, ≥ 1.25× fewer SCC iterations),
`dftb2-dispersion-d3` and `dftb2-dispersion-d3-periodic` (D3(BJ) cluster and
lattice sums vs s-dftd3 1.2.1), `dftb2-spin-analytic-stress` (O₂ triplet and
NO doublet stress vs strain-FD, `tol = 1e-12`) and `dftb-plus-u` (Dudarev \(E_U\) identity).
The variants under [`dftb2-kpoints`](#dftb2-kpoints),
[`dftb2-periodic-forces`](#dftb2-periodic-forces) and
[`dftb2-periodic-gamma`](#dftb2-periodic-gamma) have no section in the case.

## Three-body dispersion

Pass `DftbD3()` to `set_dispersion` for the two-body D3(BJ) correction. Set its
`three_body` field to include Axilrod–Teller–Muto triples in the energy, forces
and stress. There is no dispersion by default. The correction depends only on geometry,
so it leaves the SCC charges unchanged.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.array([8, 1, 1], dtype=np.uint32),
            "x": np.array([0.0, 0.757, -0.757]),
            "y": np.zeros(3),
            "z": np.array([0.0, 0.586, 0.586]),
        }
    }
)
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "electronic"
d = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster)
d.set_dispersion(atv.semiempirical.DftbD3(three_body=True, cutoff=40 * 0.529177210903))
forces = d.calc_forces(frame)
print(d.last_e_disp())  # BJ plus ATM, eV
```

For periodic water construct the method with
`boundary=atv.semiempirical.DftbBoundary.lattice` and set the `periodic` field of
`DftbD3`. The image sum requires an
orthorhombic box. The pair cutoff in Å also bounds coordination numbers
and all three triangle edges. These have an additional 40 Bohr cap. Match `Cutoff` in
DFTB+ to the pair distance in Bohr and set `CutoffCN` to the capped value. The default is about 49.85 Å.
Check cutoff convergence carefully because the number of candidate triples
grows quadratically with the number of images inside the cutoff.
Rebuild after changing the
atom count or if cell contraction exhausts the reserved image storage.

The BJ defaults are `s6 = 1`, `s8 = 0.5883`, `a1 = 0.5719`
and `a2 = 3.6017` Bohr. Changing them leaves the ATM scale at one.
Subtract `last_e_disp()` from a two-body solve at the same geometry and
cutoff from the combined result to isolate the ATM energy.

## Isolated water dynamics

Use a finite box for MD and select `cluster` explicitly to exclude periodic
images from DFTB2. In metal units the positions are in Å, velocities in
Å/ps, masses in u and the 0.1 fs time step is 0.0001 ps. The neutral
singlet uses mio-1-1 and no thermostat.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.9994, 1.00794, 1.00794]))
atoms.insert("x", np.array([0.0, 0.96, -0.24]))
atoms.insert("y", np.array([0.0, 0.0, 0.93]))
atoms.insert("z", np.zeros(3))
atoms.insert("vx", np.array([0.2, 1.1, -0.6]))
atoms.insert("vy", np.array([-0.1, 0.4, 0.8]))
atoms.insert("vz", np.array([0.3, -0.7, 0.5]))
frame["atoms"] = atoms

method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster)
method.set_predictor(1)
method.set_convergence(1e-10)
method.set_max_iter(200)
method.set_mixing(0.8)
md = atv.md.MD(units="metal")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.0001))
md.set_evaluator(method)
md.run(frame, 3)
md.run(frame, 5)
print(frame.meta["energy"], frame.meta["kinetic"], method.last_scc_residual())
```

Continue on the same unedited Frame. Each return exposes potential and
kinetic energies in eV, forces in eV/Å and full-step velocities.
The short charge history and stronger mixing work for this water example.
For difficult systems start with the default mixing of 0.3. An SCC solve
that exceeds the iteration cap raises an exception.

## Common setup

**SK sets.** `DftbSkSet::MioSketch` is DFTB.org **mio-1-1** H/C/N/O — onsite
energies, Hubbard \(U\), the full two-centre SK grids and the spline
repulsive for every ordered pair, transcribed from the released `.skf` by
[`tools/gen_dftb_mio_tables.py`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/gen_dftb_mio_tables.py) into `basis_data/dftb_mio_sk_tables.h` (H–H also
in `basis_data/dftb_mio_hh_sk.h`); despite the name, no pair is a sketch.
`DftbSkSet::ThreeOb` is DFTB.org **3ob-3-1** organic CHNO
(`basis_data/dftb_3ob_tables.h`). There is no runtime `.skf` parser; tables
store length in Bohr and energy in Ha, converted at the use site. Elements
outside H/C/N/O throw.

**Boundary.** `boundary = DftbBoundary::cluster` is an isolated molecule
(DFTB+ `C` geometry: no lattice images in \(H^0\), \(S\), \(\gamma\) or the
repulsive); `lattice` (the default) image-sums \(H^0\)/\(S\)/repulsive inside
the SK cutoff and Ewald-sums \(\gamma\) (DFTB+ `S`/`F` geometry). Every
molecular section below sets `cluster` explicitly; a large box is not a
substitute.

**SCC and energy.** Anderson charge mixing (`mix_beta`, default 0.3) until
\(\max|\Delta q|\) (and \(|\Delta m|\) when open shell) is below `tol`;
exhausting `max_iter` throws. The total energy is assembled as
\(E = \mathrm{Tr}(\rho H^0) + E^{(2)} (+ E_{\mathrm{spin}}) + E_{\mathrm{rep}}\),
which equals the band-sum form
\(\sum_i n_i\varepsilon_i - \tfrac12\sum_{AB}\Delta q_A\gamma_{AB}\Delta q_B + E_{\mathrm{rep}}\)
once the SCC shift is double-count subtracted.

**Analytic forces and stress.** Closed form at the converged SCC density —
Hellmann–Feynman on \(\partial H^0\), Pulay energy-weighted density on
\(\partial S\) plus the SCC (and spin) shift on \(\partial S\), the
fixed-\(\Delta q\) \(\gamma\) gradient, and the repulsive derivative — in one
spin-resolved assembly (`analytic_forces_stress` in
`src/cpu/semiempirical/dftb2_forces.cpp`) that also emits the pair virial. A
converged SCC-DFTB2 density is stationary, so no coupled-perturbed term is
needed and analytic vs re-SCC central FD is exact up to truncation. This is
the DFTB+ force-module boundary (Hourahine et al., *J. Chem. Phys.* **152**,
124101 (2020)).

**Units.** Public surface eV, Å, eV/Å, eV/Å³, Mulliken populations in e.
Masses (H 1.008, C 12.011, O 15.999) are Frame columns only, not in the
Hamiltonian.
1 Ha = 27.211386245988 eV (`kHartreeInEv`, DFTB+ printout / CODATA);
1 Ha/Bohr = 51.42206747467393 eV/Å.

**Build.** SE-only closure (`-DATV_BUILD_SEMIEMPIRICAL=ON
-DATV_BUILD_EVALUATE=ON -DATV_BUILD_REGRESSIONS=ON`, every other domain and
CUDA OFF) in the CPU environment `buildenv-gcc/2026.03-mpich`.

## Oracle

Family oracle for every DFTB row is **DFTB+** (24.1 unless stated) — never
OpenMOPAC, never xtb, and GFN-xTB is not a DFTB3 successor. Pins are offline
transcripts; ctest never launches DFTB+. Where no DFTB+ number exists for a
geometry, the gate is a formula-level identity (analytic vs re-SCC FD of the
same ATV energy) and the oracle line says `literature`.

## dftb2-dftbplus-energy-pin — SCC-DFTB2 H₂ total energy vs DFTB+ / mio-1-1 {#dftb2-dftbplus-energy-pin}

```text
oracle: dftb+
oracle_version: 24.1
```

### Summary

SCC-DFTB2 on isolated H₂ at \(r(\mathrm{H–H}) = 0.74\) Å is pinned to an
offline **DFTB+ 24.1** total energy obtained with the published **mio-1-1**
`H-H.skf`, on the public Evaluate surface (eV on `frame.meta[kEnergy]`). This
is the absolute-energy hygiene pin for H–H.

### Method

\[
E = E_{\mathrm{band}} + E_{\mathrm{SCC}} + E_{\mathrm{rep}},\quad
E_{\mathrm{band}} = \sum_{i\in\mathrm{occ}} n_i\,\varepsilon_i
  \ (\text{or }\operatorname{Tr}(P H^0)),\quad
E_{\mathrm{SCC}} = \tfrac12\sum_{A,B}\Delta q_A\,\gamma_{AB}(R_{AB})\,\Delta q_B,\quad
E_{\mathrm{rep}} = \sum_{A<B} V_{\mathrm{rep}}^{AB}(R_{AB}).
\]

\(H^0_{μν}\) and \(S_{μν}\) come from the H \(s\) SK radial tables;
\(\gamma_{AB}\) is the DFTB+ Elstner screened kernel with atomic \(U_A\). At
homonuclear H₂ symmetry \(\Delta q_A = 0\), so \(E_{\mathrm{SCC}} = 0\) and the
pin reduces to band + repulsive.

| Piece | Source in ATV | Oracle twin |
| ----- | ------------- | ----------- |
| H–H \(H_{ss}\), \(S_{ss}\) radial grids | `dftb_mio_hh_sk.h` (mio-1-1) | DFTB+ `H-H.skf` |
| H onsite \(E_s\), Hubbard \(U\) | same header | mio-1-1 |
| Repulsive | mio-1-1 spline (static) | DFTB+ spline |

| Setting | Value |
| ------- | ----- |
| System | H₂, \(Z=1\), closed shell, charge 0 |
| \(r(\mathrm{H–H})\) | **0.74 Å** |
| Box | cubic 30 Å, `boundary = cluster` |
| SCC | `tol = 1e-8`, `max_iter = 50`; forces off |

```cpp
cpu::Frame frame = make_h2(0.74);   // box = cpu::Box::cubic(30.0)

cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::MioSketch,
                               cpu::semiempirical::DftbBoundary::cluster};
dftb.set_convergence(1e-8);
dftb.set_max_iter(50);
dftb.calc_energy(frame);

const double E_eV = frame.meta.get(kEnergy);
// gate: |E_eV − (−18.36635052)| ≤ 1e−3 eV
```

### Validation

DFTB+ 24.1, mio-1-1, `SCC = Yes`, `SCCTolerance = 1e-8`,
`MaxAngularMomentum { H = "s" }`, Type2 SK names; SK: dftbparams/mio
`H-H.skf` (operator host; not vendored as binary).

| Quantity | Value | Unit |
| -------- | ----: | ---- |
| Total energy | −0.6749509324 | Ha |
| Total energy (pin) | **−18.36635052** | eV |
| Band energy | −0.6807883427 | Ha |
| Repulsive | +0.0058374104 | Ha |
| SCC energy | 0 (\(\Delta q = 0\)) | Ha |

| Quantity | Atomiverse / pin | DFTB+ 24.1 | Tol | Notes |
| -------- | ---------------: | ---------: | --- | ----- |
| \(E_{\mathrm{tot}}\) | `kEnergy` | **−18.36635052 eV** | **1×10⁻³ eV** | `kTol_eV = 1.0e-3` |
| Host residual | \(\lvert E_{\mathrm{ATV}}-E_{\mathrm{pin}}\rvert\) | — | — | ~**3×10⁻⁹ eV** |

The tolerance is intentionally loose against the residual (mHa-scale hygiene
for SK interpolation / unit-conversion drift); the measured residual is near
machine identity for the transcribed tables + DFTB+ "new" SK interpolation +
spline repulsive.

### Performance

Informative only — not asserted in ctest.

| Twin | \(T_{\mathrm{oracle}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r = T_{\mathrm{ATV}}/T_{\mathrm{oracle}}\) | ≤10× | Caveat |
| ---- | --------------------------: | ----------------------: | ----------------------------------------: | ---- | ------ |
| H₂ SCC-DFTB2 Evaluate (forces off) | ~0.15 (DFTB+ 24.1 cold, incl. I/O) | ~0.06 | **≈ 0.4** | ✓ | Cold DFTB+ includes SK/I/O; ATV tables are static |

### Limitations

This pin establishes absolute oracle identity for H–H only, where
\(\Delta q = 0\) and \(\gamma_{AB}\) never enters the energy; polar mio-1-1
identity is the `h2o_dftb2_mio` section, 3ob identity is
[`dftb2-3ob-organic`](#dftb2-3ob-organic).

## dftb2-3ob-organic — SCC-DFTB2 — CH₄ / 3ob-3-1 organic SK {#dftb2-3ob-organic}

```text
oracle: dftb+
oracle_version: 24.1
```

### Summary

SCC-DFTB2 total energy for isolated methane using the DFTB.org **3ob-3-1**
organic H/C/N/O tables, via `DFTB2{DftbSkSet::ThreeOb}`. The section asserts

\[
\bigl|E_{\mathrm{ATV}} - (-87.86856831\,\mathrm{eV})\bigr| \le 0.05\,\mathrm{eV}
\]

against an offline DFTB+ 24.1 pin (pure SCC-DFTB2, **no** ThirdOrder). This is
**SK fidelity under DFTB2** for production 3ob tables — not a DFTB3 claim (3ob
was trained with third-order corrections; the twin is deliberately DFTB2).
`perf_exempt`.

### Method

```text
ParameterSet → SK → H/S → eigen → P → SCC(Hubbard, γ) → repulsive → E
```

**SK set — 3ob-3-1 organic CHNO** (Gaus, Goez, Elstner, *J. Chem. Theory
Comput.* **9**, 338 (2013); DOI
[10.1021/ct300849w](https://doi.org/10.1021/ct300849w)). The in-tree header
is a CC-BY-SA 4.0 transcription of the DFTB.org `.skf`
([`tools/gen_dftb_3ob_tables.py`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/gen_dftb_3ob_tables.py), `Dftb3obSkPoint` stored as `double` at 17
significant digits).

**ThreeOb Hamiltonian and overlap.** Each element pair has its own SK
cutoff. DFTB2 uses eight-point Lagrange interpolation on the pair's radial
grid, then a quintic polynomial that brings the integrals smoothly to zero
one bohr beyond the last grid point. Forces and stress use the analytic
derivatives of both polynomials.

For unlike heavy atoms, the two orbital orders use distinct tables. For
example, \(s_\mathrm{C}\)–\(p_\mathrm{O}\) uses C–O, while
\(p_\mathrm{C}\)–\(s_\mathrm{O}\) uses O–C with the bond direction reversed.
These changes can shift molecular ThreeOb energies, forces and stress from
earlier releases, especially for C–N, C–O and N–O bonds and for pairs near
the cutoff.

| Item | Setting |
| ---- | ------- |
| Spin | Closed shell (`multiplicity = 1`), charge 0 |
| SCC | Yes, `tol = 1e-10`, `max_iter = 80` |
| ThirdOrder | **No** (pure DFTB2) |
| SK | 3ob-3-1 (`H-H`, `C-C`, `C-H`, `H-C`) |
| System | CH₄, tetrahedral, C at origin; H at \(\pm s,\pm s,\pm s\) with \(s=1.09/\sqrt{3}\), \(r(\mathrm{C{-}H})=1.09\) Å |
| Cell | cubic \(L = 20\) Å, `boundary = cluster` |
| Forces | off (`calc_energy(frame)`) |

```cpp
cpu::Frame frame = make_ch4();   // s = 1.09 / std::sqrt(3.0); box = cpu::Box::cubic(20.0)

cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::ThreeOb,
                               cpu::semiempirical::DftbBoundary::cluster};
dftb.set_convergence(1e-10);
dftb.set_max_iter(80);
dftb.calc_energy(frame);

const double e_eV = frame.meta.get(kEnergy);  // [eV]
```

### Validation

DFTB+ 24.1 total energy −3.2291103259 Ha. Decomposition (documentation):

| Term | Ha | eV |
| ---- | --: | --: |
| Electronic | −3.1685644194 | −86.2210 |
| SCC | 0.0011039499 | 0.0300 |
| Repulsive | −0.0605459065 | −1.6475 |
| **Total** | **−3.2291103259** | **−87.8686** |

| Quantity | Atomiverse / pin | DFTB+ 24.1 | Tol | Notes |
| -------- | ---------------: | ---------: | --- | ----- |
| \(E_{\mathrm{tot}}\) | **−87.86856831 eV** | **−87.86856831 eV** (−3.2291103259 Ha) | **0.05 eV** | `\|E − pin\| ≤ 0.05` |
| Finite energy | required | — | finite | |

The methane check retains the **50 meV** absolute energy tolerance. Methane
contains only C–H and H–H pairs, so this check cannot detect errors in the
ordered channels for unlike heavy atoms.

To reproduce the pin, run DFTB+ 24.1 with `SCC = Yes`, ThirdOrder off and
3ob-3-1 SK tables at \(r_{\mathrm{CH}}=1.09\) Å. Multiply the total energy
in hartree by 27.211386245988 to obtain eV.

### Performance

`perf_exempt: true` — energy pin only. DFTB+ wall for this molecule ~0.12 s
(single core, release); ATV expected well under 10× (small dense
eigenproblem).

### Limitations

- **DFTB2 + 3ob SK**, not DFTB3 accuracy for the 3ob training set.
- Energy-only gate. ThreeOb forces and cell stress are closed-form on the
  product path, with no standing ThreeOb regression; ThreeOb is molecular
  only (a k mesh beyond Γ throws) and closed shell only.
- Organic CHNO only; other 3ob extensions (S, P, …) are not in-tree.
- Related narrative: [ch17-semiempirical-am1](../ch17-semiempirical-am1.md)
  (NDDO/AM1; different family — OpenMOPAC oracle).

## dftb2-analytic-forces — SCC-DFTB2 analytic forces — H₂O (mio-1-1) {#dftb2-analytic-forces}

```text
oracle: literature
oracle_version: Hourahine et al., J. Chem. Phys. 152, 124101 (2020); Elstner
  et al., Phys. Rev. B 58, 7260 (1998) — closed-form SCC-DFTB2 nuclear gradient
family_oracle: dftb+
```

### Summary

Closed-shell SCC-DFTB2 nuclear forces on off-equilibrium water. After one SCC
solve, forces are the closed-form gradient at the SCC density, written to
`frame.span(kAtom_f*)` in eV/Å — **not** a \(6N\) re-SCC finite difference of
\(E\). No DFTB+ run produced an absolute energy or force for this geometry:
the gate is analytic \(F\) vs re-SCC central FD of the same ATV energy.
`perf_exempt: true`.

### Method

Ionic forces, pairwise accumulation of antisymmetrized bond contributions:

\[
\mathbf{F}_A = -\frac{\partial E}{\partial \mathbf{R}_A}
= \mathbf{F}_A^{H_0} + \mathbf{F}_A^{\mathrm{Pulay}}
+ \mathbf{F}_A^{\mathrm{SCC}\,\gamma} + \mathbf{F}_A^{\mathrm{rep}},
\]

| Term | Contraction (schematic) |
| ---- | ----------------------- |
| Electronic \(H_0\) | \(\mathrm{Tr}\!\bigl(P\,\partial H_0/\partial R\bigr)\) |
| Pulay + shift on \(S\) | \(-\mathrm{Tr}\!\bigl(W\,\partial S/\partial R\bigr) + \mathrm{Tr}\!\bigl(P\,(\tfrac12(V_A+V_B)\,\partial S/\partial R)\bigr)\) with \(V_A=\sum_B\gamma_{AB}\Delta q_B\), \(W=\sum_i n_i\varepsilon_i\,c_ic_i^\top\) |
| SCC \(\gamma\) (fixed \(\Delta q\)) | \(+\Delta q_A\Delta q_B\,(\partial\gamma_{AB}/\partial r)\,\hat r\) with bond \(= R_B - R_A\) |
| Repulsive | \(\partial E_{\mathrm{rep}}/\partial R\) from the mio-1-1 pair spline |

SK block derivatives \(\partial H_0/\partial R\), \(\partial S/\partial R\)
combine the radial derivative of the SK grids with directional factors for
\(s\)/\(p\) blocks (`fill_sk_block_deriv`).

| Knob | Value |
| ---- | ----- |
| System | Isolated H₂O, **off-equilibrium** so \(\|F\|\neq 0\): O (0, 0, 0), H1 (1.05, 0, 0), H2 (−0.26, 1.00, 0) Å |
| Cell | Cubic 20 Å, `boundary = cluster` |
| Method | SCC-DFTB2, closed shell (`multiplicity = 1`, `charge = 0`), `DftbSkSet::MioSketch` |
| SCC | `tol = 1e-10` |
| Forces | a parent force request |
| FD protocol | Central re-SCC energy-only, \(h=10^{-4}\) Å |

```cpp
cpu::Frame frame = make_water();   // geometry above, box = cpu::Box::cubic(20.0)

cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::MioSketch,
                               cpu::semiempirical::DftbBoundary::cluster};
dftb.set_convergence(1e-10);

cpu::Evaluate eval;
eval.on(evaluate::Phase::evaluate).add(std::move(dftb));
eval.build();
eval.run(frame);
// Energy: frame.meta.get(kEnergy) [eV]; forces: kAtom_fx / fy / fz [eV/Å]
```

### Validation

| Quantity | Pin / gate | Tol | Notes |
| -------- | ---------: | --- | ----- |
| \(E\) [eV] | finite, \(\|E\| > 10^{-3}\) | hard | ATV twin, not an absolute DFTB+ \(E\) |
| \(\|F\|^2\) [eV²/Å²] | \(> 10^{-8}\) | hard | Off-eq geometry must produce force |
| \(\|\sum_i F_{i,d}\|\) [eV/Å] | \(\le 10^{-6}\) | hard | Translation invariance, each Cartesian |
| \(F_{\mathrm{O},x}\) vs re-SCC FD [eV/Å] | identity | \(1\times10^{-5}\) | measured 2.5e-07 |
| \(F_{\mathrm{H1},y}\) vs re-SCC FD [eV/Å] | identity | \(1\times10^{-5}\) | measured 4.9e-09 |

Measured energy −91.70909683 eV (ATV twin snapshot, not gated). The
analytic path replaces \(6N\) full re-SCC force evaluations with **one**
post-SCC contraction of \(P\), \(W\), \(\partial H_0\), \(\partial S\),
\(\partial\gamma\), and \(\partial E_{\mathrm{rep}}\).

### Limitations

- Not an absolute DFTB+ force pin; the absolute mio-1-1 energy on a
  polar water geometry is the `h2o_dftb2_mio` section.
- Molecular cluster only here; periodic and open-shell analytic forces use
  the same assembly (see [`dftb2-periodic-forces`](#dftb2-periodic-forces),
  [`dftb2-spin-analytic-forces`](#dftb2-spin-analytic-forces)).

## spin-dftb2-o2 — Collinear spin-polarized SCC-DFTB2 — O₂ triplet {#spin-dftb2-o2}

```text
oracle: dftb+
oracle_version: 24.1
family_oracle: dftb+
```

### Summary

Collinear unrestricted SCC-DFTB2 on gas-phase **O₂** in the triplet ground
multiplet \(^3\Sigma_g^-\). `DFTB2` owns the SCC loop, dual \(\alpha/\beta\)
Fock matrices and Mulliken charge/spin populations. Collinear spin constants
\(W\) are **not** in the SK tables: they are explicit `set_spin` input in Ha
(as in DFTB+ HubbardDerivs / SpinConstants — NOT eV), assigned from
`basis_data::kDftbSpinConstantsPbeHa` (`basis_data/dftb_spin_constants.h`,
included by `dftb2.h`). `multiplicity = 3` without spin constants throws.
Gates: total energy vs DFTB+ 24.1, \(E_{\mathrm{spin}}\), and total Mulliken
spin \(\sum_A m_A \approx 2\).

### Method

- Charge SCC: DFTB+ Elstner \(\gamma_{AB}\) + onsite Hubbard \(U\).
- Spin: `launch()` converts the spin constants Ha→eV and collapses the shell matrix
  to the highest-occupied atomic orbital (HOAO) diagonal (H \(W_{ss}\), O
  \(W_{pp}\)), matching DFTB+ `ShellResolvedSpin = No`. Published PBE table for
  O \(\{W_{ss},W_{sp},W_{ps},W_{pp}\}=\{-0.035,-0.030,-0.030,-0.028\}\) Ha (DFTB+
  manual appendix; Köhler et al. 2007). Dual \(\alpha/\beta\) generalized
  eigenproblems per SCC cycle.

\[
\varepsilon_A^\sigma = \sum_B \gamma_{AB}\,\Delta q_B + \sigma\, W_A\, m_A,
\qquad \sigma \in \{+1,-1\}\ (\alpha/\beta),
\]

\[
E = \mathrm{Tr}(\rho H^0)+E^{(2)}+E_{\mathrm{spin}}+E_{\mathrm{rep}}
  = \sum_{\sigma i} f_{i\sigma}\,\varepsilon_{i\sigma}
  - \tfrac12\sum_{AB}\gamma_{AB}\,\Delta q_A\Delta q_B
  - \tfrac12\sum_A W_A\, m_A^2
  + E_{\mathrm{rep}}.
\]

**Occupations.** Integer fillings from charge \(q\) and multiplicity:
\(N_\alpha - N_\beta = m-1\), \(N_\alpha + N_\beta = N_{\mathrm{val}} - q\).
Oxygen \(Z_{\mathrm{val}}=6\) → \(N_{\mathrm{val}}=12\); multiplicity 3 →
\(N_\alpha=7\), \(N_\beta=5\), \(\sum_A m_A = 2\).

**Why \(\Delta E_{\mathrm{total}} = \Delta E_{\mathrm{spin}}\) under a change
of \(W\).** O₂ is homonuclear, so \(\Delta q_A\equiv 0\) and the spin shift
\(\sigma W_A m_A\) is one constant \(c\) on both atoms; \(H^\sigma=H^0\pm cS\)
has the same eigenvectors as \(H^0\), so \(\rho^\alpha,\rho^\beta\),
\(\mathrm{Tr}(\rho H^0)\), \(E^{(2)}\) and \(E_{\mathrm{rep}}\) are unchanged and
only \(E_{\mathrm{spin}}=W_{\mathrm{pp}}(\mathrm{O},\mathrm{PBE})\) moves
(\(m_A=1\)). Against a \(W=-1\) eV reference energy −177.2425823576 eV, the
published \(W=-0.028\) Ha \(=-0.761918814888\) eV shifts the total by exactly
\(+0.238081185112\) eV; the section gates that identity at 1e-4 eV.

| Observable | Definition | Unit | Access |
| ---------- | ---------- | ---- | ------ |
| \(E\) | total energy | eV | `frame.meta.get(kEnergy)` / `last_energy()` |
| \(q_A=-\Delta q_A\) | gross Mulliken charge | e | `last_charges()` |
| \(m_A\) | Mulliken spin \(N_{\alpha,A}-N_{\beta,A}\) | e | `last_mulliken_spin()` |

### Implementation

```cpp
cpu::Frame frame(2);   // O (0,0,0), O (1.21,0,0) Å; box = cpu::Box::cubic(30.0)

cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::MioSketch,
                               cpu::semiempirical::DftbBoundary::cluster, // DFTB+ `C` geometry
                               /*charge=*/0, /*multiplicity=*/3};
dftb.set_spin(cpu::semiempirical::basis_data::kDftbSpinConstantsPbeHa);
dftb.set_convergence(1e-10);
dftb.set_max_iter(80);
// set_spin(w, /*shell_resolved=*/true) is DFTB+ ShellResolvedSpin = Yes

dftb.calc_energy(frame);

const double e = frame.meta.get(kEnergy);          // [eV]
const auto& m = dftb.last_mulliken_spin();         // m_A [e]
const auto q = dftb.last_charges();                // gross charge [e]
```

`add_ref(lvalue)` keeps the component with the caller after `run` (Mulliken
accessors); `add(rvalue)` transfers ownership into the plan.

### Validation

DFTB+ 24.1 twin: mio-1-1 `O-O.skf`, `SpinConstants { ShellResolvedSpin = No;
O = { -0.028 } }`, `UnpairedElectrons = 2`, cluster geometry; O₂ at
\(R(\mathrm{O{-}O}) = 1.21\) Å (near experimental), charge 0, multiplicity 3,
`tol = 1e-10`, `max_iter = 80`.

| Quantity | DFTB+ | Converted |
| -------- | ----- | --------- |
| Total energy | −6.5047954387 H | **−177.004501133607 eV** |
| Energy SPIN | −0.0280000000 H | **−0.761918814888 eV** |
| Energy SCC | 0 (Δq = 0) | 0 |
| Gross atomic spins | 1.000, 1.000 | e |

| Quantity | Atomiverse / pin | Reference | Tol | Notes |
| -------- | ---------------: | --------: | --- | ----- |
| \(E\) [eV] | **−177.004501172488** (measured −177.004501172479) | DFTB+ 24.1 **−177.004501133607** | **\(10^{-4}\)** | \(\lvert\Delta\rvert=3.9\times10^{-8}\) eV |
| \(E_{\mathrm{spin}}\) [eV] | **−0.761918814888** | DFTB+ Energy SPIN \(=-0.028\) Ha | **\(10^{-9}\)** | \(W_{pp}(\mathrm{O},\mathrm{PBE})\); \(m_A=1\) |
| \(E-E_{\mathrm{ref}}\) [eV] | +0.238081185121 | +0.238081185112 | \(10^{-4}\) | \(W=-1\) eV reference −177.2425823576 eV |
| \(\sum_A m_A\) [e] | **2.0** (observed \([1.0, 1.0]\)) | 2 (triplet occupations) | **0.25** | Mulliken spin sum |
| Per-atom \(\lvert m_A\rvert\) | \(> 0.3\) each | both atoms spin-polarized | — | asymmetry gate \(\lvert m_0-m_1\rvert < 0.2\) |
| \(\Delta q_A\) | observed \([0, 0]\) | homonuclear | finite | not hard-pinned beyond finiteness |

### Performance

`perf_exempt: true` — DFTB+ 24.1 wall is a cold process + I/O (~0.3 s); ATV
Evaluate+DFTB2 is ~0.02 s. Not a fair kernel-vs-kernel wall.

### Limitations

- **MioSketch only for spin.** ThreeOb open shell throws.
- **The spin constants are required.** There is no silent \(W\) default, and \(W\)
  does not live in the SK tables.
- Periodic spin calculations and triplet TD require the default HOAO collapse.
- **No noncollinear / SOC.**
- Multiplet reference: Herzberg, *Molecular Spectra and Molecular Structure*
  I (O₂ \(^3\Sigma_g^-\) ground multiplet).

When a driver reorders atoms, DFTB2 follows the current Frame order for
both spin models. Match entries of `last_mulliken_spin()` to atom tags in
that order when tracking an atom across steps.

### Resolve s and p spin separately

For an isolated open-shell mio molecule, pass `shell_resolved=True`
to `set_spin` to use the full symmetric spin matrix of each element. This example uses
neutral doublet NO with six alpha and five beta electrons.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.array([7, 8], dtype=np.uint32),
            "x": np.array([0.0, 1.20]),
            "y": np.zeros(2),
            "z": np.zeros(2),
        }
    }
)
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "metal"

d = atv.semiempirical.DFTB2(
    atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster, multiplicity=2
)
d.set_spin(atv.semiempirical.kDftbSpinConstantsPbeHa, shell_resolved=True)
d.set_convergence(1e-10)
print(d.calc_forces(frame))
print(d.last_energy(), d.last_mulliken_spin(), d.last_scc_residual())
```

The coordinates are in Å. The first call returns forces in eV/Å. The next
line prints energy in eV, one spin per atom in electrons (about 0.68118 on
N and 0.31882 on O), and the maximum SCC residual in electrons.

Supply the spin constants in Hartree. Hydrogen needs one s shell. C, N and O
need an s shell and one p shell shared by all three p orbitals. For shell
spin \(m_{Al}=\sum_{\mu\in Al}[(P^\alpha-P^\beta)S]_{\mu\mu}\),
the spin shift is \(u_A=W_A m_A\) and the energy contribution is
\(\tfrac12\sum_A m_A^T u_A\) after conversion to eV. SCC checks every
shell spin and every atomic charge against `tol`. The reported atomic
spin sums the shell spins. Closed shells ignore the flag.

## dftb2-spin-analytic-forces — Collinear spin-DFTB2 analytic forces — O₂ {#dftb2-spin-analytic-forces}

```text
oracle: dftb+
oracle_version: 24.1
```

### Summary

Closed-form nuclear forces for collinear unrestricted SCC-DFTB2 on triplet
O₂ at a stretched bond: dual \(\alpha/\beta\) Hellmann–Feynman + Pulay with
spin-dependent onsite shifts on \(\partial S\) + fixed-\(\Delta q\) SCC
\(\gamma\) + repulsive. \(W_A\) is geometry-independent and the fixed-\(m\)
spin energy contributes no extra nuclear term. Same public surface as
[`spin-dftb2-o2`](#spin-dftb2-o2) with a parent force request.

### Settings and gates

O₂ at (0, 0, 0) and (1.30, 0, 0) Å, cubic 30 Å box, `boundary = cluster`,
`multiplicity = 3`, `set_spin(kDftbSpinConstantsPbeHa)`,
`tol = 1e-10`, `max_iter = 80`.

| Gate | Tol |
| ---- | --- |
| \(E\) finite, \(\lvert E\rvert > 10^{-3}\) eV | hard |
| \(\lvert F\rvert^2 > 10^{-8}\) at the off-eq geometry | hard |
| \(\lvert\sum_i F_{i,d}\rvert\) per Cartesian | \(10^{-6}\) eV/Å |
| \(F_{0,x}\), \(F_{1,x}\) vs re-SCC central FD (\(h=10^{-4}\) Å) | 0.05 eV/Å |

Measured: \(E = -176.77425642\) eV, \(F_{0,x} = 4.91147291\) eV/Å
(re-SCC FD 4.91147232, \(\lvert d\rvert = 5.9\times10^{-7}\) eV/Å). Recorded
DFTB+ 24.1 comparison (archived `dftb.out.txt`, not gated): total energy
−6.4963341184 H = −176.774256878772 eV, \(F_{0,x} = +0.095512870310\) Ha/Bohr
= +4.9114692618 eV/Å; \(\lvert\Delta E\rvert = 4.6\times10^{-7}\) eV,
\(\lvert\Delta F_{0,x}\rvert = 3.6\times10^{-6}\) eV/Å. Homonuclear O₂ has
\(\Delta q\equiv 0\), so this does not exercise the charge-dependent
\(\gamma\) gradient; the NO doublet in `dftb2-spin-analytic-stress` does.
`perf_exempt: true`.

## dftb2-kpoints — Periodic polar water on a 3×1×1 mesh {#dftb2-kpoints}

Use a lattice boundary and the mio tables. The restricted solver fills
the same number of bands at every point, so choose an insulator with a
common gap. This example uses eight water molecules in a 7 Å cube.

```python
import atomiverse as atv
import molpy
import numpy as np

xyz = np.array(
    [  # O, H, H of one molecule a line, in Å
        [-0.07328, -0.000708, 0.110177, 0.180961, -0.634755, -0.56432, 0.682443, 0.037806, 0.700939],
        [-0.05143, -0.298269, 3.242605, 0.614178, -0.4893, 2.577719, 0.053564, -0.99477, 3.89488],
        [-0.240768, 3.621005, -0.083841, 0.109444, 2.758813, -0.319588, -1.141482, 3.445652, 0.198231],
        [-0.162678, 3.601382, 3.535073, -0.524768, 3.91907, 2.704672, -0.732742, 2.869314, 3.781454],
        [3.376286, -0.126788, 0.128257, 4.053371, 0.362301, -0.344975, 3.716981, -0.205139, 1.022342],
        [3.335858, -0.046264, 3.518694, 2.614148, 0.398649, 3.969011, 3.257113, 0.233439, 2.603727],
        [3.53441, 3.652803, -0.118345, 2.748935, 3.182555, 0.170614, 3.740677, 3.272393, -0.975283],
        [3.437252, 3.34803, 3.687764, 3.825691, 2.479489, 3.815637, 2.502001, 3.176051, 3.556126],
    ]
).reshape(-1, 3)
atoms = dict(zip("xyz", xyz.T.copy()))
atoms["atomic_number"] = np.array([8, 1, 1] * 8, dtype=np.uint32)
frame = molpy.Frame({"atoms": atoms})
frame.box = molpy.Box.cube(7.0)
frame.meta["units_style"] = "electronic"

d = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
d.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
d.set_convergence(1e-11)
d.set_ewald(cutoff=10.0, accuracy=1e-11)
d.set_max_iter(200)
forces = d.calc_forces(frame)
stress = d.calc_stress(frame)
print(d.last_energy(), d.last_scc_residual(), forces[0], stress)
```

Each call solves the SCC problem. Expect about −888.066508 eV and a
residual below 1e-11 e. Forces have shape (24, 3) in eV/Å. The returned
stress contains xx, yy, zz, xy, xz, yz in eV/Å³. Use the shear values
directly as tensor entries. The virial on the Frame includes the cell
volume. Pass `time_reversal=False` to `MonkhorstPack` to evaluate all three points.

To evaluate the same cell at Γ only, continue with the same frame and method.

```python
d.set_k_points(atv.semiempirical.MonkhorstPack())
xx, yy, zz, xy, xz, yz = d.calc_stress(frame)
sigma = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
print(d.last_energy(), sigma)
```

Expect about −888.059399 eV and xy ≈ 0.000126 eV/Å³. A simple shear
that adds h times y to x in both the cell and atomic positions gives
xy = −(dE/dh)/V at h = 0. Changing y by h times x at the same time
would measure twice that value. This convention also applies to molecular
virials and the optional D3 correction.

### Method

Restricted closed-shell SCC-DFTB2 with a Monkhorst–Pack k-mesh beyond Γ
(`set_k_points`; requires `boundary = lattice`). With k-point
weights \(w_k\) (\(\sum_k w_k = 1\)), complex Bloch matrices \(H^{0k}\),
\(S^k\) and density \(P^k\),

\[
E = \sum_k w_k\,\mathrm{Re}\,\mathrm{Tr}\bigl(P^k H^{0k}\bigr)
  + E^{(2)}[\{\Delta q\}] + E_{\mathrm{rep}},
\qquad
E^{(2)} = \tfrac12\sum_{AB}\Delta q_A\,\gamma_{AB}\,\Delta q_B,
\]

with \(\Delta q_A\) the **k-weighted** Mulliken fluctuation; the SCC shift
\(\varepsilon_A = \sum_B \gamma_{AB}\,\Delta q_B\) is real, k-independent, and
added onsite at every \(\mathbf{k}\). For fractional wavevector
\(\boldsymbol{\kappa}\) and \(\mathbf{T}=n_0\mathbf{a}_1+n_1\mathbf{a}_2+n_2\mathbf{a}_3\),

\[
H^{0k}_{\mu\nu}
  = \sum_{\mathbf{T}} e^{2\pi i\,\boldsymbol{\kappa}\cdot\mathbf{n}}\,
    H^{0,\mathrm{SK}}_{\mu\nu}\big(|\mathbf{R}_\nu+\mathbf{T}-\mathbf{R}_\mu|\big),
\quad
S^{k}_{\mu\nu}
  = \sum_{\mathbf{T}} e^{2\pi i\,\boldsymbol{\kappa}\cdot\mathbf{n}}\,
    S^{\mathrm{SK}}_{\mu\nu}\big(|\mathbf{R}_\nu+\mathbf{T}-\mathbf{R}_\mu|\big),
\]

with the Γ-path shell enumeration (`fill_sk_block_phased`). Mesh (CP2K / DFTB+ convention, `MonkhorstPack{.mesh = {N_0, N_1, N_2}}`,
sampled by `cpu::electronic::sample_kpoints`):
\(\kappa_d = (2r - N_d - 1)/(2 N_d)\), \(r = 1,\ldots,N_d\), uniform weight
\(1/(N_0 N_1 N_2)\) before folding. `gamma_centered = true` shifts every axis with an even
\(N_d\) by \(1/(2 N_d)\), so that the mesh contains Γ. `time_reversal = true` (default) folds
\(\pm\mathbf{k}\) pairs with doubled weight — exact for real-Hamiltonian
closed-shell densities. The default mesh `{1,1,1}` keeps the real Γ solver.
For this example Γ carries weight 1/3 and the folded pair at ±1/3
carries 2/3. The DFTB+ 26.1 reference uses all three points explicitly.
The multi-k method also accepts collinear spin with spin constants.
ThreeOb and DFTB2+U require the Γ mesh.

## dftb2-periodic-forces — Γ-PBC SCC-DFTB2 analytic forces — off-eq 1-D C chain {#dftb2-periodic-forces}


Roadmap: Γ-point periodic DFTB2 ✓ with analytic F/σ on MioSketch.

### Method

Closed-form nuclear forces for Γ-point periodic SCC-DFTB2 under the **same
lattice-image walk** used for the energy (\(H^0\), \(S\), \(\gamma\),
repulsive), so \(F=-\nabla E\) of the lattice-summed energy rather than a
min-image contraction. Matrices walk lattice translations with \(|\mathbf{T}|\)
up to the maximum pair cutoff (element `r_cut`; `enumerate_lattice` /
`lattice_images_for`):

\[
H^0_{\mu\nu} = \sum_{\mathbf{T}} H^{0,\mathrm{SK}}_{\mu\nu}\big(|\mathbf{R}_\nu+\mathbf{T}-\mathbf{R}_\mu|\big),
\quad
S_{\mu\nu} = \sum_{\mathbf{T}} S^{\mathrm{SK}}_{\mu\nu}\big(|\mathbf{R}_\nu+\mathbf{T}-\mathbf{R}_\mu|\big).
\]

The force terms are those of [`dftb2-analytic-forces`](#dftb2-analytic-forces),
accumulated over every lattice image of \(B\) within \(r_\mathrm{cut}\) (with
the symmetric \(A\leftarrow B+\mathbf{T}\) bookkeeping, matching `build_h0_s` /
`gamma_pair` / `repulsive_energy`). Self-images (\(A=A+\mathbf{T}\),
\(\mathbf{T}\ne\mathbf{0}\)) carry **zero** nuclear force (\(|\mathbf{T}|\) is
geometry-independent) but enter the virial.

### Recorded check

Two C atoms at (0, 0, 0) and (1.20, 0, 0) Å, orthorhombic \(L_x=2.8\),
\(L_y=L_z=12.0\) Å, so left/right image contacts sit at 1.20 Å and 1.60 Å
(plus farther shells inside \(r_\mathrm{cut}\approx 4.5\) Å) and
\(F_x\neq 0\); a parent force request, `tol = 1e-10`, `max_iter = 50`,
no dispersion. Oracle `literature` (formula level: Elstner 1998; Hourahine et
al. 2020), family dftb+.

| Quantity | Pin / gate | Tol | Notes |
| -------- | ---------: | --- | ----- |
| \(E\) [eV] | finite, \(\|E\| > 10^{-3}\) | hard | ATV twin |
| \(\|F\|^2\) [eV²/Å²] | \(> 10^{-8}\) | hard | off-eq geometry |
| \(\|\sum_i F_{i,d}\|\) [eV/Å] | \(\le 10^{-6}\) | hard | each Cartesian |
| \(F_{0,x}\), \(F_{1,x}\) vs re-SCC FD [eV/Å] | identity | **\(1\times 10^{-5}\)** | \(h=10^{-4}\) Å, lattice-summed \(E\) |
| \(\lvert E_{\mathrm{PBC}}-E_{\mathrm{mol}}\rvert\) [eV] | \(> 0.05\) | hard | same dimer in a 20 Å cubic box must separate |

The equilibrium \(r=1.4\) chain of [dftb2-periodic-gamma](#dftb2-periodic-gamma)
has vanishing force by symmetry and is not used. The same geometry with
`DFTB3` is the `dftb3-periodic-forces` section of
[DFTB3](semiempirical-dftb3.md#dftb3-water-mio). `perf_exempt: true`.

## dftb2-periodic-gamma — Γ-point periodic SCC-DFTB2 — 1-D carbon chain {#dftb2-periodic-gamma}


Γ-point periodic DFTB2 energy is pinned against DFTB+ by the
`dftb2-ewald-gamma` section.

### Method

Γ-point SCC-DFTB2 with `boundary = lattice`: lattice-summed two-centre
\(H^0\) and \(S\) and pair repulsive within the static SK cutoffs (element
`r_cut`), and the Ewald-summed \(\gamma\). When all \(L_d \gg r_\mathrm{cut}\)
only \(\mathbf{T}=\mathbf{0}\) contributes to \(H^0\)/\(S\). On this
homonuclear chain \(\Delta q\equiv 0\), so \(\gamma\) does not enter the
energy.

### Recorded check

Two C atoms at (0, 0, 0) and (1.40, 0, 0) Å, orthorhombic \(L_x=2.8\) Å,
\(L_y=L_z=12.0\) Å: each carbon has nearest-neighbour contacts along \(\pm x\)
from the partner **and** its periodic images. `tol = 1e-10`,
`max_iter = 50`, forces off, charge 0, multiplicity 1. Oracle `literature`
(ATV Hamiltonian twin), family dftb+.

| Quantity | Recorded value | Tol | Notes |
| -------- | -------------: | --- | ----- |
| Total energy \(E\) [eV] | **−113.5976598145** | ±0.05 eV | removed end-to-end case, exponential-sketch C–C tables |
| \(\lvert E-E_{\mathrm{mol}}\rvert\) [eV] | \(> 0.05\) | — | same dimer in a 20 Å cubic box; lattice images must matter |

Not a DFTB+ digit match. `perf_exempt: true`.

## References

- M. Elstner, D. Porezag, G. Jungnickel, J. Elsner, M. Haugk, Th. Frauenheim,
  S. Suhai, G. Seifert, *Phys. Rev. B* **58**, 7260 (1998),
  DOI [10.1103/PhysRevB.58.7260](https://doi.org/10.1103/PhysRevB.58.7260)
- B. Hourahine et al., *J. Chem. Phys.* **152**, 124101 (2020),
  DOI 10.1063/1.5143190 (DFTB+ force module)
- M. Gaus, A. Goez, M. Elstner, *J. Chem. Theory Comput.* **9**, 338 (2013),
  DOI [10.1021/ct300849w](https://doi.org/10.1021/ct300849w) (3ob-3-1)
- C. Köhler, Th. Frauenheim, B. Hourahine, G. Seifert, M. Sternberg,
  *J. Phys. Chem. A* **111**, 5622 (2007),
  DOI [10.1021/jp068802p](https://doi.org/10.1021/jp068802p)
  (collinear spin-DFTB / DFTB+ spin constants)
- DFTB.org / dftbparams mio-1-1 and 3ob-3-1; DFTB+ 24.1
- Roadmap: [`docs/roadmap/semiempirical.md`](../../roadmap/semiempirical.md) §2

## Electronic temperature

For a stretched molecule, the frontier levels can be close enough that both
contribute to the density. Set the electronic temperature in kelvin when
constructing the method. This temperature stays fixed during the solve and
does not thermostat the nuclei.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.ones(2, dtype=np.uint32),
            "x": np.array([0.0, 2.1]),
            "y": np.zeros(2),
            "z": np.zeros(2),
        }
    }
)
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "electronic"
d = atv.semiempirical.DFTB2(
    atv.semiempirical.DftbSkSet.mio,
    boundary=atv.semiempirical.DftbBoundary.cluster,
    electronic_temperature=3000.0,
)
d.set_convergence(1e-12)
forces = d.calc_forces(frame)
print(d.last_occupations(), d.last_electron_count(), d.last_entropy())
print(d.last_internal_energy(), d.last_energy(), frame.meta["energy"])
# DFTB+ Total Electronic energy in eV (without +U)
print(d.last_internal_energy() - d.last_e_rep() - d.last_e_disp())
```

The default 0 K retains integer filling. Positive temperatures require an
even electron count, singlet multiplicity, cluster boundary and Γ sampling.
Use mio or neutral threeob. Periodic dispersion, shell spin, +U and TD-DFTB
are incompatible with thermal filling. Molecular D3 contributes equally to
both energies. Restricted Γ occupations include both spins and sum to
`last_electron_count()`. Entropy is in units of Boltzmann's constant.
`last_internal_energy()` reports U and `last_energy()` reports F = U − TS,
both in the Frame's energy unit. Both `run` and `forces` publish F in Frame units and gross atomic charges
in electrons. Forces are the negative gradient of F at fixed temperature
and electron count.
