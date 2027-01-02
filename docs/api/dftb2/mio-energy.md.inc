## dftb2-dftbplus-energy-pin — SCC-DFTB2 H₂ total energy vs DFTB+ / mio-1-1 {#dftb2-dftbplus-energy-pin}

```text
oracle: dftb+
oracle_version: 24.1
```

### Summary

SCC-DFTB2 on isolated H₂ at \(r(\mathrm{H–H}) = 0.74\) Å is compared with a
**DFTB+ 24.1** total energy obtained with the published **mio-1-1** `H-H.skf`.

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
energy reduces to band + repulsive.

| Piece | Source | DFTB+ input |
| ----- | ------------- | ----------- |
| H–H \(H_{ss}\), \(S_{ss}\) radial grids | `dftb_mio_sk_tables.h` (mio-1-1) | DFTB+ `H-H.skf` |
| H onsite \(E_s\), Hubbard \(U\) | `dftb_mio_tables.h` | mio-1-1 |
| Repulsive | mio-1-1 spline (static) | DFTB+ spline |

| Setting | Value |
| ------- | ----- |
| System | H₂, \(Z=1\), closed shell, charge 0 |
| \(r(\mathrm{H–H})\) | **0.74 Å** |
| Box | cubic 30 Å, `boundary = cluster` |
| SCC | `tol = 1e-8`, `max_iter = 50`; forces off |

```cpp
cpu::Frame frame(2);   // H (0,0,0), H (0.74,0,0) [Å]; kAtom_atomic_number = 1
frame.box = cpu::Box::cubic(30.0);

cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::MioSketch,
                               cpu::semiempirical::DftbBoundary::cluster};
dftb.set_convergence(1e-8);
dftb.set_max_iter(50);
dftb.calc_energy(frame);

const double E_eV = frame.meta.get(kEnergy);  // −18.36635052
```

### Validation

DFTB+ 24.1, mio-1-1, `SCC = Yes`, `SCCTolerance = 1e-8`,
`MaxAngularMomentum { H = "s" }`, Type2 SK names, dftbparams/mio `H-H.skf`.

| Quantity | Value | Unit |
| -------- | ----: | ---- |
| Total energy | −0.6749509324 | Ha |
| Total energy | **−18.36635052** | eV |
| Band energy | −0.6807883427 | Ha |
| Repulsive | +0.0058374104 | Ha |
| SCC energy | 0 (\(\Delta q = 0\)) | Ha |

The Atomiverse energy differs by about 3×10⁻⁹ eV. The unit test allows
5×10⁻³ eV.

### Limitations

This covers H–H only, where \(\Delta q = 0\) and \(\gamma_{AB}\) never enters
the energy. The H₂O comparison of the reference record covers a polar molecule,
[`dftb2-3ob-organic`](#dftb2-3ob-organic) the 3ob set.
