## dftb2-3ob-organic — SCC-DFTB2 — CH₄ / 3ob-3-1 organic SK {#dftb2-3ob-organic}

```text
oracle: dftb+
oracle_version: 24.1
```

### Summary

SCC-DFTB2 total energy for isolated methane using the DFTB.org **3ob-3-1**
organic H/C/N/O tables, via `DFTB2{DftbSkSet::ThreeOb, DftbBoundary::cluster}`.
Atomiverse gives −87.86856823 eV, DFTB+ 24.1 −87.86856831 eV (pure SCC-DFTB2,
**no** ThirdOrder). 3ob was fitted with third-order corrections, so use
[DFTB3](semiempirical-dftb3.md) for its published accuracy.

### Method

```text
ParameterSet → SK → H/S → eigen → P → SCC(Hubbard, γ) → repulsive → E
```

**SK set — 3ob-3-1 organic CHNO** (Gaus, Goez, Elstner, *J. Chem. Theory
Comput.* **9**, 338 (2013); DOI
[10.1021/ct300849w](https://doi.org/10.1021/ct300849w)). The in-tree header
transcribes the DFTB.org `.skf` with 17 significant digits.

**ThreeOb Hamiltonian and overlap.** Each element pair has its own SK
cutoff. DFTB2 uses eight-point Lagrange interpolation on the pair's radial
grid, then a quintic polynomial that brings the integrals smoothly to zero
one bohr beyond the last grid point. Forces and stress use the analytic
derivatives of both polynomials.

For unlike heavy atoms, the two orbital orders use distinct tables. For
example, \(s_\mathrm{C}\)–\(p_\mathrm{O}\) uses C–O, while
\(p_\mathrm{C}\)–\(s_\mathrm{O}\) uses O–C with the bond direction reversed.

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
cpu::Frame frame(5);   // C and four H as above, s = 1.09 / std::sqrt(3.0)
frame.box = cpu::Box::cubic(20.0);

cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::ThreeOb,
                               cpu::semiempirical::DftbBoundary::cluster};
dftb.set_convergence(1e-10);
dftb.set_max_iter(80);
dftb.calc_energy(frame);

const double e_eV = frame.meta.get(kEnergy);  // [eV]
```

### Validation

DFTB+ 24.1 total energy −3.2291103259 Ha. Decomposition:

| Term | Ha | eV |
| ---- | --: | --: |
| Electronic | −3.1685644194 | −86.2210 |
| SCC | 0.0011039499 | 0.0300 |
| Repulsive | −0.0605459065 | −1.6475 |
| **Total** | **−3.2291103259** | **−87.8686** |

The Atomiverse energy is −87.86856823 eV; the check allows 0.05 eV. Methane
contains only C–H and H–H pairs, so this check cannot detect errors in the
ordered channels for unlike heavy atoms.

To reproduce the reference, run DFTB+ 24.1 with `SCC = Yes`, ThirdOrder off and
3ob-3-1 SK tables at \(r_{\mathrm{CH}}=1.09\) Å. Multiply the total energy
in hartree by 27.211386245988 to obtain eV.

### Performance

DFTB+ takes about 0.12 s for this molecule (single core, release).

### Limitations

- **DFTB2 + 3ob SK**, not DFTB3 accuracy for the 3ob training set.
- This molecular check covers the energy. The [periodic example](#periodic-3ob)
  uses the same tables for analytic forces and cell stress.
- Organic CHNO only; other 3ob extensions (S, P, …) are not in-tree.
- Related narrative: [ch17-semiempirical-am1](../ch17-semiempirical-am1.md)
  (NDDO/AM1, a different family).
