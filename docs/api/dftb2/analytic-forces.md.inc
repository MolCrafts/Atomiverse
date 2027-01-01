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
\(E\). The check compares the analytic \(F\) with re-SCC central differences of
the same energy; there is no DFTB+ number for this geometry.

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
\(s\)/\(p\) blocks (`MioSketchPair::set_block_derivative`).

| Knob | Value |
| ---- | ----- |
| System | Isolated H₂O, **off-equilibrium** so \(\|F\|\neq 0\): O (0, 0, 0), H1 (1.05, 0, 0), H2 (−0.26, 1.00, 0) Å |
| Cell | Cubic 20 Å, `boundary = cluster` |
| Method | SCC-DFTB2, closed shell (`multiplicity = 1`, `charge = 0`), `DftbSkSet::MioSketch` |
| SCC | `tol = 1e-10` |
| Forces | requested by the driver |
| FD protocol | Central re-SCC energy-only, \(h=10^{-4}\) Å |

```cpp
cpu::Frame frame(3);   // geometry above; kAtom_atomic_number = Z
frame.box = cpu::Box::cubic(20.0);

cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::MioSketch,
                               cpu::semiempirical::DftbBoundary::cluster};
dftb.set_convergence(1e-10);

cpu::Evaluate eval;
eval.set_units("metal");  // Å, eV
eval.on(evaluate::Phase::evaluate).add(std::move(dftb));
eval.build();
eval.run(frame);
// Energy: frame.meta.get(kEnergy) [eV]; forces: kAtom_fx / fy / fz [eV/Å]
```

### Validation

| Quantity | Expected | Tol | Notes |
| -------- | -------: | --- | ----- |
| \(\|\sum_i F_{i,d}\|\) [eV/Å] | 0 | \(10^{-6}\) | Translation invariance, each Cartesian |
| \(F_{\mathrm{O},x}\) vs re-SCC FD [eV/Å] | identity | \(1\times10^{-5}\) | measured 2.5e-07 |
| \(F_{\mathrm{H1},y}\) vs re-SCC FD [eV/Å] | identity | \(1\times10^{-5}\) | measured 4.9e-09 |

The analytic path replaces \(6N\) full re-SCC force evaluations with **one**
post-SCC contraction of \(P\), \(W\), \(\partial H_0\), \(\partial S\),
\(\partial\gamma\), and \(\partial E_{\mathrm{rep}}\).

### Limitations

- This is not an absolute comparison with DFTB+ forces.
- Molecular cluster only here; periodic and open-shell analytic forces use
  the same assembly (see [`dftb2-periodic-forces`](#dftb2-periodic-forces),
  [`dftb2-spin-analytic-forces`](#dftb2-spin-analytic-forces)).
