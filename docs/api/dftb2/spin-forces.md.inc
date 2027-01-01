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
[`spin-dftb2-o2`](#spin-dftb2-o2), with `calc_forces(frame)`.

### Settings and checks

O₂ at (0, 0, 0) and (1.30, 0, 0) Å, cubic 30 Å box, `boundary = cluster`,
`multiplicity = 3`, `set_spin(kDftbSpinConstantsPbeHa)`,
`tol = 1e-10`, `max_iter = 80`.

| Check | Tol |
| ----- | --- |
| \(\lvert\sum_i F_{i,d}\rvert\) per Cartesian | \(10^{-6}\) eV/Å |
| \(F_{0,x}\), \(F_{1,x}\) vs re-SCC central FD (\(h=10^{-4}\) Å) | 0.05 eV/Å |

Measured: \(E = -176.77425642\) eV, \(F_{0,x} = 4.91147291\) eV/Å
(re-SCC FD 4.91147232, \(\lvert d\rvert = 5.9\times10^{-7}\) eV/Å). DFTB+ 24.1
gives a total energy of
−6.4963341184 H = −176.774256878772 eV, \(F_{0,x} = +0.095512870310\) Ha/Bohr
= +4.9114692618 eV/Å; \(\lvert\Delta E\rvert = 4.6\times10^{-7}\) eV,
\(\lvert\Delta F_{0,x}\rvert = 3.6\times10^{-6}\) eV/Å. Homonuclear O₂ has
\(\Delta q\equiv 0\), so this does not exercise the charge-dependent
\(\gamma\) gradient.
