## Common setup

Two water geometries (Å), both closed shell, charge 0, in a cubic 20 Å cell.

| Atom | \(Z\) | near-eq \((x,y,z)\) | stretched \((x,y,z)\) |
| ---- | ----: | ------------------- | --------------------- |
| O | 8 | \((0.00, 0.00, 0.00)\) | \((0.00, 0.00, 0.00)\) |
| H1 | 1 | \((0.96, 0.00, 0.00)\) | \((\mathbf{1.10}, 0.00, 0.00)\) |
| H2 | 1 | \((-0.24, 0.93, 0.00)\) | \((-0.24, 0.93, 0.00)\) |

The **near-eq 0.96 Å** geometry is used by `gfn2-quadrupole-aes` and `gfn-xtb-analytic-hessian`. The **stretched**
geometry (O–H 0.96 → **1.10** Å, so \(\|F\|\neq 0\)) is used by
`gfn2-xtb-forces` and `gfn2-aes-fock`.

Units: \(E\) [eV] on `kEnergy`; \(\mathbf{R}\) [Å]; \(\mathbf{F}\) [eV/Å];
internals in Hartree / Bohr (tblite convention). Conversions:
\(a_0=1/1.8897261245650618\) Å (CODATA); Ha → eV public write
\(27.211386245988\) (CODATA-2018, `units::kHartreeInEv`); Ha → eV for table
ε \(27.21138505\) (xtb/tblite `kXtbEvInHartree`); forces
\(F=-\nabla E\times\) `units::kHartreePerBohrInEvPerAngstrom`.

```cpp
cpu::Frame frame(3);                 // one geometry above: kAtom_x/y/z, kAtom_atomic_number = Z
frame.box = cpu::Box::cubic(20.0);
```

Build with `-DATV_BUILD_SEMIEMPIRICAL=ON -DATV_BUILD_EVALUATE=ON`.
Enable `ATV_BUILD_PYTHON` for the Python example and `ATV_BUILD_VIB` for
the C++ Hessian section.
