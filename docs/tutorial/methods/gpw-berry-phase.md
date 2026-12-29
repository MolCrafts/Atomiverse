# GPW Berry-phase polarization

King–Smith–Vanderbilt (KSV) formal polarization of a periodic insulator on the
CPU GPW method: string meshes of k-points along each reciprocal lattice vector,
occupied link determinants between neighbouring k-points, and the electronic
polarization from the string-averaged Berry phase. `cpu::gpw::BerryPolarization`
(`set_strings`, `set_directions`) takes a built
`cpu::gpw::GpwDft` and the Frame and returns phases, electronic / ionic / total
fractional polarization and the dipole.

The example below is bulk diamond Si with collinear UKS
(`n_alpha = n_beta = 8`). Two exact symmetry results check it; CP2K supplies
the reference time. The linked record also has the closed-shell RKS result
(`n_occ = 8`).

Record of the comparison with the reference program: [`regressions/gpw/berry-phase/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/berry-phase).

## Common setup

- **System:** diamond Si, 4-atom body-centred tetragonal orthorhombic cell,
  \(a = 5.43\) Å, DZVP-MOLOPT-GTH / GTH-PBE-q4, `XCType::PADE`, 80 Ry density
  cutoff, SCF tol \(10^{-7}\) Ha; strings `k_perp = 1`, `k_string = 4`.
- **Exact results:** (1) centrosymmetric crystal ⇒ every ideal-Si \(p_i\) on the
  half-quantum lattice; (2) elemental crystal ⇒ Born effective charge
  \(Z^* = 0\) under a sublattice displacement (acoustic sum rule).
- **Oracle:** CP2K 2026.1 Quickstep `&MOMENTS PERIODIC`; matched geometry,
  MOLOPT, PADE, 80 Ry. The time comparison sets one string-mesh SCF + Berry
  direction against one CP2K ENERGY + MOMENTS job (1 MPI, OMP=8).
- **Scope:** insulators only (metallic smearing is rejected); orthorhombic
  cells.

## References

- King-Smith & Vanderbilt, *Phys. Rev. B* **47**, 1651 (1993)
- Spaldin, *J. Solid State Chem.* **195**, 2 (2012)

## periodic-berry-gpw-uks — Collinear UKS Berry-phase polarization, bulk Si {#periodic-berry-gpw-uks}

### Method

Per-spin occupied link determinants on the string meshes (dual-channel string
phases); electronic polarization
\(p^\mathrm{el}=(\varphi_\uparrow+\varphi_\downarrow)/2\pi\), wrap quantum 1.

```cpp
// frame: Si positions [Å], Z = 14 in kAtom_atomic_number, orthorhombic box [Å]
// Si: Kind with DZVP-MOLOPT-GTH and GTH-PBE-q4
GpwDft m{{Si}, /*cutoff_ry=*/80.0, cpu::xc::XCType::PADE};
m.set_spin(8, 8);
m.set_convergence(1e-7);
m.build(frame);
BerryPolarization berry;
berry.set_strings(/*k_perp=*/1, /*k_string=*/4);
auto r = berry.compute(m, frame);
```

### Validation

Measured \(Z^*=+0.0026\); ideal \(p=(0,0,0)\).

### Performance

One string-mesh direction (21.09 s) vs CP2K ENERGY+MOMENTS
(98.68 s), OMP=8, 1 MPI: \(T_\mathrm{atv}/T_\mathrm{cp2k} \approx 0.214\).

### Limitations

CP2K k-point PERIODIC moments are closed-shell only (2026.1), so the CP2K run is
Γ UKS Berry-phase moments (`LSD`).
