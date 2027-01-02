## Limitations

- **H/B/C/N/O/F/P/S/Cl/Br/I tables only.** Unsupported \(Z\) throws.
  Lattice calculations, fitted solvents and nonzero spin polarization
  are limited to H, C, N, O, F, P and S.
- **Spin populations.** Both \(b\) and \(u\) must be
  nonnegative integers and \(b+u\) must fit the basis. An odd electron
  count with the default singlet raises an error. Set the spin multiplicity
  explicitly for open shells. Thermal smearing requires an isolated
  molecule with shared spatial orbitals. The symmetric singlet initial guess does
  not seed broken spin symmetry.
- **No dipole–quadrupole / quadrupole–quadrupole pair ranks** (not GFN2
  terms).
- ALPB, GBSA and CPCM-X require an isolated molecule. CPCM-X provides
  energies only, in water with integer occupations.
- sTDA is outside this method. GFN-FF is a separate classical force field.

Sibling methods: GFN0 is [`gfn0-xtb-forces`](semiempirical-gfn0-xtb.md#gfn0-xtb-forces) /
[`gfn0-xtb-analytic-hessian`](semiempirical-gfn0-xtb.md#gfn0-xtb-analytic-hessian);
GFN1 [`gfn1-xtb-organic`](semiempirical-gfn1-xtb.md#gfn1-xtb-organic) /
[`gfn1-xtb-forces`](semiempirical-gfn1-xtb.md#gfn1-xtb-forces).
IPEA energy / \(G\) / FD Hessian / VIP/VEA are [`ipea-xtb-small`](semiempirical-ipea-xtb.md#ipea-xtb-small) /
[`ipea-xtb-forces`](semiempirical-ipea-xtb.md#ipea-xtb-forces) /
[`ipea-xtb-analytic-hessian`](semiempirical-ipea-xtb.md#ipea-xtb-analytic-hessian) /
[`ipea-xtb-vip`](semiempirical-ipea-xtb.md#ipea-xtb-vip).
