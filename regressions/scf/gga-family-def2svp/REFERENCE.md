# Molecular PBE variants with spherical def2-SVP

[The JSON Lines records](pyscf.jsonl) contain the inputs and direct output of
PySCF 2.15.1 for 12 benchmark rows. Regenerate them from the repository root
with PySCF, Pydantic and threadpoolctl installed.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m tools.pyscf_oracle.pin_gga_family > pyscf.jsonl
```

The selector reads the RKS and UKS declarations in `benchmarks/scf` and calls
`benchmarks.scf.dft.pyscf_adapter`. Each record gives the nuclear charges,
coordinates in Å, molecular charge, spin (Nα − Nβ), explicit LibXC ingredients,
requested model, resolved grid, AO count and SCF settings. The systems are water,
distorted water, doublet H₂⁺ and triplet O₂. The asymmetric geometry tests all
nine Cartesian force components away from zero.

PySCF's `scf.hf.kernel` uses the RKS or UKS `get_veff` and `energy_elec`
in `dft/rks.py` or `dft/uks.py`. The pure GGA terms use `nr_rks` or
`nr_uks` in `dft/numint.py`. The level-3 Treutler–Ahlrichs grid uses
NWChem pruning, Treutler radii adjustment, original Becke weights and no
small-density removal. The total energy includes nuclear repulsion.
Forces are the negative analytic nuclear gradient. With `grid_response=True`,
`get_vxc_full_response` in `grad/rks.py` and `grad/uks.py` includes both
the moving grid points and the changing partition weights.

The CPU KS iteration evaluates Tr(HP) + Tr(J[P]P)/2 + E_xc[P] + E_nuc
at a single input density P (the sum of both spin densities for UKS, with
spin-resolved XC). This matches the density convention of PySCF energy_elec.
Mixing the updated density into just the traces would introduce a first-order
error in the energy change near self-consistency. The traces cost O(N²) for
N basis functions and accumulate in extended precision where available.

[Replay the public comparison](../../../benchmarks/scf/README.md#molecular-density-functional-theory)
with zero relative tolerance. All 21 energies must agree within 1e-8 Ha and
each Cartesian component of the 12 force arrays within 1e-6 Ha/Bohr.
The adapter first checks the Frame energy within 1e-10 Ha and the returned
forces against the Frame columns within 1e-8 eV/Å.
