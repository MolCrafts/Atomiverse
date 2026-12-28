# Molecular PBE variants with spherical def2-SVP

[The JSON Lines records](pyscf.jsonl) contain the inputs and direct output of
PySCF 2.15.1 for 12 benchmark rows. Regenerate them from the repository root
with PySCF, Pydantic and threadpoolctl installed.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m tools.pyscf_oracle.pin_gga_family > regressions/scf/gga-family-def2svp/pyscf.jsonl
```

The selector reads the RKS and UKS declarations in `benchmarks/scf` and calls
`benchmarks.scf.dft.pyscf_adapter`. Each record gives the nuclear charges,
coordinates in Å, molecular charge, spin (Nα − Nβ), explicit LibXC ingredients,
requested model, resolved grid, AO count and SCF settings. The systems are water,
distorted water, doublet H₂⁺ and triplet O₂. PBEsol adds two closed-shell
water chains and the water–OH doublet. The asymmetric geometry tests all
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
with zero relative tolerance. All 27 energies must agree within 1e-8 Ha and
each Cartesian component of the 15 force arrays within 1e-6 Ha/Bohr.
The adapter first checks the Frame energy within 1e-10 Ha and the returned
forces against the Frame columns within 1e-8 eV/Å.

## Restricted PBEsol water chains

The first 12 and all 16 waters of the canonical HF fixture
`water_chain16` in `benchmarks/systems/hf.json` have 60 and 80 doubly occupied orbitals. Start each neutral
singlet from MINAO with eight-vector CDIIS and no damping. Require convergence
within 200 cycles at 1e-12 Ha in energy and 1e-8 in orbital gradient norm.
The force rows repeat SCF on fresh Frames and compare all 108 and 144
components with the negative PySCF gradient including grid response.

| Waters | Spherical AOs | PySCF 2.15.1 total (Ha) | Main cycle | ΔE (Ha) | Main gradient norm | Extra-cycle norm |
| --- | --- | --- | --- | --- | --- | --- |
| 12 | 288 | −912.1421299612932 | 13 | −9.095e-13 | 3.545e-9 | 3.601e-9 |
| 16 | 384 | −1216.1888628230279 | 13 | −9.095e-13 | 4.060e-9 | 3.917e-9 |

PySCF’s `scf.hf.get_grad` measures the occupied–virtual block 2 Cvirᵀ F Cocc.
The callback observes the last main cycle before the extra diagonalization
of the physical Fock. The total energy and `final_gradient_norm` include
that extra cycle. Atomiverse checks the full orthogonalized commutator.
For a closed-shell projector its two off-diagonal blocks give a norm √2
times the occupied–virtual norm. Both programs retain their own stopping
tests, so iteration counts can differ.

## PBEsol doublet on seven waters and OH

`water7_oh` keeps the first 23 atoms of the parallel water chain, removing
the negative-y hydrogen of water eight. The neutral system has 187 spherical
AOs. PySCF builds 259,776 grid points. Atomiverse discards points with
absolute quadrature weights at or below 1e-30 during grid construction.

PySCF 2.15.1 gives −607.405322580654 Ha and ⟨S²⟩ = 0.7515139268197046.
The α and β occupations sum to 40 and 39. The unrestricted determinant
need not be spin pure. Compare both energy and all 69 force components
from fresh MINAO starts, since convergence alone cannot identify a state.

In `scf.hf.kernel`, cycle 80 meets both thresholds with |ΔE| = 6.82e-13 Ha
and combined occupied–virtual gradient norm 9.17e-9. PySCF then diagonalizes
the physical Fock again. Its final norm is 1.26e-8, above the original 1e-8
but within PySCF's separate extra-cycle check. The pin records both norms
through `callback` and `post_kernel` without replacing either test.

## Spherical MINAO starting density

The initial density follows PySCF's `scf.hf.init_guess_by_minao` and
`scf.addons.project_mo_nr2nr`. With Cartesian-to-spherical coefficients C
and Cartesian cross-overlap B against the minimal basis, solve
S A = Cᵀ B using the spherical target overlap S. Only the target index
transforms. The projected density is A diag(occupations) Aᵀ, without
renormalization. This costs O(N³) once for a full-rank N-function basis.
Using the core Hamiltonian instead can lead to a different stationary
solution or extra iterations of both Coulomb and grid integration.

The water unit test checks the overlap trace and Frobenius norm of the
initial density to 1e-6, the Cartesian MINAO test tolerance.

```python
import numpy as np
import pyscf
from pyscf import gto, scf

mol = gto.M(
    atom="O 0 0 0.117; H 0 0.757 -0.468; H 0 -0.757 -0.468",
    unit="Angstrom",
    basis="def2-svp",
    cart=False,
    verbose=0,
)
dm = scf.hf.init_guess_by_minao(mol)
overlap = scf.hf.get_ovlp(mol)
print(pyscf.__version__, mol.nao, np.trace(dm @ overlap), np.linalg.norm(dm))
```

```text
2.15.1 24 9.986265399988273 3.1506766448927674
```
