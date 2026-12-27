# Molecular optB88 with original PW92

[Raw records](pins.jsonl) come from PySCF 2.15.1 and LibXC 7.2.2.
From the repository root, with the benchmark dependencies and those versions installed, run

```bash
PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B tools/pyscf_oracle/pin_optb88.py
```

The input deck is the point list in the driver and the RKS and UKS
`optb88vdw.sto3g` benchmark rows. Each molecular record repeats the geometry
in Å, charge, spin, basis, quadrature and SCF settings. The molecular pair is
`GGA_X_OPTB88_VDW,LDA_C_PW` (139 and 12). No nonlocal correlation, dispersion
or exact exchange enters these results. Scalar GPW retains its own parameters.

## Point convention

`rho_dx` lists two spin densities followed by their x derivatives in atomic
units. The y and z derivatives vanish. PySCF `dft/libxc.py:eval_xc` supplies
energy per electron and first derivatives. Multiply only the former by
the physical total density to obtain Ha/Bohr³. The three sigma derivatives
are ordered aa, ab, bb. Compare the first six combined records at absolute
1e-12, including the empty spin and vacuum. The last point (total density
2e-13) documents LibXC's distinct low-density behavior. The native vacuum
cutoff remains 1e-12 Bohr⁻³. Substituting PW_MOD changes the first energy
density from -0.41397393289971524 to -0.41397379729799416.

Exchange follows LibXC 7.2.2 `src/gga_x_b88.c` (`b88_optb88_values`).
For equal spin densities and equal squared gradients the two exchange
evaluations have identical inputs, so one evaluation supplies both sets
of derivatives and twice its energy. Correlation follows `src/lda_c_pw.c`
(`par_pw`), with the original three A coefficients and interpolation
curvature 1.709921. The local work is linear in the number of grid points.

## Molecular checks

The public benchmark adapters compare `run(frame)` and `forces(frame)`
against PySCF's `nr_rks` and `nr_uks` quadrature and the negative nuclear
gradients from `grad/rks.py` and `grad/uks.py` with grid response enabled.
Use absolute 1e-8 Ha for each total energy and 1e-6 Ha/Bohr for every
Cartesian force component. Water tests the restricted energy, asymmetric
water exercises all nine force components, and H₂⁺ and triplet O₂ cover
empty and occupied minority channels.

## Spherical basis force replay

For a nonsymmetric def2-SVP check, use the RKS force adapter with
`benchmarks.scf.hf.eight_water_chain()` and add
`numpy.random.default_rng(88).uniform(-0.007, 0.007, (24, 3))` Å to its
coordinates. Apply the molecular tolerances above to the energy and all
72 force components.

The one-electron derivative matrices use the same Cartesian-to-spherical
matrix C as the energy calculation. For each nuclear coordinate and
Cartesian derivative matrix D, compute one row
`r[l] = sum_k C[k,i] D[k,l]` and then `sum_l r[l] C[l,j]` for each j.
This gives the (i,j) element of CᵀDC because C is independent of nuclear
position. Both sums omit only exact zeros of C. For bounded shell angular
momentum each column has bounded support, so each matrix takes quadratic
work in the AO count and one row of scratch per worker.

## Convergence on 16 waters

[PySCF 2.15.1 and LibXC 7.2.2 output](chain16.jsonl) covers 48 atoms
and 384 spherical def2-SVP orbitals. Run this deck from the repository
root with 32 OpenMP and BLAS threads. Use the same energy bound and
compare all 144 force components with the molecular force bound above.

```python
import json
import numpy as np
import pyscf
from pyscf.dft import libxc
from benchmarks.scf.dft import pyscf_adapter, row

case = row("RKS", "OptB88VdW", "forces", ["water_chain16"], basis="def2-SVP")
system = case.systems[0]
xyz = np.array(system.positions_angstrom)
xyz += np.random.default_rng(88).uniform(-0.007, 0.007, xyz.shape)
system = system.model_copy(update={"positions_angstrom": xyz.tolist()})
ref = next(p for p in case.participants if p.id == case.reference)
result = pyscf_adapter(case, system, ref, 32)()
print(json.dumps(dict(version=f"{pyscf.__version__}/{libxc.libxc_version()}",
                      settings=result["metadata"]["resolved_settings"],
                      obs=result["observables"])))
```

For the public calculation use `atv_adapter` from the same module with
`case.participants[0]`. Both runs require convergence within 200 cycles
at 1e-12 Ha and 1e-8 orbital gradient. As in PySCF `dft/rks.py:energy_elec`,
the SCF energy uses one density P throughout. The core and Coulomb terms
are Tr(HP) and Tr(J[P]P)/2, with the grid term evaluated on P. Inserting
the next density into the traces alone introduces a first-order error
near convergence. Using the input density keeps both traces quadratic
in the number of orbitals and requires no additional Fock build.

For direct molecular KS builds the Coulomb engine updates J by contracting
the density change. A screened increment is absent from later accumulated
matrices too. The per-quartet screening threshold is 1e-16 to retain small
updates near convergence. The 1e-12 Ha energy test is unchanged.
