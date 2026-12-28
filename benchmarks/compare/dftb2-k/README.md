# Periodic SCC-DFTB2 against DFTB+ 26.1

From the repository root, with Atomiverse and molpy installed and `MIO`
pointing to mio-1-1, run

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 python benchmarks/compare/dftb2-k/run.py \
    --executable "$(command -v dftb+)" --sk-dir "$MIO"
```

The default calls `DFTB2.forces(frame)` on 512 carbon atoms (2048 orbitals)
in a 4×4×4 supercell of cubic diamond with lattice constant 3.567 Å. A
0.01 Å displacement of one sublattice along x gives nonzero forces. Both
programs use mio-1-1, zero electronic temperature and the full spectrum on
a 2×2×2 Monkhorst–Pack mesh. Time reversal leaves four equally weighted
points (−¼, ±¼, ±¼). The driver reports energy and maximum force errors.
For carbon at every replication size the writer scales both coordinates and
lattice vectors by 0.529177249 / 0.529177210903 to match distances in Bohr.
Run `python regressions/semiempirical/dftb2/dftb2_carbon.py` to check the
[512-carbon pin](../../../regressions/semiempirical/dftb2/REFERENCE.md#displaced-diamond-multi-k-scc-dftb2),
including a separate call to `DFTB2.stress(frame)`.

Add `--water` for the 3×3×3 replication of the polar reference cell with 648 atoms
and 1296 orbitals. Set `--repeat` to change the replication per axis.
Both sides evaluate the full spectrum at Γ and −1/3 along x, with weights
1/3 and 2/3. Each timed call evaluates energy, forces and stress together
from neutral charges.

For both workloads, SCC uses a 1e-11 e charge residual, at most 200 steps
and six Anderson vectors with damping 0.3. There is no geometry relaxation
or separate energy or gradient stopping test.

After one excluded warm-up pair (trial −1), the driver alternates five public
solves with five DFTB+ invocations. Water uses `Evaluate.run(frame)`.
Timing includes the native solver setup and DFTB+ process and file I/O.
Input generation, Python imports and parsing the output are outside the
timed intervals. Compare the best wall times. Water accuracy uses the separate
24-atom [pin](../../../regressions/semiempirical/dftb2/REFERENCE.md#polar-multi-k-scc-dftb2).

For the real Γ solver, run the same water comparison with one point of
weight one. Both programs evaluate all 1296 orbitals for 648 atoms.

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 python benchmarks/compare/dftb2-k/run.py \
    --water --gamma --repeat 3 --executable "$(command -v dftb+)" --sk-dir "$MIO"
```

The stress error compares the nine mechanical tensor entries in eV/Å³.
The three off-diagonal values returned by `last_stress()` fill both triangles.

Use `--water --gamma --atm` for the same polar cell with DFTB3-D3(BJ)
parameters and ATM. The pair, coordination and three-body cutoffs are
40 Bohr. The GEN writer matches lengths in Bohr as for carbon. For this
case, if the first measured pair differs by more than a factor of three,
the driver reports that pair and stops.
