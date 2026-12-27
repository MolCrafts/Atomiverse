# Polar SCC-DFTB2 against DFTB+ 26.1

From the repository root, with Atomiverse and molpy installed and `MIO`
pointing to mio-1-1, run

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 python benchmarks/compare/dftb2-k/run.py \
    --executable "$(command -v dftb+)" --sk-dir "$MIO"
```

The default 3×3×3 replication of the polar reference cell has 648 atoms
and 1296 orbitals. Set `--repeat` to change the replication per axis.
Both sides evaluate the full spectrum at Γ and −1/3 along x, with weights
1/3 and 2/3. Each timed call evaluates energy, forces and stress together
from neutral charges. SCC uses a 1e-11 e charge residual, at most 200 steps
and six Anderson vectors with damping 0.3. There is no geometry relaxation
or separate energy or gradient stopping test.

The driver alternates five public Evaluate calls with five DFTB+ invocations.
Timing includes the native solver setup and DFTB+ process and file I/O.
Input generation, Python imports and parsing the output are outside the
timed intervals. Compare the best wall times. Accuracy uses the separate
24-atom [pin](../../../regressions/semiempirical/dftb2/REFERENCE.md#polar-multi-k-scc-dftb2).
