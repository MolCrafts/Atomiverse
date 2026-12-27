# Molecular PW92 correlation

[The records](pins.jsonl) come from PySCF 2.15.1 with LibXC 7.2.2.
Regenerate them from the repository root with the benchmark dependencies installed.

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B tools/pyscf_oracle/pin_pw92.py > regressions/scf/pw92/pins.jsonl
```

PySCF's `dft/libxc.py::eval_xc` requests first derivatives of
`LDA_C_PW` (12). The point records also give `LDA_C_PW_MOD` to distinguish
the coefficient sets. Compare energies per volume in Ha/Bohr³ and potentials
in Ha to absolute 1e-12. The inputs are total density or the two spin
densities in electrons/Bohr³. The energy density multiplies the returned
energy per particle by the original total density.

LibXC's `src/lda_c_pw.c` supplies `par_pw`, and `maple/lda_exc/lda_c_pw.mpl`
defines the three channels in `g` and their interpolation in `f_pw`.
For restricted input only the paramagnetic channel contributes. With
spin polarization the kernel uses the two floored densities to form
\(2n_\sigma/n\) directly, avoiding cancellation near an empty channel.
At or below machine epsilon the clipped fraction contributes zero derivative.
The analytic radial and spin derivatives give
\(v_{\alpha,\beta}=\epsilon-r_s\epsilon_{r_s}/3+(\pm1-\zeta)\epsilon_\zeta\).
Each point takes constant work and storage.

PySCF's `dft/numint.py` integrates the local potential in `nr_rks` and
`nr_uks`. The rows specify level-3 quadrature, moving-grid forces, MINAO,
zero small-density pruning, energy tolerance 1e-12, gradient tolerance 1e-8,
200 cycles and DIIS space 8 starting at cycle 1. Compare converged energies
to absolute 1e-8 Ha and each negative gradient to 1e-6 Ha/Bohr. The
16-water chain (384 orbitals) and a water monomer use spherical def2-SVP. The remaining rows
use Cartesian STO-3G.

Replay with the Python package and benchmark dependencies installed.
The CPU adapter checks the selected functional and Frame publication.

```python
import json

import numpy as np
from benchmarks.scf import bench_rks, bench_uks
from benchmarks.scf.dft import atv_adapter

rows = bench_rks.SPEC.rows + bench_uks.SPEC.rows
for line in open("regressions/scf/pw92/pins.jsonl"):
    pin = json.loads(line)
    if "row" not in pin:
        continue
    row = next(r for r in rows if r.id == pin["row"])
    system = next(s for s in row.systems if s.id == pin["system"]["id"])
    cpu = next(p for p in row.participants if p.id == "atv.cpu")
    result = atv_adapter(row, system, cpu, 1)()
    print(row.id, system.id)
    for check in row.checks:
        error = np.abs(
            np.asarray(result["observables"][check.observable]) - pin[check.observable]
        )
        print(check.observable, error.max())
        assert np.all(error <= check.atol)
```
