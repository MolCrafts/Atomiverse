# Molecular PW86PBE

The external input is `tools/pyscf_oracle/pin_pw86pbe.py`. The six lines of
[pins.jsonl](pins.jsonl) record the full inputs and printed results from
PySCF 2.15.1 with LibXC 7.2.2. Regenerate from the repository root with

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python -B tools/pyscf_oracle/pin_pw86pbe.py
```

The RKS and UKS rows use Cartesian STO-3G and level-3 Treutler–Ahlrichs
quadrature with NWChem pruning, original Becke partitioning and Treutler
radius adjustment. PySCF's `dft/numint.py` integrates `GGA_X_PW86,GGA_C_PBE`
in `nr_rks` and `nr_uks`. Both gradient drivers use `get_vxc_full_response`.
Forces are the negative total energy derivatives, including moving weights.
The dilute-tail unit check also compares the mixed gradient derivative with
LibXC 7.2.2. For `u = A t²` and `q = 1/(1 + u + u²)`, the derivative of
`t²(1 + u)q` with respect to `t²` at fixed density is `(1 + 2u)q²`. This
form avoids subtracting nearly equal terms at large reduced gradients.
Absolute bounds are 1e-8 Ha on total energy and 1e-6 Ha/Bohr on each
Cartesian force component.

Replay with the Python package and benchmark dependencies installed.
The CPU adapter checks the selected functional and Frame publication.

```python
import json

import numpy as np
from benchmarks.scf import bench_rks, bench_uks
from benchmarks.scf.dft import atv_adapter

rows = bench_rks.SPEC.rows + bench_uks.SPEC.rows
for line in open("regressions/scf/pw86pbe/pins.jsonl"):
    pin = json.loads(line)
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
