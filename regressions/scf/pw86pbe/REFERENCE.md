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

## Exchange at a finite gradient

The mixed derivative cannot distinguish PW86 from PBE exchange. Check the
energy per volume at a finite gradient to absolute error $10^{-12}$ Ha/Bohr³.
PySCF 2.15.1 with LibXC 7.2.2 prints -0.327927993160438 for PW86 and
-0.3286527836975746 for PBE. Both use PBE correlation.

```python
import numpy as np
from pyscf.dft import libxc

rho = np.array([[[0.2], [0.25], [0], [0]], [[0.3], [0.125], [0], [0]]])
for exchange in ("PW86", "PBE"):
    exc = libxc.eval_xc(f"GGA_X_{exchange},GGA_C_PBE", rho, spin=1, deriv=1)[0]
    print(exchange, float(exc[0] * rho[:, 0, 0].sum()))
```

## Mixed derivative in dilute spin densities

[dilute.tsv](dilute.tsv) gives a label, two densities and the aa, ab and bb
gradient products in atomic units. [dilute.jsonl](dilute.jsonl) records
polarized LibXC 7.2.2 with default thresholds. From the repository root,
set `L` to the LibXC installation prefix and `B` to a scratch directory.

```bash
cc -std=c11 -O2 -I"$L/include" tools/libxc_oracle/pin_spin_pbe.c \
    -L"$L/lib" -Wl,-rpath,"$L/lib" -lxc -lm -o "$B/pin_spin_pbe"
case_dir=regressions/scf/pw86pbe
"$B/pin_spin_pbe" < "$case_dir/dilute.tsv" |
    jq -c 'select(.mode == "default")' > "$B/dilute.jsonl"
```

LibXC's `xc_gga_exc_vxc` returns energy per electron followed here by
derivatives of energy per volume. The mixed derivative is `output[4]`.
PBE exchange (101) contributes exactly zero at each point. PW86 exchange
also depends on each spin separately. Compare both native mixed derivatives
directly with PBE correlation (130) to absolute error $10^{-12}$, with no
relative allowance. The C++ batch check retains the combined absolute and
relative bounds on the large diagonal derivatives.

In the notation of the PBE gradient correction, let
$x=(\sigma_{aa}+2\sigma_{ab}+\sigma_{bb})/(4\phi^2 k_s^2 n^2)$,
$u=Ax$, $q=1/(1+u+u^2)$ and $r=(\beta/\gamma)x(1+u)q$.
At fixed densities the derivative of $x(1+u)q$ with respect to $x$ is
$(1+2u)q^2$. Applying this identity to $n\gamma\phi^3\log(1+r)$ gives

$$
v_{\sigma_{ab}} =
\frac{2n\beta\phi^3(1+2u)q^2}{4\phi^2 k_s^2 n^2(1+r)}.
$$

The factor of two comes from the mixed gradient product. Factoring before
evaluation avoids cancellation at large $u$. LibXC defines the equivalent
combined energy in `maple/gga_exc/gga_c_pbe.mpl` (`f_pbe_p`) and generates
the polarized derivatives in `src/maple2c/gga_exc/gga_c_pbe.c`.
