"""Time public singlet NACs against PySCF with one OpenMP and BLAS thread.

Run from the checkout with Atomiverse, molpy and PySCF installed. Set
ATV_LOG_FILE to capture per-solve CPU cycle counts. Seven waters give 490
singles, the largest chain within the 512-dimensional dense threshold used
by Atomiverse and the pin script. Both retain four roots and differentiate
pair (0, 1). Repeat zero warms both libraries.
"""

import json
import os
from pathlib import Path
import re
import runpy
import sys
from time import perf_counter

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import atomiverse as av
import numpy as np
import pyscf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
CASE = ROOT / "regressions/scf/tddft/tda-nac"
geometry = runpy.run_path(str(CASE / "check.py"))["geometry"]
overlap = runpy.run_path(str(CASE / "check_overlap.py"))["contracted_overlap"]

from tools.pyscf_oracle.pin_tda_nac import stencil


def main():
    n = 7
    z = [8, 1, 1] * n
    xyz = np.vstack(
        [
            np.array([[0, 0, 0], [0.92 + 0.007 * i, 0.12, 0.25], [-0.34, 0.81, 0.39]])
            + [3 * i, 0.1 * i, 0.2 * i]
            for i in range(n)
        ]
    )
    frame = geometry(z, xyz)
    mf = av.RHF("STO-3G", tol=1e-12, max_iter=200)
    mf.conv_tol_grad = 1e-10
    cis = av.TDA(mf)
    print(
        json.dumps(
            dict(
                atoms=len(z),
                threads=1,
                basis="Cartesian STO-3G",
                states=10 * n * n,
                roots=[0, 1],
                energy=1e-12,
                gradient=1e-10,
                density=None,
                max_cycles=200,
                load=os.getloadavg(),
            )
        ),
        flush=True,
    )
    timings = []
    for repeat in range(6):
        start = perf_counter()
        result = cis.nac_vectors(frame)
        cpu = perf_counter() - start
        cycles = None
        if log := os.getenv("ATV_LOG_FILE"):
            cycles = [
                int(k)
                for k in re.findall(r"\[scf\] iterations=(\d+)", Path(log).read_text())
            ]
            cycles = cycles[-(1 + 6 * len(z)) :]
        start = perf_counter()
        raw, info = stencil(z, xyz, [0.002], overlap=overlap)
        oracle = perf_counter() - start
        ref = (raw[0, :, 0, 1] - raw[0, :, 1, 0]) / 2
        ref *= np.sign(ref[abs(ref) > 1e-8][0])
        error = abs(ref - result.ravel()).max()
        print(
            json.dumps(
                dict(
                    repeat=repeat,
                    cpu=cpu,
                    cpu_cycles=cycles,
                    pyscf=pyscf.__version__,
                    t_oracle_s=oracle,
                    max_error=error,
                    **info,
                )
            ),
            flush=True,
        )
        if repeat:
            timings.append((cpu, oracle))
    cpu, oracle = np.min(timings, axis=0)
    print(json.dumps(dict(t_s=cpu, t_oracle_s=oracle, load=os.getloadavg())))


if __name__ == "__main__":
    main()
