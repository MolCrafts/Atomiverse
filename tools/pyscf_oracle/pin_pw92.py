"""Print molecular PW92 and spin-resolved LibXC point pins as JSON Lines."""

import json

import numpy as np
import pyscf
from pyscf.dft import libxc

from benchmarks.scf.bench_rks import SPEC as RKS
from benchmarks.scf.bench_uks import SPEC as UKS
from benchmarks.scf.dft import PYSCF_XC, pyscf_adapter


def main():
    versions = {"pyscf": pyscf.__version__, "libxc": libxc.libxc_version()}
    xc = PYSCF_XC["PW92"]
    for densities in [
        [0.6],
        [0.0],
        [np.nextafter(1e-15, 0)],
        [1e-15],
        [np.nextafter(1e-15, 1)],
        [1.5e-15],
        [0.3, 0.3],
        [0.4, 0.1],
        [0.1, 0.4],
        [0.5, 0],
        [0, 0.5],
        [100, 0],
        [0, 100],
        [0, 0],
        [1e-15, 0],
        [1e-13, 1e-13],
    ]:
        rho = np.asarray(densities, dtype=float)[:, None]
        record = {**versions, "rho": densities}
        for code in [xc, "LDA_C_PW_MOD"]:
            exc, vxc, *_ = libxc.eval_xc(code, rho, spin=len(densities) - 1, deriv=1)
            record[code] = {
                "energy_density": float(exc[0] * sum(densities)),
                "vrho": vxc[0][0].tolist(),
            }
        print(json.dumps(record, allow_nan=False), flush=True)
    for item in RKS.rows + UKS.rows:
        if item.model["xc"] != "PW92":
            continue
        reference = next(p for p in item.participants if p.id == item.reference)
        for system in item.systems:
            result = pyscf_adapter(item, system, reference, 1)()
            print(
                json.dumps(
                    {
                        **versions,
                        "row": item.id,
                        "system": system.model_dump(mode="json"),
                        "basis": item.model["basis"],
                        **result["metadata"]["resolved_settings"],
                        **result["observables"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
