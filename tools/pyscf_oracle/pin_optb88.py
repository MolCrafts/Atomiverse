"""Print molecular optB88 and spin-resolved LibXC point pins as JSON Lines."""

import json

import numpy as np
import pyscf
from pyscf.dft import libxc

from benchmarks.scf.bench_rks import SPEC as RKS
from benchmarks.scf.bench_uks import SPEC as UKS
from benchmarks.scf.dft import PYSCF_XC, pyscf_adapter


def main():
    versions = {"pyscf": pyscf.__version__, "libxc": libxc.libxc_version()}
    xc = PYSCF_XC["OptB88VdW"]
    for a, b, ga, gb in [
        (0.3, 0.3, 0, 0),
        (0.3, 0.3, 0.1, 0.1),
        (0.4, 0.1, 0.2, -0.1),
        (0.1, 0.4, -0.1, 0.2),
        (0.5, 0, 0.1, 0),
        (1e-16, 1e-16, 0, 0),
        (1e-13, 1e-13, 0, 0),
    ]:
        rho = np.array([[a, ga, 0, 0], [b, gb, 0, 0]])[:, :, None]
        record = {**versions, "rho_dx": [a, b, ga, gb]}
        for code in [*xc.split(","), xc, "GGA_X_OPTB88_VDW,LDA_C_PW_MOD"]:
            inputs = rho[:, :1] if code == "LDA_C_PW" else rho
            exc, vxc, *_ = libxc.eval_xc(code, inputs, spin=1, deriv=1)
            record[code] = {
                "energy_density": float(exc[0] * (a + b)),
                "vrho": vxc[0][0].tolist(),
                "vsigma": vxc[1][0].tolist() if len(vxc) > 1 else None,
            }
        print(json.dumps(record), flush=True)
    for item in RKS.rows + UKS.rows:
        if item.model["xc"] != "OptB88VdW":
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
