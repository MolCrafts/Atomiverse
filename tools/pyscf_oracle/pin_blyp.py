"""Print the molecular BLYP and unpolarized LibXC pins as JSON lines."""

import json

import numpy as np
import pyscf
from pyscf.dft import libxc

from benchmarks.scf.dft import pyscf_adapter, row

if __name__ == "__main__":
    versions = {"pyscf": pyscf.__version__, "libxc": libxc.libxc_version()}
    for task, name in [("energy", "water"), ("forces", "water_asymmetric")]:
        case = row("RKS", "BLYP", task, [name])
        oracle = next(p for p in case.participants if p.id == case.reference)
        result = pyscf_adapter(case, case.systems[0], oracle, 8)()
        print(
            json.dumps(
                {
                    **versions,
                    "row": case.id,
                    "system": name,
                    "settings": case.model,
                    **result["observables"],
                }
            )
        )
    for rho, sigma in [
        (0.8, 0.0),
        (0.4, 0.01),
        (0.2, 0.3),
        (1e-4, 1e-9),
        (1e-6, 1e-12),
    ]:
        x = np.array([[rho], [np.sqrt(sigma)], [0.0], [0.0]])
        for xc in ("GGA_X_B88,", ",GGA_C_LYP", "GGA_X_B88,GGA_C_LYP"):
            e, v, _, _ = libxc.eval_xc(xc, x, spin=0, deriv=1)
            print(
                json.dumps(
                    {
                        **versions,
                        "xc": xc,
                        "rho": rho,
                        "sigma": sigma,
                        "exc": float(e[0]),
                        "vrho": float(v[0][0]),
                        "vsigma": float(v[1][0]),
                    }
                )
            )
