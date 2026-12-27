"""Print the PySCF side of the molecular PW86PBE benchmark as JSON Lines."""

import json

import pyscf
from pyscf.dft import libxc

from benchmarks.scf import bench_rks, bench_uks
from benchmarks.scf.dft import pyscf_adapter

if __name__ == "__main__":
    for row in bench_rks.SPEC.rows + bench_uks.SPEC.rows:
        if row.model["xc"] != "PW86PBE":
            continue
        oracle = next(p for p in row.participants if p.id == row.reference)
        for system in row.systems:
            result = pyscf_adapter(row, system, oracle, 1)()
            pin = {
                "row": row.id,
                "system": system.model_dump(mode="json"),
                "basis": row.model["basis"],
                "pyscf": pyscf.__version__,
                "libxc": libxc.libxc_version(),
                "settings": result["metadata"]["resolved_settings"],
                **result["observables"],
            }
            print(json.dumps(pin, allow_nan=False))
