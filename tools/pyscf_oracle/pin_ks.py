"""Print live PySCF pins for the molecular KS acceptance declarations."""

import json

import pyscf

from benchmarks.scf.bench_rks import SPEC as RKS
from benchmarks.scf.bench_uks import SPEC as UKS
from benchmarks.scf.dft import pyscf_adapter

if __name__ == "__main__":
    for spec in (RKS, UKS):
        for row in spec.rows:
            ref = next(p for p in row.participants if p.id == row.reference)
            for system in row.systems:
                if "acceptance" not in system.tiers:
                    continue
                result = pyscf_adapter(row, system, ref, 8)()
                pin = {
                    "program": "PySCF",
                    "version": pyscf.__version__,
                    "row": row.id,
                    "system": system.model_dump(),
                    "model": row.model,
                    **result,
                }
                print(json.dumps(pin, allow_nan=False), flush=True)
