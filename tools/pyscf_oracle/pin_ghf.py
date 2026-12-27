"""Print the native PySCF results for the real GHF catalogue as JSON Lines."""

import json

import pyscf

from benchmarks.scf.bench_ghf import SPEC
from benchmarks.scf.hf import pyscf_adapter

if __name__ == "__main__":
    for row in SPEC.rows:
        oracle = next(p for p in row.participants if p.id == "pyscf.cpu")
        for system in row.systems:
            result = pyscf_adapter(row, system, oracle, 1)()
            print(json.dumps({
                "program": "PySCF", "version": pyscf.__version__, "row": row.id,
                "system": system.model_dump(mode="json"), "model": row.model,
                "observables": result["observables"],
                "settings": result["metadata"]["resolved_settings"],
            }, allow_nan=False))
