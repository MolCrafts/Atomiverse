"""Print PySCF RHF CIS low-root chain pins in benchmark units."""

import json

import pyscf

from benchmarks.scf.bench_rhf_cis import SPEC
from benchmarks.scf.hf import pyscf_adapter

if __name__ == "__main__":
    for row in SPEC.rows:
        if not row.id.endswith("-low"):
            continue
        system, = row.systems
        oracle = next(p for p in row.participants if p.id == "pyscf.cpu")
        result = pyscf_adapter(row, system, oracle, threads=1)()
        print(json.dumps({
            "row": row.id,
            "pyscf": pyscf.__version__,
            "system": system.model_dump(mode="json"),
            "model": row.model,
            "observables": result["observables"],
        }, allow_nan=False), flush=True)
