#!/usr/bin/env python3
"""Print canonical RMP2 pins with python -m tools.pyscf_oracle.pin_rmp2."""
import json

import pyscf

from benchmarks.scf.bench_rmp2 import SPEC
from benchmarks.scf.hf import pyscf_adapter


if __name__ == "__main__":
    row = SPEC.rows[0]
    oracle = next(p for p in row.participants if p.id == "pyscf.cpu")
    water = row.systems[0]
    cases = [(row, system) for system in row.systems]
    for basis, frozen in (("STO-3G", 1), ("6-31G*", 1), ("6-31G*", 0)):
        model = {**row.model, "basis": basis, "frozen": frozen}
        cases.append((row.model_copy(update={"model": model, "systems": [water]}), water))

    for case, system in cases:
        result = pyscf_adapter(case, system, oracle, threads=8)()
        print(json.dumps({
            "pyscf": pyscf.__version__, "system": system.model_dump(),
            "model": case.model, "observables": result["observables"],
        }, allow_nan=False))
