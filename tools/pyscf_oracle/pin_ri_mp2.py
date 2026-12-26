"""Print fitted RHF and DFRMP2 water energies in Hartree as JSON Lines."""
import json

import pyscf

from benchmarks.scf.bench_ri_mp2 import SPEC
from benchmarks.scf.hf import pyscf_adapter


if __name__ == "__main__":
    row = SPEC.rows[0]
    oracle = next(p for p in row.participants if p.id == "pyscf.cpu")
    water = row.systems[0]
    for basis, mode, frozen in (("def2-SVP", "JK", 0), ("def2-SVP", "JK", 1),
                                ("def2-TZVP", "JK", 0), ("def2-SVP", "J", 0)):
        model = {**row.model, "basis": basis, "ri": mode, "frozen": frozen}
        case = row.model_copy(update={"model": model})
        result = pyscf_adapter(case, water, oracle, threads=8)()
        print(json.dumps({
            "pyscf": pyscf.__version__, "system": water.model_dump(), "model": model,
            "settings": result["metadata"]["resolved_settings"], "observables": result["observables"],
        }, allow_nan=False))
