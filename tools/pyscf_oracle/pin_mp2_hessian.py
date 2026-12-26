"""Print the independent Cartesian MP2 Hessian acceptance decks as JSON Lines."""
import json
import sys
from contextlib import redirect_stdout

from benchmarks.scf.bench_mp2_hessian import SPEC, pyscf_hessian

if __name__ == "__main__":
    for row in SPEC.rows:
        for system in row.systems:
            if system.id in ("water", "water_asymmetric"):
                with redirect_stdout(sys.stderr):
                    pin = pyscf_hessian(system, row.model)
                print(json.dumps(dict(system=system.model_dump(), model=row.model,
                                      **pin), allow_nan=False), flush=True)
