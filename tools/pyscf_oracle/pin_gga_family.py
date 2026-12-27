"""Print the live def2-SVP PBE-family molecular benchmark references as JSONL."""

import json

from benchmarks.scf.bench_rks import SPEC as RKS
from benchmarks.scf.bench_uks import SPEC as UKS
from benchmarks.scf.dft import pyscf_adapter


if __name__ == "__main__":
    rows = [
        row
        for row in RKS.rows + UKS.rows
        if row.model["basis"] == "def2-SVP"
        and row.model["xc"] in {"PBEsol", "RevPBE", "RPBE"}
    ]
    cases = {(row.id, system.id) for row in rows for system in row.systems}
    if len({row.id for row in rows}) != 12 or len(cases) != 23:
        raise ValueError("Expected 12 distinct rows with 23 molecular GGA observations")
    for row in rows:
        oracle = next(p for p in row.participants if p.id == row.reference)
        for system in row.systems:
            result = pyscf_adapter(row, system, oracle, threads=1)()
            meta = result["metadata"]
            record = {
                "row": row.id,
                "system": system.model_dump(exclude={"label", "tiers"}),
                "model": row.model,
                "pyscf_version": meta["actual_engine_config"]["pyscf_version"],
                "resolved": meta["resolved_settings"],
                **result["observables"],
            }
            print(json.dumps(record, allow_nan=False), flush=True)
