"""Print molecular HF inputs and independent PySCF results, one JSON object per workload."""

import json

from benchmarks.scf.hf import pyscf_adapter
from benchmarks.scf.hf_clean import selection


if __name__ == "__main__":
    specs, _, _ = selection()
    for spec in specs:
        for row in spec.rows:
            oracle = next(p for p in row.participants if p.id == row.reference)
            for system in row.systems:
                if "performance" not in system.tiers:
                    continue
                result = pyscf_adapter(row, system, oracle, 8)()
                meta = result["metadata"]
                print(
                    json.dumps(
                        dict(
                            pyscf=meta["package_version"],
                            threads=meta["requested_threads"],
                            row=row.id,
                            task=row.task,
                            system=system.model_dump(exclude={"tiers"}),
                            model=row.model,
                            settings=meta["resolved_settings"],
                            observables=result["observables"],
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )
