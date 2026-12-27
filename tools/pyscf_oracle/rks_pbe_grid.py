"""Print moving-grid PBE energies and forces using the live benchmark model."""

import json

import pyscf

from benchmarks.scf.dft import pyscf_adapter, row

if __name__ == "__main__":
    case = row("RKS", "PBE", "forces", ["h2_stretched", "water", "water_asymmetric"])
    reference = next(p for p in case.participants if p.id == case.reference)
    for system in case.systems:
        result = pyscf_adapter(case, system, reference, 1)()
        print(
            json.dumps(
                {
                    "program": "PySCF",
                    "version": pyscf.__version__,
                    "system": system.model_dump(mode="json"),
                    "model": case.model,
                    "observables": result["observables"],
                }
            ),
            flush=True,
        )
