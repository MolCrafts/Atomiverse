"""Print PySCF RHF energies for the eight-slot CDIIS acceptance geometries."""
import json
import math

import pyscf

from benchmarks.scf.bench_rhf_cdiis_chain import SPEC
from benchmarks.scf.hf import pyscf_adapter


if __name__ == "__main__":
    for case in SPEC.rows:
        oracle = next(p for p in case.participants if p.id == case.reference)
        for system in case.systems:
            if "acceptance" not in system.tiers:
                continue
            result = pyscf_adapter(case, system, oracle, threads=8)()
            energy = result["observables"]["energy_hartree"]
            settings = result["metadata"]["resolved_settings"]
            if not settings["converged"] or not math.isfinite(energy):
                raise ValueError(f"Invalid RHF energy for {case.id}/{system.id}")
            print(json.dumps(dict(pyscf=pyscf.__version__, row=case.id, system=system.id,
                                  basis=case.model["basis"], charge=system.charge, spin=system.spin,
                                  energy_hartree=energy, **settings), allow_nan=False), flush=True)
