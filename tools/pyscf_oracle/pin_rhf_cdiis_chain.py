"""Print PySCF RHF energies for the eight-slot CDIIS acceptance geometries."""
import argparse
import json
import math

import pyscf

from benchmarks.scf.bench_rhf_cdiis_chain import SPEC
from benchmarks.scf.hf import pyscf_adapter


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", choices=[case.id for case in SPEC.rows])
    args = parser.parse_args()
    for case in SPEC.rows:
        if args.row and case.id != args.row:
            continue
        oracle = next(p for p in case.participants if p.id == case.reference)
        for system in case.systems:
            if "acceptance" not in system.tiers:
                continue
            result = pyscf_adapter(case, system, oracle, threads=8)()
            energy = result["observables"]["energy_hartree"]
            settings = result["metadata"]["resolved_settings"]
            if not settings["converged"] or not math.isfinite(energy):
                raise ValueError(f"Invalid RHF energy for {case.id}/{system.id}")
            record = dict(pyscf=pyscf.__version__, row=case.id, system=system.id,
                          basis=case.model["basis"], charge=system.charge, spin=system.spin,
                          energy_hartree=energy)
            for name in ("cartesian", "initial_guess", "diis_space", "diis_start_cycle",
                         "damping", "level_shift", "max_cycle", "conv_tol", "conv_tol_grad",
                         "iterations", "converged", "pyscf_diis_driver"):
                record[name] = settings[name]
            print(json.dumps(record, allow_nan=False), flush=True)
