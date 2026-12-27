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
    parser.add_argument("--driver", choices=("evd", "default"), default="evd",
                        help="Use EVD (default) or leave the DIIS solve to PySCF as archived.")
    args = parser.parse_args()
    for row in SPEC.rows:
        if args.row and row.id != args.row:
            continue
        case = row.model_copy(deep=True)
        case.model["pyscf_diis_driver"] = None if args.driver == "default" else args.driver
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
                          energy_hartree=energy, pyscf_diis_driver=args.driver)
            for name in ("cartesian", "initial_guess", "diis_space", "diis_start_cycle",
                         "damping", "level_shift", "max_cycle", "conv_tol", "conv_tol_grad",
                         "iterations", "converged"):
                record[name] = settings[name]
            print(json.dumps(record, allow_nan=False), flush=True)
