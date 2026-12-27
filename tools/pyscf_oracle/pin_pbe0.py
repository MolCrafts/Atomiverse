"""Print the molecular PBE0 campaign and exchange-disabled PySCF controls."""

import json

import pyscf
from pyscf.dft import libxc

from benchmarks.scf.bench_rks import SPEC as RKS
from benchmarks.scf.bench_uks import SPEC as UKS
from benchmarks.scf.dft import pyscf_adapter


def main():
    for row in RKS.rows + UKS.rows:
        if row.model["xc"] != "PBE0":
            continue
        reference = next(p for p in row.participants if p.id == row.reference)
        control = row.model_copy(
            update={"model": {**row.model, "pyscf_xc": "0.75*GGA_X_PBE,GGA_C_PBE"}}
        )
        for case, label, expected in [
            (row, "PBE0", 0.25),
            (control, "exchange_disabled", 0.0),
        ]:
            for system in case.systems:
                result = pyscf_adapter(case, system, reference, 1)()
                settings = result["metadata"]["resolved_settings"]
                fraction = libxc.hybrid_coeff(settings["xc"], spin=system.spin)
                if fraction != expected:
                    raise ValueError(f"{case.id}: unexpected HF fraction {fraction}")
                record = {
                    "pyscf": pyscf.__version__,
                    "row": case.id,
                    "variant": label,
                    "system": system.model_dump(mode="json"),
                    "basis": case.model["basis"],
                    "hf_fraction": fraction,
                    "settings": settings,
                    "observables": result["observables"],
                }
                print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
