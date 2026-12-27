"""Replay the two PySCF pins through the public NEVPT2 benchmark adapter."""
import json
from pathlib import Path

from benchmarks.scf.bench_nevpt2 import SPEC
from benchmarks.scf.hf import atv_adapter

row = SPEC.rows[0]
pins = Path(__file__).with_suffix(".jsonl").read_text().splitlines()
for system, line in zip(row.systems, pins, strict=True):
    pin = json.loads(line)
    assert system.id == pin["geom"]
    run = atv_adapter(row, system, row.participants[0], 1)
    result = run()
    dimensions = result["metadata"]["resolved_settings"]
    for key in ("ncas", "nelecas", "ncore", "nvirt"):
        assert dimensions[key] == pin[key]
    values = result["observables"]
    pt2 = values["pt2_hartree"]
    total = values["energy_hartree"]
    cas = values["hf_energy_hartree"] + values["casscf_correlation_hartree"]
    print(system.id, "PySCF", pin["pyscf"], "errors (Ha)", pt2 - pin["e_corr_ha"], total - pin["e_tot_ha"])
    assert abs(pt2 - pin["e_corr_ha"]) < 1e-8
    assert abs(total - pin["e_tot_ha"]) < 1e-8
    assert abs(cas - pin["e_casscf_ha"]) < 1e-8
    if system.id == "h2":
        assert pt2 == 0 and abs(total - cas) < 1e-10
    else:
        assert pt2 < 0
