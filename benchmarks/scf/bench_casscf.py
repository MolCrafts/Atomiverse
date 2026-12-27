"""Closed-shell CASSCF(2,2) in the Cartesian STO-3G orbital space."""
from benchmarks.framework.specification import Check, Method, Row
from benchmarks.scf.hf import row

_rhf = row("RHF", "sto3g.energy", "energy", "STO-3G", ["h2", "water"])
_participants = {p.id: p for p in _rhf.participants}

SPEC = Method(id="casscf", rows=[Row(
    id="casscf.sto3g.energy",
    label="Closed-shell CASSCF(2,2)/STO-3G energy",
    capability="post-hf.casscf.energy",
    task="energy",
    model={**_rhf.model, "correlation": "CASSCF", "ncas": 2, "nelecas": 2,
           "orb_tol": 1e-8, "max_macro": 50},
    systems=_rhf.systems,
    participants=[_participants["atv.cpu"], _participants["pyscf.cpu"]],
    reference="pyscf.cpu",
    checks=[
        Check(observable=name, unit="Ha", atol=1e-8,
              justification="PySCF CASSCF with 1e-12 Ha RHF tolerance and 1e-8 orbital gradient target.")
        for name in ("energy_hartree", "hf_energy_hartree", "correlation_energy_hartree")
    ],
)])

if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
