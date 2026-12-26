"""State-specific closed-shell SC-NEVPT2 in a CAS(2,2)."""
from benchmarks.framework.specification import Check, Method, Row
from benchmarks.scf.hf import row

_rhf = row("RHF", "sto3g.energy", "energy", "STO-3G", ["h2", "water"])
SPEC = Method(id="nevpt2", rows=[Row(
    id="nevpt2.sto3g.energy",
    label="SC-NEVPT2/CAS(2,2)/STO-3G",
    capability="post-hf.nevpt2.energy",
    task="energy",
    model={**_rhf.model, "correlation": "NEVPT2", "ncas": 2, "nelecas": 2},
    systems=_rhf.systems,
    participants=[p for p in _rhf.participants if p.backend == "cpu"],
    reference="pyscf.cpu",
    checks=[
        Check(observable=name, unit="Ha", atol=1e-8,
              justification="Closed-shell RHF to 1e-12 Ha and CASSCF orbital gradient to 1e-8 Ha.")
        for name in ("energy_hartree", "hf_energy_hartree", "correlation_energy_hartree",
                     "casscf_correlation_hartree", "pt2_hartree")
    ],
)])

if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
