"""State-specific closed-shell SC-NEVPT2 in a CAS(2,2)."""
from benchmarks.framework.specification import Check, Method, Row
from benchmarks.scf.hf import row

_references = [
    row("RHF", "sto3g.energy", "energy", "STO-3G", ["h2", "water"]),
    row("RHF", "def2tzvppd.energy", "energy", "def2-TZVPPD", ["h2"]),
]
SPEC = Method(id="nevpt2", rows=[Row(
    id=reference.id.replace("rhf.", "nevpt2.", 1),
    label=f"SC-NEVPT2/CAS(2,2)/{reference.model['basis']}",
    capability="post-hf.nevpt2.energy",
    task="energy",
    model={**reference.model, "correlation": "NEVPT2", "ncas": 2, "nelecas": 2},
    systems=reference.systems,
    participants=[p for p in reference.participants if p.backend == "cpu"],
    reference="pyscf.cpu",
    checks=[
        Check(observable=name, unit="Ha", atol=1e-8,
              justification="Closed-shell RHF to 1e-12 Ha and CASSCF orbital gradient to 1e-8 Ha.")
        for name in ("energy_hartree", "hf_energy_hartree", "correlation_energy_hartree",
                     "casscf_correlation_hartree", "pt2_hartree")
    ],
) for reference in _references])

if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
