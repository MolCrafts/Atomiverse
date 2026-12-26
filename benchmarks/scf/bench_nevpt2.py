"""State-specific closed-shell SC-NEVPT2 in a CAS(2,2)."""
from benchmarks.framework.specification import Check, Method, Row
from benchmarks.scf.hf import row

SPEC = Method(id="nevpt2", rows=[Row(
    id=f"nevpt2.{key}.energy",
    label=f"SC-NEVPT2/CAS(2,2)/{basis}",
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
) for key, basis, names in [
    ("sto3g", "STO-3G", ["h2", "water"]),
    ("def2tzvppd", "def2-TZVPPD", ["h2"]),
] for reference in [row("RHF", f"{key}.energy", "energy", basis, names)]])

if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
