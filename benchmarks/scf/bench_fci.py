"""Closed-shell full CI in the complete Cartesian STO-3G orbital space."""
from benchmarks.framework.specification import Check, Method, Row
from benchmarks.scf.hf import row

_rhf = row("RHF", "sto3g.energy", "energy", "STO-3G", ["he", "h2", "water"])
_participants = {p.id: p for p in _rhf.participants}
_dication = _rhf.systems[-1].model_copy(update={
    "id": "water_dication", "label": "Water dication", "charge": 2,
})

SPEC = Method(id="fci", rows=[Row(
    id="fci.sto3g.energy",
    label="Closed-shell full CI/STO-3G energy",
    capability="post-hf.fci.energy",
    task="energy",
    model={**_rhf.model, "correlation": "FCI"},
    systems=[*_rhf.systems, _dication],
    participants=[_participants["atv.cpu"], _participants["atv.cuda"], _participants["pyscf.cpu"]],
    reference="pyscf.cpu",
    checks=[
        Check(observable=name, unit="Ha", atol=1e-8,
              justification="Full-space PySCF direct_spin1 with fresh RHF converged to 1e-12 Ha.")
        for name in ("energy_hartree", "hf_energy_hartree", "correlation_energy_hartree")
    ],
)])

if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
