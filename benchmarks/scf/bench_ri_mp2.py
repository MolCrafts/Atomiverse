"""Closed-shell fitted RHF and RI-MP2 with the same auxiliary basis."""
from benchmarks.framework.specification import Check, Method, Row
from benchmarks.scf.hf import eight_water_chain, row

_rhf = row("RHF", "def2svp.energy", "energy", "def2-SVP", ["water"])
_rhf.systems[0].tiers.insert(0, "smoke")

_all_electron = Row(
    id="ri_mp2.def2svp.energy",
    label="RI-JK RHF and RI-MP2/def2-SVP energy",
    capability="post-hf.ri-mp2.energy",
    task="energy",
    model={**_rhf.model, "correlation": "MP2", "frozen": 0,
           "ri": "JK", "aux_basis": "def2-universal-jkfit"},
    systems=[*_rhf.systems, eight_water_chain()],
    participants=[p for p in _rhf.participants if p.backend == "cpu"],
    reference=_rhf.reference,
    checks=[
        Check(observable=observable, unit="Ha", atol=1e-8, rtol=0,
              justification="Matched spherical bases and fitted RHF converged to 1e-12 Ha and 1e-8 gradient.")
        for observable in ("energy_hartree", "hf_energy_hartree", "correlation_energy_hartree",
                           "opposite_spin_energy_hartree", "same_spin_energy_hartree")
    ],
)
_frozen = _all_electron.model_copy(update={
    "id": "ri_mp2.def2svp.frozen.energy",
    "label": "Frozen-core RI-MP2/def2-SVP water energy",
    "model": {**_all_electron.model, "frozen": 1},
    "systems": _rhf.systems,
})
SPEC = Method(id="ri_mp2", rows=[_all_electron, _frozen])

if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
