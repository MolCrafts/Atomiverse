"""All-electron and frozen-core canonical RMP2 through independent public engine calls."""
from benchmarks.framework.specification import Check, Method, Row
from benchmarks.scf.hf import eight_water_chain, row, systems

_rhf = row("RHF", "sto3g.energy", "energy", "STO-3G", ["water"])
_rhf.systems[0].tiers.insert(0, "smoke")
_participants = [p for p in _rhf.participants if p.id != "gpu4pyscf.cuda"]

_all_electron = Row(
    id="rmp2.sto3g.energy",
    label="Canonical RMP2/STO-3G energy",
    capability="post-hf.rmp2.energy",
    task="energy",
    model={**_rhf.model, "correlation": "MP2", "frozen": 0},
    systems=[*_rhf.systems, eight_water_chain()],
    participants=_participants,
    reference=_rhf.reference,
    checks=[
        Check(observable=observable, unit="Ha", atol=1e-6,
              justification="Live PySCF RHF and canonical MP2, with the existing water-chain energy tolerance.")
        for observable in ("energy_hartree", "hf_energy_hartree", "correlation_energy_hartree",
                           "opposite_spin_energy_hartree", "same_spin_energy_hartree")
    ],
)
_chain = systems("water_chain16")[0]
_waters = 11
_frozen = Row(
    id="rmp2.631gs.frozen.energy",
    label="Frozen-core RMP2/6-31G* energy",
    capability=_all_electron.capability,
    task="energy",
    model={**_all_electron.model, "basis": "6-31G*", "frozen": _waters},
    systems=[_chain.model_copy(update=dict(
        id=f"water_chain{_waters}", label="Eleven-water chain", tiers=["performance"],
        atomic_numbers=_chain.atomic_numbers[:3 * _waters],
        positions_angstrom=_chain.positions_angstrom[:3 * _waters],
    ))],
    participants=_participants,
    reference=_rhf.reference,
    checks=_all_electron.checks,
)
SPEC = Method(id="rmp2", rows=[_all_electron, _frozen])

if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
