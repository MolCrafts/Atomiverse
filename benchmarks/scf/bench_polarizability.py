"""Static RHF dipole response against independent PySCF field calculations."""

import json
from pathlib import Path

from benchmarks.framework.specification import Check, Method, System
from benchmarks.scf.hf import eight_water_chain, row, systems

_deck = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "tools/pyscf_oracle/inputs/rhf-polarizability.json"
    ).read_text()
)
_rows = []
for case in _deck["cases"]:
    system = System(
        id=case["id"],
        label=case["id"],
        atomic_numbers=[z for z, _ in case["atom"]],
        positions_angstrom=[xyz for _, xyz in case["atom"]],
        tiers=["smoke", "acceptance"] if case["id"] == "water" else ["acceptance"],
    )
    entry = row(
        "RHF", "polarizability." + case["id"], "polarizability", case["basis"], []
    )
    entry.capability = "hf.polarizability"
    entry.systems = [system]
    entry.model.update(
        conv_tol=1e-14,
        conv_tol_grad=1e-10,
        directions=_deck["directions"],
        step=_deck["step"],
    )
    entry.participants = [p for p in entry.participants if p.id != "gpu4pyscf.cuda"]
    entry.checks.append(
        Check(
            observable="dipole_response",
            unit="a.u.",
            atol=1e-5,
            justification="Three Cartesian and two oblique dipole derivatives from independent fields.",
        )
    )
    _rows.append(entry)
_chain = _rows[0].model_copy(deep=True)
_chain.id = "rhf.polarizability.chains"
_chain.systems = [eight_water_chain(), *systems("water_chain16")]
for chain in _chain.systems:
    chain.tiers = ["performance"]
_chain.checks[0].atol = 1e-6
_rows.append(_chain)
SPEC = Method(id="polarizability", rows=_rows)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
