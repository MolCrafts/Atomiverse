"""Adaptive spin-string products on the PySCF hydrogen deck."""

import json
from pathlib import Path

from benchmarks.framework.specification import Check, Method, Row, System
from benchmarks.scf.hf import row, systems

_deck = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "tools/pyscf_oracle/inputs/selected_ci.json"
    ).read_text()
)
_rhf = row("RHF", "sto3g.energy", "energy", "STO-3G", [], guess="minao")
_rows = []
for label, (select, prune) in zip(
    ("minimal", "coarse", "medium", "default", "tight", "full"),
    _deck["cutoffs"],
    strict=True,
):
    cases = []
    for name, xyz in _deck["hydrogen"].items():
        tiers = ["acceptance"]
        if name == "H2":
            tiers.append("smoke")
        if name == "H8" and label == "default":
            tiers.append("performance")
        cases.append(
            System(
                id=name,
                label=name,
                atomic_numbers=[1] * len(xyz),
                positions_angstrom=xyz,
                tiers=tiers,
            )
        )
    if label == "default":
        cases.extend(systems("H14"))
    ci = {
        "select_cutoff": select,
        "ci_coeff_cutoff": prune,
        "tol": 1e-12,
        "start_tol": 3e-4,
        "tol_decay_rate": 0.3,
        "level_shift": 1e-3,
        "max_space": 12,
        "max_cycle": 100,
    }
    _rows.append(
        Row(
            id=f"selected-ci.sto3g.{label}",
            label=f"Selected CI/STO-3G (selection {select} Ha, pruning {prune})",
            capability="post-hf.selected-ci.energy",
            task="energy",
            model={
                **_rhf.model,
                "conv_tol_grad": 1e-6,
                "correlation": "SelectedCI",
                "ci": ci,
            },
            systems=cases,
            participants=[
                p for p in _rhf.participants if p.backend == "cpu" or p.id == "atv.cuda"
            ],
            reference=_rhf.reference,
            checks=[
                *_rhf.checks,
                *[
                    Check(
                        observable=spin,
                        unit="bitmask",
                        atol=0,
                        justification="Exact ordered orbital occupations in the selected spin product.",
                    )
                    for spin in ("alpha", "beta")
                ],
            ],
        )
    )

SPEC = Method(id="selected-ci", rows=_rows)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main

    raise SystemExit(method_main(SPEC))
