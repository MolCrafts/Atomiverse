"""Adaptive spin-string products on the PySCF hydrogen deck."""
import json
from pathlib import Path

from benchmarks.framework.specification import Check, Method, Row, System
from benchmarks.scf.hf import row

_deck = json.loads((Path(__file__).resolve().parents[2] /
                    "tools/pyscf_oracle/inputs/selected_ci.json").read_text())
_rhf = row("RHF", "sto3g.energy", "energy", "STO-3G", ["water"], guess="minao")
_rows = []
for label, (select, prune) in zip(
    ("minimal", "coarse", "medium", "default", "tight", "full"), _deck["cutoffs"], strict=True
):
    systems = []
    for name, xyz in _deck["hydrogen"].items():
        tiers = ["acceptance"]
        if name == "H2":
            tiers.append("smoke")
        if name == "H8" and label == "default":
            tiers.append("performance")
        systems.append(System(id=name, label=name, atomic_numbers=[1] * len(xyz),
                              positions_angstrom=xyz, tiers=tiers))
    if label == "default":
        # Extend the asymmetric chain by three dimers for the larger timing case.
        xyz = _deck["hydrogen"]["H8"] + [
            [0.04, 0.5, 8.1], [0.14, 0.6, 8.88], [0.8, 0.4, 10.0],
            [0.9, 0.4, 10.74], [0.3, 0.6, 12.1], [0.4, 0.5, 12.88],
        ]
        systems.append(System(id="H14", label="Asymmetric H14", atomic_numbers=[1] * len(xyz),
                              positions_angstrom=xyz, tiers=["performance"]))
    ci = dict(select_cutoff=select, ci_coeff_cutoff=prune, tol=1e-12, start_tol=3e-4,
              tol_decay_rate=0.3, level_shift=1e-3, max_space=12, max_cycle=100)
    _rows.append(Row(
        id=f"selected-ci.sto3g.{label}",
        label=f"Selected CI/STO-3G (selection {select} Ha, pruning {prune})",
        capability="post-hf.selected-ci.energy", task="energy",
        model={**_rhf.model, "conv_tol_grad": 1e-6, "correlation": "SelectedCI", "ci": ci},
        systems=systems, participants=[p for p in _rhf.participants if p.backend == "cpu"],
        reference=_rhf.reference,
        checks=[*_rhf.checks, *[
            Check(observable=spin, unit="bitmask", atol=0,
                  justification="Exact ordered orbital occupations in the selected spin product.")
            for spin in ("alpha", "beta")
        ]],
    ))

SPEC = Method(id="selected-ci", rows=_rows)

if __name__ == "__main__":
    from benchmarks.__main__ import method_main
    raise SystemExit(method_main(SPEC))
