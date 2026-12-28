"""Compare public PW energies, forces and stresses with the QE density pins."""

import json

import numpy as np

from benchmarks.periodic.adapters import STRESS_AU_IN_EV_ANG3
from benchmarks.periodic.pw_python import ROOT, catalogue, compare, solve


if __name__ == "__main__":
    (base,) = (pair for pair in catalogue() if pair[0].id == "pw.si2-rks.pbesol")
    pins = ROOT / "regressions/pw/density-cutoff/pins.jsonl"
    records = [json.loads(line) for line in pins.read_text().splitlines()]
    if [pin["case"] for pin in records] != [
        "default",
        "explicit",
        "dense",
        "skew",
        "automatic",
    ]:
        raise ValueError("Incomplete QE density cutoff pins")
    for pin in records:
        row, system = base
        if pin["case"] == "skew":
            cell = np.array(row.model["cell_vectors_angstrom"], dtype=float)
            cell[1, 0] = 0.4
            row = row.model_copy(
                update={"model": dict(row.model, cell_vectors_angstrom=cell.tolist())}
            )
        result = solve(
            row,
            system,
            ecutrho_ry=pin["ecutrho_ry"],
            automatic_grid=pin["case"] == "automatic",
        )
        errors = compare(
            row,
            result["observables"],
            dict(
                energy_hartree=pin["energy_ha"],
                forces_hartree_per_bohr=pin["forces_ha_bohr"],
                stress=(
                    np.array(pin["stress_ha_bohr3"]) * STRESS_AU_IN_EV_ANG3
                ).tolist(),
            ),
        )
        print(json.dumps(dict(case=pin["case"], errors=errors, **result)), flush=True)
