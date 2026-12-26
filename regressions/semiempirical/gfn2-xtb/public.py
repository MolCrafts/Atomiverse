"""Check every signed GFN2 force component via the public Python Frame path."""

import json
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np

HARTREE_EV = 27.211386245988
ANGSTROM_BOHR = 1.8897261245650618
SPECIES = {"H": (1, 1.008), "C": (6, 12.011), "N": (7, 14.007), "O": (8, 15.999)}
ENERGY_TOL_EV = {
    "h2o_gfn2": 5e-4,
    "h2o_gfn2_offeq_grad": 1e-2,
    "h2o_gfn2_rotated_grad": 5e-4,
    "formamide_gfn2_grad": 5e-4,
}


def check(pin):
    name = pin["case"]
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    numbers, masses = zip(*(SPECIES[s] for s in pin["atoms"]))
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    atoms.insert("mass", np.array(masses))
    xyz = np.asarray(pin["xyz_bohr"]) / ANGSTROM_BOHR
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    method = atv.GFN2()
    method.with_forces = True
    atv.single_point(frame, method)
    if not 0 <= method.last_scc_residual < method.scc_tol:
        raise ValueError(f"{name}: SCC did not converge")

    forces = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
    reference = -np.array(pin["gradient_Eh_bohr"]) * HARTREE_EV * ANGSTROM_BOHR
    if reference.shape != (len(numbers), 3) or forces.shape != reference.shape:
        raise ValueError(f"{name}: incomplete force vector")
    delta = np.abs(forces - reference)
    de = abs(frame.meta["energy"] - pin["energy_Eh"] * HARTREE_EV)
    if not de <= ENERGY_TOL_EV[name] or not np.all(delta <= 1e-3):
        raise AssertionError(f"{name}: dE={de} eV, |dF|={delta} eV/Å")
    print(
        json.dumps(
            dict(
                case=name,
                xtb=pin["xtb"],
                iterations=method.last_scc_iterations,
                abs_dE_eV=de,
                max_dF_eV_A=delta.max(),
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    pending = set(ENERGY_TOL_EV)
    for line in Path(__file__).with_name("xtb.jsonl").read_text().splitlines():
        pin = json.loads(line)
        pending.remove(pin["case"])
        check(pin)
    if pending:
        raise ValueError(f"missing cases: {pending}")
