"""Replay integer spin and singlet GFN1 pins through the public Python API."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np
from check_thermal import check


def molecule(z, xyz):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(2 * np.ptp(xyz, axis=0).max() + 30)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(z, dtype=np.uint32))
    mass = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}
    atoms.insert("mass", np.array([mass[i] for i in z]))
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    return frame


if __name__ == "__main__":
    for archive, count in (("spin", 6), ("thermal", 16), ("thermal-spin", 16)):
        records = (
            Path(__file__).with_name(f"{archive}-pins.jsonl").read_text().splitlines()
        )
        if len(records) != count:
            raise ValueError(f"incomplete {archive} archive")
        for line in records:
            p = json.loads(line)
            frame = molecule(p["Z"], np.array(p["xyz_A"]).reshape(-1, 3))
            g = av.GFN1(p["charge"], p["uhf"] + 1, p["temperature_K"], device="cpu")
            g.scc_tol = 1e-11
            g.max_scc = 500
            g.run(frame)
            energy = frame.meta["energy"]
            force = g.forces(frame)
            np.testing.assert_allclose(
                [frame.meta["energy"], g.last_energy()], energy, rtol=0, atol=1e-10
            )
            np.testing.assert_array_equal(
                force,
                np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")]),
            )
            values = [
                energy,
                *force.flat,
                *g.last_occupations(),
                *g.last_charges(),
                g.last_electron_count(),
                g.last_entropy(),
                g.last_internal_energy(),
                g.last_scc_residual(),
            ]
            check(p, "GFN1 " + " ".join(map(str, values)))
            print(
                p["program"],
                p["case"],
                p["temperature_K"],
                g.last_scc_iterations(),
                *values,
            )
