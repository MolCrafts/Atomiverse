"""Public RHF counterpoise replay. Pass the JSON line from pin_counterpoise.py on stdin."""

import json
import math
import sys

import molpy
import numpy as np
from atomiverse import scf


def calculate(xyz, threads):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    waters = len(xyz) // 3
    for key, column in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("atomic_number", np.array([8, 1, 1] * waters, dtype=np.uint32))
    atoms.insert("mass", np.array([15.999, 1.008, 1.008] * waters))
    atoms.insert(
        "group_mask", np.repeat(np.array([1, 2], dtype=np.uint64), len(xyz) // 2)
    )
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(30 + float(np.ptp(xyz, axis=0).max()))
    method = scf.RHF("6-31G*", tol=1e-12, max_iter=200)
    method.set_threads(threads)
    method.init_guess = "hcore"
    method.conv_tol_grad = 1e-8
    method.conv_tol_dm = 0
    method.diis_space = 8
    method.diis_start_cycle = 1
    method.max_memory_mb = 4000
    return scf.Counterpoise().run(frame, method)


if __name__ == "__main__":
    pin = json.load(sys.stdin)
    r = calculate(pin["geometry_angstrom"], 8)
    names = (
        "e_dimer",
        "e_a",
        "e_b",
        "e_a_ghost",
        "e_b_ghost",
        "e_int_raw",
        "e_int_cp",
        "bsse",
    )
    values = {name: getattr(r, name) for name in names}
    print(
        json.dumps(dict(hartree=values, iterations=r.iterations), allow_nan=False),
        flush=True,
    )
    for name, value in values.items():
        if not math.isclose(value, pin["hartree"][name], abs_tol=1e-8, rel_tol=0):
            raise AssertionError(name)
    if r.bsse >= 0 or not math.isclose(
        r.e_int_cp, r.e_int_raw - r.bsse, abs_tol=1e-12, rel_tol=0
    ):
        raise AssertionError("signed BSSE")
