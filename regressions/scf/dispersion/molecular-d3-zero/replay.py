"""Replay the isolated PBE-D3(0) pins through Python Evaluate."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np
from molpy.io import read_xyz

EV_PER_HARTREE = 27.211386245988
BOHR_PER_ANGSTROM = 1.8897261245650618

pins = [
    json.loads(line)
    for line in Path(__file__).with_name("pins.jsonl").read_text().splitlines()
]
atm = pins.pop()
assert atm["input"] == "triangle.xyz" and atm["parameters"]["s9"] == 1
assert len({pin["input"] for pin in pins}) == len(pins) == 10

driver = av.Evaluate(device="cpu", units="metal").set_evaluator(av.D3Zero())
controls = set()
for pin in pins:
    name = pin["input"]
    assert pin["parameters"]["s9"] == 0, name
    rows = pin["xyz_angstrom"]
    frame = read_xyz(("\n".join([str(len(rows)), name, *rows]) + "\n").encode())
    molpy.Element.fill_atomic_numbers(frame)
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(100)
    for shift in (0, 1.25):
        np.asarray(frame["atoms"]["y"])[:] += shift
        driver.run(frame)
        energy = frame.meta["energy"] / EV_PER_HARTREE
        forces = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
        gradient = -forces / EV_PER_HARTREE / BOHR_PER_ANGSTROM
        de = energy - pin["energy"]
        dg = gradient - pin["gradient"]
        print(
            json.dumps(
                dict(
                    input=name, shift=shift, energy_error=de, gradient_error=dg.tolist()
                )
            )
        )
        assert abs(de) <= 1e-8 and np.max(np.abs(dg)) <= 1e-6, name
        if name in ("atom.xyz", "cut60_outside.xyz"):
            assert energy == 0 and not forces.any(), name
        elif name.startswith("cut"):
            assert energy < 0 and abs(de) <= 1e-8 * abs(pin["energy"]), name
        if name == "triangle.xyz":
            assert abs(energy - atm["energy"]) > 1e-8
            controls.add("ATM")
        if name == "dimer.xyz":
            assert np.max(np.abs(-gradient - pin["gradient"])) > 1e-6
            controls.add("force sign")
assert controls == {"ATM", "force sign"}
