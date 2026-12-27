"""Check physical outputs at the returned coordinates, including a shifted control."""

import json
import math
from pathlib import Path

import molpy
import numpy as np

from atomiverse.path import StringMethod
from pin_string_muller_brown import surface

pin = json.loads(Path(__file__).with_name("string_muller_brown.jsonl").read_text())
tol = pin["tolerances"]


def endpoint(point):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, value in zip("xyz", point):
        atoms.insert(key, np.array([value], dtype=float))
    frame["atoms"] = atoms
    return frame


def vector(frame, prefix=""):
    return [float(frame["atoms"][prefix + key][0]) for key in "xyz"]


def shifted(frame):
    energy, forces = surface(pin["coefficients"], *vector(frame))
    frame.meta["energy"] = energy + 1.0
    for key, value in zip(("fx", "fy", "fz"), forces):
        frame["atoms"][key] = np.array([value])


def replay(control):
    string = StringMethod(**pin["controls"])
    if control:
        string.set_force_fn(shifted)
    else:
        string.use_muller_brown()
    updates = string.run(*map(endpoint, pin["endpoints"]))
    assert 1 <= updates <= pin["controls"]["max_iter"]
    assert string.converged or updates == pin["controls"]["max_iter"]
    assert string.n_images == 21
    maximum = string.max_energy()
    assert abs(maximum - pin["saddle_energy"]) < tol["saddle"]
    energies = []
    errors = []
    for i in range(string.n_images):
        frame = string.image(i)
        point = vector(frame)
        assert all(map(math.isfinite, point))
        if i in (0, 20):
            assert math.dist(point, pin["endpoints"][i // 20]) < tol["endpoint"]
        energy, forces = surface(pin["coefficients"], *point)
        energies.append(energy)
        for actual, expected in zip(vector(frame, "f"), forces):
            assert abs(actual - expected) <= tol["force"]
        for value in (string.energy(i), frame.meta["energy"]):
            assert math.isfinite(value)
            errors.append(abs(value - energy))
    print(
        json.dumps(
            dict(
                formula=pin["formula"],
                python=pin["python"],
                control=control,
                images=string.n_images,
                updates=updates,
                converged=string.converged,
                max_energy=maximum,
                max_image_error=max(errors),
            )
        )
    )
    assert max(errors) <= tol["energy"], "per-image energy discrepancy"
    assert abs(maximum - max(energies)) <= tol["energy"]


replay(False)
try:
    replay(True)
except AssertionError as error:
    if str(error) != "per-image energy discrepancy":
        raise
else:
    raise AssertionError("shifted energy passed")
