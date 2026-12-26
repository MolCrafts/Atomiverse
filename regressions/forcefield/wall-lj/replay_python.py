"""Replay the fixed LJ wall archive with public Python drivers."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import Evaluate
from atomiverse.md import MD, FixWallLJ93, FixWallLJ126
from atomiverse.md.integrator import VelocityVerlet

WALLS = {"lj93": FixWallLJ93, "lj126": FixWallLJ126}
# eV/Å per amu, converted to Å/ps² using core/physical_units.h.
METAL_IMPULSE = 1.602176634e-19 * 6.02214076e23 * 0.1


def replay(pin, include_cutoff=False):
    xyz = np.asarray(pin["xyz"], dtype=float)
    n = len(xyz)
    dynamics = pin["case"] == "md"
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(32.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    atoms.insert("type_id", np.zeros(n, dtype=np.uint64))
    mass = 39.948
    if dynamics:
        mass *= METAL_IMPULSE / pin["ftm2v"]
    atoms.insert("mass", np.full(n, mass))
    for axis, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, column.copy())
        atoms.insert("v" + axis, np.zeros(n))
    frame["atoms"] = atoms

    if dynamics:
        driver = MD(units="metal")
        driver.set_integrator(VelocityVerlet(0.001))
        driver.set_thermo(1)
    else:
        driver = Evaluate(units="metal")
    walls = []
    fields = iter(pin["walls"].split())
    for face, plane, epsilon, sigma, cutoff in zip(*[fields] * 5, strict=True):
        rc = float(cutoff)
        if include_cutoff:
            rc = np.nextafter(rc, np.inf)
        wall = WALLS[pin["style"]](
            "xyz".index(face[0]),
            -1 if face.endswith("lo") else 1,
            float(plane),
            float(epsilon),
            float(sigma),
            float(rc),
        )
        driver.set_evaluator(wall)
        walls.append(wall)
    try:
        if dynamics:
            driver.run(frame, 1)
        else:
            driver.run(frame)
    except RuntimeError as error:
        if "error" in pin and pin["error"] in str(error):
            return
        raise
    if "error" in pin:
        raise AssertionError("contact accepted")

    atoms = frame["atoms"]
    rows = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][rows], np.arange(1, n + 1))
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    virial = np.asarray(pin["pressure"]) * pin["volume"] / 1602176.5
    checks = {
        "forces": (forces[rows].ravel(), pin["forces"]),
        "energy": (frame.meta["energy"], pin["pe"]),
        "reaction": ([wall.last_reaction for wall in walls], pin["reaction"]),
        "virial": (frame.meta["stress"], virial),
    }
    if dynamics:
        checks["position"] = ([atoms[a][0] for a in "xyz"], pin["position"])
        checks["velocity"] = ([atoms["v" + a][0] for a in "xyz"], pin["velocity"])
    for name, (value, expected) in checks.items():
        label = f"{pin['style']} {pin['case']} {name}"
        if not np.isfinite(value).all() or not np.isfinite(expected).all():
            raise AssertionError(label)
        np.testing.assert_allclose(value, expected, rtol=1e-8, atol=0, err_msg=label)


if __name__ == "__main__":
    pins = Path(__file__).with_name("lammps-20250722.jsonl")
    for style in WALLS:
        cases = [
            p
            for p in map(json.loads, pins.read_text().splitlines())
            if p["style"] == style
        ]
        assert len(cases) == 41 and all(p["version"] == 20250722 for p in cases)
        for case in cases:
            replay(case)
        cut = next(p for p in cases if p["case"] == "xlo/cut")
        try:
            replay(cut, include_cutoff=True)
        except AssertionError as error:
            if f"{style} xlo/cut forces" not in str(error):
                raise
        else:
            raise AssertionError("cutoff control unexpectedly passed")
        print(f"LAMMPS 20250722 {style}: 41 passed, inclusive cutoff rejected")
