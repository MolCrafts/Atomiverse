"""Check the public CPU MD result against LAMMPS and virtual work."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.md import (
    MD,
    FixEfield,
    FixShake,
    FixRattle,
    FixWallLJ93,
    FixWallLJ126,
    VirtualSites,
)
from atomiverse.md.integrator import VelocityVerlet

FIELD = np.array([0.2, -0.1, 0.05])
DX = 0.9572 * np.cos(np.deg2rad(104.52 / 2))
ALPHA = 0.15 / DX
PINS = list(
    map(json.loads, Path(__file__).with_name("pins.jsonl").read_text().splitlines())
)
WATER = np.array(PINS[0]["xyz"]).reshape(3, 3)


def check(actual, expected):
    expected = np.asarray(expected)
    error = np.abs(np.asarray(actual) - expected)
    assert np.all(error <= np.where(expected == 0, 1e-12, 1e-8 * np.abs(expected))), (
        actual,
        expected,
    )


def run(wall=None, field=False, constraint=None, direct=False):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(32.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    rows = np.array([2, 3, 0, 1])
    atoms.insert("tag", (rows + 1).astype(np.int32))
    atoms.insert("mass", np.array([15.9994, 1.008, 1.008, 0])[rows])
    atoms.insert("type_id", np.zeros(4, dtype=np.uint64))
    q = np.array([0, 0.52, 0.52, -1.04])
    if direct:
        q = np.r_[PINS[0]["forces"][::3], 0.0] / FIELD[0]
    atoms.insert("charge", q[rows])
    for axis, coord in zip("xyz", np.vstack([WATER, [1.0, 1.0, 1.0]]).T, strict=True):
        atoms.insert(axis, coord[rows])
    frame["atoms"] = atoms
    sim = MD(device="cpu", units="metal")
    sim.set_integrator(VelocityVerlet(0.0001))
    if constraint:
        bonds = molpy.Block()
        for key, values in (("atomi", [2, 2]), ("atomj", [3, 0]), ("type_id", [0, 0])):
            bonds.insert(key, np.array(values, dtype=np.uint32))
        frame["bonds"] = bonds
        fix = constraint(0.0001, tolerance=1e-12)
        fix.constrain_bond(0, 0.9572)
        sim.set_observer(fix)
    sites = VirtualSites()
    if wall and wall["case"] == "cross":
        sites.add_out_of_plane3(4, 1, 2, 3, 0.1, 0.1, -0.3)
    else:
        sites.add_weighted3(
            4, 1, 2, 3, sites.tip4p_alpha(0.15, 0.9572, np.deg2rad(104.52))
        )
    sim.set_observer(sites)
    if field:
        sim.on("post_force").add(FixEfield(*FIELD))
    if wall:
        face, *args = wall["walls"].split()
        cls = {"lj93": FixWallLJ93, "lj126": FixWallLJ126}[wall["style"]]
        surface = cls(
            "xyz".index(face[0]), -1 if face.endswith("lo") else 1, *map(float, args)
        )
        sim.set_observer(surface)
    snapshots = []
    for steps in (0, 1):
        sim.run(frame, steps)
        atoms = frame["atoms"]
        force = np.column_stack([atoms["f" + k] for k in "xyz"])[
            np.argsort(atoms["tag"])
        ]
        np.testing.assert_array_equal(force[3], 0.0)
        if wall and steps == 0:
            check(surface.last_reaction, wall["reaction"][0])
            check(force.sum(axis=0)["xyz".index(face[0])], -surface.last_reaction)
        snapshots.append((force[:3].copy(), frame.meta["energy"]))
    return snapshots


def test_field():
    pin = PINS[0]
    check(pin["off"], np.zeros(9))
    expected = np.array(pin["forces"]).reshape(3, 3)
    for i, (force, energy) in enumerate(run(field=True)):
        check(force, expected)
        check(force.sum(axis=0), np.zeros(3))
        if i == 0:
            check(energy, pin["pe"])
            torque = np.cross(WATER - WATER[0], force).sum(axis=0)
            check(torque, 2 * 0.52 * (DX - 0.15) * np.array([0, -FIELD[2], FIELD[1]]))
    for cls in (FixShake, FixRattle):
        for (actual, _), (direct, _) in zip(
            run(field=True, constraint=cls),
            run(field=True, constraint=cls, direct=True),
            strict=True,
        ):
            check(actual, direct)


def test_walls():
    for wall in PINS[1:]:
        raw = np.array(wall["forces"]).reshape(4, 3)
        load = raw[3]
        if wall["case"] == "cross":
            u, v = WATER[1:] - WATER[0]
            h1 = 0.1 * load - 0.3 * np.cross(v, load)
            h2 = 0.1 * load - 0.3 * np.cross(load, u)
        else:
            h1 = h2 = 0.5 * ALPHA * load
        expected = raw[:3] + np.stack([load - h1 - h2, h1, h2])
        force, energy = run(wall)[0]
        check(force, expected)
        check(energy, wall["pe"])
        if wall["case"] == "weighted":
            force, energy = run(wall, field=True)[0]
            check(force, expected + np.array(PINS[0]["forces"]).reshape(3, 3))
            check(energy, wall["pe"] + PINS[0]["pe"])


if __name__ == "__main__":
    test_field()
    test_walls()
    print("LAMMPS 20250722 field, constraints, walls and combined loads passed")
