"""Check public velocity Verlet against the single-rank LAMMPS fix nve pins."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

PINS = [
    json.loads(line)
    for line in Path(__file__).with_name("verlet-lammps.jsonl").read_text().splitlines()
]
LENGTH = 10.0
MASS = np.array([1.0, 2.0, 1.0, 2.0])


def replay(chunks, dt=0.005):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.meta["energy"] = 999.0
    frame.box = molpy.Box.cube(LENGTH)
    atoms = molpy.Block()
    rows = [2, 0, 3, 1]
    atoms.insert("tag", np.arange(1, 5, dtype=np.int32)[rows])
    atoms.insert("type_id", np.array([1, 2, 1, 2], dtype=np.uint32)[rows])
    atoms.insert("mass", MASS[rows])
    for dim, axis in enumerate("xyz"):
        for key, prefix in (("x", ""), ("v", "v")):
            atoms.insert(prefix + axis, np.array(PINS[0][key][dim::3])[rows])
        atoms.insert("i" + axis, np.zeros(4, dtype=np.int32))
        atoms.insert("f" + axis, np.full(4, 999.0))
    frame["atoms"] = atoms
    sim = av.MD(device="cpu", units="lj")
    sim.set_integrator(av.VelocityVerlet(dt))
    sim.set_neighbor(av.NeighborList(2.5, 0.3))
    sim.set_evaluator(av.PairLJCut(1.0, 1.0, 2.5, energy_shift=True))
    endpoints = {}
    step = 0
    for count in chunks:
        sim.run(frame, count)
        step += count
        pin = PINS[step]
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        np.testing.assert_array_equal(atoms["tag"][order], pin["ids"])
        x, image, v, force = [
            np.column_stack([atoms[prefix + axis] for axis in "xyz"])[order]
            for prefix in ("", "i", "v", "f")
        ]
        x = x + LENGTH * image
        expected = np.reshape(pin["x"], (-1, 3)) + LENGTH * np.reshape(
            pin["image"], (-1, 3)
        )
        pe = frame.meta["energy"]
        ke = frame.meta["kinetic"] if step else 0.5 * np.sum(MASS[:, None] * v**2)
        energies = [pe, ke, pe + ke]
        for key, actual, reference in (
            ("x", x, expected),
            ("v", v, np.reshape(pin["v"], (-1, 3))),
            ("f", force, np.reshape(pin["f"], (-1, 3))),
            ("energy", energies, [pin["pe"], pin["ke"], pin["etotal"]]),
        ):
            assert np.isfinite([actual, reference]).all(), (step, key)
            trajectory = key in ("x", "v")
            np.testing.assert_allclose(
                actual,
                reference,
                atol=1e-8 if trajectory and step else 0,
                rtol=0 if trajectory else 1e-8,
                err_msg=f"step {step} {key}",
            )
        endpoints[step] = (x, v, force, energies)
        if step == 1:
            assert x[0, 0] > LENGTH and x[3, 0] < 0
        if step == 20:
            assert image[0, 0] == 1 and image[3, 0] == -1
    return endpoints


if __name__ == "__main__":
    assert [p["step"] for p in PINS] == list(range(21))
    assert all(p["version"] == 20250722 and p["ids"] == [1, 2, 3, 4] for p in PINS)
    assert PINS[1]["nbuild"] == 0 and PINS[-1]["nbuild"] > 0
    uninterrupted = {n: replay([n])[n] for n in (1, 7, 20)}
    for schedule in ([0] + [1] * 20, [7, 13]):
        states = replay(schedule)
        for step in states.keys() & uninterrupted.keys():
            for actual, expected in zip(states[step], uninterrupted[step]):
                np.testing.assert_array_equal(
                    actual, expected, err_msg=f"split step {step}"
                )
        print("Matched LAMMPS 20250722", schedule)
    try:
        replay([1], dt=0.006)
    except AssertionError as error:
        if "step 1 x" not in str(error):
            raise
        print("Wrong timestep rejected at step 1 drift")
    else:
        raise AssertionError("Wrong timestep unexpectedly matched")
