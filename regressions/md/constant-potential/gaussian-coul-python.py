"""Replay pin_gaussian_coul.py JSON Lines from stdin through public Evaluate."""

import json
import sys

import atomiverse as av
import molpy
import numpy as np


def evaluate(pin, widths, include_self, copies=1, crossing=False):
    size = len(pin["types"])
    n = size * copies
    cell = np.arange(n) // size
    xyz = 1.0 + 4 * np.column_stack((cell % 3, cell // 3 % 3, cell // 9))
    if size == 2:
        xyz[::2] += np.asarray(pin["d"], dtype=float)
    if crossing:
        xyz[:, 0] = [0.25, 11.5]

    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(pin["box"])
    atoms = molpy.Block()
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("mass", np.ones(n))
    atoms.insert(
        "charge", np.tile(np.array(pin["charges"][:size], dtype=float), copies)
    )
    atoms.insert("type_id", np.tile(np.array(pin["types"], dtype=np.uint32), copies))
    atoms.insert("tag", np.arange(n, dtype=np.int32))
    frame["atoms"] = atoms

    cutoff = pin["cutoff"]
    driver = av.Evaluate(device="cpu", units="metal")
    driver.set_neighbor(av.NeighborList(cutoff, 0.3))
    driver.set_evaluator(av.PairGaussianCoul(cutoff, widths, include_self=include_self))
    driver.run(frame)
    return frame


def check(actual, expected):
    expected = np.asarray(expected, dtype=float)
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Nonfinite observable")
    limit = np.where(expected == 0, 1e-12, 1e-9 * np.abs(expected))
    np.testing.assert_array_equal(np.shape(actual), expected.shape)
    if np.any(np.abs(actual - expected) > limit):
        raise AssertionError(f"{case} (include_self={setting}): {actual} != {expected}")


pins = {p["name"]: p for p in map(json.loads, sys.stdin) if "name" in p}
cases = [
    "unequal",
    "mixed",
    "reverse",
    "point",
    "diffuse",
    "isolated",
    "cut",
    "outside",
]
for case in [*cases, "replicas", "crossing", "empty"]:
    name = {"replicas": "unequal", "crossing": "unequal", "empty": "point"}.get(
        case, case
    )
    pin = pins[name]
    copies = 17 if case == "replicas" else 1
    widths = [] if case == "empty" else list(map(float, pin["widths"]))
    off = None
    for setting in (False, True):
        frame = evaluate(pin, widths, setting, copies, case == "crossing")
        energy = frame.meta["energy"]
        pair = frame.meta["energy_pair"]
        expected = copies * float(pin["on" if setting else "off"])
        check(energy, expected)
        check(pair, expected)
        if setting:
            check(energy - off, copies * float(pin["diagonal"]))
        else:
            off = energy
        atoms = frame["atoms"]
        tags = np.asarray(atoms["tag"])
        order = np.argsort(tags)
        size = len(pin["types"])
        np.testing.assert_array_equal(tags[order], np.arange(copies * size))
        forces = np.column_stack([atoms[key] for key in ("fx", "fy", "fz")])[order]
        force = np.asarray(pin["force0"], dtype=float)
        check(forces, np.tile([force, -force][:size], (copies, 1)))
        stress = np.asarray(frame.meta["stress"])
        check(stress, copies * np.asarray(pin["stress"], dtype=float))
        print(
            json.dumps(
                dict(
                    case=case,
                    include_self=setting,
                    energy=energy,
                    energy_pair=pair,
                    forces=forces.tolist(),
                    stress=stress.tolist(),
                )
            ),
            flush=True,
        )

try:
    evaluate(pins["isolated"], [0.0], False)
except IndexError as exc:
    if "atom type 1 has no Gaussian width" not in str(exc):
        raise
else:
    raise AssertionError("Accepted an isolated site outside the width table")
