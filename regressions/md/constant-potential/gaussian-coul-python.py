"""Replay pin_gaussian_coul.py JSON Lines from stdin through public Evaluate."""

import argparse
import json
import sys

import atomiverse as av
import molpy
import numpy as np


def evaluate(device, pin, widths, include_self, copies=1, crossing=False):
    size = len(pin["types"])
    n = size * copies
    cell = np.arange(n) // size
    xyz = 1.0 + 4 * np.column_stack((cell % 3, cell // 3 % 3, cell // 9))
    if "xyz" in pin:
        xyz = np.asarray(pin["xyz"], dtype=float)
    elif size == 2:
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
    driver = av.Evaluate(device=device, units="metal")
    driver.set_neighbor(av.NeighborList(cutoff, 0.3))
    driver.set_evaluator(av.PairGaussianCoul(cutoff, widths, include_self=include_self))
    driver.run(frame)
    return frame


def check(actual, expected):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Nonfinite observable")
    limit = np.where(expected == 0, 1e-12, 1e-9 * np.abs(expected))
    np.testing.assert_array_equal(np.shape(actual), expected.shape)
    if np.any(np.abs(actual - expected) > limit):
        raise AssertionError(
            f"{device} {case} (include_self={setting}): {actual} != {expected}"
        )


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("device", nargs="?", choices=("cpu", "cuda", "both"), default="cpu")
selection = parser.parse_args().device
devices = ("cpu", "cuda") if selection == "both" else (selection,)
records = map(json.loads, sys.stdin)
plate = next(records)
pins = {p["name"]: p for p in records}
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
    off = {}
    for setting in (False, True):
        reference = None
        for device in devices:
            frame = evaluate(device, pin, widths, setting, copies, case == "crossing")
            atoms = frame["atoms"]
            tags = np.asarray(atoms["tag"])
            order = np.argsort(tags)
            size = len(pin["types"])
            np.testing.assert_array_equal(tags[order], np.arange(copies * size))
            forces = np.column_stack([atoms[key] for key in ("fx", "fy", "fz")])[order]
            values = {
                "energy": frame.meta["energy"],
                "energy_pair": frame.meta["energy_pair"],
                "forces": forces.tolist(),
                "stress": np.asarray(frame.meta["stress"]).tolist(),
            }
            energy = copies * float(pin["on" if setting else "off"])
            force = np.asarray(pin["force0"], dtype=float)
            expected = {
                "energy": energy,
                "energy_pair": energy,
                "forces": np.tile([force, -force][:size], (copies, 1)),
                "stress": copies * np.asarray(pin["stress"], dtype=float),
            }
            if setting:
                values["diagonal"] = values["energy"] - off[device]
                expected["diagonal"] = copies * float(pin["diagonal"])
            else:
                off[device] = values["energy"]
            print(
                json.dumps(
                    dict(device=device, case=case, include_self=setting, **values)
                ),
                flush=True,
            )
            for key, target in expected.items():
                check(values[key], target)
                if reference is not None:
                    check(values[key], reference[key])
            reference = values

case, setting = "five_site", True
geometry = {
    "box": 100,
    "cutoff": 40,
    "types": [1, 1, 1, 1, 0],
    "charges": [0.25, 0.25, -0.25, -0.25, 1],
    "xyz": [[0, 0, 0], [2, 0, 0], [0, 0, 10], [2, 0, 10], [1, 0, 5]],
}
reference = None
for device in devices:
    frame = evaluate(device, geometry, [0, 1], setting)
    energies = [frame.meta[k] for k in ("energy", "energy_pair")]
    print(
        json.dumps(
            {
                "device": device,
                "case": case,
                "energy": energies[0],
                "energy_pair": energies[1],
            }
        ),
        flush=True,
    )
    check(energies, [float(plate["five_site_energy"])] * 2)
    if reference is not None:
        check(energies, reference)
    reference = energies
    historical = energies[0] * 14.399645 / float(plate["metal_K"])
    if abs(historical - 1.938689655050537) > 1e-9:
        raise AssertionError(f"Historical plate energy: {historical}")

    try:
        evaluate(device, pins["isolated"], [0.0], False)
    except IndexError as exc:
        message = (
            "atom type 1 has no Gaussian width"
            if device == "cpu"
            else "provide a width for atom type 1"
        )
        if message not in str(exc):
            raise
    else:
        raise AssertionError("Accepted an isolated site outside the width table")
