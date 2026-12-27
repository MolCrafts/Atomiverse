"""Repeat public molpy evaluations in shuffled input order against OpenMM."""

import argparse

import atomiverse as av
import molpy
import numpy as np
from atomiverse.units import from_style

from obc_cases import cases

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", choices=("obc1", "obc2"), default="obc2")
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
args = parser.parse_args()
deck, pins = cases(args.model)


def check_identity(frame, columns, bond):
    for key, expected in columns.items():
        np.testing.assert_array_equal(frame["atoms"][key], expected, err_msg=key)
    if bond:
        tags = np.asarray(frame["atoms"]["tag"])
        endpoints = [tags[frame["bonds"][key][0]] for key in ("atomi", "atomj")]
        np.testing.assert_array_equal(endpoints, [17, 24])


def replay(case, pin, order, repeat, device):
    if device == "cuda":
        from atomiverse.potentials import cuda as terms
    else:
        terms = av
    model = terms.GbObc1 if args.model == "obc1" else terms.GbObc2
    particles = np.array(case["atoms"], dtype=float)[order]
    cutoff = 10 * case.get("cutoff", 0)
    modes = model.Mode
    mode = (
        modes.CutoffPeriodic
        if "box" in case
        else modes.CutoffNonPeriodic
        if cutoff
        else modes.NoCutoff
    )
    solute, solvent = deck["solute"], deck["solvent"]
    factor = (
        from_style("real").coulomb_constant
        * 0.4184
        * (1 / solvent - 1 / solute)
        / pin["K"]
    )
    radii, scales = np.array(deck["types"]).T
    gb = model(
        10 * radii,
        scales,
        mode,
        cutoff,
        solute * factor,
        solvent * factor,
        deck["gamma"],
    )
    driver = av.Evaluate(device=device, units="real").set_evaluator(gb)
    if cutoff:
        driver.set_neighbor(av.NeighborList(cutoff, 0.5))

    frame = molpy.Frame()
    frame.meta["units_style"] = "real"
    frame.box = molpy.Box.cube(10 * case.get("box", 4))
    tags = (17 + 7 * order).astype(np.int32)
    columns = {
        "tag": tags,
        "type_id": particles[:, 0].astype(np.uint64),
        "atomic_number": (1 + order % 8).astype(np.uint64),
        "mass": 1.0 + order,
        "charge": particles[:, 1].copy(),
        **dict(zip("xyz", 10 * particles[:, 2:].T)),
    }
    atoms = molpy.Block()
    for key, values in columns.items():
        atoms.insert(key, values.copy())
    frame["atoms"] = atoms
    bond = case.get("bond")
    rows = np.argsort(order)
    if bond:
        bonds = molpy.Block()
        for key, row in zip(("atomi", "atomj", "type_id"), [*rows[:2], 0]):
            bonds.insert(key, np.array([row], dtype=np.uint64))
        frame["bonds"] = bonds

    sorted_inside = False
    if repeat and len(order) >= 31:
        primed = {
            **columns,
            "x": columns["x"].copy(),
            "charge": columns["charge"].copy(),
        }
        primed["x"][tags == 17] += 1
        primed["charge"][tags == 17] = 0
        for key in ("x", "charge"):
            frame["atoms"].insert(key, primed[key].copy())
        driver.run(frame)
        check_identity(frame, primed, bond)
        sorted_inside = not np.array_equal(gb.radius_tags, tags)
        target = np.asarray(frame["atoms"]["tag"]) == 17
        for key in ("x", "charge"):
            values = np.array(frame["atoms"][key])
            values[target] = columns[key][tags == 17]
            frame["atoms"].insert(key, values)

    ref = pin["total"]
    expected = np.r_[
        ref["energy"],
        pin["polar"]["energy"],
        pin["ace"]["energy"],
        pin["radii"],
        np.ravel(ref["forces"]),
        ref["virial"],
    ]
    for _ in range(2 if repeat else 1):
        driver.run(frame)
        check_identity(frame, columns, bond)
        sorted_inside |= not np.array_equal(gb.radius_tags, tags)
        np.testing.assert_array_equal(np.sort(gb.radius_tags), tags[rows])
        forces = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
        actual = np.r_[
            4.184 * frame.meta["energy"],
            4.184 * gb.polar_energy,
            4.184 * gb.ace_energy,
            0.1 * gb.born_radii[np.argsort(gb.radius_tags)],
            41.84 * forces[rows].ravel(),
            4.184 * np.asarray(frame.meta["stress"]),
        ]
        check(actual, expected, case["name"])

    if repeat and len(order) >= 31:
        swapped = columns["type_id"].copy()
        other = np.flatnonzero(swapped != swapped[0])[0]
        swapped[0], swapped[other] = swapped[other], swapped[0]
        frame["atoms"].insert("type_id", swapped)
        with np.testing.assert_raises(AssertionError):
            check_identity(frame, columns, bond)
    return actual, sorted_inside


def check(actual, expected, name, relative=1e-8):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"{name}: nonfinite result")
    tolerance = np.where(expected == 0, 1e-10, relative * np.abs(expected))
    if np.any(np.abs(actual - expected) > tolerance):
        i = np.argmax(np.abs(actual - expected) / tolerance)
        raise ValueError(
            f"{name} component {i}: got {actual[i]}, expected {expected[i]}"
        )


rng = np.random.default_rng(219)
for case, pin in zip(deck["cases"], pins, strict=True):
    if case["name"] != pin["name"]:
        raise ValueError("pin order differs from input")
    n = len(case["atoms"])
    fresh, _ = replay(case, pin, np.arange(n), False, "cpu")
    order = rng.permutation(n)
    repeated, permuted = replay(case, pin, order, True, "cpu")
    if n >= 31 and not permuted:
        raise ValueError("cluster did not exercise a spatial sort")
    check(repeated, fresh, case["name"])
    if args.device == "cuda":
        gpu, _ = replay(case, pin, order, True, "cuda")
        check(gpu, repeated, case["name"], 1e-9)
    print(pin["version"], pin["name"], "internal permutation", permuted)
