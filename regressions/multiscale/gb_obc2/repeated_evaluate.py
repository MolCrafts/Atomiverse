"""Repeat public molpy evaluations in shuffled input order against OpenMM."""

import argparse
import json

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
    tags = np.asarray(frame["atoms"]["tag"])
    assert len(np.unique(tags)) == len(tags)
    if bond:
        endpoints = [tags[frame["bonds"][key][0]] for key in ("atomi", "atomj")]
        np.testing.assert_array_equal(endpoints, [17, 24])
        np.testing.assert_array_equal(frame["bonds"]["type_id"], [0])


def replay(case, pin, order, repeat, device):
    if device == "cuda":
        from atomiverse.potentials import cuda as terms
    else:
        terms = av
    model = terms.GbObc1 if args.model == "obc1" else terms.GbObc2
    particles = np.array(case["atoms"], dtype=float)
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
    # Independent of molpy storage and of every permutation applied below.
    population = {
        17 + 7 * i: (int(kind), 1 + i % 8, 1.0 + i, q, 10 * x, 10 * y, 10 * z)
        for i, (kind, q, x, y, z) in enumerate(particles)
    }
    bond = case.get("bond")

    def install(indices):
        tags = (17 + 7 * indices).astype(np.int32)
        columns = {"tag": tags}
        values = np.array([population[tag] for tag in tags]).T
        keys = ("type_id", "atomic_number", "mass", "charge", "x", "y", "z")
        for key, data in zip(keys, values, strict=True):
            columns[key] = data.astype(np.uint64) if key in keys[:2] else data
        atoms = molpy.Block()
        for key, data in columns.items():
            atoms.insert(key, data.copy())
        frame["atoms"] = atoms
        rows = np.argsort(indices)
        if bond:
            bonds = molpy.Block()
            for key, row in zip(("atomi", "atomj", "type_id"), [*rows[:2], 0]):
                bonds.insert(key, np.array([row], dtype=np.uint64))
            frame["bonds"] = bonds
        return columns, tags, rows

    columns, tags, rows = install(order)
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
        if device == "cuda":
            np.testing.assert_array_equal(gb.radius_tags, tags)
        else:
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
    results = []
    for step in range(3 if repeat and len(order) > 1 else 2 if repeat else 1):
        if step == 2:
            columns, tags, rows = install(np.roll(order, 1))
        driver.run(frame)
        check_identity(frame, columns, bond)
        if device == "cuda":
            np.testing.assert_array_equal(gb.radius_tags, tags)
        else:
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
        results.append(actual)
        print(
            json.dumps(
                dict(
                    version=pin["version"],
                    case=case["name"],
                    device=device,
                    tags=tags.tolist(),
                    step=step,
                    values=actual.tolist(),
                )
            ),
            flush=True,
        )

    if repeat and len(order) >= 31:
        swapped = columns["type_id"].copy()
        other = np.flatnonzero(swapped != swapped[0])[0]
        swapped[0], swapped[other] = swapped[other], swapped[0]
        frame["atoms"].insert("type_id", swapped)
        with np.testing.assert_raises(AssertionError):
            check_identity(frame, columns, bond)
    return np.stack(results), sorted_inside


def check(actual, expected, name, relative=1e-8):
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"{name}: nonfinite result")
    expected = np.broadcast_to(expected, actual.shape).ravel()
    actual = actual.ravel()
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
