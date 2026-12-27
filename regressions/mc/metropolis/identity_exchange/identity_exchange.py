"""Replay the OpenMM site permutation through public MC in metal units."""

import argparse
import json
from math import isclose
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

HERE = Path(__file__).resolve().parent
INPUT = HERE.parents[3] / "tools/openmm_oracle/inputs/identity_exchange.json"


def check(actual, expected):
    assert isclose(actual, expected, rel_tol=1e-8, abs_tol=0), (actual, expected)


def replay(deck, case, pin, reverse, no_swap):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(deck["box"])
    atoms = molpy.Block()
    initial, final = ("exchanged", "initial") if reverse else ("initial", "exchanged")
    images = np.array(case["images"], dtype=np.int32)
    if reverse:
        images = images[::-1]
    for d, axis in enumerate("xyz"):
        atoms.insert(axis, np.array(case[initial], dtype=float)[:, d].copy())
        atoms.insert("i" + axis, images[:, d].copy())
    atoms.insert("mass", np.ones(3))
    atoms.insert("tag", np.array(deck["tags"], dtype=np.int32))
    atoms.insert("charge", np.array(deck["charges"], dtype=float))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, values in zip(("atomi", "atomj"), zip(*deck["bonds"])):
        bonds.insert(key, np.array(values, dtype=np.uint32))
    bonds.insert("type_id", np.zeros(2, dtype=np.uint32))
    frame["bonds"] = bonds
    mc = av.MC(1.0, 42, units="metal")
    mc.set_mover(
        av.AtomIdentityExchangeMove(pairs=[(deck["tags"][0], deck["tags"][2])])
    )
    mc.set_evaluator(av.BondHarmonic([deck["K"]], [deck["r0"]]))
    # Reversing both the field and the starting geometry makes the return
    # trial downhill. Bond energies are invariant and field energies linear.
    sign = -1 if reverse else 1
    if any(case["field"]):
        mc.set_evaluator(av.FixEfield(*(sign * np.asarray(case["field"]))))
    mc.run(frame, 0)
    before = mc.current_energy()
    check(before, pin[initial]["bond"] + sign * pin[initial]["field"])
    mc.run(frame, 0 if no_swap else 1)
    after = mc.current_energy()
    check(after - before, sign * pin["delta"]["bond"] + pin["delta"]["field"])
    check(after, pin[final]["bond"] + sign * pin[final]["field"])
    assert mc.accepts() == 1
    if any(case["field"]):
        mc.run(frame, 1)
        assert mc.accepts() == 1 and mc.current_energy() == after
    assert frame.meta["energy"] == after
    for d, axis in enumerate("xyz"):
        np.testing.assert_array_equal(frame["atoms"][axis], np.array(case[final])[:, d])
        np.testing.assert_array_equal(frame["atoms"]["i" + axis], images[::-1, d])
    print(
        json.dumps(
            dict(
                case=case["name"],
                reverse_field=reverse,
                before=before,
                after=after,
                delta=after - before,
                accepted=mc.accepts(),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-swap", action="store_true", help="negative control on the field case"
    )
    args = parser.parse_args()
    deck = json.loads(INPUT.read_text())
    pins = [
        json.loads(line) for line in (HERE / "openmm.jsonl").read_text().splitlines()
    ]
    for case, pin in zip(deck["cases"], pins, strict=True):
        assert case["name"] == pin["case"]
        if args.no_swap and case["name"] != "field":
            continue
        for reverse in (False, True):
            replay(deck, case, pin, reverse, args.no_swap)
