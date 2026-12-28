"""Run isolated class2 dimers through the public search."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np


def dimers(count, r, sign):
    atoms = molpy.Block()
    for axis in "xyz":
        atoms.insert(
            axis,
            np.tile([-r / 2, r / 2], count)
            if axis == "x"
            else np.repeat(np.arange(count, dtype=float) * 4, 2),
        )
        atoms.insert(
            "v" + axis, np.tile([-1.0, 1.0], count) * (sign if axis == "x" else 0)
        )
    atoms.insert("mass", np.ones(2 * count))
    atoms.insert("type_id", np.ones(2 * count, dtype=np.uint32))
    bonds = molpy.Block()
    bonds.insert("atomi", np.arange(0, 2 * count, 2, dtype=np.uint32))
    bonds.insert("atomj", np.arange(1, 2 * count, 2, dtype=np.uint32))
    bonds.insert("type_id", np.ones(count, dtype=np.uint32))
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame["atoms"] = atoms
    frame["bonds"] = bonds
    return frame


def search(k, d, timestep=0.00002, **options):
    local = av.Minimize(units="metal")
    local.set_optimizer(av.LBFGS(memory=5, alpha0=1.0, max_ls=40))
    local.add_criterion(av.ForceConverged(1e-9, 1e-9, 1e-9, 1e-9, 1e-13))
    local.set_evaluator(av.BondClass2([av.BondClass2Coeff(1, 1.0, 18.0, -32.0, 15.0)]))
    return av.MinimaHopping(local, timestep, k, d, **options)


def check_frame(frame, x, energy):
    assert abs(frame.meta["energy"] - energy) <= (1e-9 if energy else 1e-12)
    assert frame.meta["units_style"] == "metal"
    atoms = frame["atoms"]
    np.testing.assert_allclose(atoms["x"], x, atol=1e-7, rtol=0)
    for axis in "yz":
        np.testing.assert_array_equal(atoms[axis], [0, 0])
    for axis in "xyz":
        assert np.max(np.abs(atoms["f" + axis])) <= 1e-9
        np.testing.assert_array_equal(atoms["v" + axis], [0, 0])
    for key in ("mass", "type_id"):
        np.testing.assert_array_equal(atoms[key], [1, 1])
    for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 1)):
        np.testing.assert_array_equal(frame["bonds"][key], [value])


if __name__ == "__main__":
    rows = [
        json.loads(line)
        for line in Path(__file__).with_name("reference.jsonl").read_text().splitlines()
    ]
    chain = search(1.8, 0.99)
    for i, row in enumerate(rows):
        s = chain if i else search(1, 0.99)
        f = dimers(1, 1, 0)
        launches = rows[1 : i + 1] if i else rows[:1]
        directions = [dimers(1, p["r"], p["sign"]) for p in launches]
        assert s.run(f, len(directions), directions) == s.accepted == int(i >= 2)
        assert s.attempts == len(directions)
        assert s.outcome == row["outcome"], s.outcome
        assert s.last_md_steps == row["valley"][0] + 1
        assert abs(s.last_trial_energy - row["energy"]) <= (
            1e-9 if i in (1, 2) else 1e-12
        )
        assert abs(s.current_energy - int(i >= 2)) <= (1e-9 if i >= 2 else 1e-12)
        assert abs(s.best_energy) <= 1e-12
        assert (
            abs(s.escape_energy - [1.1, 1.8 / 1.1, 1.8 / 1.1**2, 1.8 / 1.1][i]) < 1e-14
        )
        assert abs(s.threshold - (0.99 / 0.98 if i == 1 else 0.99)) < 1e-14
        check_frame(f, [-0.5, 0.5], 0)
        print(s.outcome, s.last_md_steps, s.current_energy, s.last_trial_energy)
    outer = dimers(1, 2, 0)
    downhill = search(rows[-1]["k"], 0.99)
    downhill.run(outer, 0)
    check_frame(outer, rows[2]["x"], 1)
    assert downhill.run(outer, 1, [dimers(1, 2, -1)]) == 1
    check_frame(outer, rows[3]["x"], 0)
    for opts, reason in [
        ({"max_md_steps": 1}, "md_exhausted"),
        ({"max_iter": 2}, "quench_failed"),
    ]:
        f = dimers(1, 1, 0)
        s = search(1.8, 2, **opts)
        assert s.run(f, 1, [dimers(1, 1, 1)]) == 0 and s.outcome == reason
        check_frame(f, [-0.5, 0.5], 0)

    random_search = search(1.0, 0.99, seed=23)
    draws = []
    for _ in range(2):
        f = dimers(1, 1, 0)
        random_search.run(f, 1)
        draws.append(
            (
                random_search.outcome,
                random_search.last_md_steps,
                random_search.last_trial_energy,
            )
        )
    assert draws[0] == draws[1] and draws[0][0] == "returned", draws
