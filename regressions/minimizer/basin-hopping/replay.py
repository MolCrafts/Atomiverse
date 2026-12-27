"""Public, fixed-cell two-well replay. See REFERENCE.md."""

import json
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np

from pin import inner, temperature


def dimer(r):
    atoms = molpy.Block()
    atoms.insert("x", np.array([5.0, 5.0 + r]))
    for name in ("y", "z"):
        atoms.insert(name, np.full(2, 5.0))
    atoms.insert("mass", np.ones(2))
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    atoms.insert("atomic_number", np.full(2, 18, dtype=np.uint32))
    bonds = molpy.Block()
    for name, index in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
        bonds.insert(name, np.array([index], dtype=np.uint32))
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame["atoms"] = atoms
    frame["bonds"] = bonds
    frame.box = molpy.Box.cube(20.0)
    return frame


def minimizer():
    local = av.Minimize(units="metal")
    local.set_optimizer(av.LBFGS(memory=5, alpha0=1.0, max_ls=40))
    local.add_criterion(av.ForceConverged(1e-9, 1e-9, 1e-9, 1e-9, 1e-13))
    local.set_neighbor(av.NeighborList(1.5, 0.3))
    local.set_evaluator(av.PairLJCut(1.0, (19 / 40) ** (1 / 6), 1.5, s12=1.0))
    local.set_evaluator(av.BondHarmonic([57 / 200], [2.0]))
    return local


def separation(frame):
    return np.linalg.norm([frame["atoms"][a][1] - frame["atoms"][a][0] for a in "xyz"])


def check_best(frame, best_energy, well):
    expected = float(inner) if well == 1 else 0.0
    assert abs(best_energy - expected) <= 1e-12
    assert abs(frame.meta["energy"] - expected) <= 1e-12
    assert abs(separation(frame) - well) <= 1e-8
    assert frame.meta["units_style"] == "metal"
    assert abs(frame.box.volume() - 8000) < 1e-10
    atoms = frame["atoms"]
    for axis in "xyz":
        assert np.max(np.abs(atoms["f" + axis])) <= 1e-9
    for key, value in (("mass", 1), ("atomic_number", 18), ("type_id", 1)):
        np.testing.assert_array_equal(atoms[key], [value, value])
    for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
        np.testing.assert_array_equal(frame["bonds"][key], [value])


def replay(start, seed, divisor, decisions):
    local = minimizer()
    search = av.BasinHopping(local, float(temperature / divisor), 0.85, seed, 250)
    accepted = 0
    best = current = round(start)
    for hops, (probability, decision, well) in enumerate(decisions):
        frame = dimer(start)
        begin = perf_counter()
        count = search.run(frame, hops)
        elapsed = perf_counter() - begin
        accepted += decision
        if decision:
            current = well
            best = min(best, current)
        assert search.attempts == hops
        assert search.accepted == count == accepted
        assert search.last_accepted == decision
        assert abs(search.last_probability - probability) <= 1e-12
        assert (
            abs(search.current_energy - (float(inner) if current == 1 else 0.0))
            <= 1e-12
        )
        check_best(frame, search.best_energy, best)
        if hops == 0:
            initial = {
                key: np.array(frame["atoms"][key])
                for key in ("x", "y", "z", "fx", "fy", "fz")
            }
        elif best == round(start) and (not accepted or current != best):
            for key, values in initial.items():
                np.testing.assert_array_equal(frame["atoms"][key], values)
        print(
            json.dumps(
                dict(
                    start=start,
                    seed=seed,
                    divisor=divisor,
                    hops=hops,
                    accepted=count,
                    probability=search.last_probability,
                    decision=search.last_accepted,
                    current=search.current_energy,
                    best=search.best_energy,
                    r=separation(frame),
                    t_s=elapsed,
                )
            )
        )
    try:
        local.set_optimizer(av.CG())
    except RuntimeError as error:
        assert "already run" in str(error)
    else:
        raise AssertionError("completed search left Minimize mutable")


if __name__ == "__main__":
    zero = (0.0, False, None)
    replay(1.01, 42, 1, [zero, (0.5, False, 2), (1.0, True, 1)])
    replay(1.01, 23, 1, [zero, (0.5, True, 2), (1.0, True, 2)])
    replay(1.01, 42, 2, [zero, (0.25, False, 2)])
    replay(1.98, 3, 1, [zero, (1.0, True, 1)])
