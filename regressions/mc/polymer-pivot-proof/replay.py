"""Replay independent public pivot trials against the analytic JSON line."""

import json
import sys
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np


def setup(pin, seed, order, bending):
    box = pin["box_A"]
    points = np.array(pin["xyz_A"], dtype=float)[order]
    atoms = molpy.Block()
    atoms.insert("tag", np.array(pin["tags"], dtype=np.int32)[order])
    atoms.insert("mass", np.ones(len(order)))
    for axis, values in zip("xyz", points.T):
        atoms.insert(axis, values % box)
        atoms.insert("i" + axis, (values // box).astype(np.int32))
    frame = molpy.Frame()
    frame.meta["units_style"] = pin["units"]
    frame.box = molpy.Box.cube(box)
    frame["atoms"] = atoms
    rows = np.argsort(order)
    topology = {"bonds": pin["bonds"]}
    if bending:
        topology["angles"] = [pin["angle"]]
    for name, entries in topology.items():
        block = molpy.Block()
        for suffix, indices in zip("ijk", rows[entries].T):
            block.insert("atom" + suffix, indices.astype(np.uint32))
        block.insert("type_id", np.zeros(len(entries), dtype=np.uint32))
        frame[name] = block

    mc = av.MC(pin["temperature_K"], seed, units=pin["units"])
    if bending:
        mc.set_evaluator(av.AngleCosine([pin["K_eV"]]))
    else:
        mc.set_evaluator(
            av.BondHarmonic([pin["bond_K_eV_per_A2"]], [pin["bond_length_A"]])
        )
    mc.set_mover(av.PivotMove(paths=[pin["path"]], max_angle=pin["max_angle_rad"]))
    return frame, mc


def trial(pin, seed, order, bending):
    frame, mc = setup(pin, seed, order, bending)
    box = pin["box_A"]
    rows = np.argsort(order)
    if bending:
        mc.run(frame, 0)
        before = snapshot(frame, mc)
        assert before["mc"] == 0
    steps = mc.run(frame, 1)
    assert steps == mc.attempts() == mc.attempts("displace") == 1, seed
    accepted = mc.accepts()
    assert accepted == mc.accepts("displace") and accepted in (0, 1), seed
    if not accepted:
        assert bending, (seed, "rejected rigid rotation")
        after = snapshot(frame, mc)
        assert before.keys() == after.keys()
        for key, value in before.items():
            assert np.array_equal(value, after[key]), (seed, "rollback", key)

    atoms = frame["atoms"]
    assert np.array_equal(np.asarray(atoms["tag"])[rows], pin["tags"]), seed
    xyz = np.column_stack([atoms[d] for d in "xyz"])[rows]
    images = np.column_stack([atoms["i" + d] for d in "xyz"])[rows]
    assert np.all((xyz >= 0) & (xyz < box)), seed
    result = xyz + box * images
    initial = np.asarray(pin["xyz_A"])
    fixed = slice(0, 2) if pin["path"][0] == pin["tags"][1] else slice(2, None)
    assert np.array_equal(result[fixed], initial[fixed]), (seed, "fixed fragment moved")
    i, j = np.asarray(pin["bonds"]).T
    assert np.all(np.abs(result[i] - result[j]) < box / 2), (seed, "broken image")
    expected = 0.0
    if bending:
        left, right = result[[0, 2]] - result[1]
        expected = pin["K_eV"] * (
            1 + left @ right / (np.linalg.norm(left) * np.linalg.norm(right))
        )
    energy = mc.current_energy()
    assert energy == frame.meta["energy"], seed
    error = abs(energy - expected)
    assert error <= pin["energy_atol_eV"], (seed, error)
    return result, accepted, error


def snapshot(frame, mc):
    state = {
        ("box", k): np.copy(getattr(frame.box, k)) for k in ("matrix", "origin", "pbc")
    }
    for name in frame.keys():
        block = frame[name]
        for key in block.keys():
            state[name, key] = np.copy(block[key])
    for key, value in frame.meta.items():
        if key.startswith(("energy", "stress")) or "virial" in key or "force" in key:
            state["meta", key] = np.copy(value)
    state["mc"] = mc.current_energy()
    assert state["mc"] == state["meta", "energy"]
    return state


def principal_axis(r, identity_atol):
    skew = (r - r.T)[[2, 0, 1], [1, 2, 0]]
    if np.trace(r) < -0.99:
        # The symmetric part has a well-separated axial eigenvalue near pi.
        axis = np.linalg.eigh(r + r.T)[1][:, -1]
        return -axis if axis @ skew < 0 else axis
    norm = np.linalg.norm(skew)
    if norm <= identity_atol:
        return None
    return skew / norm


def replay(pin, experiment):
    bending = experiment == "accept"
    first, last = pin["seeds"][experiment]
    n = pin["samples"]
    assert last - first + 1 == n
    initial = np.asarray(pin["xyz_A"])
    i, j = np.triu_indices(len(initial) - 1, 1)
    i, j = i + 1, j + 1
    distances = np.linalg.norm(initial[i] - initial[j], axis=1)
    order, alternate = pin["orders"]
    totals = {key: np.zeros(3) for key in ("first", "second", "fourth", "cross")}
    accepted = identities = changed = moved = 0
    max_energy = max_geometry = 0.0
    for seed in range(first, last + 1):
        result, decision, error = trial(pin, seed, order, bending)
        accepted += decision
        max_energy = max(max_energy, error)
        if not decision:
            continue
        if not bending and seed == first:
            other, _, _ = trial(pin, seed, alternate, bending)
            np.testing.assert_allclose(other, result, atol=pin["geometry_atol"], rtol=0)
        p, a, b, c = result[1:5]
        r = np.column_stack((a - p, b - a, c - a)) / pin["bond_length_A"]
        predicted = p + (initial[2:] - initial[1]) @ r.T
        observed = np.linalg.norm(result[i] - result[j], axis=1)
        errors = [
            np.max(np.abs(r.T @ r - np.eye(3))),
            abs(np.linalg.det(r) - 1),
            np.max(np.abs(predicted - result[2:])),
            np.max(np.abs(distances - observed)),
        ]
        assert np.max(errors) <= pin["geometry_atol"], (seed, errors)
        max_geometry = max(max_geometry, *errors)
        if bending:
            continue
        changed += int(np.any(result // pin["box_A"] != initial // pin["box_A"]))
        moved += int(np.max(np.abs(result - initial)) > pin["geometry_atol"])
        axis = principal_axis(r, pin["identity_atol"])
        if axis is None:
            identities += 1
            continue
        totals["first"] += axis
        totals["second"] += axis**2
        totals["fourth"] += axis**4
        totals["cross"] += axis * np.roll(axis, -1)

    report = dict(
        experiment=experiment,
        trials=n,
        accepted=accepted,
        max_energy_error_eV=max_energy,
        max_geometry_error=max_geometry,
    )
    if bending:
        assert 0 < accepted < n
        totals = {"accept": np.array(accepted)}
    else:
        assert changed and moved
        assert identities == 0, ("unresolved axes", identities)
        report.update(
            identities=identities,
            image_changes=changed,
            moved=moved,
        )
    for key, total in totals.items():
        target = pin["targets"][key]
        delta = total / n - target["mean"]
        report[key] = dict(
            mean=(total / n).tolist(), signed_se=(delta / target["se"]).tolist()
        )
        assert np.all(np.abs(delta) <= target["tolerance"]), (key, report[key])
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to keep all checks enabled")
    deck = json.loads(Path(sys.argv[1]).read_text())
    for name in ("geometry", "accept"):
        replay(deck, name)
