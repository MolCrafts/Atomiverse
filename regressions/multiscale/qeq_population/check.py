"""Replay the analytic and LAMMPS step-zero pins in REFERENCE.md."""

import json
import math

import atomiverse as av
import molpy
import numpy as np

K = 14.399645478487882
PAIR = [(4, 12), (7, 14)]


def check(label, xyz, types, params, cutoff, total, expected, objective):
    atoms = molpy.Block()
    for axis, values in zip("xyz", zip(*xyz)):
        atoms.insert(axis, np.array(values, dtype=float))
    atoms.insert("type_id", np.array(types, dtype=np.uint64))
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame["atoms"] = atoms
    model = av.QEq(cutoff, total)
    for i, (chi, eta) in enumerate(params, 1):
        model.set_type(i, chi * K, eta * K)
    model.run(frame, units="metal")
    charges = np.asarray(frame["atoms"]["charge"]).tolist()
    energy = model.qeq_energy / K
    print(
        json.dumps(
            dict(case=label, q=charges, E_over_K=energy, net=model.net_charge),
            allow_nan=False,
        )
    )
    for actual in (charges, model.charges):
        for q, pin in zip(actual, expected, strict=True):
            if not math.isclose(q, pin, rel_tol=1e-9, abs_tol=1e-12 if pin == 0 else 0):
                raise AssertionError(f"{label} charge {q} vs {pin}")
        if not math.isclose(sum(actual), total, rel_tol=0, abs_tol=1e-12):
            raise AssertionError(f"{label} charge constraint")
    if not math.isclose(energy, objective, rel_tol=1e-9):
        raise AssertionError(f"{label} objective {energy} vs {objective}")


if __name__ == "__main__":
    pair = [(0, 0, 0), (2, 0, 0)]
    check("charged", pair, [1, 2], PAIR, 2, 0.25, [0.255, -0.005], 4399 / 3200)
    check("neutral", pair, [1, 2], PAIR, 2, 0, [0.12, -0.12], -9 / 50)
    check("outside", [(0, 0, 0), (3, 0, 0)], [1, 2], PAIR, 2, 0.25, [0.25, 0], 11 / 8)
    check(
        "LAMMPS 20250722",
        [(20, 20, 20), (20, 20, 21.205), (20.943, 20, 19.412), (19.057, 20, 19.412)],
        [1, 2, 3, 3],
        [(5.343, 10.126), (8.741, 13.364), (4.528, 13.8904)],
        10,
        0,
        [
            0.04627997081991986,
            -0.23079557174278414,
            0.09225780046143223,
            0.09225780046143223,
        ],
        -0.46731178376705707,
    )
    try:
        check("missing", pair, [1, 2], PAIR[:1], 2, 0, [0.12, -0.12], -9 / 50)
    except RuntimeError as exc:
        if "atom type 2" not in str(exc):
            raise
    else:
        raise AssertionError("accepted missing parameters")
    try:
        check("wrong neutral pin", pair, [1, 2], PAIR, 2, 0.25, [0.12, -0.12], -9 / 50)
    except AssertionError as exc:
        if "charge " not in str(exc):
            raise
    else:
        raise AssertionError("accepted neutral charges for a charged pair")
