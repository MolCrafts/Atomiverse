"""Replay the analytic and LAMMPS step-zero pins in REFERENCE.md."""

import argparse
import json
import math
import os
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

K = 14.399645478487882
PAIR = [(4, 12), (7, 14)]


def stationarity(chi, hq):
    gradient = chi + hq
    scale = max(np.max(np.abs(chi)), np.max(np.abs(hq)))
    error = np.max(np.abs(gradient - gradient.mean()))
    relative = error / scale if scale else error
    if not relative <= 1e-12:
        raise AssertionError(f"projected residual {relative}")
    return relative


def pair_observables(xyz, types, charges, pin):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(40.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
    atoms.insert("mass", np.array([12.011, 15.999, 1.008, 1.008]))
    atoms.insert("type_id", np.asarray(types, dtype=np.uint64))
    atoms.insert("atomic_number", np.array([6, 8, 1, 1], dtype=np.uint64))
    atoms.insert("charge", np.array(charges))
    for axis, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, values.copy())
        atoms.insert("v" + axis, np.zeros(4))
    frame["atoms"] = atoms
    md = av.MD(units="metal", device=device)
    md.set_neighbor(av.NeighborList(10, 2))
    md.set_integrator(av.VelocityVerlet(1e-7))
    md.set_evaluator(av.PairCoulCut(10, coulomb=K))
    if device == "cuda":
        # CUDA MD tallies the virial only for a pressure consumer.
        md.set_pressure_series(os.devnull, every=1, epsilon_ev=1.0, direction=0)
    md.run(frame, 0)
    atoms = frame["atoms"]
    rows = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][rows], [1, 2, 3, 4])
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    result = dict(
        ecoul=frame.meta["energy"],
        f=forces[rows].ravel().tolist(),
        virial=list(frame.meta["stress"]),
    )
    print(json.dumps(result, allow_nan=False))
    # Planarity in y and reflection in x give these exact zeros.
    zero_indices = {"ecoul": [], "f": [0, 1, 3, 4, 7, 10], "virial": [1, 3, 4, 5]}
    for key, values in result.items():
        ref = np.atleast_1d(pin[key]) * (K / pin["K"])
        zeros = np.zeros(ref.size, dtype=bool)
        zeros[zero_indices[key]] = True
        np.testing.assert_allclose(np.atleast_1d(values)[zeros], 0, atol=1e-12)
        np.testing.assert_allclose(
            np.atleast_1d(values)[~zeros], ref[~zeros], rtol=1e-8
        )


def check(label, xyz, types, params, cutoff, total, expected, objective):
    atoms = molpy.Block()
    for axis, values in zip("xyz", zip(*xyz)):
        atoms.insert(axis, np.array(values, dtype=float))
    atoms.insert("type_id", np.array(types, dtype=np.uint64))
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame["atoms"] = atoms
    model = av.QEq(cutoff, total, device=device)
    for i, (chi, eta) in enumerate(params, 1):
        model.set_type(i, chi * K, eta * K)
    model.run(frame, units="metal")
    charges = np.asarray(frame["atoms"]["charge"]).tolist()
    energy = model.qeq_energy / K
    chi, eta = np.asarray(params)[np.asarray(types) - 1].T
    distances = np.linalg.norm(np.asarray(xyz)[:, None] - np.asarray(xyz), axis=2)
    h = np.zeros_like(distances)
    np.divide(1, distances, out=h, where=(distances > 0) & (distances <= cutoff))
    np.fill_diagonal(h, eta)
    residual = stationarity(chi, h @ charges)
    print(
        json.dumps(
            dict(
                case=label,
                q=charges,
                E_over_K=energy,
                net=model.net_charge,
                residual=residual,
            ),
            allow_nan=False,
        )
    )
    if not math.isclose(model.net_charge, total, rel_tol=0, abs_tol=1e-12):
        raise AssertionError(f"{label} reported net charge")
    for actual in (charges, model.charges):
        for q, pin in zip(actual, expected, strict=True):
            if not math.isclose(q, pin, rel_tol=1e-9, abs_tol=1e-12 if pin == 0 else 0):
                raise AssertionError(f"{label} charge {q} vs {pin}")
        if not math.isclose(sum(actual), total, rel_tol=0, abs_tol=1e-12):
            raise AssertionError(f"{label} charge constraint")
    if not math.isclose(energy, objective, rel_tol=1e-9):
        raise AssertionError(f"{label} objective {energy} vs {objective}")

    return charges, chi, h


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    device = parser.parse_args().device
    pair = [(0, 0, 0), (2, 0, 0)]
    check("charged", pair, [1, 2], PAIR, 2, 0.25, [0.255, -0.005], 4399 / 3200)
    check("neutral", pair, [1, 2], PAIR, 2, 0, [0.12, -0.12], -9 / 50)
    check("outside", [(0, 0, 0), (3, 0, 0)], [1, 2], PAIR, 2, 0.25, [0.25, 0], 11 / 8)
    pin = json.loads(
        next(
            line
            for line in Path(__file__)
            .with_name("REFERENCE.md")
            .read_text()
            .splitlines()
            if line.startswith('{"version": 20250722,')
        )
    )
    xyz = np.array(pin["x"]).reshape(-1, 3)
    types = [1, 2, 3, 3]
    charges, chi, h = check(
        "LAMMPS 20250722",
        xyz,
        types,
        [(5.343, 10.126), (8.741, 13.364), (4.528, 13.8904)],
        10,
        0,
        pin["q"],
        pin["objective"],
    )
    pair_observables(xyz, types, charges, pin)
    try:
        stationarity(chi, h @ (charges + np.array([1e-4, -1e-4, 0, 0])))
    except AssertionError as exc:
        if "projected residual" not in str(exc):
            raise
    else:
        raise AssertionError("accepted a neutral but nonstationary population")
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
