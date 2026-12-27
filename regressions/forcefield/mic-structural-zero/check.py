"""Replay the periodic OpenMM pins through public Evaluate and Minimize in metal units."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import Evaluate
from atomiverse.minimizer import Minimize, StressConverged, TriclinicCellRelax
from atomiverse.potentials.bond import Harmonic
from numpy.testing import assert_allclose, assert_array_equal

BAR = 1602176.634
BULK = BAR / 10
VOIGT = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])


def virial(start, h, xyz):
    i, j = np.array(start["bonds"]).T
    d = xyz[i] - xyz[j] - start["images"] @ h.T
    length = np.linalg.norm(d, axis=1)
    slope = 2 * start["K_eV_A2"] * (length - start["r0_A"])
    return np.einsum("b,bi,bj->ij", -slope / length, d, d)


def geometry(start):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    h = np.array(start["vectors_A"]).T
    frame.box = molpy.Box.from_lengths_tilts(
        h.diagonal().tolist(), h[np.triu_indices(3, 1)].tolist()
    )
    atoms = molpy.Block()
    for key, values in zip("xyz", np.array(start["xyz_A"]).T, strict=True):
        atoms.insert(key, values.copy())
    n = len(start["xyz_A"])
    atoms.insert("mass", np.full(n, 12.0))
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, values in zip(
        ("atomi", "atomj"), np.array(start["bonds"], np.uint32).T, strict=True
    ):
        bonds.insert(key, values.copy())
    bonds.insert("type_id", np.zeros(len(start["bonds"]), np.uint32))
    frame["bonds"] = bonds
    return frame


def compare(actual, expected, tol=1e-9):
    assert_allclose(actual, expected, rtol=tol, atol=0, equal_nan=False)


def check(start, pin, h, xyz, w, budget):
    # The imposed deformation fixes each inactive axis. QR of the full
    # tilted cell can introduce a fictitious rotation about an active axis
    # when it subtracts the projection of b on a (xz cases).
    inactive = np.all(w == 0, axis=1)
    active = np.ix_(~inactive, ~inactive)
    q = np.eye(3)
    if not inactive.all():
        rotation, r = np.linalg.qr(h[active])
        q[active] = rotation * np.sign(np.diag(r))
    compare(pin["vectors_A"], np.triu(q.T @ h).T)
    compare(pin["xyz_A"], xyz @ q)
    results = []
    for device in devices:
        frame = geometry(pin)
        Evaluate(device=device, units="metal").set_evaluator(
            Harmonic([pin["K_eV_A2"]], [pin["r0_A"]])
        ).run(frame)
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        assert_array_equal(atoms["tag"][order], np.arange(1, len(order) + 1))
        compare(frame.box.matrix, np.array(pin["vectors_A"]).T)
        compare(np.column_stack([atoms[k] for k in "xyz"])[order], pin["xyz_A"])
        energy = frame.meta["energy"]
        forces = np.column_stack([atoms["f" + k] for k in "xyz"])[order]
        stress = np.array(frame.meta["stress"])
        compare(energy, pin["energy_eV"])
        compare(forces, pin["force_eV_A"])
        compare(stress, (q.T @ w @ q)[VOIGT], 1e-8)
        results.append((energy, forces, stress))
    if len(results) == 2:
        for cpu, cuda in zip(*results, strict=True):
            compare(cuda, cpu)

    frame = geometry(start)
    opt = Minimize(units="metal")
    opt.set_optimizer(TriclinicCellRelax(1.0, start["max_strain"], BULK))
    opt.set_evaluator(Harmonic([start["K_eV_A2"]], [start["r0_A"]]))
    opt.add_criterion(StressConverged(stol=1e-8))
    result = opt.run(frame, budget)
    assert (result.iterations, result.converged) == (budget, False)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    assert_array_equal(atoms["tag"][order], np.arange(1, len(order) + 1))
    pos = np.column_stack([atoms[k] for k in "xyz"])[order]
    forces = np.column_stack([atoms["f" + k] for k in "xyz"])[order]
    cell = np.asarray(frame.box.matrix)
    compare(cell, h)
    compare(pos, xyz)
    compare(
        np.linalg.solve(cell, pos.T),
        np.linalg.solve(np.array(start["vectors_A"]).T, np.array(start["xyz_A"]).T),
    )
    assert_array_equal(cell[inactive], np.array(start["vectors_A"]).T[inactive])
    assert_array_equal(pos[:, inactive], np.array(start["xyz_A"])[:, inactive])
    compare(frame.meta["energy"], pin["energy_eV"])
    compare(forces, pin["force_eV_A"] @ q.T)
    compare(frame.meta["stress"], w[VOIGT], 1e-8)
    print(
        json.dumps(
            dict(
                case=pin["case"],
                devices=devices,
                openmm=pin["openmm"],
                budget=budget,
                iterations=result.iterations,
                converged=result.converged,
                energy=frame.meta["energy"],
                virial=list(frame.meta["stress"]),
            )
        )
    )


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cuda", action="store_true", help="also replay Evaluate on CUDA")
devices = ("cpu", "cuda") if parser.parse_args().cuda else ("cpu",)
pins = {
    (p["case"], p["step"]): p
    for p in map(
        json.loads, Path(__file__).with_name("openmm.jsonl").read_text().splitlines()
    )
}
assert len(pins) == 21
for name in ["xy+", "xy-", "xz+", "xz-", "yz+", "yz-", "rest", "coupled", "capped"]:
    start = pins[name, 0]
    h = np.array(start["vectors_A"]).T
    xyz = np.array(start["xyz_A"])
    for step in range(
        4 if name in ("coupled", "capped") else 1 if name == "rest" else 2
    ):
        pin = pins.pop((name, step))
        w = virial(start, h, xyz)
        check(start, pin, h, xyz, w, step)
        strain = w * BAR / (BULK * np.linalg.det(h))
        strain[~np.eye(3, dtype=bool)] *= 0.5
        cap = start["max_strain"]
        f = np.eye(3) + np.clip(strain, -cap, cap)
        h = f @ h
        xyz = xyz @ f.T
assert not pins
