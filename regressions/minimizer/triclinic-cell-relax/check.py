"""Replay the periodic OpenMM pins through public Minimize in metal units."""

import json
from pathlib import Path

import molpy
import numpy as np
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


def run(start, budget, criterion):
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
    opt = Minimize(units="metal")
    opt.set_optimizer(TriclinicCellRelax(1.0, start["max_strain"], BULK))
    opt.set_evaluator(Harmonic([start["K_eV_A2"]], [start["r0_A"]]))
    opt.add_criterion(criterion)
    result = opt.run(frame, budget)
    return frame, result


def compare(actual, expected, tol=1e-9):
    assert_allclose(actual, expected, rtol=tol, atol=0, equal_nan=False)


def check(start, pin, h, xyz, w, budget, criterion, stop=False):
    q, r = np.linalg.qr(h)
    q *= np.sign(np.diag(r))
    compare(pin["vectors_A"], np.triu(q.T @ h).T)
    compare(pin["xyz_A"], xyz @ q)
    frame, result = run(start, budget, criterion)
    assert (result.iterations, result.converged) == (1 if stop else budget, stop)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    assert_array_equal(atoms["tag"][order], np.arange(1, len(order) + 1))
    pos = np.column_stack([atoms[k] for k in "xyz"])[order]
    forces = np.column_stack([atoms["f" + k] for k in "xyz"])[order]
    cell = np.asarray(frame.box.matrix)
    compare(cell, h)
    compare(pos, xyz)
    initial_cell = np.array(start["vectors_A"]).T
    initial_pos = np.array(start["xyz_A"])
    compare(np.linalg.solve(cell, pos.T), np.linalg.solve(initial_cell, initial_pos.T))
    inactive = np.all(w == 0, axis=1)
    assert_array_equal(cell[inactive], initial_cell[inactive])
    assert_array_equal(pos[:, inactive], initial_pos[:, inactive])
    compare(frame.meta["energy"], pin["energy_eV"])
    compare(forces, pin["force_eV_A"] @ q.T)
    compare(frame.meta["stress"], w[VOIGT], 1e-8)
    print(
        json.dumps(
            dict(
                case=pin["case"],
                openmm=pin["openmm"],
                budget=budget,
                iterations=result.iterations,
                converged=result.converged,
                energy=frame.meta["energy"],
                virial=list(frame.meta["stress"]),
            )
        )
    )


pins = {
    (p["case"], p["step"]): p
    for p in map(
        json.loads, Path(__file__).with_name("openmm.jsonl").read_text().splitlines()
    )
}
for name, last in {
    **dict.fromkeys(("xy+", "xy-", "xz+", "xz-", "yz+", "yz-"), 1),
    "rest": 0,
    "coupled": 3,
    "capped": 3,
}.items():
    start = pins[name, 0]
    h = np.array(start["vectors_A"]).T
    xyz = np.array(start["xyz_A"])
    for step in range(last + 1):
        pin = pins.pop((name, step))
        w = virial(start, h, xyz)
        check(start, pin, h, xyz, w, step, StressConverged(stol=1e-8))
        if name == "rest":
            check(start, pin, h, xyz, w, 5, StressConverged(), True)
        if name == "xy+" and step == 1:
            # Only z is tested. Its pressure is exactly zero even after shear.
            for tol in (0.5, 1.0, 1.5):
                check(
                    start,
                    pin,
                    h,
                    xyz,
                    w,
                    1,
                    StressConverged(1.0, tol, False, False, True),
                    tol > 1.0,
                )
        if step == last:
            break
        strain = w * BAR / (BULK * np.linalg.det(h))
        strain[~np.eye(3, dtype=bool)] *= 0.5
        cap = start["max_strain"]
        f = np.eye(3) + np.clip(strain, -cap, cap)
        if name == "coupled" and step == 0:
            doubled = np.where(np.eye(3, dtype=bool), strain, 2 * strain)
            for wrong in (
                f @ h.T,
                h @ f,
                (np.eye(3) + doubled) @ h,
                (np.eye(3) - strain) @ h,
            ):
                with np.testing.assert_raises(AssertionError):
                    compare(wrong, f @ h)
            with np.testing.assert_raises(AssertionError):
                compare(
                    virial(
                        dict(start, images=[[0, 0, 0], *start["images"][1:]]), h, xyz
                    ),
                    w,
                    1e-8,
                )
        h = f @ h
        xyz = xyz @ f.T
assert not pins
