"""Replay the periodic OpenMM pins through public Minimize in metal units."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.minimizer import Minimize, StressConverged, TriclinicCellRelax
from atomiverse.potentials.bond import Harmonic
from numpy.testing import assert_allclose, assert_array_equal

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
devices = ("cpu", "cuda") if parser.parse_args().device == "cuda" else ("cpu",)

BAR = 1602176.634
BULK = BAR / 10
VOIGT = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])


def virial(start, h, xyz):
    i, j = np.array(start["bonds"]).T
    d = xyz[i] - xyz[j] - start["images"] @ h.T
    length = np.linalg.norm(d, axis=1)
    slope = 2 * start["K_eV_A2"] * (length - start["r0_A"])
    return np.einsum("b,bi,bj->ij", -slope / length, d, d)


def run(start, budget, criterion, backend):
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
    opt = Minimize(units="metal", device=backend)
    opt.set_optimizer(TriclinicCellRelax(1.0, start["max_strain"], BULK))
    opt.set_evaluator(Harmonic([start["K_eV_A2"]], [start["r0_A"]]))
    opt.add_criterion(criterion)
    result = opt.run(frame, budget)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    assert_array_equal(atoms["tag"][order], np.arange(1, len(order) + 1))
    pos = np.column_stack([atoms[k] for k in "xyz"])[order]
    forces = np.column_stack([atoms["f" + k] for k in "xyz"])[order]
    cell = np.asarray(frame.box.matrix)
    return result, dict(
        energy=frame.meta["energy"],
        virial=list(frame.meta["stress"]),
        cell=cell.tolist(),
        positions=pos.tolist(),
        forces=forces.tolist(),
        fractional=np.linalg.solve(cell, pos.T).T.tolist(),
    )


def compare(actual, expected, tol=1e-9):
    assert_allclose(actual, expected, rtol=tol, atol=0, equal_nan=False)


def check(start, pin, h, xyz, w, budget, criterion, stop=0):
    q, r = np.linalg.qr(h)
    q *= np.sign(np.diag(r))
    compare(pin["vectors_A"], np.triu(q.T @ h).T)
    compare(pin["xyz_A"], xyz @ q)
    reference = None
    for backend in devices:
        result, values = run(start, budget, criterion, backend)
        assert result.iterations == (stop or budget)
        assert result.converged == bool(stop)
        assert result.stop_reason == ("stress_converged" if stop else "")
        cell = np.asarray(values["cell"])
        pos = np.asarray(values["positions"])
        compare(cell, h)
        compare(pos, xyz)
        initial_cell = np.array(start["vectors_A"]).T
        initial_pos = np.array(start["xyz_A"])
        compare(values["fractional"], np.linalg.solve(initial_cell, initial_pos.T).T)
        inactive = np.all(w == 0, axis=1)
        assert_array_equal(cell[inactive], initial_cell[inactive])
        assert_array_equal(pos[:, inactive], initial_pos[:, inactive])
        compare(values["energy"], pin["energy_eV"])
        compare(values["forces"], pin["force_eV_A"] @ q.T)
        compare(values["virial"], w[VOIGT], 1e-8)
        if reference is not None:
            for key, expected in reference.items():
                compare(values[key], expected)
        reference = values
        print(
            json.dumps(
                dict(
                    case=pin["case"],
                    openmm=pin["openmm"],
                    device=backend,
                    budget=budget,
                    iterations=result.iterations,
                    converged=result.converged,
                    stop_reason=result.stop_reason,
                    **values,
                )
            ),
            flush=True,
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
            for budget in (5, 4096):
                check(start, pin, h, xyz, w, budget, StressConverged(), 1)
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
                    int(tol > 1.0),
                )
        if name == "coupled":
            pressure = w[0, 0] * BAR / np.linalg.det(h)
            if step == 1:
                first_pressure = pressure
            if step == 2:
                # Target the analytic second endpoint. The first misses by
                # four tolerances, even if its pressure has the opposite sign.
                tol = abs(first_pressure - pressure) / 4
                assert tol > 0
                check(
                    start,
                    pin,
                    h,
                    xyz,
                    w,
                    4096,
                    StressConverged(pressure, tol, True, False, False),
                    2,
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
