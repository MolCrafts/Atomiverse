"""Public Python MD replay of the Gaussian Parry pins, including a moving step."""

import json
from pathlib import Path
import molpy
import numpy as np
from atomiverse.md import MD, ConstPotBO
from atomiverse.md.integrator import VelocityVerlet


def run(box, rows, alpha=0.5, cutoff=10, steps=0):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.from_lengths_tilts(box, [0, 0, 0])
    atoms = molpy.Block()
    n = len(rows)
    groups = {}
    bo = ConstPotBO(1, alpha, cutoff, 1e-20)
    types = []
    for eta, v in rows[:, 3:]:
        if eta and (eta, v) not in groups:
            groups[eta, v] = len(groups) + 1
            bo.add_electrode(groups[eta, v], v, eta)
        types.append(groups.get((eta, v), 9))
    atoms.insert("tag", np.arange(n, 0, -1, dtype=np.int32))
    atoms.insert("type_id", np.array(types[::-1], dtype=np.uint32))
    atoms.insert("mass", np.ones(n))
    atoms.insert("charge", np.where(rows[:, 3], 0.0, rows[:, 4])[::-1].copy())
    for i, axis in enumerate("xyz"):
        atoms.insert(axis, rows[::-1, i].copy())
        atoms.insert("v" + axis, np.zeros(n))
        atoms.insert("i" + axis, np.zeros(n, dtype=np.int32))
    frame["atoms"] = atoms
    sim = MD(units="metal").set_integrator(VelocityVerlet(0.0001))
    sim.set_observer(bo).set_thermo(1)
    sim.run(frame, steps)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    m = np.count_nonzero(rows[:, 3])
    Q = np.asarray(atoms["charge"])[order][:m]
    A = np.reshape(bo.last_matrix, (m, m))
    b = np.array(bo.ion_potentials)
    psi = rows[:m, 4]
    U = frame.meta["energy"]
    potential = A @ Q + b
    np.testing.assert_allclose(potential, psi + bo.potential_offset, atol=1e-12, rtol=0)
    assert (
        max(
            bo.neutrality_residual,
            bo.constrained_residual,
            abs(sum(np.asarray(atoms["charge"]))),
        )
        < 1e-12
    )
    assert abs(bo.solve_residual - abs(bo.potential_offset)) < 1e-12
    positions = np.column_stack([atoms[c] for c in "xyz"])[order]
    return positions, dict(
        A=A.ravel(),
        Q=Q,
        b=b,
        potential=potential,
        offset=[bo.potential_offset],
        U=[U],
        omega=[U - psi @ Q],
        terms=[Q @ A @ Q / 2, Q @ b, U - Q @ A @ Q / 2 - Q @ b],
        forces=np.column_stack([atoms["f" + c] for c in "xyz"])[order].ravel(),
        virial=frame.meta["stress"],
    )


def check(actual, expected):
    max_relative = max_zero = 0.0
    for key, value in actual.items():
        ref = np.asarray(expected[key])
        tol = np.where(
            ref == 0, 1e-12, np.abs(ref) * (1e-8 if key == "forces" else 1e-9)
        )
        error = abs(np.asarray(value) - ref)
        if error.shape != ref.shape or not np.all(error <= tol):
            raise AssertionError((key, value, ref, tol))
        nz = ref != 0
        max_relative = max(
            max_relative, float(np.max(error[nz] / abs(ref[nz]), initial=0))
        )
        max_zero = max(max_zero, float(np.max(error[~nz], initial=0)))
    return {"max_relative": max_relative, "max_zero": max_zero}


if __name__ == "__main__":
    for line in Path(__file__).with_name("pins.jsonl").read_text().splitlines():
        case = json.loads(line)
        box, atoms = case["inputs"]
        rows = np.array(atoms, float)
        _, data = run(box, rows)
        base = check(data, case["values"])
        shifted = rows.copy()
        shifted[:, :3] += [0.5, 0.25, 1]
        shifted[0, 0] += box[0]
        translated = check(
            run([*box[:2], box[2] * 2], shifted, 0.63, 15)[1], case["values"]
        )
        if case["name"] == "plates":
            positions, moving = run(box, rows, steps=1)
            assert np.any(positions[-1] != rows[-1, :3])
            rows[:, :3] = positions
            check(moving, run(box, rows)[1])
        print(
            json.dumps(
                {
                    "case": case["name"],
                    "ok": True,
                    "base": base,
                    "translated": translated,
                    "values": {k: np.asarray(v).tolist() for k, v in data.items()},
                }
            )
        )
