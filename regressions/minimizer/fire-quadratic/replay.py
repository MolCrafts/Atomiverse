"""Check public FIRE prefixes against the archived analytic offsets."""

import json
from fractions import Fraction
from pathlib import Path

import molpy
import numpy as np
from atomiverse.minimizer import FIRE, ForceConverged, Minimize
from atomiverse.potentials.bond import Harmonic

here = Path(__file__).resolve().parent
deck = json.loads((here / "input.json").read_text())
counts = {"free": 5, "small": 2, "mixed": 3}
paths = {case: [] for case in counts}
for line in (here / "REFERENCE.md").read_text().splitlines():
    fields = line.split()
    if fields and fields[0] in paths and fields[2:3] == ["q"]:
        case, move = fields[:2]
        path = paths[case]
        if int(move) != len(path):
            raise AssertionError(f"{case}: expected move {len(path)}, got {move}")
        path.append([float(Fraction(q)) for q in fields[3 : fields.index("E")]])
for case, count in counts.items():
    if len(paths[case]) != count:
        raise AssertionError(
            f"{case}: expected {count} checkpoints, got {len(paths[case])}"
        )


def replay(case, cap, budgets, *, early=False):
    path = paths[case]
    k = np.array(deck["K"][: len(path[0])])
    n = 2 * len(k)
    opt = Minimize(device="cpu", units=deck["units"])
    params = {
        key: float(Fraction(deck[key]))
        for key in ("dt0", "dt_max", "f_inc", "f_dec", "alpha0", "f_alpha")
    }
    opt.set_optimizer(
        FIRE(**params, n_min=deck["n_min"], max_step=float(Fraction(cap)))
    )
    opt.set_evaluator(Harmonic(deck["K"], [deck["r0"]] * len(deck["K"])))
    if early:
        opt.add_criterion(ForceConverged(2, 1, 1, 1, 2))

    signs = np.tile([-1.0, 1.0], len(k))
    y = np.repeat(16.0 * np.arange(1, len(k) + 1), 2)
    z = np.full(n, 16.0)
    velocity = np.tile([0.125, -0.25, 0.5], (n, 1))
    for budget in budgets:
        frame = molpy.Frame()
        frame.meta["units_style"] = deck["units"]
        frame.box = molpy.Box.cube(64)
        atoms = molpy.Block()
        atoms.insert("x", 16 + signs * (deck["r0"] / 2 + deck["q0"]))
        atoms.insert("y", y.copy())
        atoms.insert("z", z.copy())
        atoms.insert("mass", np.ones(n))
        atoms.insert("atomic_number", np.ones(n, dtype=np.uint32))
        for axis, column in zip("xyz", velocity.T, strict=True):
            atoms.insert("v" + axis, column.copy())
        frame["atoms"] = atoms
        bonds = molpy.Block()
        types = np.arange(len(k), dtype=np.uint32)
        bonds.insert("atomi", 2 * types)
        bonds.insert("atomj", 2 * types + 1)
        bonds.insert("type_id", types)
        frame["bonds"] = bonds

        result = opt.run(frame, budget)
        step = 2 if early else budget
        q = np.array(path[step])
        right = -4 * k * q
        length = deck["r0"] + 2 * q
        force = np.zeros((n, 3))
        force[:, 0] = signs * right.repeat(2)
        expected = {
            "xyz": np.column_stack((16 + signs * length.repeat(2) / 2, y, z)),
            "force": force,
            "velocity": velocity,
            "energy": np.sum(4 * k * q**2),
            "stress": np.array([length @ right, 0, 0, 0, 0, 0]),
        }
        actual = {
            name: np.column_stack([frame["atoms"][prefix + a] for a in "xyz"])
            for name, prefix in (("xyz", ""), ("force", "f"), ("velocity", "v"))
        }
        for key in ("energy", "stress"):
            actual[key] = np.asarray(frame.meta[key])
        row = dict(
            case=case,
            budget=budget,
            completed=result.iterations,
            converged=result.converged,
            reason=result.stop_reason,
            actual=actual,
            expected=expected,
            absolute_error={
                key: abs(actual[key] - value) for key, value in expected.items()
            },
        )
        print(
            json.dumps(row, default=lambda a: a.tolist(), allow_nan=False), flush=True
        )
        termination = (result.iterations, result.converged, result.stop_reason)
        target = (step, early, "force_converged" if early else "")
        if termination != target:
            raise AssertionError(
                f"{case} budget {budget}: expected (iterations, converged, reason) "
                f"{target}, got {termination}"
            )
        for key, value in expected.items():
            np.testing.assert_allclose(
                actual[key],
                value,
                rtol=0 if key == "velocity" else 1e-9,
                atol=0,
                equal_nan=False,
                err_msg=f"{case} move {step} {key}",
            )


for name, cap in zip(paths, deck["caps"], strict=True):
    replay(name, cap, range(len(paths[name])))
replay("free", deck["caps"][0], [4, 2**40], early=True)
