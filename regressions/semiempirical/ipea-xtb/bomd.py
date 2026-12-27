"""Pin or replay isolated IPEA trajectories. Run with the repository on PYTHONPATH."""

import argparse
import io
import json
import os
import sys
import tempfile
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

from tools.tb_oracle.pin_ipea import pin, staged_ipea

HERE = Path(__file__).parent
DECK = json.loads((HERE / "bomd.json").read_text())
PINS = HERE / "bomd-xtb-6.8.0.jsonl"
KAPPA = 1e-4 * 1.602176634e-19 / (1e-3 / 6.02214076e23)
Z = {"H": 1, "C": 6, "N": 7, "O": 8}


class Trajectory:
    def __init__(self, symbols, r, v, h):
        self.frame = molpy.Frame()
        self.frame.meta["units_style"] = "metal"
        self.frame.box = molpy.Box.cube(float(np.max(r) + 20))
        atoms = molpy.Block()
        atoms.insert("atomic_number", np.array([Z[s] for s in symbols], np.uint32))
        atoms.insert("mass", np.array([DECK["mass_u"][s] for s in symbols]))
        for axis, x, u in zip("xyz", r.T, v.T):
            atoms.insert(axis, x.copy())
            atoms.insert("v" + axis, u.copy())
        self.frame["atoms"] = atoms
        self.method = av.IPEA()
        self.method.with_forces = True
        self.md = av.MD(units="metal")
        self.md.set_integrator(av.VelocityVerlet(h))
        self.md.set_evaluator(self.method)

    def advance(self, steps):
        self.md.run(self.frame, steps)
        if not 0 <= self.method.last_scc_residual() < self.method.scc_tol:
            raise ValueError("unconverged IPEA")
        a = self.frame["atoms"]
        return tuple(np.column_stack([a[p + k] for k in "xyz"]) for p in ("", "v", "f"))


def gradient(directory, name, symbols, r):
    with tempfile.TemporaryDirectory() as tmp:
        case = Path(tmp) / name
        case.mkdir()
        lines = [f"{s} {x:.17g} {y:.17g} {z:.17g}" for s, (x, y, z) in zip(symbols, r)]
        (case / "mol.xyz").write_text("\n".join([str(len(r)), name, *lines, ""]))
        with redirect_stdout(io.StringIO()) as capture:
            pin(case, directory, 0.01)
        return json.loads(capture.getvalue())


def check_geometry(record, name, symbols, r):
    rows = [line.split() for line in record["xyz_angstrom"]]
    if (
        record["xtb"] != "6.8.0"
        or record["banner"] != "I P E A - x T B"
        or record["case"] != name
        or [row[0] for row in rows] != symbols
    ):
        raise ValueError("unexpected IPEA pin")
    np.testing.assert_allclose(
        np.array([row[1:] for row in rows], float), r, atol=1e-12, rtol=0
    )
    return -np.array(record["gradient_Eh_bohr"]) * 27.211386245988 * 1.8897261245650618


def run(name, dt, directory, records, output):
    xyz = Path("tools/tb_oracle/inputs/xtb") / name / "mol.xyz"
    rows = [line.split() for line in xyz.read_text().splitlines()[2:]]
    symbols = [row[0] for row in rows]
    r = np.array([row[1:] for row in rows], float) + 10
    v = np.array(DECK["velocity_A_ps"][: len(r)])
    h = dt / 1000
    kick = h * KAPPA / 2 / np.array([DECK["mass_u"][s] for s in symbols])[:, None]
    path = Trajectory(symbols, r, v, h)
    steps = DECK["steps"]
    continuous = Trajectory(symbols, r, v, h)
    split = Trajectory(symbols, r, v, h)
    tolerance = np.full_like(r, 0.001)
    if name == "h2o_pair_ipea_switch":
        tolerance[:, 2] = 1e-7
    roundoff = 16 * np.finfo(float).eps * max(1, np.max(abs(r))) / h
    dr = dv = 0
    previous = None
    for step in range(steps + 1):
        x, u, f = path.advance(int(step > 0))
        if not step:
            np.testing.assert_array_equal(x, r)
            np.testing.assert_array_equal(u, v)
        else:
            old_x, old_u, old_f, ref, impulse_error = previous
            half = (x - old_x) / h
            np.testing.assert_allclose(
                half, old_u + kick * old_f, atol=roundoff, rtol=0
            )
            np.testing.assert_allclose(u, half + kick * f, atol=roundoff, rtol=0)
            v = v + kick * ref
            r = r + h * v
            dv = dv + impulse_error + roundoff
            dr = dr + h * dv
        key = {"case": name, "dt_fs": dt, "step": step}
        if directory:
            independent = gradient(directory, name, symbols, r)
            same = gradient(directory, name, symbols, x) if step else independent
        else:
            row = next(records)
            if any(row[k] != value for k, value in key.items()):
                raise ValueError("missing or unordered trajectory")
            independent = row["independent"]
            same = row["visited"] if step else independent
        ref = check_geometry(independent, name, symbols, r)
        target = check_geometry(same, name, symbols, x)
        impulse_error = kick * (tolerance + abs(ref - target))
        if step:
            v = v + kick * ref
            dv = dv + impulse_error + roundoff
        if directory:
            key.update(independent=independent, velocity_A_ps=v.tolist())
            if step:
                key["visited"] = same
            print(json.dumps(key, allow_nan=False), file=output)
        else:
            np.testing.assert_allclose(v, row["velocity_A_ps"], atol=1e-12, rtol=0)
            de = path.frame.meta["energy"] - same["TOTAL ENERGY_Eh"] * 27.211386245988
            if not abs(de) <= 0.05 or not np.all(abs(f - target) <= tolerance):
                raise ValueError(
                    f"{key}: energy error {de}, signed force errors {f - target}"
                )
            if not np.all(abs(x - r) <= dr) or not np.all(abs(u - v) <= dv):
                raise ValueError(f"{key}: trajectory outside propagated bounds")
            print(
                json.dumps(
                    dict(
                        **key,
                        xtb=same["xtb"],
                        energy_error=de,
                        force_error=float(abs(f - target).max()),
                        dx=float(abs(x - r).max()),
                        dx_bound=float(np.max(dr)),
                        dv=float(abs(u - v).max()),
                        dv_bound=float(np.max(dv)),
                    ),
                    allow_nan=False,
                )
            )
        previous = x, u, f, ref, impulse_error
        if step == 2:
            split.advance(2)
            if name == "h2o_ipea_tilted":
                failing = Trajectory(symbols, x, u, h)
                failing.method.max_scc = 1
                try:
                    failing.advance(1)
                except RuntimeError as exc:
                    if "SCC did not converge" not in str(exc):
                        raise
                else:
                    raise ValueError("unconverged continuation succeeded")
            fresh = Trajectory(symbols, x, u, h)
    for other, n in ((continuous, steps), (split, steps - 2), (fresh, steps - 2)):
        np.testing.assert_allclose(other.advance(n), (x, u, f), atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            other.frame.meta["energy"], path.frame.meta["energy"], atol=1e-12, rtol=0
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", action="store_true")
    parser.add_argument("--parameters", type=Path)
    parser.add_argument("--acc", type=float, choices=[0.01], default=0.01)
    args = parser.parse_args()
    if args.pin != bool(args.parameters):
        parser.error("use --pin and --parameters together")
    if args.pin:
        # Keep native MD logging out of the JSON Lines stream.
        output = os.fdopen(os.dup(1), "w")
        os.dup2(2, 1)
        records = None
    else:
        records = map(json.loads, PINS.read_text().splitlines())
        output = sys.stdout
    with staged_ipea(args.parameters) if args.pin else nullcontext() as directory:
        for case in DECK["cases"]:
            for dt in DECK["dt_fs"]:
                run(case, dt, directory, records, output)
    if records and next(records, None) is not None:
        raise ValueError("extra trajectory records")
    output.flush()
