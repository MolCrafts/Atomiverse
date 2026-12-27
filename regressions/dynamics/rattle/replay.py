"""Compare public MD trajectories to completed LAMMPS states."""

import argparse
import json
import os
import sys
from itertools import groupby
from pathlib import Path

import molpy
import numpy as np
from atomiverse.md import MD, FixRattle, FixShake
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools/lammps_oracle"))
from inputs.rattle.state import CASES, state


def trajectory(
    data, length, bonds, target, angle_constraint=None, rule=FixRattle, *, device="cpu"
):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(length)
    atoms = molpy.Block()
    types = data[:, 0].astype(np.uint32)
    atoms.insert("type_id", types)
    atoms.insert("tag", np.arange(1, len(data) + 1, dtype=np.int32))
    atoms.insert("mass", np.where(types == 1, 2.0, 1.0))
    for d, key in enumerate("xyz"):
        x = data[:, 1 + d]
        atoms.insert(key, x % length)
        atoms.insert("i" + key, (x // length).astype(np.int32))
        atoms.insert("v" + key, data[:, 4 + d].copy())
    frame["atoms"] = atoms
    topology = {"bonds": bonds}
    if angle_constraint is not None:
        topology["angles"], distance_13 = angle_constraint
    for name, rows in topology.items():
        block = molpy.Block()
        for axis, values in zip("ijk", np.asarray(rows).T):
            block.insert("atom" + axis, values.astype(np.uint32))
        block.insert("type_id", np.ones(len(rows), dtype=np.uint32))
        frame[name] = block
    md = MD(device=device, units="lj")
    md.set_integrator(VelocityVerlet(0.001))
    md.set_neighbor(NeighborList(2.5, 0.3))
    md.set_evaluator(LJCut(1.0, 1.0, 2.5, s12=0.0, s13=1.0, s14=1.0, energy_shift=True))
    fix = rule(0.001, tolerance=1e-12, max_iter=500)
    fix.constrain_bond(1, target)
    if angle_constraint is not None:
        fix.constrain_angle(1, distance_13)
    md.set_observer(fix)
    return md, frame


def read(frame):
    atoms = frame["atoms"]
    ids = np.asarray(atoms["tag"])
    order = np.argsort(ids)
    return ids[order], *(
        np.column_stack([atoms[prefix + d] for d in "xyz"])[order]
        for prefix in ("", "v")
    )


def observables(frame):
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    force = np.column_stack([atoms["f" + d] for d in "xyz"])[order]
    stress = np.asarray(frame.meta["stress"])
    assert stress.shape == (6,)
    return {
        "energy": np.atleast_1d(frame.meta["energy"]),
        "force": force,
        "stress": stress,
    }


def replay(control, device, paired):
    worst = {}

    def check(key, value, where):
        if not np.isfinite(value):
            raise ValueError((key, where, value))
        if key not in worst or value > worst[key][0]:
            worst[key] = float(value), where

    ends = {}
    count = 0
    with (HERE / "reference.jsonl").open() as file:
        for (case, mode), rows in groupby(
            map(json.loads, file), lambda row: (row["case"], row["mode"])
        ):
            if control and case == "startup":
                continue
            _, _, trimer, rigid = CASES[case]
            bonds = [(0, 1), (0, 3)] if trimer else [(0, 1)]
            edges = [(i, j, 1.0) for i, j in bonds]
            if rigid:
                edges.append((1, 3, 1.6))
            args = (
                np.asarray(state(case)),
                12.0,
                bonds,
                1.0,
                ([(1, 0, 3)], 1.6) if rigid else None,
                FixShake if control else FixRattle,
            )
            md, frame = trajectory(*args, device=device)
            if device == "cuda":
                md.set_pressure_series(os.devnull, 1, 1.0, 0)
            if paired:
                cpu, reference = trajectory(*args)
            step = 0
            for row in rows:
                count += 1
                md.run(frame, row["step"] - step)
                if paired:
                    cpu.run(reference, row["step"] - step)
                step = row["step"]
                ids, x, v = read(frame)
                assert ids.tolist() == row["id"] and row["version"] == 20250722
                assert row["box"] == [[0] * 3, [12] * 3]
                where = (case, mode, step)
                if paired:
                    values = observables(frame)
                    for key, ref in observables(reference).items():
                        actual = values[key]
                        assert np.all(actual[ref == 0] == 0), (where, key, actual, ref)
                        err = np.abs((actual - ref) / np.where(ref == 0, 1, ref))
                        index = np.unravel_index(err.argmax(), err.shape)
                        if key == "force":
                            component = (int(ids[index[0]]), "xyz"[index[1]])
                        elif key == "stress":
                            component = ("xx yy zz xy xz yz".split()[index[0]],)
                        else:
                            component = ()
                        check(key, err[index], (*where, *component))
                    if case == "startup":
                        # No face crossing here. Subtract the physical pair virial.
                        pair_xx = (x[:, 0] - x[0, 0]) @ values["force"][:, 0]
                        assert abs(values["stress"][0] - pair_xx) > 1e-9
                for i, j, d in edges:
                    r = x[i] - x[j]
                    r -= 12 * np.rint(r / 12)
                    check(
                        "distance", abs(r @ r - d * d) / (d * d), (*where, i + 1, j + 1)
                    )
                    check(
                        "tangent",
                        abs(r @ (v[i] - v[j])) / (d * d),
                        (*where, i + 1, j + 1),
                    )
                for key, actual in (("x", x % 12), ("v", v)):
                    ref = np.asarray(row[key]).reshape(-1, 3)
                    if key == "x":
                        ref %= 12
                    assert np.all(actual[ref == 0] == 0)
                    err = np.abs((actual - ref) / np.where(ref == 0, 1, ref))
                    i, k = np.unravel_index(err.argmax(), err.shape)
                    check(key, err[i, k], (*where, int(ids[i]), "xyz"[k]))
                    if step == 100 and mode == "whole":
                        ends[case, key] = actual
                    if step == 100 and mode == "split":
                        np.testing.assert_allclose(
                            actual, ends[case, key], rtol=1e-8, atol=0
                        )
    print(json.dumps(dict(version=20250722, device=device, count=count, worst=worst)))
    assert count == (525 if control else 526)
    if paired:
        for key in ("energy", "force", "stress"):
            assert worst[key][0] <= 1e-9, (key, worst[key])
    for key in ("tangent", "distance", "x", "v"):
        if worst[key][0] > (1e-12 if key in ("distance", "tangent") else 1e-8):
            raise AssertionError((key, worst[key]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shake",
        action="store_true",
        help="negative control without final velocity projection",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--paired", action="store_true", help="compare CUDA to CPU in FP64"
    )
    args = parser.parse_args()
    replay(args.shake, "cuda" if args.paired else args.device, args.paired)
