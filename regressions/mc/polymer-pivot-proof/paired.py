"""Emit matched draws and tag-ordered public Frame states as JSON lines."""

import json
import subprocess
import sys
from pathlib import Path

import atomiverse as av
import numpy as np

from replay import setup, snapshot, trial


def run(pin, order, reverse, recorder, output):
    if reverse:
        pin = dict(pin, path=pin["path"][::-1], angle=[1, 2, 3])
    seed = pin["seeds"]["geometry"][0]
    frame, mc = setup(pin, seed, order, True)
    mc.run(frame, 0)
    md = av.MD(units=pin["units"])
    md.enable_profiling("off")
    md.set_integrator(av.VelocityVerlet(0.001))
    md.set_evaluator(av.AngleCosine([pin["K_eV"]]))
    rows = np.argsort(order)
    pivot, moving = (2, slice(0, 2)) if reverse else (1, slice(2, None))
    positions = np.array(pin["xyz_A"], dtype=float)
    box = pin["box_A"]
    expected_energy = mc.current_energy()
    accepted = crossings = nonzero_rejections = 0

    def record(step, draw):
        raw = snapshot(frame, mc)
        md.run(frame, 0)
        atoms = frame["atoms"]
        columns = {k: np.asarray(atoms[k])[rows] for k in sorted(atoms.keys())}
        assert np.array_equal(columns["tag"], pin["tags"])
        xyz = np.column_stack([columns[k] for k in "xyz"])
        images = np.column_stack([columns["i" + k] for k in "xyz"])
        assert np.all((xyz >= 0) & (xyz < box))
        np.testing.assert_allclose(
            xyz + box * images, positions, atol=pin["geometry_atol"], rtol=0
        )
        assert abs(frame.meta["energy"] - expected_energy) <= pin["energy_atol_eV"]
        assert abs(mc.current_energy() - expected_energy) <= pin["energy_atol_eV"]
        print(
            json.dumps(
                {
                    "step": step,
                    "order": order,
                    "path": pin["path"],
                    "draw": draw,
                    "accepts": accepted,
                    "atoms": columns,
                    "meta": dict(frame.meta.items()),
                    "mc_energy": raw["mc"],
                    "mc_force": [raw["atoms", k][rows] for k in ("fx", "fy", "fz")],
                    "mc_stress": raw["meta", "stress"],
                },
                default=lambda x: np.asarray(x).tolist(),
            ),
            file=output,
        )

        return raw

    raw = record(0, None)
    with subprocess.Popen(
        [recorder], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        print(seed, pin["max_angle_rad"], file=proc.stdin, flush=True)
        for step in range(1, 65):
            path, x, y, z, theta = map(float, proc.stdout.readline().split())
            axis = np.array([x, y, z])
            v = positions[moving] - positions[pivot]
            candidate = positions.copy()
            c = np.cos(theta)
            candidate[moving] = (
                positions[pivot]
                + v * c
                + np.cross(axis, v) * np.sin(theta)
                + np.outer(v @ axis, axis) * (1 - c)
            )
            if step == 1:
                rigid, _, _ = trial(pin, seed, order, False)
                np.testing.assert_allclose(
                    candidate, rigid, atol=pin["geometry_atol"], rtol=0
                )
            a, b, d = candidate[pin["angle"]]
            energy = pin["K_eV"] * (1 + (a - b) @ (d - b) / pin["bond_length_A"] ** 2)
            delta = (energy - expected_energy) / pin["K_eV"]
            print(int(delta > 0), file=proc.stdin, flush=True)
            u = float(proc.stdout.readline())
            before = snapshot(frame, mc)
            mc.run(frame, 1)
            commit = delta <= 0 or u < np.exp(-delta)
            if commit:
                accepted += 1
                crossings += int(np.any(candidate // box != positions // box))
                positions, expected_energy = candidate, energy
            assert mc.attempts() == step and mc.accepts() == accepted, step
            previous = raw
            raw = record(step, [int(path), x, y, z, theta, u])
            if not commit:
                for key in previous:
                    assert np.array_equal(previous[key], raw[key]), (step, key)
                after = snapshot(frame, mc)
                assert before.keys() == after.keys()
                for key in before:
                    assert np.array_equal(before[key], after[key]), (step, key)
                nonzero_rejections += int(
                    any(np.any(before["atoms", k]) for k in ("fx", "fy", "fz"))
                )
        proc.stdin.close()
        assert proc.wait() == 0
    assert crossings > 1 and nonzero_rejections


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to keep all checks enabled")
    deck = json.loads(Path(sys.argv[1]).read_text())
    with Path(sys.argv[3]).open("w") as output:
        for permutation in deck["orders"]:
            for reversed_cut in (False, True):
                run(deck, permutation, reversed_cut, sys.argv[2], output)
