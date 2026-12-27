"""Replay isolated water through public MD and compare full-step DFTB+ states."""

import hashlib
import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

from tools.tb_oracle.pin_dftb2_bomd import DECK, GEO, MIO

HA = 27.211386245988
BOUNDS = dict(
    position=3.7e-8,
    velocity=8.0025e-5,
    force=1.0025e-5,
    potential=3e-7 + 5e-11 * HA,
    kinetic=3e-7 + 5e-11 * HA,
    total=6e-7 + 5e-11 * HA,
)
WATER = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
VELOCITY = np.array([[0.2, -0.1, 0.3], [1.1, 0.4, -0.7], [-0.6, 0.8, 0.5]])


class WaterMD:
    def __init__(self, positions, dt_fs):
        n = len(positions) // 3
        self.frame = molpy.Frame()
        self.frame.box = molpy.Box.cube(float(np.ptp(positions) + 20))
        self.frame.meta["units_style"] = "metal"
        atoms = molpy.Block()
        for axis, x, v in zip("xyz", positions.T, VELOCITY.T):
            atoms.insert(axis, x.copy())
            atoms.insert("v" + axis, np.tile(v, n))
        atoms.insert("mass", np.tile([15.9994, 1.00794, 1.00794], n))
        atoms.insert("atomic_number", np.tile(np.array([8, 1, 1], dtype=np.uint32), n))
        self.frame["atoms"] = atoms
        self.method = av.DFTB2(av.DftbSkSet.mio).predictor(1)
        self.method.boundary = av.DftbBoundary.cluster
        self.method.mix_beta = 0.8
        self.method.scc_tol = 1e-10
        self.method.max_scc = 200
        self.md = av.MD(units="metal")
        self.md.set_integrator(av.VelocityVerlet(dt_fs / 1000))
        self.md.set_evaluator(self.method)

    def state(self):
        atoms = self.frame["atoms"]
        e = self.frame.meta["energy"]
        k = self.frame.meta["kinetic"]
        result = dict(potential=e, kinetic=k, total=e + k)
        for name, prefix in [("position", ""), ("velocity", "v"), ("force", "f")]:
            result[name] = np.column_stack([atoms[prefix + a] for a in "xyz"]).ravel()
        return result


def reference():
    header, *rows = map(
        json.loads, Path(__file__).with_name("bomd.jsonl").read_text().splitlines()
    )
    if (
        header["version"] != "DFTB+ 26.1"
        or header["sha256"] != MIO
        or header["inputs"]
        != [hashlib.sha256(p.read_bytes()).hexdigest() for p in (DECK, GEO)]
    ):
        raise ValueError("unexpected oracle or inputs")
    expected = [
        (run, 0.8 / steps, i)
        for steps in (8, 16, 32)
        for run in ("nominal", "tight", "repeat")
        for i in range(steps + 1)
    ]
    if [(r["run"], r["dt_fs"], r["step"]) for r in rows] != expected:
        raise ValueError("missing or unordered oracle records")
    nominal = {}
    for row in rows:
        index = (row["dt_fs"], row["step"])
        if row["run"] == "nominal":
            nominal[index] = row
            continue
        if not (
            1 <= row["iterations"] <= 200
            and 0 <= row["residual"] <= (1e-12 if row["run"] == "tight" else 1e-10)
        ):
            raise ValueError(f"unconverged control at {index}")
        for key in BOUNDS:
            # A single last-place difference can straddle a decimal rounding boundary.
            allowance = 1.000001e-8 if key in ("force", "velocity") else 0
            np.testing.assert_allclose(
                row[key], nominal[index][key], rtol=0, atol=allowance, equal_nan=False
            )
    return list(nominal.values())


def check_static():
    """Reproduce the archived water pin and oxygen-x derivative gate."""
    run = WaterMD(WATER, 0.1)
    force = run.method.forces(run.frame)
    np.testing.assert_allclose(
        run.frame.meta["energy"], -110.9589675208, atol=1e-4, rtol=0
    )
    energies = []
    h = 1e-4
    for displacement in (-h, h):
        geometry = WATER.copy()
        geometry[0, 0] += displacement
        displaced = WaterMD(geometry, 0.1)
        displaced.method.run(displaced.frame)
        energies.append(displaced.frame.meta["energy"])
    np.testing.assert_allclose(
        force[0, 0],
        (energies[0] - energies[1]) / (2 * h),
        atol=1e-5,
        rtol=0,
        equal_nan=False,
    )


def replay(rows):
    drifts = []
    for steps in (8, 16, 32):
        dt = 0.8 / steps
        ref = [r for r in rows if r["dt_fs"] == dt]
        if [r["step"] for r in ref] != list(range(steps + 1)):
            raise ValueError("missing or unordered step")
        run = WaterMD(WATER, dt)
        errors = dict.fromkeys(BOUNDS, 0.0)
        counts = []
        for i, row in enumerate(ref):
            run.md.run(run.frame, int(i > 0))
            state = run.state()
            counts.append(run.method.last_scc_iterations())
            if not (
                1 <= counts[-1] <= 200
                and 0 <= run.method.last_scc_residual() <= 1e-10
                and 1 <= row["iterations"] <= 200
                and 0 <= row["residual"] <= 1e-10
            ):
                raise ValueError(f"SCC failure at {i}")
            for key, limit in BOUNDS.items():
                target = np.asarray(row[key]) * (
                    HA if key in ("potential", "kinetic", "total") else 1
                )
                delta = np.max(np.abs(state[key] - target))
                if np.shape(state[key]) != target.shape or not delta <= limit:
                    raise ValueError((dt, i, key, state[key], target, delta))
                errors[key] = max(errors[key], float(delta))
            if i == 0:
                start = state["total"]
        drift = state["total"] - start
        np.testing.assert_allclose(
            drift, (ref[-1]["total"] - ref[0]["total"]) * HA, atol=5e-9, rtol=0
        )
        drifts.append(drift)
        print(
            json.dumps(
                dict(
                    oracle="DFTB+ 26.1",
                    dt_fs=dt,
                    iterations=counts,
                    max_error=errors,
                    drift=drift,
                )
            )
        )
        if steps == 8:
            for chunks in [(8,), (3, 5)]:
                other = WaterMD(WATER, dt)
                for chunk in chunks:
                    other.md.run(other.frame, chunk)
                for key, value in other.state().items():
                    np.testing.assert_allclose(
                        value, state[key], atol=1e-10, rtol=0, equal_nan=False
                    )
    for ratio in np.abs(np.array(drifts[:-1]) / drifts[1:]):
        if not 3.5 <= ratio <= 4.5:
            raise ValueError(f"drift refinement ratio {ratio}")


if __name__ == "__main__":
    check_static()
    replay(reference())
