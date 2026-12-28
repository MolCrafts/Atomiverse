"""Replay LAMMPS RATTLE and the archived 1 ps drift through public SETTLE."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.md import MD, FixSettle
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut, LJTypeCoeff

OH = 0.9572
HH = 2 * OH * np.sin(np.deg2rad(104.52 / 2))


def prepare(x, v, length=24.0, dt=1.0, hh=HH, *, constrained=True):
    frame = molpy.Frame()
    frame.meta["units_style"] = "real"
    frame.box = molpy.Box.cube(length)
    atoms = molpy.Block()
    tags = np.arange(1, len(x) + 1, dtype=np.int32)
    atoms.insert("tag", tags)
    atoms.insert("type_id", np.tile([1, 2, 2], len(x) // 3).astype(np.uint64))
    atoms.insert("mass", np.tile([15.9994, 1.008, 1.008], len(x) // 3))
    for axis, pos, vel in zip("xyz", x.T, v.T, strict=True):
        atoms.insert(axis, pos.copy())
        atoms.insert("v" + axis, vel.copy())
    frame["atoms"] = atoms
    sim = MD(device="cpu", units="real")
    sim.set_integrator(VelocityVerlet(dt))
    sim.set_neighbor(NeighborList(8.5, 2.0))
    sim.set_evaluator(LJCut([LJTypeCoeff(1, 1, 0.1521, 3.1507)], 8.5))
    if not constrained:
        return sim, frame
    fix = FixSettle(dt, OH, hh)
    for i in range(1, len(x) + 1, 3):
        fix.add_water(i, i + 1, i + 2)
    sim.set_observer(fix)
    return sim, frame


def columns(frame, prefix):
    atoms = frame["atoms"]
    rows = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][rows], np.arange(1, len(rows) + 1))
    return np.column_stack([atoms[prefix + axis] for axis in "xyz"])[rows]


def check_constraints(x, v, hh):
    bonds = x.reshape(-1, 3, 3)
    speeds = v.reshape(-1, 3, 3)
    dr = bonds - np.roll(bonds, -1, axis=1)
    dv = speeds - np.roll(speeds, -1, axis=1)
    length = np.linalg.norm(dr, axis=2)
    error = np.max(abs(length / [OH, hh, OH] - 1))
    residual = np.max(abs(np.sum(dr * dv, axis=2) / length))
    assert error <= 1e-10 and residual <= 1e-10
    return error, residual


def replay():
    for line in (
        Path(__file__).with_name("settle_lammps.jsonl").read_text().splitlines()
        + Path(__file__).with_name("settle_slow_oh.jsonl").read_text().splitlines()
    ):
        pin = json.loads(line)
        target = (np.array(pin["x"]) + 24 * np.array(pin["image"])).reshape(-1, 3)
        velocity = np.array(pin["v"]).reshape(-1, 3)
        if pin["step"] == 0:
            start = np.array(pin["x"]).reshape(-1, 3), velocity
        sim, frame = prepare(*start)
        sim.run(frame, pin["step"])
        x, v = columns(frame, ""), columns(frame, "v")
        x += 24 * np.rint((target - x) / 24)
        np.testing.assert_allclose(x, target, rtol=1e-8, atol=0)
        np.testing.assert_allclose(v, velocity, rtol=1e-8, atol=0)
        error, residual = check_constraints(x, v, HH)
        if "pe" in pin:
            frozen, snapshot = prepare(target, velocity, constrained=False)
            frozen.run(snapshot, 0)
            for actual, expected in (
                (snapshot.meta["energy"], pin["pe"]),
                (columns(snapshot, "f").ravel(), pin["force"]),
                (snapshot.meta["stress"], pin["virial"]),
            ):
                np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)
        print(
            json.dumps(
                dict(
                    case=pin["case"],
                    step=pin["step"],
                    version=pin["version"],
                    x_rel=np.max(abs((x - target) / target)),
                    v_rel=np.max(abs((v - velocity) / velocity)),
                    distance=error,
                    residual=residual,
                )
            )
        )

    # Rotation about the H–H axis gives the hydrogens equal velocities.
    axis = np.array([1.0, 2.0, 2.0]) / 3
    bisector = np.array([2.0, 1.0, -2.0]) / 3
    half = HH / 2
    height = np.sqrt(OH**2 - half**2)
    triangle = np.array([bisector * height, -axis * half, axis * half])
    boost = np.array([0.002, -0.001, 0.0015])
    x = 5 + triangle
    spin = np.cross(0.003 * axis, triangle)
    for origin, drift, length, rotation in (
        (5, np.zeros(3), 24, np.cross(0.003 * axis, x - 5)),
        (5, boost, 90, spin),
        (70, boost, 90, spin),
    ):
        sim, frame = prepare(origin + triangle, rotation + drift, length=length)
        sim.run(frame, 10)
        v = columns(frame, "v")
        error, residual = check_constraints(columns(frame, ""), v, HH)
        np.testing.assert_allclose(v[1], v[2], rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            np.linalg.norm(v[0] - v[1]), 0.003 * height, rtol=1e-8
        )
        print(
            json.dumps(
                dict(
                    case="hh_axis",
                    origin=origin,
                    drift=drift.tolist(),
                    step=10,
                    distance=error,
                    residual=residual,
                )
            )
        )
        motion = columns(frame, "") - origin - 10 * drift
        if not np.any(drift):
            reference = motion, v
        else:
            np.testing.assert_allclose(motion, reference[0], rtol=0, atol=1e-10)
            np.testing.assert_allclose(v - drift, reference[1], rtol=0, atol=1e-10)

    # Resolve rotation far below the drift speed. Check the vector so
    # that erasing the rotation cannot satisfy the tangency check.
    for h in (1, 2):
        unit = (triangle[h] - triangle[0]) / OH
        rotation = np.cross(1e-11 * unit, triangle - triangle[0])
        for origin in (5, 70):
            for drift in (np.zeros(3), boost):
                for steps in range(1, 11):
                    sim, frame = prepare(origin + triangle, rotation + drift, length=90)
                    sim.run(frame, steps)
                    pos, vel = columns(frame, ""), columns(frame, "v")
                    check_constraints(pos, vel, HH)
                    np.testing.assert_array_equal(vel[0], vel[h])
                    np.testing.assert_allclose(
                        vel[3 - h] - vel[0],
                        rotation[3 - h],
                        rtol=1e-8,
                        atol=np.spacing(np.max(abs(drift))),
                    )
                    for i, j, target in ((0, 1, OH), (0, 2, OH), (1, 2, HH)):
                        r, dv = pos[i] - pos[j], vel[i] - vel[j]
                        length = np.linalg.norm(r)
                        assert abs(length - target) <= 1e-10
                        if np.any(dv):
                            assert abs(r @ dv) / (length * np.linalg.norm(dv)) < 1e-8
                print(
                    json.dumps(
                        dict(
                            case="slow_oh",
                            h=h,
                            origin=origin,
                            drift=drift.tolist(),
                            steps=steps,
                        )
                    )
                )

    slow = np.cross(1e-11 * axis, triangle)
    for drift in (np.zeros(3), boost):
        sim, frame = prepare(x, slow + drift, length=90)
        sim.run(frame, 10)
        v = columns(frame, "v")
        error, residual = check_constraints(columns(frame, ""), v, HH)
        np.testing.assert_array_equal(v[1], v[2])
        np.testing.assert_allclose(
            v[0] - v[1], slow[0], rtol=1e-8, atol=np.spacing(np.max(abs(drift)))
        )
        print(
            json.dumps(
                dict(
                    case="slow_hh_axis",
                    drift=drift.tolist(),
                    step=10,
                    distance=error,
                    residual=residual,
                )
            )
        )

    # The oxygen forces act along the symmetry axes, so neither water
    # should rotate even as they accelerate towards or away from each other.
    for hh in (1.5139, HH):
        half = hh / 2
        water = 5 + np.array(
            [[0, np.sqrt(OH**2 - half**2), 0], [-half, 0, 0], [half, 0, 0]]
        )
        for gap in (3, 4):
            x = np.vstack((water, water + [0, gap, 0]))
            sim, frame = prepare(x, np.zeros_like(x), hh=hh)
            sim.run(frame, 10)
            v = columns(frame, "v")
            error, residual = check_constraints(columns(frame, ""), v, hh)
            assert np.max(np.ptp(v.reshape(2, 3, 3), axis=1)) <= 1e-10
            assert v[0, 1] * v[3, 1] < 0
            print(
                json.dumps(
                    dict(
                        case="aligned",
                        hh=hh,
                        gap=gap,
                        distance=error,
                        residual=residual,
                    )
                )
            )

    half = 1.5139 / 2
    x = 5 + np.array([[0, np.sqrt(OH**2 - half**2), 0], [-half, 0, 0], [half, 0, 0]])
    v = np.tile([0.002, -0.001, 0.0015], (3, 1))
    sim, frame = prepare(x, v, dt=2.0, hh=1.5139)
    sim.run(frame, 500)
    drift = np.max(abs(columns(frame, "") - (x + 1000 * v)))
    assert drift <= 1e-9
    print(json.dumps(dict(case="drift", step=500, error=drift)))


if __name__ == "__main__":
    replay()
