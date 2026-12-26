"""Replay the single-rank Brownian displacement comparisons through Python."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

N = 16384
D = 0.125
DT = 0.01
NO_FIELD = np.zeros(3)
FIELD = np.array([0.5, -0.25, 0.125])
START = np.indices((32, 32, 16)).reshape(3, N).T + [16.5, 16.5, 24.5]
TAGS = np.arange(1, N + 1, dtype=np.int32)
PINS = Path(__file__).with_name("lammps-20250722.jsonl")


def displacement(field, seed, steps):
    atoms = molpy.Block()
    for key, values in zip("xyz", START.T):
        atoms.insert(key, values.copy())
        atoms.insert("v" + key, np.zeros(N))
    atoms.insert("mass", np.ones(N))
    atoms.insert("charge", np.ones(N))
    atoms.insert("type_id", np.ones(N, dtype=np.uint32))
    atoms.insert("tag", TAGS.copy())
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(64)
    sim = av.MD(device="cpu", units="lj")
    sim.set_integrator(av.Brownian(dt=DT, D=D, temperature=1.25, seed=seed))
    sim.set_evaluator(av.FixEfield(*field))
    sim.run(frame, steps)
    result = frame["atoms"]
    order = np.argsort(result["tag"])
    np.testing.assert_array_equal(result["tag"][order], TAGS)
    return np.column_stack([result[k] for k in "xyz"])[order] - START


# For independent Gaussian samples the null variance of Pearson r is 1/(N-1).
for steps in (1, 10):
    a = displacement(NO_FIELD, 1, steps)
    b = displacement(NO_FIELD, 3, steps)
    cross = abs(np.corrcoef(a.T, b.T)[:3, 3:])
    print(json.dumps(dict(steps=steps, max_abs_correlation=float(cross.max()))))
    np.testing.assert_array_less(cross, 5 / np.sqrt(N - 1))

pins = [json.loads(line) for line in PINS.read_text().splitlines()]
assert len(pins) == 6 and all(p["version"] == 20250722 for p in pins)
for steps in (1, 100):
    free = displacement(NO_FIELD, 271828, steps)
    forced = displacement(FIELD, 271828, steps)
    zero, drift = [p for p in pins if p["rng"] == "none" and p["steps"] == steps]
    scale = FIELD * steps * DT
    reference = (np.array(drift["mean"]) - zero["mean"]) / scale
    mobility = (forced - free) / scale
    np.testing.assert_allclose(
        mobility, np.broadcast_to(reference, mobility.shape), rtol=1e-8
    )
    print(
        json.dumps(
            dict(steps=steps, max_relative=float(abs(mobility / reference - 1).max()))
        )
    )

np.testing.assert_array_equal(free, displacement(NO_FIELD, 271828, 100))
independent = displacement(FIELD, 1618033, 100)
assert not np.array_equal(forced, independent)
# t = 1 in reduced units. Each sample contributes once.
errors = np.array([np.sqrt(2 * D / N), D * np.sqrt(2 / (N - 1))])[:, None]
for sample, field, pin in zip((free, independent), (NO_FIELD, FIELD), pins[4:]):
    assert pin["rng"] == "gaussian" and pin["steps"] == 100
    np.testing.assert_array_equal(np.fromstring(pin["field"], sep=" "), field)
    mean = np.array(pin["mean"])
    oracle = np.array([mean, (pin["second"] - mean**2) * N / (2 * (N - 1))])
    cpu = np.array([sample.mean(axis=0), sample.var(axis=0, ddof=1) / 2])
    target = np.array([field / 10, np.full(3, D)])
    print(json.dumps(dict(cpu=cpu.tolist(), lammps_20250722=oracle.tolist())))
    for measured in (cpu, oracle):
        np.testing.assert_array_less(
            abs(measured - target), np.broadcast_to(5 * errors, target.shape)
        )
    np.testing.assert_array_less(
        abs(cpu - oracle), np.broadcast_to(5 * np.sqrt(2) * errors, target.shape)
    )
    if not field.any():
        msd = np.array([(sample**2).sum(axis=1).mean(), sum(pin["second"])])
        se = 6 * D * np.sqrt(2 / (3 * N))
        print(json.dumps(dict(msd=msd.tolist())))
        assert np.all(abs(msd - 6 * D) <= 5 * se)
        assert abs(msd[0] - msd[1]) <= 5 * np.sqrt(2) * se
