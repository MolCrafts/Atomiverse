"""Public physical dimer replay. Run with the installed Atomiverse and molpy pair."""

import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np

pin = json.loads(
    Path(__file__).with_name("remd_analytic.jsonl").read_text().splitlines()[0]
)
ladder = pin["temperatures"]
bond = av.BondHarmonic([pin["k"] / 2], [pin["r0"]])


def dimer():
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(pin["box"])
    atoms = molpy.Block()
    center = pin["box"] / 2
    atoms.insert("x", np.array([center - pin["r0"] / 2, center + pin["r0"] / 2]))
    for axis in "yz":
        atoms.insert(axis, np.full(2, center))
    atoms.insert("mass", np.full(2, pin["mass"]))
    atoms.insert("type_id", np.zeros(2, dtype=np.uint32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
        bonds.insert(key, np.array([value], dtype=np.uint32))
    frame["bonds"] = bonds
    return frame


def sample(seed, rounds, steps=pin["steps"]):
    frame = dimer()
    driver = av.Remd(ladder, pin["dt"], steps, seed, pin["tau"], "metal")
    driver.set_evaluator(bond)
    start = perf_counter()
    driver.run(frame, rounds)
    elapsed = perf_counter() - start
    xyz = positions(frame)
    r = np.linalg.norm(xyz[1] - xyz[0])
    energy = float(frame.meta["energy"])
    assert float(frame.meta["energy_bond"]) == energy
    assert abs(energy - pin["k"] / 2 * (r - pin["r0"]) ** 2) < 1e-12, (energy, r)
    assert abs(r - pin["r0"]) <= pin["width_sigma"] * math.sqrt(
        pin["kb"] * ladder[0] / pin["k"]
    )
    return driver.exchange_attempts, driver.exchange_accepts, xyz, energy, elapsed


def positions(frame):
    return np.column_stack([frame["atoms"][key] for key in "xyz"])


def first_round(steps):
    # libstdc++ uniform_real_distribution<double>() on mt19937_64(7).
    draws = [0.75438530415285798, 0.94930120289264419]
    states = []
    for i, t in enumerate(ladder, 1):
        frame = dimer()
        md = av.MD(device="cpu", units="metal")
        md.set_integrator(av.VelocityVerlet(pin["dt"]))
        md.set_observer(av.InitVelocity(t, 7 ^ i))
        md.set_thermostat(
            av.CSVR(t, pin["tau"], pin["dt"], ((7 * 2654435761) ^ i) & 0xFFFFFFFF)
        )
        md.set_evaluator(bond)
        md.run(frame, steps)
        states.append((float(frame.meta["energy"]), positions(frame)))

    def predict(sign):
        decisions = []
        for i, u in zip((0, 2), draws):
            delta = (
                (states[i][0] - states[i + 1][0])
                * (1 / ladder[i] - 1 / ladder[i + 1])
                / pin["kb"]
            )
            decisions.append(math.log(u) < sign * delta)
        return sum(decisions), states[int(decisions[0])]

    attempts, accepted, xyz, energy, _ = sample(7, 1, steps)
    expected, (e, x) = predict(1)
    wrong, (bad_e, _) = predict(-1)
    print(
        json.dumps(
            dict(
                steps=steps,
                energies=[s[0] for s in states],
                accepted=accepted,
                expected=expected,
                reversed=wrong,
                cold=energy,
            )
        ),
        flush=True,
    )
    assert attempts == 2 and accepted == expected and abs(energy - e) < 1e-12
    np.testing.assert_allclose(xyz, x, rtol=0, atol=1e-12)
    return wrong != accepted or abs(bad_e - energy) > 1e-12


if __name__ == "__main__":
    frame = dimer()
    driver = av.Remd([200, 201], pin["dt"], 10, 7, pin["tau"], "metal")
    driver.set_evaluator(bond)
    driver.run(frame, 1)
    assert driver.exchange_accepts == 1
    v = positions(frame)[1] - positions(frame)[0]
    r = np.linalg.norm(v)
    virial = -pin["k"] * (r - pin["r0"]) * np.outer(v, v) / r
    np.testing.assert_allclose(
        frame.meta["stress"], virial[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]],
        rtol=0, atol=1e-12,
    )
    meta = frame.meta
    assert abs(sum(meta["stress_kinetic"][:3]) / 2 - meta["kinetic"]) < 1e-12
    total = meta["energy"] + meta["kinetic"] + meta["thermostat_energy"]
    assert abs(meta["conserved"] - total) < 1e-12

    controls = [first_round(steps) for steps in (32, 100, 400, pin["steps"])]
    assert any(controls), "reversed sign went undetected"
    a, b = [sample(pin["seed"], pin["rounds"]) for _ in range(2)]
    n, accepted, xyz, energy, seconds = a
    print(
        json.dumps(
            dict(
                atoms=2,
                replicas=4,
                attempts=n,
                accepted=accepted,
                cold=energy,
                cpu_t_s=seconds,
            )
        ),
        flush=True,
    )
    assert n == 900 and a[:2] == b[:2] and energy == b[3]
    np.testing.assert_array_equal(xyz, b[2])
    p = pin["schedule"]
    assert abs(accepted / n - p) <= pin["acceptance_se"] * math.sqrt(p * (1 - p) / n)
    energies = [sample(seed, 12)[3] for seed in range(100, 100 + pin["seeds"])]
    se = math.sqrt(pin["cold_variance"] / len(energies))
    print(
        json.dumps(
            dict(
                samples=len(energies),
                mean=mean(energies),
                expected=pin["cold_mean"],
                se=se,
            )
        )
    )
    assert abs(mean(energies) - pin["cold_mean"]) <= pin["energy_se"] * se
