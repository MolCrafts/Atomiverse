"""Replay analytic hard-sphere and OpenMM shifted LJ snapshot pins."""

import argparse
import json
import math
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cuda", action="store_true", help="also check CUDA against CPU")
devices = ("cpu", "cuda") if parser.parse_args().cuda else ("cpu",)
here = Path(__file__).resolve().parent
deck = json.loads(
    (here.parents[2] / "tools/openmm_oracle/inputs/widom.json").read_text()
)


def snapshot(length, positions):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for axis, column in zip("xyz", np.asarray(positions, dtype=np.float64).T):
        atoms.insert(axis, column.copy())
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(length)
    return frame


def replay(name, frame, trials, *params):
    for device in devices:
        w = av.Widom(*params, device=device)
        w.sample(frame)
        assert w.n_insertions == trials
        values = (w.mu_ex, w.boltzmann_avg)
        print(
            json.dumps(
                dict(
                    device=device,
                    case=name,
                    attempts=trials,
                    mu_ex=w.mu_ex,
                    avg=w.boltzmann_avg,
                )
            )
        )
        if device == "cpu":
            reference = values
        else:
            for result, expected in zip(values, reference):
                assert math.isclose(result, expected, rel_tol=1e-9)
        yield values


trials = 500_000
temperature = 298.15
p = 0.9806074527556186
bound = 5 * 0.00019502039050189535
mu_ref = 5.838686236569438
host = snapshot(12, [[0, 0, 0]])

# Using the particle radius instead of the exclusion distance must fail.
for diameter in (2.0, 1.0):
    for mu, avg in replay(
        f"hs-{diameter}",
        host,
        trials,
        temperature,
        diameter,
        trials,
        20260723,
        av.WidomPotential.hard_sphere,
    ):
        assert (abs(avg - p) <= bound) == (diameter == 2.0)
        if diameter == 2.0:
            assert abs(mu - mu_ref) < 0.002 * temperature

pins = [json.loads(line) for line in (here / "widom_lj.jsonl").read_text().splitlines()]
assert [pin["case"] for pin in pins] == list(deck["cases"])
site = np.array(deck["draws"], dtype=float) / 2**64 * deck["box"]
for pin in pins:
    name = pin["case"]
    case = deck["cases"][name]
    delta = np.array(case["positions"]) - site
    delta -= deck["box"] * np.rint(delta / deck["box"])
    np.testing.assert_allclose(delta, case["offsets"], rtol=0, atol=1e-15)
    host = snapshot(deck["box"], case["positions"])
    tol = 1e-14 if len(delta) == 1 else 1e-9
    for mu, avg in replay(
        name,
        host,
        1,
        deck["temperature"],
        deck["epsilon"],
        deck["sigma"],
        deck["cutoff"],
        1,
        deck["seed"],
    ):
        assert math.isclose(mu, pin["shifted"], rel_tol=tol)
        if name != "cutoff":
            assert not math.isclose(mu, pin["unshifted"], rel_tol=tol)
        assert math.isclose(
            avg, math.exp(-pin["shifted"] / deck["temperature"]), rel_tol=1e-9
        )
