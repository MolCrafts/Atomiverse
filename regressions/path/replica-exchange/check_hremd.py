"""Check the harmonic H-REMD ladder through the public Python interface."""

import json
import math
from pathlib import Path

import molpy
import numpy as np
from atomiverse.path import HRemd


def replay(d, x, dt, steps, rounds):
    f = molpy.Frame()
    f.meta["units_style"] = d["units"]
    f.box = molpy.Box.cube(d["box"])
    atoms = molpy.Block()
    atoms.insert("tag", np.array(d["tags"], dtype=np.int32))
    atoms.insert("mass", np.full(2, d["mass"]))
    atoms.insert("x", np.array(x, dtype=float))
    for axis in "yz":
        atoms.insert(axis, np.zeros(2))
    f["atoms"] = atoms
    h = HRemd(
        *d["tags"],
        d["center"],
        d["lambdas"],
        d["temperature"],
        dt,
        steps,
        d["seed"],
        d["thermostat_tau"],
        units=d["units"],
    )
    h.run(f, rounds)
    out = f["atoms"]
    assert list(out["tag"]) == d["tags"]
    r = math.hypot(*(math.remainder(np.diff(out[a])[0], d["box"]) for a in "xyz"))
    expected = 0.5 * d["lambdas"][0] * (r - d["center"]) ** 2
    energy = f.meta["energy"]
    result = dict(
        attempts=h.exchange_attempts(),
        accepts=h.exchange_accepts(),
        r=r,
        energy=energy,
        expected=expected,
    )
    print(json.dumps(result), flush=True)
    assert math.isclose(energy, expected, abs_tol=1e-12, rel_tol=1e-12), (
        "slot-zero energy"
    )
    assert result["attempts"] == rounds
    return result


if __name__ == "__main__":
    root = Path(__file__).parent
    pin = json.loads((root / "hremd_analytic.jsonl").read_text())
    d = json.loads((root / "hremd.json").read_text())
    assert d == pin["deck"]
    assert [round(p, 4) for p in pin["edges"]] == [0.5897, 0.5902]
    x = [d["pairs"][1][0][str(tag)] for tag in d["tags"]]
    assert replay(d, x, d["dt"], 20, 1)["accepts"] == 0
    assert replay(d, x, 1e-7, 1, 1)["accepts"] == 1
    args = (d, d["x"], d["dt"], d["steps_per_exchange"], d["rounds"])
    run = replay(*args)
    assert run == replay(*args)
    n = run["attempts"]
    p = pin["mean"]
    assert n == 1000 and abs(run["accepts"] / n - p) <= 4 * math.sqrt(p * (1 - p) / n)
    sigma = math.sqrt(d["temperature"] * d["kB_J_K"] / d["J_eV"] / d["lambdas"][0])
    assert abs(run["r"] - d["center"]) <= 9 * sigma
