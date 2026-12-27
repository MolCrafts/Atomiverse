"""Replay physical bead states through the public Frame API."""

import json
from pathlib import Path
import molpy
import numpy as np
from atomiverse import BondHarmonic
from atomiverse.path import Rpmd

root = Path(__file__).parent
data = json.loads((root / "inputs.json").read_text())


def frame(q, v, mass, bonds=True):
    f = molpy.Frame()
    f.meta["units_style"] = "lj"
    a = molpy.Block()
    a.insert("mass", np.asarray(mass, dtype=float))
    a.insert("type_id", np.ones(len(mass), np.uint32))
    a.insert("tag", np.arange(1, len(mass) + 1, dtype=np.int32))
    for key, x in zip(("", "v"), (q, v)):
        for axis, col in zip("xyz", np.asarray(x).T):
            a.insert(key + axis, col.copy())
    f["atoms"] = a
    if bonds:
        b = molpy.Block()
        i = np.arange(len(mass) - 1, dtype=np.uint32)
        b.insert("atomi", i)
        b.insert("atomj", i + 1)
        b.insert("type_id", np.zeros_like(i))
        f["bonds"] = b
    return f


def setup(d, factor):
    driver = Rpmd(
        d["beads"],
        d["omega_per_bead_ps"] / (2 * np.pi),
        d["dt_ps"] / factor,
        units="lj",
    )
    driver.set_evaluator(BondHarmonic([d["K"]], [d["r0"]]))
    beads = [
        frame(
            np.array(d["q"]) + b * np.array(d["dq"]),
            np.array(d["v"]) + b * np.array(d["dv"]),
            d["mass"],
        )
        for b in range(d["beads"])
    ]
    driver.initialize(beads)
    return driver, beads[0].copy()


def read(f, key):
    return np.column_stack([f["atoms"][key + a] for a in "xyz"])


def check(actual, expected):
    expected = np.asarray(expected)
    np.testing.assert_allclose(
        actual, expected, rtol=1e-9, atol=0 if np.all(expected) else 1e-12
    )
    return np.max(np.abs((actual - expected) / np.where(expected, expected, 1)))


def replay():
    errors = []
    records = [
        json.loads(line) for line in (root / "oracle.jsonl").read_text().splitlines()
    ]
    for pin in records:
        factor = pin["factor"]
        if not pin["step"]:
            driver, f = setup(data, factor)
        driver.run(f, pin["step"] * factor - driver.steps)
        copies = [driver.bead(i) for i in range(data["beads"])]
        for key, col in zip(("q", "v", "f"), ("", "v", "f")):
            errors.append(check([read(b, col) for b in copies], pin[key]))
            errors.append(check(read(f, col), np.mean(pin[key], axis=0)))
        errors.append(check([b.meta["energy"] for b in copies], pin["potential"]))
        errors.append(check(driver.total_energy, pin["H"]))
        pin["actual"] = driver.total_energy
    for key in ("q", "v", "f", "potential", "H"):
        x = np.array([r[key] for r in records]).reshape(3, -1)
        a, b = np.max(np.abs(np.diff(x, axis=0)), axis=1)
        assert 3.8 < a / b < 4.2, (key, a, b)
        assert np.max(abs(x[0] - x[2])) <= 4 * a / 3 + 1e-9 * np.max(abs(x))
    h = np.array([r["actual"] for r in records]).reshape(3, -1)
    drift = np.max(abs(h - h[:, :1]), axis=1)
    for ratio in drift[:-1] / drift[1:]:
        assert 3.8 < ratio < 4.2, drift
    print(
        "OpenMM", records[0]["version"], "max relative", max(errors), "H drift", drift
    )


if __name__ == "__main__":
    replay()
