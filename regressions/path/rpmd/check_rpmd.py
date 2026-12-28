"""Replay physical bead states through the public Frame API."""

import json
from pathlib import Path
import molpy
import numpy as np
from atomiverse import BondHarmonic, PairLJCut
from atomiverse.path import Pimd, Rpmd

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


def setup(d, factor, images=None):
    periodic = "box" in d
    driver = Pimd(
        d["beads"],
        d["omega_per_bead_ps"] / (2 * np.pi),
        d["dt_ps"] / factor,
        units="lj",
        mode="rpmd",
        steps_per_block=1,
    )
    if periodic:
        driver.set_evaluator(
            PairLJCut(d["epsilon"], d["sigma"], d["cutoff"], energy_shift=False)
        )
    else:
        driver.set_evaluator(BondHarmonic([d["K"]], [d["r0"]]))
    beads = [
        frame(
            np.array(d["q"]) + b * np.array(d["dq"]),
            np.array(d["v"]) + b * np.array(d["dv"]),
            d["mass"],
            not periodic,
        )
        for b in range(d["beads"])
    ]
    if periodic:
        for bead in beads:
            bead.box = molpy.Box.ortho([d["box"]] * 3)
    if images is not None:
        for b, bead in enumerate(beads):
            a = bead["atoms"]
            if b % 2:
                for col in ("tag", "mass", "type_id", "x", "y", "z", "vx", "vy", "vz"):
                    a[col][:] = a[col][::-1].copy()
            for axis in "xyz":
                offsets = np.floor(a[axis] / d["box"]).astype(np.int32)
                a[axis][:] -= offsets * d["box"]
                if images:
                    a.insert("i" + axis, offsets)
    driver.initialize(beads)
    return driver, beads[0].copy()


def read(f, key):
    return np.column_stack([f["atoms"][key + a] for a in "xyz"])


def check(actual, expected):
    expected = np.asarray(expected)
    actual = np.asarray(actual)
    zero = expected == 0
    np.testing.assert_allclose(actual[~zero], expected[~zero], rtol=1e-9, atol=0)
    np.testing.assert_allclose(actual[zero], 0.0, rtol=0, atol=1e-12)
    return np.max(np.abs((actual - expected) / np.where(expected, expected, 1)))


def replay(data, filename):
    errors = []
    records = [json.loads(line) for line in (root / filename).read_text().splitlines()]
    for pin in records:
        factor = pin["factor"]
        if not pin["step"]:
            driver, f = setup(data, factor)
        driver.run(f, pin["step"] * factor - driver.steps)
        copies = [driver.bead(i) for i in range(data["beads"])]
        pin["state"] = {}
        for key, col in zip(("q", "v", "f"), ("", "v", "f")):
            pin["state"][key] = [read(b, col) for b in copies]
            errors.append(check(pin["state"][key], pin[key]))
            errors.append(check(read(f, col), np.mean(pin[key], axis=0)))
        pin["state"]["potential"] = [b.meta["energy"] for b in copies]
        pin["state"]["H"] = driver.total_energy
        errors.append(check(pin["state"]["potential"], pin["potential"]))
        errors.append(check(driver.total_energy, pin["H"]))

    for key in ("q", "v", "f", "potential", "H"):
        x = np.array([r[key] for r in records]).reshape(3, -1)
        a, b = np.max(np.abs(np.diff(x, axis=0)), axis=1)
        assert 3.8 < a / b < 4.2, (key, a, b)
        measured = np.array([r["state"][key] for r in records]).reshape(3, -1)
        assert np.max(abs(measured[0] - x[2])) <= 4 * a / 3 + 1e-9 * np.max(abs(x))
    h = np.array([r["state"]["H"] for r in records]).reshape(3, -1)
    drift = np.max(abs(h - h[:, :1]), axis=1)
    oracle = np.max(abs(x - x[:, :1]), axis=1)
    assert np.all(abs(drift - oracle) <= 1e-9 * np.max(abs(x)))
    for ratio in drift[:-1] / drift[1:]:
        assert 3.8 < ratio < 4.2, drift
    print(
        "OpenMM", records[0]["version"], "max relative", max(errors), "H drift", drift
    )


def analytic():
    # Superpose a translating centroid, cosine and (except at P=2) sine.
    m = np.array([1.0, 2.0])[:, None]
    a = np.array([[0.32, -0.25, 0.14], [-0.22, 0.19, 0.33]])
    u = np.array([[0.21, 0.12, 0.31], [0.14, 0.28, -0.13]])
    errors = []
    for p, trap in ((2, 0.0), (3, 1.5), (4, 0.0), (5, 2.0)):
        phase = 2 * np.pi * np.arange(p)[:, None, None] / p
        wave = np.cos(phase) * u + np.sin(phase) * a

        def state(time):
            q = np.zeros_like(wave)
            v = np.zeros_like(wave)
            for x, y, link in ((a, u, 0.0), (wave, 0.3 * wave, 2 * np.sin(np.pi / p))):
                w = np.sqrt((link * p * 2 * np.pi * 0.7) ** 2 + trap / m)
                q += x * np.cos(w * time) + y * time * np.sinc(w * time / np.pi)
                v += y * np.cos(w * time) - x * w * np.sin(w * time)
            return q, v

        q, v = state(0)
        beads = [frame(x, y, m[:, 0], False) for x, y in zip(q, v)]
        d = Rpmd(p, 0.7, 0.001, trap, units="lj")
        d.initialize(beads)
        centroid = beads[0].copy()
        d.run(centroid, 0)
        expected = 0.5 * np.sum(
            m * v * v
            + trap * q * q
            + m * (p * 2 * np.pi * 0.7) ** 2 * (q - np.roll(q, 1, axis=0)) ** 2
        )
        for step in (7, 23):
            d.run(centroid, step - d.steps)
            q, v = state(step * 0.001)
            for key, value in (("", q), ("v", v), ("f", -trap * q)):
                errors.append(check([read(d.bead(b), key) for b in range(p)], value))
                errors.append(check(read(centroid, key), value.mean(axis=0)))
            errors.append(check(d.total_energy, expected))
    print("Analytic max relative", max(errors), flush=True)


def crossing():
    deck = json.loads((root / "crossing.json").read_text())
    errors = []
    for images in (False, True):
        for line in (root / "crossing.jsonl").read_text().splitlines():
            pin = json.loads(line)
            p = pin["beads"]
            if not pin["step"]:
                driver, f = setup(dict(deck, beads=p), 1, images)
            driver.run(f, pin["step"] - driver.steps)
            copies = [driver.bead(b) for b in range(p)]
            for key, col in (("q", ""), ("v", "v"), ("f", "f")):
                values = np.array([read(b, col) for b in copies])
                if key == "q":
                    values += deck["box"] * np.array([read(b, "i") for b in copies])
                errors.append(check(values, pin[key]))
            errors.append(check([b.meta["energy"] for b in copies], pin["potential"]))
            for value, key in (
                (driver.kinetic, "kinetic"),
                (driver.spring, "spring"),
                (driver.total_energy, "H"),
            ):
                errors.append(check(value, pin[key]))
    # Independently remove a lattice offset or replace P² by P.
    first = json.loads((root / "crossing.jsonl").read_text().splitlines()[0])
    for control in ("missing image", "wrong stiffness"):
        bad = json.loads((root / "crossing.json").read_text())
        if control == "missing image":
            bad["dq"][0][0] -= bad["box"]
        else:
            bad["omega_per_bead_ps"] /= np.sqrt(bad["beads"])
        driver, f = setup(bad, 1, True)
        driver.run(f, 0)
        try:
            check(driver.spring, first["spring"])
        except AssertionError:
            print(control, "rejected", driver.spring, first["spring"])
        else:
            raise AssertionError(control)
    print("Crossing max relative", max(errors), flush=True)


if __name__ == "__main__":
    crossing()
    analytic()
    replay(data, "oracle.jsonl")
    replay(json.loads((root / "periodic.json").read_text()), "periodic.jsonl")
