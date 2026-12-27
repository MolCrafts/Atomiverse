"""Check split and continuous MD calls against the archived LAMMPS histories."""

import json
from itertools import groupby
from pathlib import Path
from operator import itemgetter

import atomiverse as av
import molpy
import numpy as np


def lengths(row):
    return np.subtract(row["hi"], row["lo"])


def replay(history, chunks, modulus_scale=1):
    initial = history[0]
    style, dt = initial["style"], initial["dt"]
    # Match kinetic energy per squared speed and pressure per virial density.
    mvv2e = 1e-3 / 6.02214076e23 * 100**2 / 1.602176634e-19 if style == "metal" else 1
    pressure_ratio = (1602176.634 if style == "metal" else 1) / initial["nktv2p"]
    frame = molpy.Frame()
    frame.meta["units_style"] = style
    frame.box = molpy.Box.from_lengths_tilts(lengths(initial).tolist(), [0.0] * 3)
    atoms = molpy.Block()
    atoms.insert("tag", np.array(initial["ids"], dtype=np.int32))
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    atoms.insert("mass", np.full(2, initial["mvv2e"] / mvv2e))
    for field, prefix in (("x", ""), ("v", "v")):
        for axis, column in zip("xyz", np.reshape(initial[field], (-1, 3)).T):
            atoms.insert(prefix + axis, column.copy())
    frame["atoms"] = atoms
    sim = av.MD(device="cpu", units=style)
    sim.set_integrator(av.VelocityVerlet(dt))
    sim.set_neighbor(av.NeighborList(2.5, 0.3))
    sim.set_evaluator(av.PairLJCut(1, 1, 2.5, energy_shift=True))
    sim.set_barostat(
        av.BerendsenBarostat(
            initial["target"] * pressure_ratio,
            0.5,
            dt,
            initial["bulk"] * pressure_ratio * modulus_scale,
        )
    )
    step = 0
    for count in chunks:
        sim.run(frame, count)
        step += count
        row = history[step]
        previous = lengths(history[max(0, step - 1)])
        actual = np.asarray(frame.box.lengths)
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        np.testing.assert_array_equal(atoms["tag"][order], row["ids"])
        trace = sum(frame.meta["stress"][:3]) + sum(frame.meta["stress_kinetic"][:3])
        pressure = trace * row["nktv2p"] / (3 * np.prod(previous))
        checks = {
            "lengths": (actual, lengths(row)),
            "pressure": (pressure, row["pressure"]),
            "pe": (frame.meta["energy"], row["pe"]),
            "ke": (frame.meta["kinetic"], row["ke"]),
        }
        for field, prefix in (("x", ""), ("v", "v"), ("f", "f")):
            expected = np.reshape(row[field], (-1, 3))
            if field == "x":
                expected = expected - row["lo"]
            values = np.column_stack([atoms[prefix + axis] for axis in "xyz"])
            checks[field] = (values[order], expected)
        for key, (value, expected) in checks.items():
            np.testing.assert_allclose(
                value,
                expected,
                rtol=1e-8,
                atol=0,
                equal_nan=False,
                err_msg=f"{row['case']} step {step} {key}",
            )
        if step:
            np.testing.assert_array_equal(
                np.sign(actual - previous),
                np.full(3, np.sign(row["pressure"] - row["target"])),
            )
        if row["case"] == "stationary":
            np.testing.assert_array_equal(actual, lengths(initial))
            np.testing.assert_array_equal(checks["x"][0].ravel(), initial["x"])


if __name__ == "__main__":
    rows = Path(__file__).with_name("lammps.jsonl").read_text().splitlines()
    cases = {
        name: list(group)
        for name, group in groupby(map(json.loads, rows), itemgetter("case"))
    }
    assert set(cases) == {"expand", "contract", "metal", "stationary"}
    for case, history in cases.items():
        assert [row["step"] for row in history] == list(range(9))
        for chunks in ([0] + [1] * 8, [2, 1, 5], [8]):
            replay(history, chunks)
        print(case, "matched LAMMPS 20250722")
    try:
        replay(cases["contract"], [1], modulus_scale=2)
    except AssertionError as error:
        if "contract step 1 lengths" not in str(error):
            raise
        print("Doubled modulus rejected at step 1")
    else:
        raise AssertionError("Doubled modulus unexpectedly matched")
