"""Run from the repository root with pin output and the compiled trace client."""

import json
import math
import subprocess
import sys
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut


def frame_for(deck, points):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(float(deck["box"]))
    atoms = molpy.Block()
    for name, column in zip("xyz", np.asarray(points, dtype=float).T):
        atoms.insert(name, column.copy())
    atoms.insert("mass", np.ones(len(points)))
    atoms.insert("type_id", np.zeros(len(points), dtype=np.uint32))
    atoms.insert("tag", np.asarray(deck["tags"], dtype=np.int32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for name, column in zip(
        ("atomi", "atomj"), np.asarray(deck["bonds"], dtype=np.uint32).T
    ):
        bonds.insert(name, column.copy())
    bonds.insert("type_id", np.zeros(len(deck["bonds"]), dtype=np.uint32))
    frame["bonds"] = bonds
    return frame


def sampler(deck, case, shifted, temperature, move=None):
    driver = av.MC(temperature, deck["seed"], units="lj")
    driver.set_evaluator(av.BondHarmonic([deck["K"]], [deck["r0"]]))
    driver.set_evaluator(
        LJCut(deck["epsilon"], deck["sigma"], deck["cutoff"], energy_shift=shifted)
    )
    driver.set_neighbor(NeighborList(deck["cutoff"], 0.4))
    if move is None:
        mover = av.CBMCMove if case == "terminal" else av.ExtendedCBMCMove
        move = mover(
            [deck["cases"][case]["path"]], 2, deck["bond_sigma"], deck["bias_beta"]
        )
    driver.set_mover(move)
    return driver


def trace(deck, data, energies, points):
    tags = deck["tags"]
    fields = [
        deck["box"],
        deck["bond_sigma"],
        deck["bias_beta"],
        deck["seed"],
        len(tags),
        len(deck["bonds"]),
        len(data["path"]),
    ]
    for tag, xyz in zip(tags, deck["positions"]):
        fields.extend([tag, *xyz])
    for a, b in deck["bonds"]:
        fields.extend([tags[a], tags[b]])
    fields.extend(data["path"])
    fields.extend(energies.flat)
    lines = subprocess.check_output(
        [sys.argv[2]], input=" ".join(map(str, fields)), text=True
    ).splitlines()
    observed = np.array([np.fromstring(line, sep=" ") for line in lines[:-1]])
    np.testing.assert_allclose(
        observed.reshape(points.shape), points, atol=1e-13, rtol=0
    )
    return float(lines[-1])


def ratio(deck, data, energies, swap=False, omit_reverse=False):
    # Unwrapped deck. Each row pairs the selected forward and old reverse bead.
    anchor = np.array(deck["positions"][0])
    endpoint = np.array(deck["positions"][3]) + [deck["box"], 0, 0]
    total = 0
    for i, pool in enumerate(data["pools"]):
        remaining = 3 - i
        bridge = len(data["path"]) == 4
        variance = deck["bond_sigma"] ** 2 * (1 - 1 / remaining if bridge else 1)
        for direction in (0, 1):
            start = 2 * (direction ^ swap)
            weights = np.exp(-deck["bias_beta"] * energies[i, start : start + 2])
            prob = weights[0] / weights.sum()
            if start == 0:
                assert int(deck["uniform"][i] >= prob) == data["selected"][i] == 0
            bead = np.array(pool[start][i])
            prev = np.array(pool[start][0]) if i else anchor
            mean = prev + (endpoint - prev) / remaining if bridge else prev
            cost = math.dist(bead, mean) ** 2 / (2 * variance)
            if not (direction and omit_reverse):
                cost -= math.log(prob)
            total += (-1 if direction else 1) * cost
    return total


def replay(deck, pins, case, shifted):
    data = deck["cases"][case]
    pool = [
        row
        for row in pins
        if row["shifted"] == shifted and row["case"] in ("initial", case)
    ]
    initial, *scores = [row["bonded"] + row["lj"] for row in pool]
    energies = np.array(scores).reshape(2, 4)
    points = np.tile(np.array(deck["positions"], dtype=float), (8, 1, 1))
    points[:, 1:3] = np.array(data["pools"]).reshape(8, 2, 3) % deck["box"]
    measured = []
    for xyz, expected in zip([deck["positions"], *points], [initial, *scores]):
        driver = sampler(deck, case, shifted, 1.0)
        driver.run(frame_for(deck, xyz), 0)
        np.testing.assert_allclose(driver.current_energy(), expected, rtol=1e-8, atol=0)
        measured.append(driver.current_energy())
    actual = trace(deck, data, np.array(measured[1:]), points)
    correction = ratio(deck, data, energies)
    assert abs(actual - ratio(deck, data, energies, omit_reverse=True)) > 1e-10
    for altered in ("missing", "displaced"):
        other = dict(deck, bonds=deck["bonds"][:-1]) if altered == "missing" else deck
        xyz = points[0].copy()
        if altered == "displaced":
            xyz[6, 1] -= 0.15
        driver = sampler(other, case, shifted, 1.0)
        driver.run(frame_for(other, xyz), 0)
        assert not math.isclose(driver.current_energy(), scores[0], rel_tol=1e-8)
    for temperature in (10.0, 0.01):
        delta = (scores[4] - initial) / temperature
        log_r = correction - delta
        assert abs(log_r + ratio(deck, data, energies, swap=True) + delta) < 1e-10
        measured_log_r = actual - (measured[5] - measured[0]) / temperature
        assert abs(measured_log_r - log_r) < 1e-10
        accept = math.log(deck["uniform"][-1]) < log_r
        frame = frame_for(deck, deck["positions"])
        driver = sampler(deck, case, shifted, temperature)
        assert driver.run(frame, 1) == driver.attempts() == 1
        assert driver.accepts() == int(accept)
        xyz = np.array([frame["atoms"][key] for key in "xyz"]).T
        np.testing.assert_allclose(
            xyz, points[4] if accept else deck["positions"], atol=1e-13, rtol=0
        )
        np.testing.assert_allclose(
            driver.current_energy(), scores[4] if accept else initial, rtol=1e-8, atol=0
        )
        print(
            json.dumps(
                dict(
                    version=pool[0]["version"],
                    case=case,
                    shifted=shifted,
                    temperature=temperature,
                    log_ratio=log_r,
                    error=abs(measured_log_r - log_r),
                    accepted=accept,
                )
            )
        )


if __name__ == "__main__":
    deck = json.loads(Path("tools/openmm_oracle/inputs/cbmc.json").read_text())
    pins = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    for name in deck["cases"]:
        for shifted in (True, False):
            replay(deck, pins, name, shifted)
