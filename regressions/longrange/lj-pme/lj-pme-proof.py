"""Replay LAMMPS dispersion PPPM through the public Python drivers."""

import json
import sys
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np


def frame_for(case):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho(case["box"])
    types, *xyz = np.asarray(case["atoms"]).T
    atoms = molpy.Block()
    for key, values in zip("xyz", xyz):
        atoms.insert(key, values.copy())
        atoms.insert("v" + key, np.zeros(len(types)))
    atoms.insert("mass", np.ones(len(types)))
    atoms.insert("type_id", types.astype(np.uint64) - 1)
    atoms.insert("tag", np.arange(1, len(types) + 1, dtype=np.int32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    bonds.insert("atomi", np.arange(3, dtype=np.uint64))
    bonds.insert("atomj", np.arange(1, 4, dtype=np.uint64))
    bonds.insert("type_id", np.zeros(3, dtype=np.uint64))
    frame["bonds"] = bonds
    return frame


def configure(driver, case, part):
    rows = [av.LJTypeCoeff(0, 0, 0.7, 1.1), av.LJTypeCoeff(1, 1, 1.3, 0.95)]
    if case["name"] == "seven":
        for i in range(3, 8):
            rows.append(av.LJTypeCoeff(i - 1, i - 1, i / 5, 1 + i / 100))
    if case["mix"] == "explicit":
        rows.append(av.LJTypeCoeff(0, 1, 1.6, 1.05))
    driver.set_neighbor(av.NeighborList(case["cutoff"], 0.3))
    driver.set_evaluator(
        av.PairLJPME(
            rows,
            case["cutoff"],
            case["alpha"],
            case["mesh"],
            case["order"],
            av.LJMix.geometric if case["mix"] == "geometric" else av.LJMix.arithmetic,
            part,
            special=(0, 0, 0.5),
        )
    )


def check(frame, case, mode, energy, device):
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + k] for k in "xyz"])
    actual = np.r_[
        frame.meta["energy"],
        forces[np.argsort(atoms["tag"])].ravel(),
        frame.meta["stress"],
    ]
    expected = np.r_[case[energy], case[mode + "_forces"], case[mode + "_virial"]]
    error = np.abs(actual - expected)
    limit = np.where(expected == 0, 1e-12, 1e-8 * np.abs(expected))
    if not np.all(error <= limit):
        i = np.argmax(error / limit)
        raise AssertionError((case["name"], mode, i, actual[i], expected[i], limit[i]))
    print(
        json.dumps(
            dict(
                case=case["name"],
                device=device,
                mode=mode,
                lammps=case["version"],
                energy=actual[0],
                max_fraction_of_limit=max(error / limit),
            )
        )
    )
    return actual


def replay(cases, device):
    records = {}
    for case in cases.values():
        results = []
        for part, mode, energy in (
            (av.LJPart.full, "total", "pe"),
            (av.LJPart.real, "real", "evdwl"),
            (av.LJPart.reciprocal, "reciprocal", "elong"),
        ):
            frame = frame_for(case)
            driver = av.Evaluate(device=device, units="lj")
            configure(driver, case, part)
            driver.run(frame)
            actual = check(frame, case, mode, energy, device)
            records[case["name"], mode] = actual
            results.append(actual)
        np.testing.assert_allclose(
            results[0], results[1] + results[2], rtol=0, atol=1e-12
        )

    case = cases["geometric-1"]
    frame = frame_for(case)
    md = av.MD(device=device, units="lj", dt=0.001)
    configure(md, case, av.LJPart.full)
    md.set_thermo(1, keywords=["pe", "press"]).set_deform("erate", 1.0, 0.001)
    for step, name in enumerate(("geometric-1", "live-1", "live-2")):
        md.run(frame, int(step > 0))
        expected = cases[name]
        records[name, "md"] = check(frame, expected, "total", "pe", device)
        atoms = frame["atoms"]
        xyz = np.column_stack([atoms[k] for k in "xyz"])[np.argsort(atoms["tag"])]
        np.testing.assert_allclose(
            frame.box.lengths, expected["box"], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            xyz, np.asarray(expected["atoms"])[:, 1:], atol=1e-12, rtol=0
        )
    return records


if __name__ == "__main__":
    path = Path(__file__).with_name("lammps-20250722.jsonl")
    cases = {c["name"]: c for c in map(json.loads, path.read_text().splitlines())}
    assert len(cases) == 15
    cpu = replay(cases, "cpu")
    if sys.argv[1:] == ["cuda"]:
        cuda = replay(cases, "cuda")
        for key, ref in cpu.items():
            limit = np.where(ref == 0, 1e-12, 1e-9 * np.abs(ref))
            error = np.abs(cuda[key] - ref)
            if not np.all(error <= limit):
                raise AssertionError((key, error, limit))
    elif sys.argv[1:]:
        raise SystemExit("usage: lj-pme-proof.py [cuda]")
