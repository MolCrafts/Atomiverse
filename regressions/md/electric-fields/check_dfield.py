"""Replay dfield.jsonl through local Python MD. Pass cuda to include FP64 parity."""

import json
import sys
from pathlib import Path

import molpy
import numpy as np

from atomiverse import NeighborList
from atomiverse.md import FixDfield, MD


def setup(pin, device):
    frame = molpy.Frame()
    frame.meta["units_style"] = pin["units"]
    frame.box = molpy.Box.cube(10.0)
    atoms = molpy.Block()
    n = len(pin["q"])
    atoms.insert("mass", np.ones(n))
    atoms.insert("charge", np.array(pin["q"], dtype=float))
    atoms.insert("type_id", np.ones(n, dtype=np.uint32))
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    for axis, r, i in zip(
        "xyz", np.array(pin["xyz"], float).T, np.array(pin["images"], np.int32).T
    ):
        atoms.insert(axis, r.copy())
        atoms.insert("i" + axis, i.copy())
    frame["atoms"] = atoms
    field = FixDfield(*pin["field"], pin["feedback"], device=device)
    sim = MD(dt=0.0001, device=device, units=pin["units"])
    sim.set_neighbor(NeighborList(2.0, 0.5))
    sim.set_evaluator(field)
    return sim, frame, field


def sample(frame, field):
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    f = np.column_stack([atoms["f" + j] for j in "xyz"])[order]
    values = np.r_[
        field.last_Pz,
        field.last_Ez,
        field.last_energy,
        frame.meta["energy"],
        f.ravel(),
        frame.meta["stress"],
    ]
    assert np.isfinite(values).all()
    return values


def static(pin, device):
    sim, frame, field = setup(pin, device)
    sim.run(frame, 0)
    result = sample(frame, field)
    expected = np.r_[
        pin["Pz"],
        pin["Ez"],
        pin["energy"],
        pin["energy"],
        np.ravel(pin["forces"]),
        np.zeros(6),
    ]
    np.testing.assert_allclose(
        result, expected, rtol=0, atol=1e-13 if pin["feedback"] else 1e-12
    )
    if not pin["feedback"]:
        assert field.last_Ez == pin["field"][2]
    return result


def replay(device):
    pins = [
        json.loads(line)
        for line in Path(__file__).with_name("dfield.jsonl").read_text().splitlines()
    ]
    results = []
    for pin in pins:
        if "steps" in pin:
            continue
        results.append(static(pin, device))
        if len(pin["q"]) == 2 and pin["units"] == "metal":
            sim, frame, field = setup(dict(pin, field=[0, 0, 0]), device)
            step = 0
            for probe in pins:
                if "steps" not in probe:
                    continue
                sim.run(frame, probe["steps"] - step)
                step = probe["steps"]
                atoms = frame["atoms"]
                order = np.argsort(atoms["tag"])
                z = np.asarray(atoms["z"])[order]
                v = np.asarray(atoms["vz"])[order]
                if pin["feedback"]:
                    assert abs(z[0] - z[1] - probe["separation"]) <= 5e-5
                    assert (
                        abs(field.last_Ez + 4 * np.pi * probe["k"] * field.last_Pz)
                        <= 1e-13
                    )
                    if step == 532:
                        assert (
                            abs(
                                frame.meta["energy"]
                                + v @ v / (2 * probe["ftm2v"])
                                - probe["total"]
                            )
                            <= 1e-6
                        )
                else:
                    np.testing.assert_array_equal(z, [6, 4])
                    assert field.last_Ez == 0
                results.append(np.r_[sample(frame, field), z, v])
    return np.concatenate(results)


if __name__ == "__main__":
    cpu = replay("cpu")
    print(json.dumps(dict(device="cpu", values=cpu.tolist())))
    if sys.argv[1:] == ["cuda"]:
        gpu = replay("cuda")
        print(json.dumps(dict(device="cuda", values=gpu.tolist())))
        np.testing.assert_array_less(
            np.abs(gpu - cpu), np.where(cpu == 0, 1e-12, np.abs(cpu) * 1e-9)
        )
