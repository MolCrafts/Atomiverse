"""Replay the Parry pins through the local Python drivers."""

import argparse
import json
import os
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

HERE = Path(__file__).parent
PINS = {
    row["name"]: np.array(row["values"], dtype=float)
    for file in ("pins.jsonl", "md-pins.jsonl")
    for row in map(json.loads, (HERE / file).read_text().splitlines())
}


def slab(rows, units, height, speed=0.0):
    frame = molpy.Frame()
    frame.meta["units_style"] = units
    frame.box = molpy.Box.from_lengths_tilts([12, 10, height], [0, 0, 0])
    atoms = molpy.Block()
    n = len(rows)
    # Reverse storage order so the comparison must follow tags.
    atoms.insert("tag", np.arange(n, 0, -1, dtype=np.int32))
    atoms.insert("mass", np.ones(n))
    atoms.insert("type_id", np.zeros(n, dtype=np.uint64))
    atoms.insert("charge", rows[::-1, 3].copy())
    for i, axis in enumerate("xyz"):
        atoms.insert(axis, rows[::-1, i].copy())
        atoms.insert("v" + axis, np.full(n, speed if axis == "z" else 0.0))
        atoms.insert("i" + axis, np.zeros(n, dtype=np.int32))
    frame["atoms"] = atoms
    return frame


def run(frame, alpha, cutoff, accuracy, device, steps=None):
    units = frame.meta["units_style"]
    sim = (av.Evaluate if steps is None else av.MD)(units=units, device=device)
    sim.set_neighbor(av.NeighborList(cutoff, 0.2))
    sim.set_evaluator(av.Ewald2D(alpha, cutoff, accuracy, device=device))
    if steps is None:
        sim.run(frame)
    else:
        sim.set_integrator(av.VelocityVerlet(0.001))
        sim.set_thermo(1)
        if device == "cuda":
            # Request the full virial tally. Only the Frame result is needed.
            sim.set_pressure_series(os.devnull, every=1, epsilon_ev=1.0, direction=0)
        sim.run(frame, steps)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(
        np.asarray(atoms["tag"])[order], np.arange(1, len(order) + 1)
    )
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[order]
    return np.r_[frame.meta["energy"], forces.ravel(), frame.meta["stress"]]


def check(label, values, device, cpu=None):
    name = label.split("-")[0]
    ref = PINS[name]
    np.testing.assert_equal(values.shape, ref.shape)
    # Reflections in x and y forbid planar forces and all shears.
    zero = np.zeros(ref.size, dtype=bool)
    if name in {"planes", "far", "far80", "md1", "cross"}:
        zero[1:-6].reshape(-1, 3)[:, :2] = True
        zero[-3:] = True
    assert np.all(np.abs(ref[zero]) < 1e-18)
    np.testing.assert_allclose(values[zero], 0, atol=1e-12)
    rel = np.abs((values[~zero] - ref[~zero]) / ref[~zero])
    assert np.all(rel <= 1e-9), (label, rel)
    np.testing.assert_allclose(values[1:-6].reshape(-1, 3).sum(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(values[-6:-3].sum(), values[0], rtol=1e-9, atol=0)
    record = {
        "case": label,
        "device": device,
        "max_relative": float(rel.max()),
        "values": values.tolist(),
    }
    if cpu is not None:
        np.testing.assert_allclose(values[zero], cpu[zero], rtol=0, atol=1e-12)
        parity = np.abs((values[~zero] - cpu[~zero]) / cpu[~zero])
        assert np.all(parity <= 1e-9), (label, parity)
        record["max_relative_to_cpu"] = float(parity.max())
    print(json.dumps(record), flush=True)


def crossing(rows, height, split, device):
    frame = slab(rows, "lj", height, 2000.0)
    for suffix, steps in (("", 1), ("-evaluate", None)):
        yield f"cross-{height}{suffix}", run(frame, *split, device, steps=steps)
        atoms = frame["atoms"]
        second = np.argmax(atoms["tag"])
        image = atoms["iz"][second]
        assert image == int(height == 92)
        assert abs(atoms["z"][second] + height * image - 93) < 1e-7
    if height == 92:
        frame["atoms"]["iz"] = np.zeros(2, dtype=np.int32)
        wrong = run(frame, *split, device)
        assert np.isfinite(wrong[0])
        assert abs(wrong[0] / PINS["cross"][0] - 1) > 1e-9
        print(
            json.dumps(
                {"case": "cleared-iz", "device": device, "energy": float(wrong[0])}
            )
        )


def replay(device):
    seen = set()
    with (HERE / "input.txt").open() as deck:
        for line in deck:
            label, units, height, alpha, cutoff, accuracy, count = line.split()
            split = tuple(map(float, (alpha, cutoff, accuracy)))
            rows = np.array(
                [next(deck).split() for _ in range(int(count))], dtype=float
            )
            frame = slab(rows, units, float(height))
            yield label, run(frame, *split, device)
            seen.add(label)
            if label == "far-base":
                for steps, name in enumerate(("far", "md1")):
                    yield name, run(slab(rows, units, 92), *split, device, steps=steps)
                for length in (92, 120):
                    yield from crossing(rows, length, split, device)

    assert seen == {
        f"{name}-{variant}"
        for name in PINS.keys() - {"cross", "md1"}
        for variant in ("base", "vacuum", "translate", "image", "tail")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="cpu")
    device = parser.parse_args().device
    if device == "both":
        for (label, cpu), (other, gpu) in zip(
            replay("cpu"), replay("cuda"), strict=True
        ):
            assert label == other
            check(label, cpu, "cpu")
            check(label, gpu, "cuda", cpu)
    else:
        for label, values in replay(device):
            check(label, values, device)


if __name__ == "__main__":
    main()
