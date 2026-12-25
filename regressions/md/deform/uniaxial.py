"""Replay the archived fix deform dimers through the public Python drivers."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import MD, Evaluate, NeighborList, PairLJCut


def sample(case, device):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.from_lengths_tilts([12, 14, 16], [1.4, 0.8, 1.6])
    atoms = molpy.Block()
    for key, a, b in zip("xyz", (3, 4, 5), case["second"]):
        atoms.insert(key, np.array([a, b], dtype=float))
        atoms.insert("v" + key, np.zeros(2))
    atoms.insert("mass", np.ones(2))
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    frame["atoms"] = atoms

    sim = MD(dt=0.01, device=device, units="lj")
    sim.enable_profiling("off")
    # A distinct fallback makes the comparison sensitive to clock negotiation.
    sim.set_deform(case["mode"], case["rate"], 0.03, "xyz".index(case["axis"]))
    sim.set_neighbor(NeighborList(2.5))
    stretch = case["rate"] > 0
    sim.set_evaluator(PairLJCut(0 if stretch else 1, 1, 2.5, energy_shift=True))
    sim.run(frame, 4)
    if stretch:
        static = MD(dt=0.01, device=device, units="lj")
        static.enable_profiling("off")
        static.set_neighbor(NeighborList(2.5))
        static.set_evaluator(PairLJCut(1, 1, 2.5, energy_shift=True))
        static.run(frame, 0)

    # CUDA MD gates virial accumulation on demand. Sample the final
    # geometry separately so the MD energy and forces remain under test.
    stress_frame = frame
    if device == "cuda":
        stress_frame = frame.copy()
        probe = Evaluate(device=device, units="lj")
        probe.set_neighbor(NeighborList(2.5))
        probe.set_evaluator(PairLJCut(1, 1, 2.5, energy_shift=True))
        probe.run(stress_frame)

    atoms = frame["atoms"]
    tags = np.asarray(atoms["tag"])
    order = np.argsort(tags)
    np.testing.assert_array_equal(tags[order], case["ids"])
    return {
        "cell": np.asarray(frame.box.matrix),
        "positions": np.column_stack([atoms[k] for k in "xyz"])[order],
        "energy": np.asarray(frame.meta["energy"]),
        "forces": np.column_stack([atoms["f" + k] for k in "xyz"])[order],
        "virial": np.asarray(stress_frame.meta["stress"]),
    }


def compare(result, reference, tolerance):
    errors = {}
    for key, actual in result.items():
        expected = np.asarray(reference[key])
        assert actual.shape == expected.shape, key
        assert np.isfinite(actual).all() and np.isfinite(expected).all(), key
        delta = abs(actual - expected)
        nonzero = expected != 0
        relative = np.max(delta[nonzero] / abs(expected[nonzero]), initial=0)
        absolute = np.max(delta[~nonzero], initial=0)
        errors[key] = {
            "relative": float(relative),
            "zero_absolute": float(absolute),
        }
        assert relative <= tolerance and absolute <= 1e-12, (key, actual, expected)
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cuda", action="store_true", help="also check CUDA against CPU and LAMMPS"
    )
    args = parser.parse_args()
    pins = Path(__file__).with_name("lammps.jsonl").read_text().splitlines()
    assert len(pins) == 12
    for line in pins:
        case = json.loads(line)
        result = sample(case, "cpu")
        case["positions"] = np.reshape(case["positions"], (2, 3)) - case["lo"]
        case["forces"] = np.reshape(case["forces"], (2, 3))
        record = {k: case[k] for k in ("mode", "axis", "rate")}
        record["errors"] = compare(result, case, 1e-8)
        record["cpu"] = {k: v.tolist() for k, v in result.items()}
        if args.cuda:
            gpu = sample(case, "cuda")
            record["cuda_errors"] = compare(gpu, case, 1e-8)
            record["parity"] = compare(gpu, result, 1e-9)
            record["cuda"] = {k: v.tolist() for k, v in gpu.items()}
        print(json.dumps(record, allow_nan=False))
