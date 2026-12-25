"""Replay the archived fix deform dimers through the public Python drivers."""

import argparse
import json
from itertools import product
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory

import molpy
import numpy as np
from atomiverse import MD, Evaluate, NeighborList, PairLJCut


CASE_FIELDS = ("mode", "axis", "rate")
case_key = itemgetter(*CASE_FIELDS)


def sample(case, device, chunks):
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
    # Keep CPU timing summaries out of the JSON stream.
    sim.enable_profiling("off")
    # A distinct fallback makes the comparison sensitive to clock negotiation.
    sim.set_deform(case["mode"], case["rate"], 0.03, "xyz".index(case["axis"]))
    sim.set_neighbor(NeighborList(2.5))
    stretch = case["rate"] > 0
    sim.set_evaluator(PairLJCut(0 if stretch else 1, 1, 2.5, energy_shift=True))
    request_stress = device == "cuda" and not stretch and chunks == (4,)
    if request_stress:
        with TemporaryDirectory() as tmp:
            sim.set_pressure_series(Path(tmp) / "pressure.csv", 1, 1.0, 0)
            sim.run(frame, 4)
    else:
        for steps in chunks:
            sim.run(frame, steps)
    if stretch:
        static = MD(dt=0.01, device=device, units="lj")
        static.enable_profiling("off")
        static.set_neighbor(NeighborList(2.5))
        static.set_evaluator(PairLJCut(1, 1, 2.5, energy_shift=True))
        static.run(frame, 0)

    # Probe only the virial when CUDA MD had no pressure consumer.
    stress_frame = frame
    if device == "cuda" and not request_stress:
        stress_frame = frame.copy()
        probe = Evaluate(device=device, units="lj")
        probe.set_neighbor(NeighborList(2.5))
        probe.set_evaluator(PairLJCut(1, 1, 2.5, energy_shift=True))
        probe.run(stress_frame)

    atoms = frame["atoms"]
    tags = np.asarray(atoms["tag"])
    order = np.argsort(tags)
    np.testing.assert_array_equal(
        tags[order],
        case["ids"],
        err_msg=f"ids {device} {case_key(case)} {chunks}",
    )
    return {
        "cell": np.asarray(frame.box.matrix),
        "positions": np.column_stack([atoms[k] for k in "xyz"])[order],
        "energy": np.asarray(frame.meta["energy"]),
        "forces": np.column_stack([atoms["f" + k] for k in "xyz"])[order],
        "virial": np.asarray(stress_frame.meta["stress"]),
    }


def compare(result, reference, tolerance, context=None):
    if context is None:
        context = case_key(reference)
    errors = {}
    for key, actual in result.items():
        expected = np.asarray(reference[key])
        if actual.shape != expected.shape:
            raise AssertionError((key, context, "shape", actual.shape, expected.shape))
        if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
            raise AssertionError((key, context, "nonfinite", actual, expected))
        delta = abs(actual - expected)
        nonzero = expected != 0
        relative = np.max(delta[nonzero] / abs(expected[nonzero]), initial=0)
        absolute = np.max(delta[~nonzero], initial=0)
        errors[key] = {
            "relative": float(relative),
            "zero_absolute": float(absolute),
        }
        if relative > tolerance or absolute > 1e-12:
            raise AssertionError((key, context, errors[key], actual, expected))
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cuda", action="store_true", help="also check CUDA against CPU and LAMMPS"
    )
    args = parser.parse_args()
    pins = [
        json.loads(line)
        for line in Path(__file__).with_name("lammps.jsonl").read_text().splitlines()
    ]
    expected = list(product(("erate", "trate"), "xyz", (-1, 1)))
    cases = [case_key(p) for p in pins]
    if sorted(cases) != expected:
        raise AssertionError(f"Expected one pin per case {expected}, got {cases}")
    for case, identity in zip(pins, cases):
        if case["version"] != 20250722:
            raise AssertionError(
                (identity, "expected LAMMPS 20250722", case["version"])
            )
        case["positions"] = np.reshape(case["positions"], (2, 3)) - case["lo"]
        case["forces"] = np.reshape(case["forces"], (2, 3))
        for chunks in ((4,), (1, 3)):
            context = (*identity, chunks)
            record = dict(zip((*CASE_FIELDS, "chunks"), context))
            result = sample(case, "cpu", chunks)
            record["errors"] = compare(result, case, 1e-8, (context, "cpu"))
            record["cpu"] = {k: v.tolist() for k, v in result.items()}
            if args.cuda:
                gpu = sample(case, "cuda", chunks)
                record["cuda_errors"] = compare(
                    gpu, case, 1e-8, (context, "cuda")
                )
                record["parity"] = compare(gpu, result, 1e-9, (context, "parity"))
                record["cuda"] = {k: v.tolist() for k, v in gpu.items()}
            print(json.dumps(record, allow_nan=False))
