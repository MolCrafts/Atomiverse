"""Time periodic snapshots through the public API, including transfers.

Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1.
Run bulk.py cpu cuda --cells 32 24 16 --samples 5 on one machine. Alternate
whole calls after one warmup per device for each 49,152-site FCC snapshot
(a = 4.07 Å, then uniform ±0.08 Å displacements with seed 17). The CPU
implementation in the same build supplies the per-row reference. Run
bulk.py cuda separately under Nsight Systems for the kernel breakdown.
"""

import argparse
import json
import os
import statistics
import time

import molpy
import numpy as np
from atomiverse import units
from atomiverse.md import VoronoiVolume


def measure(case, points, lengths, methods, samples):
    frame = molpy.Frame()
    atoms = molpy.Block()
    for axis, values in zip("xyz", points.T, strict=True):
        atoms.insert(axis, values.copy())
    frame["atoms"] = atoms
    frame.box = molpy.Box.ortho(lengths)
    units.annotate(frame, "metal")
    timings = {device: [] for device in methods}
    reference = None
    for sample in range(samples + 1):
        # Warm the CPU first so the first CUDA output already has a reference.
        for device in sorted(methods):
            start_unix_ns = time.time_ns()
            start = time.perf_counter()
            volumes = methods[device].volumes(frame)
            elapsed = time.perf_counter() - start
            values = np.asarray(volumes)
            if values.shape != (len(points),) or not np.all(np.isfinite(values) & (values > 0)):
                raise ValueError("expected one positive finite volume per row")
            np.testing.assert_allclose(values.sum(), lengths.prod(), rtol=1e-10, atol=0)
            if case == "fcc":
                np.testing.assert_allclose(values, 4.07**3 / 4, rtol=1e-9, atol=0)
            if sample == 0 and device == "cpu":
                reference = values
            record = {
                "case": case,
                "n": len(points),
                "device": device,
                "sample": sample,
                "warmup": sample == 0,
                "start_unix_ns": start_unix_ns,
                "t_s": elapsed,
                "load": os.getloadavg(),
                "total": float(values.sum()),
                "minimum": float(values.min()),
            }
            if reference is not None:
                record["max_relative"] = float(np.max(np.abs(values / reference - 1)))
                np.testing.assert_allclose(values, reference, rtol=1e-9, atol=0)
            print(json.dumps(record), flush=True)
            if sample:
                timings[device].append(elapsed)
    medians = {device: statistics.median(times) for device, times in timings.items()}
    summary = {"case": case, "n": len(points), "samples": samples, "median_s": medians}
    if len(methods) == 2:
        summary["speedup"] = medians["cpu"] / medians["cuda"]
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devices", nargs="+", choices=("cpu", "cuda"))
    parser.add_argument("--cells", type=int, nargs=3, default=(32, 24, 16))
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    if min(args.cells) < 1 or args.samples < 1:
        parser.error("cell counts and sample count must be positive")
    if len(set(args.devices)) == 2 and args.samples < 3:
        parser.error("paired timings require at least three samples per device")
    methods = {d: VoronoiVolume(device=d) for d in args.devices}
    basis = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2
    origins = np.indices(args.cells).reshape(3, -1).T
    crystal = (origins[:, None, :] + basis).reshape(-1, 3) * 4.07
    lengths = np.array(args.cells) * 4.07
    noise = np.random.default_rng(17).uniform(-0.08, 0.08, crystal.shape)
    results = [
        measure(case, points, lengths, methods, args.samples)
        for case, points in (("fcc", crystal), ("perturbed", crystal + noise))
    ]
    if any(row.get("speedup", 1) < 1 for row in results):
        raise SystemExit("CUDA slower than CPU in paired measurements")


if __name__ == "__main__":
    main()
