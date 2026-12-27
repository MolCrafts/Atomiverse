"""Time public periodic Voronoi snapshots. Run bulk.py cpu cuda for paired samples."""

import argparse
import json
import os
import time

import molpy
import numpy as np
from atomiverse import VoronoiVolume, units


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devices", nargs="+", choices=("cpu", "cuda"))
    parser.add_argument("--cells", type=int, nargs=3, default=(32, 24, 16))
    args = parser.parse_args()
    methods = {d: VoronoiVolume(device=d) for d in args.devices}
    basis = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2
    origins = np.indices(args.cells).reshape(3, -1).T
    crystal = (origins[:, None, :] + basis).reshape(-1, 3) * 4.07
    lengths = np.array(args.cells) * 4.07
    noise = np.random.default_rng(17).uniform(-0.08, 0.08, crystal.shape)
    for case, points in (("fcc", crystal), ("perturbed", crystal + noise)):
        frame = molpy.Frame()
        atoms = molpy.Block()
        for axis, values in zip("xyz", points.T):
            atoms.insert(axis, values.copy())
        frame["atoms"] = atoms
        frame.box = molpy.Box.ortho(lengths)
        units.annotate(frame, "metal")
        reference = None
        for sample in range(4):
            for device, method in methods.items():
                start = time.perf_counter()
                volumes = method.volumes(frame)
                elapsed = time.perf_counter() - start
                values = np.asarray(volumes)
                if device == "cpu":
                    reference = values
                record = {
                    "case": case,
                    "n": len(points),
                    "device": device,
                    "sample": sample,
                    "t_s": elapsed,
                    "load": os.getloadavg(),
                    "total": float(values.sum()),
                    "minimum": float(values.min()),
                }
                if reference is not None:
                    record["max_relative"] = float(
                        np.max(np.abs(values / reference - 1))
                    )
                print(json.dumps(record), flush=True)
                assert values.shape == (len(points),) and values.min() > 0
                np.testing.assert_allclose(
                    values.sum(), lengths.prod(), rtol=1e-10, atol=0
                )
                if case == "fcc":
                    np.testing.assert_allclose(values, 4.07**3 / 4, rtol=1e-9, atol=0)
                if reference is not None:
                    np.testing.assert_allclose(values, reference, rtol=1e-9, atol=0)


if __name__ == "__main__":
    main()
