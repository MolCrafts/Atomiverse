"""Time warmed public Hessian and PySCF solves on the same cubic spring network."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "regressions/response/vibrations"))
from check_rrho import ATTRS, FIELDS, compare, spring_system


def network(side):
    n = side**3
    edges = [(i, i - s) for i in range(n) for s in (1, side, side**2) if i // s % side]
    return dict(
        Z=[6] * n,
        mass=[12.011] * n,
        xyz=np.indices((side,) * 3).reshape(3, -1)[::-1].T.tolist(),
        edges=edges,
        k=4,
        rest=0,
        temperature=298.15,
        pressure_bar=1.01325,
        multiplicity=1,
        sigma=24,
    )


def measure(args):
    import atomiverse as av

    case = network(args.side)
    n = len(case["Z"])
    calls = {}
    versions = {}
    for device in args.devices:
        if device == "pyscf":
            import pyscf
            from tools.pyscf_oracle import pin_rrho

            blocks = np.zeros((n, n))
            for i, j in case["edges"]:
                blocks[i, i] += case["k"]
                blocks[j, j] += case["k"]
                blocks[i, j] = blocks[j, i] = -case["k"]
            case["blocks"] = blocks
            inputs = pin_rrho.prepare(case)
            calls[device] = (pin_rrho.analyze, (case, *inputs))
            versions[device] = pyscf.__version__
        else:
            driver, frame = spring_system(case, device)
            calls[device] = (driver.run, (frame,))
            versions[device] = av.__version__
    load = os.getloadavg()
    for trial in range(args.repeats + 1):
        for device, (solve, inputs) in calls.items():
            start = perf_counter()
            result = solve(*inputs)
            elapsed = perf_counter() - start
            if device == "pyscf":
                freq, thermo = result
                np.testing.assert_equal(thermo["sym_number"][0], case["sigma"])
                values = [float(thermo[key][0]) for key in FIELDS[:-1]]
                values.append(values[-1] - thermo["E0"][0])
            else:
                freq = result.frequencies
                values = [getattr(result, name) for name in ATTRS]
            row = dict(
                device=device,
                version=versions[device],
                atoms=n,
                trial=trial,
                seconds=elapsed,
                load_start=load,
                load=os.getloadavg(),
                threads=os.environ["OMP_NUM_THREADS"],
                frequencies=freq.tolist(),
                **dict(zip(ATTRS, values, strict=True)),
            )
            print(json.dumps(row, allow_nan=False), flush=True)
            del result


def check_timings(files, repeats):
    host, *device_files = (
        [
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.startswith("{")
        ]
        for path in files
    )
    reference = next(r for r in host if r["device"] == "pyscf")
    cpu = next(r for r in host if r["device"] == "cpu")
    batches = [(host, "pyscf"), (host, "cpu")]
    if any(r["device"] == "cuda" for r in host):
        batches.append((host, "cuda"))
    for rows in device_files:
        batches.append((rows, "cuda"))
        if any(r["device"] == "cpu" for r in rows):
            batches.append((rows, "cpu"))
    for rows, device in batches:
        batch = [r for r in rows if r["device"] == device]
        np.testing.assert_equal([r["trial"] for r in batch], list(range(repeats + 1)))
        for row in batch:
            np.testing.assert_equal(row["threads"], reference["threads"])
            np.testing.assert_equal(row["atoms"], reference["atoms"])
            np.testing.assert_equal(len(row["frequencies"]), 3 * reference["atoms"] - 6)
            for key in ("frequencies", *ATTRS):
                compare(row[key], reference[key], key)
                if device == "cuda" or rows is not host:
                    compare(row[key], cpu[key], key)
        print(
            device if rows is host else f"GPU machine {device}",
            batch[0]["version"],
            reference["atoms"],
            min(r["seconds"] for r in batch[1:]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devices", nargs="*")
    parser.add_argument("--side", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--check", type=Path, nargs="+")
    args = parser.parse_args()
    if args.check:
        check_timings(args.check, args.repeats)
    elif (
        args.side < 2
        or not args.devices
        or not set(args.devices) <= {"cpu", "cuda", "pyscf"}
    ):
        parser.error("use cpu, cuda or pyscf and side >= 2")
    else:
        measure(args)
