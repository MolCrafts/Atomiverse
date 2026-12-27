"""Alternate public fits with Amber resp (including its file I/O) or CUDA."""

import argparse
import ctypes
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from atomiverse import scf

sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "regressions/scf/properties/resp")
)
from replay import CASES, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("peer", choices=["amber", "cuda", "profile"])
    options = parser.parse_args()
    pin = next(
        p
        for p in map(json.loads, (CASES / "pins.jsonl").read_text().splitlines())
        if p["case"] == "ring"
    )
    args = inputs("ring")
    settings = {"qwt": pin["qwt"], "ihfree": bool(pin["ihfree"])}
    print(
        json.dumps(
            dict(
                load=os.getloadavg(),
                threads=os.getenv("OMP_NUM_THREADS"),
                atoms=len(pin["charges"]),
                probes=len(args[0]),
                total=args[-1],
                **settings,
                threshold=1e-6,
                limit=24,
                ambertools=pin["ambertools"],
                amber_iterations=pin["iterations"],
            )
        ),
        flush=True,
    )
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if options.peer == "amber":
            exe = Path(shutil.which("resp")).resolve()
            (meta,) = (exe.parents[1] / "conda-meta").glob("ambertools-*.json")
            if json.loads(meta.read_text())["version"] != pin["ambertools"]:
                raise ValueError("AmberTools version differs from the pin")
            shutil.copyfile(CASES / "ring.in", work / "case.in")
            with gzip.open(CASES / "ring.esp.gz") as f:
                (work / "case.esp").write_bytes(f.read())
        else:
            scf.CudaRESPCharges(**settings).fit_potential(*args)
        profile = options.peer == "profile"
        if profile:
            runtime = ctypes.CDLL("libcudart.so")
            if runtime.cudaProfilerStart():
                raise RuntimeError("cudaProfilerStart failed")
        for _ in range(1 if profile else 5):
            for backend in ["cuda"] if profile else ["cpu", options.peer]:
                start = perf_counter()
                if backend == "amber":
                    subprocess.run(
                        [
                            exe,
                            "-O",
                            "-i",
                            "case.in",
                            "-o",
                            "case.out",
                            "-e",
                            "case.esp",
                            "-t",
                            "case.qout",
                            "-p",
                            "case.punch",
                        ],
                        cwd=work,
                        check=True,
                        capture_output=True,
                        timeout=120,
                    )
                    elapsed = perf_counter() - start
                    q = np.fromstring((work / "case.qout").read_text(), sep=" ")
                    report = (work / "case.out").read_text()
                    if (
                        int(re.search(r"Convergence in\s+(\d+) iterations", report)[1])
                        != pin["iterations"]
                    ):
                        raise RuntimeError("Amber iteration count changed")
                else:
                    cls = scf.RESPCharges if backend == "cpu" else scf.CudaRESPCharges
                    q = cls(**settings).fit_potential(*args)
                    elapsed = perf_counter() - start
                    if profile:
                        runtime.cudaProfilerStop()
                print(
                    json.dumps(
                        {
                            "backend": backend,
                            "seconds": elapsed,
                            "max_error": max(abs(np.subtract(q, pin["charges"]))),
                            "total_error": abs(sum(q) - args[-1]),
                        }
                    ),
                    flush=True,
                )
        print(json.dumps({"load": os.getloadavg()}), flush=True)


if __name__ == "__main__":
    main()
