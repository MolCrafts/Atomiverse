"""Alternate restricted water cluster forces with DFTB+ 26.1."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from regressions.semiempirical.dftb2.bomd import WATER
from regressions.semiempirical.dftb2.fermi import HA, molecule
from tools.tb_oracle.pin_dftb2_fermi import input_deck
from tools.tb_oracle.pin_dftb2_k import tagged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mio-dir", type=Path, required=True)
    parser.add_argument("--side", type=int, default=5)
    args = parser.parse_args()
    centers = np.indices((args.side,) * 3).reshape(3, -1).T * 3.2
    xyz = (centers[:, None, :] + WATER).reshape(-1, 3)
    symbols = ["O", "H", "H"] * len(centers)
    row = dict(symbols=symbols, xyz=xyz, width=0.01, sk="mio", scc_tol=1e-12)
    deck = input_deck(args.mio_dir.resolve(), row["width"], symbols, xyz)
    print(
        json.dumps(
            dict(
                atoms=len(xyz),
                orbitals=2 * len(xyz),
                load=os.getloadavg(),
                threads=os.environ["OMP_NUM_THREADS"],
                both="mio-1-1, 0.01 Ha, neutral singlet, max SCC 200, charge tolerance 1e-12 e",
            )
        )
    )
    for _ in range(5):
        d, f = molecule(row)
        start = perf_counter()
        d.forces(f)
        elapsed = perf_counter() - start
        print(
            json.dumps(
                dict(
                    program="Atomiverse CPU",
                    seconds=elapsed,
                    iterations=d.last_scc_iterations(),
                    residual=d.last_scc_residual(),
                    F=d.last_energy() / HA,
                )
            ),
            flush=True,
        )
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "dftb_in.hsd").write_text(deck)
            start = perf_counter()
            out = subprocess.check_output(["dftb+"], cwd=work, text=True)
            elapsed = perf_counter() - start
            if (
                "DFTB+ release 26.1 " not in out
                or "SCC converged" not in (work / "detailed.out").read_text()
            ):
                raise ValueError(out)
            iterations, residual = re.findall(
                r"^\s*(\d+)\s+[-.\dE+]+\s+[-.\dE+]+\s+([-.\dE+]+)\s*$", out, re.M
            )[-1]
            (energy,) = tagged((work / "results.tag").read_text(), "mermin_energy", ())
            print(
                json.dumps(
                    dict(
                        program="DFTB+ 26.1",
                        seconds=elapsed,
                        iterations=int(iterations),
                        residual=float(residual),
                        F=energy,
                    )
                ),
                flush=True,
            )
    print(json.dumps(dict(load=os.getloadavg())))


if __name__ == "__main__":
    main()
