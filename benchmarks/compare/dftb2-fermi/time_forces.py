"""Alternate restricted all-trans polyene forces with DFTB+ 26.1."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from regressions.semiempirical.dftb2.fermi import HA, molecule
from tools.tb_oracle.pin_dftb2_fermi import input_deck
from tools.tb_oracle.pin_dftb2_k import tagged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mio-dir", type=Path, required=True)
    parser.add_argument("--double-bonds", type=int, default=128)
    args = parser.parse_args()
    if args.double_bonds < 1:
        parser.error("a polyene needs at least one double bond")
    # Planar trans chain with 120 degree bond angles. Complete the terminal
    # CH2 groups along the directions of the missing single bonds.
    single = np.array([0.5, np.sqrt(3) / 2, 0.0])
    double = np.array([1.0, 0.0, 0.0])
    origins = np.arange(args.double_bonds)[:, None] * (1.34 * double + 1.46 * single)
    carbons = np.stack((origins, origins + 1.34 * double), axis=1)
    hydrogens = carbons + 1.09 * np.outer([1, -1], single - double)
    ends = [carbons[0, 0] - 1.09 * single, carbons[-1, 1] + 1.09 * single]
    xyz = np.vstack((carbons.reshape(-1, 3), hydrogens.reshape(-1, 3), ends))
    n = 2 * args.double_bonds
    symbols = ["C"] * n + ["H"] * (n + 2)
    row = dict(symbols=symbols, xyz=xyz, width=0.01, sk="mio", scc_tol=1e-12)
    deck = input_deck(args.mio_dir.resolve(), row["width"], symbols, xyz)
    print(
        json.dumps(
            dict(
                atoms=len(xyz),
                orbitals=5 * n + 2,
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
