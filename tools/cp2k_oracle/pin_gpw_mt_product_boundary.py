"""Pin CP2K MT water energies and ordered forces from the supplied decks."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.periodic.adapters import cp2k_observables


def pin(path, executable):
    with TemporaryDirectory() as directory:
        cwd = Path(directory)
        for name in ("BASIS_MOLOPT", "GTH_POTENTIALS"):
            (cwd / name).symlink_to(Path(os.environ["CP2K_DATA_DIR"]) / name)
        start = perf_counter()
        subprocess.run(
            [executable, "-i", str(path.resolve()), "-o", "out"], cwd=cwd, check=True
        )
        elapsed = perf_counter() - start
        output = (cwd / "out").read_text()
    coords = path.read_text().split("&COORD")[1].split("&END")[0].strip().splitlines()
    species = {"O": 8, "H": 1}
    system = SimpleNamespace(
        atomic_numbers=[species[row.split()[0]] for row in coords], spin=0
    )
    version, obs = cp2k_observables(output, system, stress_kind=None)
    (revision,) = re.findall(r"source code revision number:\s+(\S+)", output)
    lines = [
        line.strip()
        for line in output.splitlines()
        if re.match(
            r"\s*(ENERGY\||FORCES\| +\d+ |PW_GRID\|.*Bounds|QS\|.*(?:cutoff|grid levels)|.*SCF run converged)",
            line,
        )
    ]
    return dict(
        deck=path.name,
        version=version,
        revision=revision,
        converged=True,
        lines=lines,
        seconds=elapsed,
        **obs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", required=True)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.inputs:
        print(json.dumps(pin(path, args.executable)), flush=True)
