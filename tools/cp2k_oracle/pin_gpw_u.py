"""Run CP2K and archive its unstrained H3 PLUS_U records. No model evaluation."""

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.periodic.adapters import (
    check_cp2k_grid_levels,
    cp2k_h3_plus_u,
    cp2k_observables,
)


def pin(job):
    path, tight = job
    system = SimpleNamespace(atomic_numbers=[1, 1, 1], spin=1)
    deck = path.read_text()
    if tight:
        deck = deck.replace("EPS_SCF 1.0E-10", "EPS_SCF 1.0E-11")
    with TemporaryDirectory() as directory:
        cwd = Path(directory)
        for name in ("BASIS_SET", "GTH_POTENTIALS"):
            (cwd / name).symlink_to(Path(os.environ["CP2K_DATA_DIR"]) / name)
        (cwd / "input.inp").write_text(deck)
        subprocess.run(
            [args.executable, "-i", "input.inp", "-o", "out"], cwd=cwd, check=True
        )
        output = (cwd / "out").read_text()
    check_cp2k_grid_levels(output, [80], 40)
    version, obs = cp2k_observables(output, system, stress_kind="Numerical")
    obs.update(cp2k_h3_plus_u(output, f"{path.stem}-GTH-PADE"))
    before, after = output.split("NUMERICAL STRESS END")
    final = before.rsplit("SCF run converged", 1)[1]
    (revision,) = re.findall(r"source code revision number:\s+(\S+)", output)
    lines = [
        line.strip()
        for line in final.splitlines()
        if re.match(
            r" +(DFT\+U|Atom +Shell|\d+ +\d+ +[-\d.]+ +[-\d.]+$|Total +[-\d.]+ +[-\d.]+$)",
            line,
        )
    ]
    lines += [
        line.strip()
        for line in after.split("STRESS| 1/3 Trace")[0].splitlines()
        if re.match(r" +(ENERGY\||FORCES\| +[123] |STRESS\| +[xyz] +[-\d.])", line)
    ]
    return dict(
        version=version,
        revision=revision,
        input=path.name,
        tight=tight,
        **obs,
        printed=lines,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="cp2k.psmp")
    parser.add_argument(
        "--inputs", type=Path, default=Path(__file__).parent / "inputs/gpw-u"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jobs = [
        (args.inputs.resolve() / f"{b}.inp", t)
        for b in ("SZV", "DZV")
        for t in (False, True)
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(pin, jobs))
    for normal, tight in zip(results[::2], results[1::2]):
        if abs(normal["eu_ha"] - tight["eu_ha"]) > 1e-8:
            raise ValueError("Unstable CP2K EU")
    args.output.write_text(json.dumps(results, indent=2) + "\n")
