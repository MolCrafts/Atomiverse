"""Pin isolated PBE-D4 energies (Ha) and positive gradients (Ha/Bohr)."""

import argparse
import json
import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def pin(case):
    xyz, s9 = case
    count, comment, *atoms = xyz.read_text().splitlines()
    charge = int(comment.removeprefix("charge="))
    if len(atoms) != int(count) or not atoms:
        raise ValueError(f"Invalid atom count in {xyz}")
    command = [
        "dftd4",
        "--model",
        "d4",
        "--qmodel",
        "eeq",
        "--charge",
        str(charge),
        "--zeta",
        "3",
        "2",
        "--wfactor",
        "6",
        "--param",
        "1.0",
        "0.95948085",
        "0.38574991",
        "4.80688534",
        "--mbdscale",
        str(s9),
        "--grad",
        "gradient.txt",
        "--json",
        "result.json",
    ]
    with tempfile.TemporaryDirectory() as work:
        subprocess.run(
            [*command, xyz.resolve()], cwd=work, check=True, stdout=subprocess.DEVNULL
        )
        result = json.loads((Path(work) / "result.json").read_text())
    gradient = result["gradient"]
    if (
        not result["version"]
        or len(gradient) != 3 * len(atoms)
        or not all(map(math.isfinite, [result["energy"], *gradient]))
    ):
        raise ValueError(f"Invalid dftd4 result for {xyz}, s9={s9}")
    return json.dumps(
        {
            "xyz": xyz.name,
            "charge": charge,
            "s9": s9,
            "dftd4": result["version"],
            "energy_Ha": result["energy"],
            "gradient_Ha_per_Bohr": gradient,
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = [
        (args.inputs / name, s9)
        for name in ("water.xyz", "cluster.xyz", "ammonium.xyz")
        for s9 in (0, 1)
    ]
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        records = list(pool.map(pin, cases))
    args.output.write_text("\n".join(records) + "\n")
