"""Pin SQM single points at the 42 AM1 water samples, using only geometry and time."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

TEMPLATE = Path(__file__).parent / "inputs/am1-water/sqm.in"


def single_point(sqm, deck):
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "sqm.in").write_text(deck)
        subprocess.run(
            [sqm, "-O", "-i", "sqm.in", "-o", "sqm.out"], cwd=tmp, check=True
        )
        text = Path(tmp, "sqm.out").read_text()
    if text.count("Calculation Completed") != 1 or "SCF NOT CONVERGED" in text.upper():
        raise ValueError("SQM did not finish successfully")
    (version,) = re.findall(r"AMBER SQM VERSION .+", text)
    (cycles,) = re.findall(r"QMMM: SCF Converged to .* Cycles.*", text)
    (energy,) = re.findall(r" Total SCF energy .*", text)
    _, gradients = text.split("Forces on QM atoms from SCF calculation")
    lines = re.findall(r"QMMM: Atm .*", gradients)
    forces = []
    for index, line in zip(range(1, 4), lines, strict=True):
        _, _, atom, x, y, z = line.split()
        if atom != f"{index}:":
            raise ValueError("wrong SQM atom order")
        forces.append([-float(v) / 23.061 for v in (x, y, z)])
    return dict(
        version=version.strip(),
        deck=deck,
        deck_sha256=hashlib.sha256(deck.encode()).hexdigest(),
        raw=[cycles, energy, *lines],
        iterations=int(cycles.split()[-2]),
        energy=float(energy.split("(")[1].split()[0]),
        forces=forces,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--sqm", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sqm = args.sqm.resolve(strict=True)
    (metadata,) = (sqm.parents[1] / "conda-meta").glob("ambertools-*.json")
    package = json.loads(metadata.read_text())
    provenance = dict(
        ambertools=package["version"],
        build=package["build"],
        binary_sha256=hashlib.sha256(sqm.read_bytes()).hexdigest(),
    )
    template = TEMPLATE.read_text().splitlines(keepends=True)
    samples = args.samples.read_text().splitlines()
    times = ((dt, i / 2) for dt in (0.1, 0.05) for i in range(21))
    archive = []
    for (dt, t), line in zip(times, samples, strict=True):
        sample = json.loads(line)
        if (sample["dt_fs"], sample["time_fs"]) != (dt, t):
            raise ValueError("missing or out-of-order sample")
        xyz = sample["xyz"]
        deck = "".join(template[:-3])
        for atom, pos in zip(template[-3:], xyz, strict=True):
            if len(pos) != 3 or not all(map(math.isfinite, pos)):
                raise ValueError("invalid water coordinate")
            deck += (
                " " + " ".join(atom.split()[:2] + [repr(float(x)) for x in pos]) + "\n"
            )
        if t == 0:
            if xyz != [list(map(float, s.split()[2:])) for s in template[-3:]]:
                raise ValueError("wrong initial geometry")
            if dt == 0.1:
                initial = single_point(sqm, TEMPLATE.read_text())
            result = initial
        else:
            result = single_point(sqm, deck)
        record = dict(dt_fs=dt, time_fs=t, xyz=xyz, **provenance, **result)
        archive.append(json.dumps(record, allow_nan=False) + "\n")
    args.output.write_text("".join(archive))


if __name__ == "__main__":
    main()
