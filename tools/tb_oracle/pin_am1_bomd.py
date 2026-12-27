"""Run OpenMOPAC on both sampled AM1 trajectories, reading only times and positions."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from extract_mopac_pin import extract

TEMPLATE = Path(__file__).parent / "inputs/mopac/live-23.2.5/inputs/am1-water.mop"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--mopac", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binary = args.mopac.resolve(strict=True)
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    header = TEMPLATE.read_text().splitlines()[:3]
    times = ((dt, i / 2) for dt in (0.1, 0.05) for i in range(21))
    archive = []
    initial = None
    for (dt, t), line in zip(times, args.samples.read_text().splitlines(), strict=True):
        sample = json.loads(line)
        if (sample["dt_fs"], sample["time_fs"]) != (dt, t):
            raise ValueError("missing or out-of-order sample")
        xyz = sample["xyz"]
        atoms = [
            el + " " + " ".join(f"{v:.16f} 1" for v in pos)
            for el, pos in zip("OHH", xyz, strict=True)
        ]
        deck = "\n".join(header + atoms) + "\n"
        if t == 0 and dt == 0.05:
            if deck != initial["deck"]:
                raise ValueError("initial geometries differ")
            pin = initial
        else:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "water.mop"
                path.write_text(deck)
                subprocess.run(
                    [binary, path.name], cwd=tmp, check=True, capture_output=True
                )
                pin = extract(path.with_suffix(".aux"), path.with_suffix(".out"))
            if pin["method"] != "AM1" or pin["oracle_version"] != "23.2.5":
                raise ValueError("expected OpenMOPAC 23.2.5 AM1")
            pin.update(
                deck=deck,
                binary_sha256=digest,
                deck_sha256=hashlib.sha256(deck.encode()).hexdigest(),
            )
            if t == 0:
                initial = pin
        record = dict(dt_fs=dt, time_fs=t, xyz=xyz, **pin)
        archive.append(json.dumps(record, allow_nan=False) + "\n")
    args.output.write_text("".join(archive))


if __name__ == "__main__":
    main()
