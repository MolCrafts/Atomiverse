"""Print JSON lines from AmberTools resp for the archived single-stage decks."""

import argparse
import gzip
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    exe = Path(shutil.which("resp")).resolve()
    (meta,) = (exe.parents[1] / "conda-meta").glob("ambertools-*.json")
    version = json.loads(meta.read_text())["version"]
    for deck in sorted(args.cases.resolve().glob("*.in")):
        text = deck.read_text()
        esp = deck.with_name(text.splitlines()[0] + ".esp")
        with tempfile.TemporaryDirectory(dir=args.scratch) as work:
            shutil.copyfile(deck, Path(work) / "case.in")
            if esp.exists():
                shutil.copyfile(esp, Path(work) / "case.esp")
            else:
                with gzip.open(esp.with_suffix(".esp.gz")) as src:
                    (Path(work) / "case.esp").write_bytes(src.read())
            with (Path(work) / "case.esp").open() as stream:
                atoms = int(stream.read(5))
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
            )
            report = (Path(work) / "case.out").read_text()
            rows = (Path(work) / "case.qout").read_text().splitlines()
        settings = {
            k: float(v)
            for k, v in re.findall(
                r"\b(nmol|iqopt|irstrnt|ihfree|qwt)\s*=\s*([\d.]+)", report
            )
        }
        if settings != {
            k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", text)
        }:
            raise ValueError(f"{deck}: inconsistent control parameters")
        converged = re.search(r"Convergence in\s+(\d+) iterations", report)
        if (settings["qwt"] and not converged) or re.search(
            r"singular|failed|not converged", report, re.I
        ):
            raise ValueError(f"{deck}: solve failed")
        charges = [
            float(row[i : i + 10]) for row in rows for i in range(0, len(row), 10)
        ]
        if len(charges) != atoms or not all(map(math.isfinite, charges)):
            raise ValueError(f"{deck}: invalid qout")
        print(
            json.dumps(
                dict(
                    case=deck.stem,
                    ambertools=version,
                    **settings,
                    iterations=int(converged[1]) if converged else 0,
                    charges=charges,
                )
            )
        )


if __name__ == "__main__":
    main()
