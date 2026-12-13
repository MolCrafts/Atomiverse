"""Capture printed QE 7.6 totals and London records; no pair model here."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from benchmarks.framework.provenance import file_hash
from benchmarks.periodic.adapters import qe_observables
from benchmarks.periodic.cases import ROOT, _fixture


def capture(binary, deck, directory):
    system, model = _fixture("pw", "d2-dispersion", deck, 0)
    directory.mkdir(parents=True)
    shutil.copyfile(deck, directory / "qe.in")
    for source, digest in model["oracle_assets"].items():
        target = directory / Path(source).name
        shutil.copyfile(ROOT / source, target)
        if file_hash(target) != digest:
            raise ValueError(f"Changed potential: {source}")
    raw = directory / "qe.out"
    with raw.open("w") as stream:
        start = time.perf_counter()
        subprocess.run([binary, "-in", "qe.in"], cwd=directory, stdout=stream, check=True)
        elapsed = time.perf_counter() - start
    text = raw.read_text()
    version, values = qe_observables(text, system, fermi_dirac=False)
    if (version != "7.6" or not re.search(r"Number of MPI processes:\s+1\b", text)
            or not re.search(r"Threads/MPI process:\s+8\b", text)):
        raise ValueError("Expected PWSCF 7.6, one MPI rank and eight threads")
    london = model.get("london_d2")
    correction = re.findall(r"Dispersion Correction\s*=\s*([-0-9.]+) Ry", text)
    if london:
        table = text.split("Parameters for Dispersion (Grimme-D2) Correction:", 1)[1]
        rows = re.findall(r"^\s*([OH])\s+([0-9.]+)\s+([0-9.]+)\s*$",
                          table.split("Crystallographic axes")[0], re.M)
        if (len(correction) != 1 or [row[0] for row in rows] != ["O", "H"]
                or [[float(c6), float(radius)] for _, radius, c6 in rows] != london["species"]):
            raise ValueError(f"Wrong or missing D2 record for {deck}")
    elif correction or "Grimme-D2" in text:
        raise ValueError("D2 unexpectedly active for the off control")
    return {
        "case": deck.stem, "version": version, "seconds": elapsed,
        "input_sha256": file_hash(directory / "qe.in"), "output_sha256": file_hash(raw),
        "assets": model["oracle_assets"], "london": london,
        "correction_ry": float(correction[0]) if correction else 0, **values,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pw", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1")
    records = {}
    with args.output.open("a") as stream:
        for name in ("on", "off", "scaled", "short", "long", "self", "below", "warm"):
            deck = args.cases.resolve() / f"{'on' if name == 'warm' else name}.in"
            item = capture(args.pw.resolve(), deck, args.output.parent / "qe" / name)
            records[name] = item
            line = json.dumps({"sample": name, **item}, allow_nan=False)
            print(line, flush=True)
            print(line, file=stream, flush=True)
    off = records["off"]
    for name, record in records.items():
        delta = record["energy_hartree"] - off["energy_hartree"]
        if abs(2 * delta - record["correction_ry"]) > 1.1e-8:
            raise ValueError(f"{name}: printed London correction disagrees with total")
    if not (records["long"]["correction_ry"] < records["on"]["correction_ry"]
            < records["short"]["correction_ry"] < 0
            and records["self"]["correction_ry"] < 0 == records["below"]["correction_ry"]
            and records["self"]["stress"] != off["stress"]
            and records["self"]["forces_hartree_per_bohr"] == off["forces_hartree_per_bohr"]
            and records["on"]["forces_hartree_per_bohr"] != off["forces_hartree_per_bohr"]):
        raise ValueError("Ineffective D2 controls")


if __name__ == "__main__":
    main()
