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
    fixture = "sic-d2" if deck.stem.startswith("sic-") else "d2-dispersion"
    system, model = _fixture("pw", fixture, deck, 0)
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
    if fixture == "sic-d2" and not all(re.search(pattern, text) for pattern in (
        r"number of electrons\s*=\s*8\.00\b",
        r"number of Kohn-Sham states\s*=\s*4\b",
        r"FFT dimensions:\s*\(\s*16,\s*16,\s*16\)",
    )):
        raise ValueError("Expected eight electrons, four bands and the 16³ SiC grid")
    london = model.get("london_d2")
    correction = re.findall(r"Dispersion Correction\s*=\s*([-0-9.]+) Ry", text)
    if london:
        table = text.split("Parameters for Dispersion (Grimme-D2) Correction:", 1)[1]
        symbols = [line.split()[0] for line in deck.read_text().split(
            "ATOMIC_SPECIES\n")[1].split("CELL_PARAMETERS")[0].splitlines() if line.strip()]
        rows = re.findall(r"^\s*([A-Z][a-z]?)\s+([0-9.]+)\s+([0-9.]+)\s*$",
                          table.split("Crystallographic axes")[0], re.M)
        if (len(correction) != 1 or [row[0] for row in rows] != symbols
                or [[float(c6), float(radius)] for _, radius, c6 in rows] != london["species"]):
            raise ValueError(f"Wrong or missing D2 record for {deck}")
    elif correction or "Grimme-D2" in text:
        raise ValueError("D2 unexpectedly active for the off control")
    return {
        "case": deck.stem, "version": version, "seconds": elapsed,
        "iterations": int(re.search(r"convergence has been achieved in\s+(\d+)", text)[1]),
        "mpi_ranks": 1, "omp_threads": 8, "openblas_threads": 1,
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
    enabled = (args.cases / "sic-on.in").read_text().splitlines()
    if [line for line in enabled if "london_" not in line] != (
            args.cases / "sic-off.in").read_text().splitlines():
        raise ValueError("SiC decks differ beyond the D2 controls")
    with args.output.open("a") as stream:
        for name in ("on", "off", "scaled", "short", "long", "self", "below", "warm",
                     "sic-on", "sic-off", "sic-warm"):
            deck = args.cases.resolve() / f"{name.replace('warm', 'on')}.in"
            item = capture(args.pw.resolve(), deck, args.output.parent / "qe" / name)
            records[name] = item
            line = json.dumps({"sample": name, **item}, allow_nan=False)
            print(line, flush=True)
            print(line, file=stream, flush=True)
    off = records["off"]
    for name, record in records.items():
        baseline = records["sic-off"] if name.startswith("sic-") else off
        delta = record["energy_hartree"] - baseline["energy_hartree"]
        if abs(2 * delta - record["correction_ry"]) > 1.1e-8:
            raise ValueError(f"{name}: printed London correction disagrees with total")
    sic, control = records["sic-on"], records["sic-off"]
    force = "forces_hartree_per_bohr"
    if (abs(sic["energy_hartree"] - control["energy_hartree"]) <= 1e-8
            or max(abs(a - b) for row, ref in zip(sic[force], control[force], strict=True)
                   for a, b in zip(row, ref, strict=True)) <= 1e-8
            or max(abs(a - b) for a, b in zip(sic["stress"][3:], control["stress"][3:],
                                              strict=True)) <= 1.1e-6):
        raise ValueError("Ineffective SiC energy, force or shear control")
    if not (records["long"]["correction_ry"] < records["on"]["correction_ry"]
            < records["short"]["correction_ry"] < 0
            and records["self"]["correction_ry"] < 0 == records["below"]["correction_ry"]
            and records["self"]["stress"] != off["stress"]
            and records["self"]["forces_hartree_per_bohr"] == off["forces_hartree_per_bohr"]
            and records["on"]["forces_hartree_per_bohr"] != off["forces_hartree_per_bohr"]):
        raise ValueError("Ineffective D2 controls")


if __name__ == "__main__":
    main()
