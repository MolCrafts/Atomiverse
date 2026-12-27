"""Capture QE XML (Hartree, 2π/alat) and verbatim dos.x columns (eV)."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def run(folder, program, name, deck):
    path = folder / name
    path.write_text(deck)
    proc = subprocess.run(
        [program, "-in", name],
        cwd=folder,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log = proc.stdout
    rejection = "The bands code with constrained magnetization has not been tested"
    if program == "bands.x" and proc.returncode and rejection in log:
        return {
            "program": re.search(r"Program\s+\S+\s+v\.\S+", log).group(),
            "error": rejection,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    if (
        proc.returncode
        or "JOB DONE." not in log
        or ("not converged" in log and name != "scf.in")
        or (name == "scf.in" and "convergence has been achieved" not in log)
    ):
        raise RuntimeError(f"{name}: {deck[:450]} {log[-1800:]}")
    version = re.search(r"Program\s+\S+\s+v\.\S+", log).group()
    print(version, name, "JOB DONE.", flush=True)
    record = {
        "program": version,
        "completion": "JOB DONE.",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    if program == "pw.x":
        xc = re.search(r"Exchange-correlation=.*\n.*", log).group()
        if not re.search(r"1\s+2\s+0\s+0\s+0\s+0\s+0", xc):
            raise ValueError(xc)
        record["xc"] = xc.strip()
        xml = ET.parse(folder / "tmp/si.save/data-file-schema.xml")
        bands = xml.find("output/band_structure")
        record["fermi_ha"] = bands.findtext("fermi_energy")
        record["states"] = [
            {
                "k": list(map(float, row.findtext("k_point").split())),
                "weight": float(row.find("k_point").get("weight")),
                "eigenvalues_ha": list(map(float, row.findtext("eigenvalues").split())),
                "occupations": list(map(float, row.findtext("occupations").split())),
            }
            for row in bands.findall("ks_energies")
        ]
    return record


def capture(inputs, upf, case, threshold):
    spin = 2 if case.startswith("spin") else 1
    fd = case.endswith("fd")
    occupation = (
        "occupations='smearing', smearing='fd', degauss=0.02"
        if fd
        else "occupations='fixed'"
    )
    if spin == 2:
        occupation += (
            ", starting_magnetization(1)=0.0"
            if fd
            else f", tot_magnetization={2 if case == 'spin-m2' else 0}"
        )
    records = {}
    with tempfile.TemporaryDirectory() as root:
        for step in ("scf", "bands", "nscf"):
            folder = Path(root) / step
            folder.mkdir()
            shutil.copyfile(upf, folder / "Si_lda_nc.upf")
            if step != "scf":
                shutil.copytree(Path(root) / "scf/tmp/si.save", folder / "tmp/si.save")
            deck = (
                (inputs / "pw.in")
                .read_text()
                .format(
                    calculation=step,
                    spin=spin,
                    threshold=threshold,
                    occupation=occupation,
                    bands=8 if fd or step != "scf" else (5 if case == "spin-m2" else 4),
                    points=(inputs / f"{step}.k").read_text().strip(),
                )
            )
            if case == "spin-m2":
                # Lift the degenerate valence shell for integer spin filling.
                deck = deck.replace("Si 0.25 0.25 0.25", "Si 0.18 0.27 0.35")
            records[step] = run(folder, "pw.x", step + ".in", deck)
            if step == "bands":
                for channel in range(1, spin + 1):
                    deck = (inputs / "bands.in").read_text().format(spin=channel)
                    records[f"path{channel}"] = run(
                        folder, "bands.x", f"path{channel}.in", deck
                    )
            if step == "nscf":
                records["dos"] = run(
                    folder, "dos.x", "dos.in", (inputs / "dos.in").read_text()
                )
                records["dos"]["columns"] = (folder / "si.dos").read_text().splitlines()
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "upf", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=10) as pool:
        jobs = {
            f"{case}/{tol}": pool.submit(capture, args.inputs, args.upf, case, tol)
            for case in ("fixed", "fd", "spin-fixed", "spin-fd", "spin-m2")
            for tol in ("1d-12", "1d-14")
        }
    pins = {
        "upf_sha256": hashlib.sha256(args.upf.read_bytes()).hexdigest(),
        "cases": {key: job.result() for key, job in jobs.items()},
    }
    args.output.write_text(json.dumps(pins, indent=0, allow_nan=False) + "\n")
