"""Capture QE's fixed-occupation Si2 Gamma matrix and signed frequencies."""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

from tools.qe_oracle.pin_periodic_dispersion import digest


def gamma_matrix(text):
    """Read the four complex, unweighted 3x3 fildyn blocks in atom order."""
    blocks = text.split("Dynamical  Matrix in cartesian axes", 1)[1].split()
    if blocks[:3] != ["q", "=", "("] or list(map(float, blocks[3:6])) != [0.] * 3:
        raise ValueError("Expected the Gamma dynamical matrix")
    data = iter(blocks[7:])
    rows = [[] for _ in range(6)]
    for i in range(2):
        for j in range(2):
            if (int(next(data)), int(next(data))) != (i + 1, j + 1):
                raise ValueError("Unexpected fildyn atom order")
            for axis in range(3):
                for _ in range(3):
                    rows[3 * i + axis].append(float(next(data)))
                    if float(next(data)) != 0:
                        raise ValueError("Complex Gamma force constant")
    return rows


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pw", default="pw.x")
    parser.add_argument("--ph", default="ph.x")
    parser.add_argument("--work-dir", type=Path, required=True)
    return parser.parse_args()


def capture(args, scf_deck, ph_deck, upf, prefix):
    """Run one two-atom Gamma calculation and return the matrix and SCF XML."""
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.work_dir) as tmp:
        (Path(tmp) / upf.name).symlink_to(upf)
        outputs = []
        for program, deck in [(args.pw, scf_deck), (args.ph, ph_deck)]:
            output = subprocess.run(
                [program, "-in", str(deck.resolve())], cwd=tmp,
                check=True, text=True, stdout=subprocess.PIPE,
            ).stdout
            if "JOB DONE." not in output or "convergence NOT achieved" in output:
                raise ValueError(f"Incomplete QE calculation for {deck}")
            outputs.append(output)
        matrix = gamma_matrix((Path(tmp) / f"{prefix}.dyn").read_text())
        xml = (Path(tmp) / f"{prefix}.save/data-file-schema.xml").read_text()

    scf, ph = outputs
    xc = "XC-001I-002I-000I-000I-000I-000I"
    if "Exchange-correlation= SLA VWN" not in scf or xc not in ph:
        raise ValueError("Expected Slater exchange and VWN correlation")
    grid = list(map(int, re.search(r"FFT dimensions:\s*\(([^)]+)", scf)[1].split(",")))
    frequencies = re.findall(r"\[THz\]\s*=\s*(\S+)\s*\[cm-1\]", ph)
    responses = re.findall(r"iter #\s*(\d+)[^#]*?Convergence has been achieved", ph)
    if len(responses) != 6 or len(frequencies) != 6 or grid != [20] * 3:
        raise ValueError("Expected six converged Gamma responses and modes on a 20³ grid")
    return {
        "pw": re.search(r"Program PWSCF v\.(\S+)", scf)[1],
        "ph": re.search(r"Program PHONON v\.(\S+)", ph)[1],
        "sha256": {p.name: digest(p) for p in (upf, scf_deck, ph_deck)},
        "xc": xc, "fft": grid,
        "scf_iterations": int(re.search(r"convergence has been achieved in\s+(\d+)", scf)[1]),
        "response_iterations": list(map(int, responses)),
        "force_constants_ry_bohr2": matrix,
        "frequencies_cm1": list(map(float, frequencies)),
    }, xml


def main():
    decks = Path(__file__).parent / "inputs/pw-dfpt-gamma"
    upf = Path(__file__).resolve().parents[2] / "tests/data/pw/Si_lda_nc.upf"
    record, _ = capture(arguments(), decks / "scf.in", decks / "ph.in", upf, "si")
    print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
