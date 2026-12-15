"""QE 7.6 pins for regressions/pw/pbe-family (Si2 RKS and skew H3 UKS).

``run`` executes pw.x on ``qe-inputs/<case>/input.in`` in a scratch copy and
archives QE's stdout as ``qe-inputs/<case>/qe.out``. ``pins`` parses archived
outputs and prints the C++ entries of ``qe_pins.h`` with the SHA-256 of every
input and output. Pins come only from QE's stdout, never from Atomiverse.
"""

import argparse
import hashlib
import math
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

# Index of each QE input_dft in regressions/pw/pbe-family/qe_pins.h.
FUNCTIONALS = {"pbesol": 0, "revpbe": 1, "rpbe": 2, "pw86pbe": 3, "pbe": 4}
# QE 7.6 XClib/qe_dft_list.f90 IDs (iexch icorr igcx igcc ...).
XC_IDS = {"pw86pbe": "1 4 21 4 0 0 0", "pbe": "1 4 3 4 0 0 0"}


def number(token):
    value = float(token.upper().replace("D", "E"))
    if not math.isfinite(value):
        raise ValueError("nonfinite QE observable")
    return value


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def one(pattern, text, what):
    matches = re.findall(pattern, text, re.M)
    if not matches:
        raise ValueError(f"missing QE {what}")
    return matches[-1]


def parse(text, case):
    if "Program PWSCF v.7.6 " not in text or "JOB DONE." not in text:
        raise ValueError("expected a completed QE 7.6 run")
    if "convergence has been achieved" not in text:
        raise ValueError("QE SCF did not converge")
    functional = case.rsplit("-", 1)[1]
    # QE prints the name, then the IDs in parentheses on the next line.
    name, ids = one(r"Exchange-correlation\s*=\s*(\S+)\s*\(([^)]*)\)", text,
                    "XC report")
    if name.lower() != functional:
        raise ValueError(f"QE ran {name}, expected {functional}")
    if functional in XC_IDS and " ".join(ids.split()) != XC_IDS[functional]:
        raise ValueError(f"unexpected QE XC IDs ({ids}) for {name}")
    final = text[text.rfind("\n!") + 1:]
    energy = number(one(r"^!\s+total energy\s*=\s*(\S+)\s+Ry", final, "energy"))
    entropy = number(one(r"smearing contrib\.\s*\(-TS\)\s*=\s*(\S+)", final, "-TS"))
    if entropy >= -1e-5:
        raise ValueError("QE reference has no nontrivial smearing energy")
    head = final.index("Forces acting on atoms (cartesian axes, Ry/au):")
    forces = []
    for line in final[head:].splitlines()[1:]:
        row = re.fullmatch(r"\s*atom\s+(\d+)\s+type\s+\d+\s+force\s*=(.*)", line)
        if row:
            if int(row[1]) != len(forces) + 1:
                raise ValueError("unordered QE force rows")
            forces.append([number(v) / 2 for v in row[2].split()])
        elif forces:
            break  # verbosity='high' prints the force contributions after this.
    stress_head = final.index("total   stress  (Ry/bohr**3)")
    rows = final[stress_head:].splitlines()[1:4]
    tensor = [[number(v) / 2 for v in row.split()[:3]] for row in rows]
    # Physical Voigt xx, yy, zz, xy, xz, yz in QE's own sign convention.
    stress = [tensor[0][0], tensor[1][1], tensor[2][2], tensor[0][1],
              tensor[0][2], tensor[1][2]]
    return energy / 2, forces, stress


def emit(case, energy, forces, stress):
    spin = case.startswith("h3-")
    padded = forces + [[0.0, 0.0, 0.0]] * (3 - len(forces))
    force_text = ",\n       ".join(
        "{" + ", ".join(f"{v!r}" for v in row) + "}" for row in padded)
    print(f'    {{"{case}",\n     {FUNCTIONALS[case.rsplit("-", 1)[1]]},\n'
          f"     {str(spin).lower()},\n     {len(forces)},\n     {energy!r},\n"
          f"     {{{{{force_text}}}}},\n"
          f"     {{{', '.join(repr(v) for v in stress)}}}}},")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run", "pins"])
    parser.add_argument("--inputs", type=Path, required=True,
                        help="regressions/pw/pbe-family/qe-inputs")
    parser.add_argument("--pw", type=Path, help="pw.x for mode run")
    parser.add_argument("cases", nargs="+")
    args = parser.parse_args()
    for case in args.cases:
        source = args.inputs / case
        out = source / "qe.out"
        if args.mode == "run":
            with TemporaryDirectory() as scratch:
                for path in [source / "input.in", *source.glob("*.gth")]:
                    shutil.copyfile(path, Path(scratch) / path.name)
                result = subprocess.run([str(args.pw), "-in", "input.in"],
                                        cwd=scratch, text=True,
                                        stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT)
            out.write_text(result.stdout)
            result.check_returncode()
            print(f"// {case}: pw.x {sha256(args.pw)}")
        energy, forces, stress = parse(out.read_text(), case)
        hashes = " ".join(f"{p.name}={sha256(p)[:16]}" for p in
                          sorted(source.iterdir()))
        print(f"// {case}: {hashes}")
        emit(case, energy, forces, stress)


if __name__ == "__main__":
    main()
