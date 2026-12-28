#!/usr/bin/env python3
"""No program names and no notices in src/, include/ and python/src/.

The source names the method, equation or paper. Origin, copyright lines and
licences of third-party material are in THIRD_PARTY_NOTICES.md.

Usage: tools/check_program_names.py [FILE ...]   (default: every tracked file)
"""

import re
import subprocess
import sys

ROOTS = ("src/", "include/", "python/src/")

# Programs and libraries, wherever they stand, also inside an identifier.
PROGRAMS = re.compile("|".join((
    "abinit", "ambertools", "antechamber", "castep", "cp2k", "espresso", "fdlibm", "fftw",
    "glibc", "gromacs", "kokkos", "lammps", "libcint", "libvdwxc", "libxc", "metalwalls",
    "molpro", "mopac", "multicharge", "nanobind", "nwchem", "openblas", "openmm", "plumed",
    "psi4", "pwscf", "pyscf", "pytorch", "q-chem", "quickstep", "s-dftd3", "scipy",
    "simple-dftd3", "spdlog", "tblite", "terachem", "turbomole", "wannier90", "xsimd",
    "xtensor",
)))
# Short names as a word of their own, and notices. DFTB+U is a method, GFN2-xTB too.
WORDS = re.compile(
    r"DFTB\+(?!U)|\bQE\b|\bqe_|\b(?:GAMESS|MKL|ORCA|SQM|VASP|mkl|postg|sqm)\b|(?<![-/\w])xtb\b"
    r"|\b(?i:copyright|SPDX|all rights reserved|licen[sc]ed (?:under|by))\b"
    r"|\b(?:Apache-2|[AL]?GPL|MPL[- ]2|BSD[- ][23])"
)

# Text without which the code would not compile, link or find its data.
ALLOWED = (
    # Include lines, and the namespaces, macros and symbols of linked libraries.
    r"^[ \t]*#[ \t]*include[ \t]*[<\"][^>\"\n]*[>\"]",
    r"\bnamespace nb = nanobind\b|\bnamespace nanobind\b|\bnanobind::\w+",
    r"\bxt::xtensor(?:_\w+)?\b|\bxsimd::|\bXSIMD_\w+",
    r"\bspdlog::|\bSPDLOG_\w+",
    r"\bKokkos::|\bKOKKOS_\w+",
    r"\bfftwf?_\w+|\bFFTWF?_\w+",
    r"\bopenblas_get_num_threads\b",
    r"\b__GLIBC_PREREQ\b",
)
# Names defined elsewhere, in the one file that needs them.
ALLOWED_IN = {
    # The distribution that the native build installs.
    "python/src/atomiverse/cli/build.py": r"\"nanobind(?:>=[\d.]+)?\"",
    # Parameter and metadata keys of a molpy force field.
    "python/src/atomiverse/forcefield.py": r"\blammps_(?:j?type_id)?",
}


def findings(path: str) -> list[str]:
    allowed = re.compile("|".join((*ALLOWED, *filter(None, [ALLOWED_IN.get(path)]))))
    out = [f"{path}: file name contains '{m[0]}'" for m in PROGRAMS.finditer(path.lower())]
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if PROGRAMS.search(line.lower()) or WORDS.search(line):
                rest = allowed.sub("", line)
                for m in (*PROGRAMS.finditer(rest.lower()), *WORDS.finditer(rest)):
                    out.append(f"{path}:{number}: '{m[0]}'")
    return out


def main() -> int:
    paths = sys.argv[1:] or subprocess.run(
        ["git", "ls-files", "--", *ROOTS], check=True, capture_output=True, text=True
    ).stdout.splitlines()
    found = [line for path in paths if path.startswith(ROOTS) for line in findings(path)]
    if found:
        print("\n".join(found))
        print("Name the method, equation or paper instead; record origin and notices in "
              "THIRD_PARTY_NOTICES.md.")
    return bool(found)


if __name__ == "__main__":
    sys.exit(main())
