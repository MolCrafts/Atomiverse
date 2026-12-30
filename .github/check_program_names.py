#!/usr/bin/env python3
"""No program names and no notices in src/, include/ and python/src/.

The source names the method, equation or paper. Code that reads or writes
another program's files may name that format: see FORMAT_*.

Usage: .github/check_program_names.py [FILE ...]   (default: every tracked file)
"""

import re
import subprocess
import sys
from collections.abc import Iterable

ROOTS = ("src/", "include/", "python/src/")

# Programs and libraries, wherever they stand, also inside an identifier.
PROGRAMS = re.compile(
    "|".join(
        (
            "abinit",
            "ambertools",
            "antechamber",
            "castep",
            "cp2k",
            "espresso",
            "fdlibm",
            "fftw",
            "glibc",
            "gromacs",
            "kokkos",
            "lammps",
            "libcint",
            "libvdwxc",
            "libxc",
            "metalwalls",
            "molpro",
            "mopac",
            "multicharge",
            "nanobind",
            "nwchem",
            "openblas",
            "openmm",
            "plumed",
            "psi4",
            "pwscf",
            "pyscf",
            "pytorch",
            "q-chem",
            "quickstep",
            "s-dftd3",
            "scipy",
            "simple-dftd3",
            "spdlog",
            "tblite",
            "terachem",
            "turbomole",
            "wannier90",
            "xsimd",
            "xtensor",
        )
    )
)
# Short names as a word of their own, and notices. DFTB+U is a method, GFN2-xTB too.
WORDS = re.compile(
    r"DFTB\+(?!U)|\bQE\b|\bqe_|\b(?:GAMESS|MKL|ORCA|SQM|VASP|mkl|postg|sqm)\b|(?<![-/\w])xtb\b"
    r"|\b(?i:copyright|SPDX|all rights reserved|licen[sc]ed (?:under|by))\b"
    r"|\b(?i:(?:ported|transplanted|adapted) from)\b"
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
# File formats. A reader or writer may name the program its format belongs to, and
# only that program; notices stay forbidden there.
FORMAT_FILES = {
    r"(?:src|include/atomiverse)/cpu/potentials/agni\.(?:h|cpp)": r"(?i:lammps)",
    r"(?:src|include/atomiverse)/cpu/io/lammps_\w+\.(?:h|cpp)": r"(?i:lammps)",
}
# Everywhere else: calls to these readers, and "a LAMMPS data file" in plain words.
FORMAT_NAMES = (
    r"\bload_lammps_(?:coeffs|data)\b|\bLammpsCoeffs\b",
    r"\bcpu/io/lammps_(?:coeffs|data|real)\.(?:h|cpp)\b",
    r"\bLAMMPS agni files?\b",
    r"\bLAMMPS (?:coefficient|data|tersoff) files?\b",
)
# Names defined elsewhere, in the one file that needs them.
ALLOWED_IN = {
    # The distribution that the native build installs.
    "python/src/atomiverse/cli/build.py": r"\"nanobind(?:>=[\d.]+)?\"",
    # Parameter and metadata keys of a molpy force field.
    "python/src/atomiverse/forcefield.py": r"\blammps_(?:j?type_id)?",
}


# Path, line, and whether the check must report it. Run at every start, so that a wider
# exception cannot switch the check off unnoticed.
PROBES = (
    ("src/cpu/io/lammps_data.cpp", "// Reads a LAMMPS data file.", False),
    ("src/cpu/io/lammps_data.cpp", "// Ported from LAMMPS.", True),
    ("src/cpu/io/lammps_data.cpp", "// Copyright (2003) Somebody", True),
    ("src/cpu/io/lammps_data.cpp", "// The same as in PySCF.", True),
    ("src/cpu/io/extxyz.cpp", "// LAMMPS order", True),
    ("src/cpu/dynamics/md.cpp", 'auto f = load_lammps_data(path, "real");', False),
    ("src/cpu/dynamics/md.cpp", "// a LAMMPS data file has no elements", False),
    ("src/cpu/dynamics/md.cpp", "// Step order of LAMMPS.", True),
    ("src/cpu/dynamics/md.cpp", "int lammps_order;", True),
    ("src/cpu/dynamics/lammps_data.cpp", "", True),
)


def findings(path: str, lines: Iterable[str]) -> list[str]:
    formats = [name for files, name in FORMAT_FILES.items() if re.fullmatch(files, path)]
    extra = [*formats, *filter(None, [ALLOWED_IN.get(path)])]
    allowed = re.compile("|".join((*ALLOWED, *FORMAT_NAMES, *extra)))
    shown = path if not formats else re.sub("|".join(formats), "", path)
    out = [f"{path}: file name contains '{m[0]}'" for m in PROGRAMS.finditer(shown.lower())]
    for number, line in enumerate(lines, 1):
        if PROGRAMS.search(line.lower()) or WORDS.search(line):
            rest = allowed.sub("", line)
            found = (*PROGRAMS.finditer(rest.lower()), *WORDS.finditer(rest))
            out.extend(f"{path}:{number}: '{m[0]}'" for m in found)
    return out


def check(path: str) -> list[str]:
    with open(path, encoding="utf-8") as stream:
        return findings(path, stream)


def main() -> int:
    for path, line, reported in PROBES:
        if bool(findings(path, [line])) != reported:
            print(f"This check is broken: {path}: {line!r} must{'' if reported else ' not'} be reported.")
            return 1
    paths = (
        sys.argv[1:]
        or subprocess.run(
            ["git", "ls-files", "--", *ROOTS], check=True, capture_output=True, text=True
        ).stdout.splitlines()
    )
    found = [line for path in paths if path.startswith(ROOTS) for line in check(path)]
    if found:
        print("\n".join(found))
        print("Name the method, equation or paper instead.")
    return bool(found)


if __name__ == "__main__":
    sys.exit(main())
