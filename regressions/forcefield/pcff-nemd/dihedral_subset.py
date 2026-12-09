"""Print independent LAMMPS dihedral_coeff overrides for each isolated term."""

import sys

ZERO = {
    "primary": "0 0 0 0 0 0",
    "mbt": "mbt 0 0 0 1",
    "ebt": "ebt 0 0 0 0 0 0 1 1",
    "at": "at 0 0 0 0 0 0 100 100",
    "aat": "aat 0 100 100",
    "bb13": "bb13 0 1 1",
}

if __name__ == "__main__":
    case = sys.argv[1]
    if case not in {"full", *ZERO}:
        raise ValueError(f"unknown dihedral case {case!r}")
    if case != "full":
        for name, coeffs in ZERO.items():
            if name != case:
                print(f"dihedral_coeff * {coeffs}")
