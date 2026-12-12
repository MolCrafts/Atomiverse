"""Print LAMMPS coefficient overrides for a 27589 bonded single point."""

import sys
from pathlib import Path


def overrides(data, case):
    if case == "bond":
        return ["angle_style zero", "angle_coeff *"]
    enabled = {
        "angle": {"quartic", "bb", "ba"},
        "quartic": {"quartic"},
        "bb": {"bb"},
        "ba": {"ba"},
        "quartic_bb": {"quartic", "bb"},
        "quartic_ba": {"quartic", "ba"},
    }[case]
    lines = ["bond_style zero", "bond_coeff *"]
    if "quartic" not in enabled:
        # BA still depends on the original theta0 with K2=K3=K4=0.
        section = data.split("Angle Coeffs # class2\n", 1)[1].split(
            "BondBond Coeffs", 1
        )[0]
        for row in section.splitlines():
            if row.strip():
                type_id, theta0, *_ = row.split()
                lines.append(f"angle_coeff {type_id} {theta0} 0 0 0")
    if "bb" not in enabled:
        lines.append("angle_coeff * bb 0 1 1")
    if "ba" not in enabled:
        lines.append("angle_coeff * ba 0 0 1 1")
    return lines


if __name__ == "__main__":
    print("\n".join(overrides(Path(sys.argv[1]).read_text(), sys.argv[2])))
