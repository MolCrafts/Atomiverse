"""Write the compiled class2 bonded rows of a PCFF+ data file as text for cuda_bonded_27589.cpp.

Usage: python export_class2_rows.py initial.data rows.txt
"""
from pathlib import Path
import sys

import molpy
from atomiverse import AngleClass2, BondClass2, DihedralClass2, ImproperClass2, forcefield

FIELDS = {
    BondClass2: ["r0", "k2", "k3", "k4"],
    AngleClass2: ["theta0", "k2", "k3", "k4", "bb_m", "bb_r1", "bb_r2",
                  "ba_n1", "ba_n2", "ba_r1", "ba_r2"],
    DihedralClass2: ["k", "phase", "mbt_a", "mbt_r2", "ebt_b", "ebt_c", "ebt_r1", "ebt_r3",
                     "at_d", "at_e", "at_theta1", "at_theta2", "aat_m", "aat_theta1",
                     "aat_theta2", "bb13_n", "bb13_r1", "bb13_r3"],
    ImproperClass2: ["k", "chi0", "aa_k1", "aa_k2", "aa_k3", "aa_theta1", "aa_theta2",
                     "aa_theta3"],
}

data, out = Path(sys.argv[1]), Path(sys.argv[2])
frame = molpy.io.read_lammps_data(data)
frame.meta["units_style"] = "real"
ff = molpy.io.lammps.LammpsForcefieldReader().read_data_coeffs(
    frame, units="real", cutoff=9.5, special_lj=(0, 0, 1), special_coul=(0, 0, 1), tail=True)
system = forcefield.compile(ff, frame, units="real", kspace_accuracy=1e-4, kspace_order=5,
                            kspace_alpha=0.27389933, kspace_mesh=(20, 20, 20))
with out.open("w") as f:
    for term in system.evaluators:
        fields = FIELDS.get(type(term))
        if fields is None:
            continue
        for row in term.rows:
            values = []
            for key in fields:
                value = getattr(row, key)
                values += list(value) if hasattr(value, "__len__") else [value]
            f.write(f"{type(term).__name__} {row.type_id} "
                    + " ".join(repr(float(v)) for v in values) + "\n")
