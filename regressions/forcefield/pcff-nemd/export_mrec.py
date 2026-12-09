"""Write system 27589 as the Atomiverse driver frame (mrec) for cuda_pair_27589.cpp.

Usage: python export_mrec.py initial.data out.mrec
"""
from pathlib import Path
import sys

import molpy as mp
from atomiverse.forcefield import _driver_frame

source = mp.io.read_lammps_data(Path(sys.argv[1]))
source.meta["units_style"] = "real"
out = _driver_frame(source, {})
for k in ("bonds", "angles", "dihedrals", "impropers"):
    out[k] = source[k]
mp.io.write_mrec(Path(sys.argv[2]), frame=out)
