"""Print integer-filled tblite GFN2 energy and gradient pins from XYZ decks."""

import json
import sys
from pathlib import Path

from pin_gfn2_tblite import SETTINGS, pin

if __name__ == "__main__":
    SETTINGS.update(accuracy=0.001, temperature=1e-6, annealing=0.0)
    for case in map(Path, sys.argv[1:]):
        count, _, *rows = (case / "mol.xyz").read_text().splitlines()
        if len(rows) != int(count):
            raise ValueError(f"{case}: XYZ atom count mismatch")
        symbols, x, y, z = zip(*(row.split() for row in rows), strict=True)
        xyz = [list(map(float, r)) for r in zip(x, y, z, strict=True)]
        print(json.dumps(pin(case.name, symbols, xyz), allow_nan=False), flush=True)
