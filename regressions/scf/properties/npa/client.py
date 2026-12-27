"""Record molecular NPA via the public Python API, one JSON line per case."""

import json
import sys
from pathlib import Path

import molpy
import numpy as np

from atomiverse import scf

prefix = {"cpu": "", "cuda": "Cuda"}[sys.argv[1]]
basis = {"sto-3g": "STO-3G", "6-31g*": "6-31G*", "def2-svp": "def2-SVP"}
presets = {
    "water": "O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692",
    "oh": "O 0 0 0; H 0 0 .96966",
}
for case in json.loads(Path("tools/pyscf_oracle/inputs/npa.json").read_text()):
    geom = presets.get(case["geom"], case["geom"])
    symbols, *coords = zip(*(row.split() for row in geom.split(";")))
    numbers = np.array([{"O": 8, "H": 1}[s] for s in symbols], dtype=np.uint32)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(40.0)
    atoms = molpy.Block()
    for axis, values in zip("xyz", coords):
        atoms.insert(axis, np.array(values, dtype=float))
    atoms.insert("mass", np.where(numbers == 8, 15.999, 1.008))
    atoms.insert("atomic_number", numbers)
    frame["atoms"] = atoms
    method = getattr(scf, prefix + ("UHF" if case["spin"] else "RHF"))
    hf = method(
        basis[case["basis"]],
        *([5, 4] if case["spin"] else []),
        charge=case["charge"],
        tol=1e-12,
        max_iter=200,
    )
    if not prefix:
        hf.init_guess = "minao" if case["cart"] else "hcore"
        hf.conv_tol_grad = 1e-11
    hf.npa(frame)
    p, q, m = (frame["atoms"]["npa_" + key] for key in ("population", "charge", "spin"))
    print(
        json.dumps(
            dict(
                case=case["id"],
                atoms=symbols,
                converged=hf.converged(),
                energy_Ha=hf.energy(),
                iterations=hf.iterations(),
                alpha=((p + m) / 2).tolist(),
                beta=((p - m) / 2).tolist(),
                population=p.tolist(),
                charge=q.tolist(),
                spin=m.tolist(),
            )
        ),
        flush=True,
    )
