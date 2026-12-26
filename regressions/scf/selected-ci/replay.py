"""Replay public Python SelectedCI with the orbital diagnostics from check.cpp."""

import json
import sys
from pathlib import Path

import molpy
import numpy as np
from atomiverse.scf import RHF, SelectedCI
from compare import compare

here = Path(__file__).resolve().parent
deck = json.loads(
    (here.parents[2] / "tools/pyscf_oracle/inputs/selected_ci.json").read_text()
)
records = [json.loads(line) for line in (here / "pyscf.jsonl").read_text().splitlines()]
orbitals = {r["case"]: r for r in records if "mo" in r}
native = (line for line in sys.stdin if line.startswith("SCI "))
cases = (
    (name, xyz, pair)
    for name, xyz in deck["hydrogen"].items()
    for pair in deck["cutoffs"]
)
for (name, xyz, pair), line, ref in zip(
    cases, native, (r for r in records if "total" in r), strict=True
):
    if name != ref["case"] or pair != [ref["select"], ref["prune"]]:
        raise ValueError("Pin order differs from the deck")
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for key, column in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("mass", np.full(len(xyz), 1.008))
    atoms.insert("atomic_number", np.ones(len(xyz), dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)
    rhf = RHF(deck["basis"].upper(), tol=orbitals[name]["rhf_tol"])
    result = SelectedCI(rhf, select_cutoff=pair[0], ci_coeff_cutoff=pair[1]).run(frame)
    if not result.converged or not rhf.converged():
        raise ValueError("Unconverged reference or CI")
    np.testing.assert_allclose(
        result.e_tot, rhf.energy() + result.e_corr, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        frame.meta["energy"], result.e_tot * 27.211386245988, atol=1e-11, rtol=0
    )
    compare(line, ref, orbitals[name], result)
    if name == "H2" and result.coefficients.size == 1:
        # SCI, six diagnostics, one alpha mask and one beta mask precede the amplitude.
        corrupted = line.split()
        corrupted[9] = "0"
        with np.testing.assert_raises_regex(ValueError, "CI coefficient overlap"):
            compare(" ".join(corrupted), ref, orbitals[name], result)
