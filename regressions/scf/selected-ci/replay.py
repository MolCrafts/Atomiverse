"""Replay public Python SelectedCI with the orbital diagnostics from check.cpp."""

import argparse
import json
import sys
from pathlib import Path

import molpy
import numpy as np
from atomiverse import scf
from compare import compare

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
cuda = parser.parse_args().backend == "cuda"
reference = scf.CudaRHF if cuda else scf.RHF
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
    basis, tol = deck["basis"].upper(), orbitals[name]["rhf_tol"]
    rhf = reference(basis, tol=tol)
    result = scf.SelectedCI(rhf, select_cutoff=pair[0], ci_coeff_cutoff=pair[1]).run(
        frame
    )
    if not result.converged or not rhf.converged():
        raise ValueError("Unconverged reference or CI")
    np.testing.assert_allclose(
        result.e_tot, rhf.energy() + result.e_corr, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        frame.meta["energy"], result.e_tot * 27.211386245988, atol=1e-11, rtol=0
    )
    compare(line, ref, orbitals[name], result)
    if cuda:
        cpu = scf.SelectedCI(
            scf.RHF(basis, tol=tol), select_cutoff=pair[0], ci_coeff_cutoff=pair[1]
        ).run(frame)
        np.testing.assert_allclose(result.e_tot, cpu.e_tot, rtol=1e-9, atol=0)
        print("parity", name, pair, result.e_tot, cpu.e_tot)
    if name == "H8" and pair == [0.008, 0.0001]:
        swapped = scf.SelectedCI(
            rhf, select_cutoff=pair[1], ci_coeff_cutoff=pair[0]
        ).run(frame)
        with np.testing.assert_raises(AssertionError):
            compare(line, ref, orbitals[name], swapped)
    if name == "H2" and result.coefficients.size == 1:
        # SCI, six diagnostics, one alpha mask and one beta mask precede the amplitude.
        corrupted = line.split()
        corrupted[7] = "0"
        with np.testing.assert_raises(AssertionError):
            compare(" ".join(corrupted), ref, orbitals[name], result)
        corrupted = line.split()
        corrupted[9] = "0"
        with np.testing.assert_raises_regex(ValueError, "CI coefficient overlap"):
            compare(" ".join(corrupted), ref, orbitals[name], result)
