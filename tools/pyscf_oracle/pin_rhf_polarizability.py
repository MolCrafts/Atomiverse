"""Record PySCF RHF dipoles in uniform electric fields (atomic units)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, scf


def field_records(mf, directions, step):
    """Yield independent RHF calculations in order +h, -h, +h/2, -h/2."""
    mol = mf.mol
    origin = np.average(mol.atom_coords(), axis=0, weights=mol.atom_charges())
    with mol.with_common_orig(origin):
        position = mol.intor("int1e_r", comp=3)
    core = mf.get_hcore()
    for direction in directions:
        unit = np.asarray(direction) / np.linalg.norm(direction)
        for h in (step, -step, step / 2, -step / 2):
            field = h * unit
            trial = scf.RHF(mol)
            trial.chkfile = None
            trial.conv_tol = mf.conv_tol
            trial.conv_tol_grad = mf.conv_tol_grad
            trial.max_cycle = mf.max_cycle
            trial.init_guess = mf.init_guess
            perturbed = core + np.einsum("i,ijk->jk", field, position)
            trial.get_hcore = lambda *_, matrix=perturbed: matrix
            energy = trial.kernel()
            dipole = trial.dip_moment(unit="AU", origin=origin, verbose=0)
            if not trial.converged or not np.isfinite([energy, *dipole]).all():
                raise RuntimeError(f"PySCF {pyscf.__version__} invalid RHF at {field}")
            yield {
                "pyscf": pyscf.__version__,
                "field": field.tolist(),
                "energy": energy,
                "converged": bool(trial.converged),
                "dipole": dipole.tolist(),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    deck = json.loads(args.input.read_text())
    for case in deck["cases"]:
        mol = gto.M(
            atom=case["atom"],
            unit="Angstrom",
            basis=case["basis"],
            cart=case["cart"],
            verbose=0,
        )
        case["nao"] = mol.nao_nr()
        case["max_l"] = max(mol.bas_angular(i) for i in range(mol.nbas))
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-14
        mf.conv_tol_grad = 1e-10
        mf.max_cycle = 200
        case["records"] = list(field_records(mf, deck["directions"], deck["step"]))
    args.output.write_text(json.dumps(deck, indent=2, allow_nan=False) + "\n")
