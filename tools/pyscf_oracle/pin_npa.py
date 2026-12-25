"""Offline restored-NAO pins with two independent PySCF population routines."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyscf
from pin_scf import _mol
from pyscf import gto, scf
from pyscf.lo import nao, pipek


def pin(case, args):
    geom = case["geom"]
    if ";" in geom:
        mol = gto.M(
            atom=geom,
            unit="Angstrom",
            verbose=0,
            **{k: case[k] for k in ("basis", "cart", "charge", "spin")},
        )
    else:
        mol = _mol(geom, case["basis"], case["charge"], case["spin"], case["cart"])
    mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    mf.conv_tol = args.conv_tol
    mf.conv_tol_grad = args.conv_tol_grad
    mf.init_guess = "minao" if mol.cart else "1e"
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(case["id"])
    s = mf.get_ovlp()
    c = nao.nao(mol, mf, s=s, restore=args.restore)
    identity = np.eye(mol.nao)
    orth = np.linalg.norm(c.T @ s @ c - identity)
    np.testing.assert_allclose(orth, 0, atol=1e-10)
    coeff, occ = mf.mo_coeff, mf.mo_occ
    if not mol.spin:
        coeff, occ = [coeff] * 2, [occ / 2] * 2
    proj = s @ c, mol.offset_nr_by_atom()
    a, b = [
        pipek.atomic_pops(mol, f, method="lowdin", proj_data=proj, mode="pop") @ w
        for f, w in zip(coeff, occ)
    ]
    dm = scf.uhf.make_rdm1([c.T @ s @ f for f in coeff], occ)
    _, q = scf.uhf.mulliken_pop(mol, dm, s=identity, verbose=0)
    _, spin = scf.uhf.mulliken_spin_pop(mol, dm, s=identity, verbose=0)
    residual = [sum(a + b) - mol.nelectron, sum(q) - mol.charge, sum(spin) - mol.spin]
    np.testing.assert_allclose(
        [q, spin], [mol.atom_charges() - a - b, a - b], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(residual, 0, atol=1e-10)
    return {
        "pyscf": pyscf.__version__,
        "case": case["id"],
        "method": type(mf).__name__,
        "guess": mf.init_guess,
        "tol": mf.conv_tol,
        "grad": mf.conv_tol_grad,
        "restored": args.restore,
        "converged": bool(mf.converged),
        "energy_Ha": mf.e_tot,
        "atoms": [mol.atom_symbol(i) for i in range(mol.natm)],
        "alpha": a.tolist(),
        "beta": b.tolist(),
        "population": (a + b).tolist(),
        "charge": q.tolist(),
        "spin": spin.tolist(),
        "residual": residual,
        "orth": orth,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--conv-tol", type=float, required=True)
    parser.add_argument("--conv-tol-grad", type=float, required=True)
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--jsonl", action="store_true")
    args = parser.parse_args()
    records = [pin(case, args) for case in json.loads(args.input.read_text())]
    for record in records:
        print(json.dumps(record, indent=None if args.jsonl else 2, allow_nan=False))
