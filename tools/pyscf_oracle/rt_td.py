"""Print molecular RHF and singlet TDHF observables in atomic units."""

import argparse
import json
from pathlib import Path

import pyscf
from pyscf import gto, lib, scf, tdscf

GEOMETRIES = {
    "h2-1.4-bohr": "H 0 0 -0.7; H 0 0 0.7",
    "h2-1.8-bohr": "H 0 0 -0.9; H 0 0 0.9",
    "water-sto3g": "O 0 0 0; H 0 1.43 -1.1; H 0 -1.43 -1.1",
}


def record(case, args):
    inputs = {
        "atom": GEOMETRIES[case],
        "basis": "sto-3g",
        "unit": "Bohr",
        "cart": True,
        "symmetry": False,
    }
    with lib.temporary_env(gto.mole, NORMALIZE_GTO=False):
        mol = gto.M(**inputs, verbose=0)
    hf = scf.RHF(mol)
    hf.conv_tol = args.scf_tol
    hf.conv_tol_grad = args.grad_tol
    hf.level_shift = 0
    hf.kernel()
    if not hf.converged:
        raise RuntimeError(f"{case}: RHF did not converge")
    td = tdscf.TDHF(hf)
    td.conv_tol = args.td_tol
    td.nstates = mol.nelectron // 2 * (mol.nao - mol.nelectron // 2)
    td.kernel()
    if len(td.e) != td.nstates or not all(td.converged) or not all(td.e > 0):
        raise RuntimeError(f"{case}: incomplete singlet spectrum")
    moments = td.transition_dipole()
    if sum(abs(moments[:, 2]) > 0.1) < (2 if case == "water-sto3g" else 1):
        raise RuntimeError(f"{case}: insufficient bright poles")
    return {
        "program": "PySCF",
        "version": pyscf.__version__,
        "case": case,
        "inputs": inputs,
        "normalize_contractions": False,
        "scf_tol": hf.conv_tol,
        "grad_tol": hf.conv_tol_grad,
        "td_tol": td.conv_tol,
        "S": hf.get_ovlp(),
        "C": hf.mo_coeff,
        "epsilon": hf.mo_energy,
        "position": mol.intor("int1e_r"),
        "dipole": hf.dip_moment(unit="AU", verbose=0),
        "omega": td.e,
        "moments": moments,
        "strengths": td.oscillator_strength(gauge="length"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--scf-tol", type=float, required=True)
    parser.add_argument("--grad-tol", type=float, required=True)
    parser.add_argument("--td-tol", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lines = [
        json.dumps(record(case, args), default=lambda x: x.tolist(), allow_nan=False)
        for case in args.cases.split(",")
    ]
    args.output.write_text("\n".join(lines) + "\n")
    print(*lines, sep="\n")
