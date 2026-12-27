"""Pin Cartesian RHF force constants and projected modes with PySCF."""

import argparse
import json
from pathlib import Path

import pyscf
from pyscf import gto, hessian, scf
from pyscf.hessian import thermo


def pin(case):
    atoms = list(zip(case["atomic_numbers"], case["positions_angstrom"], strict=True))
    mol = gto.M(atom=atoms, basis="6-31G*", unit="Angstrom", cart=True, charge=0, spin=0, verbose=0)
    mf = scf.RHF(mol)
    mf.chkfile = None
    mf.init_guess = "1e"
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.conv_tol_cpscf = 1e-12
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"RHF did not converge for {case['id']}")
    response = hessian.RHF(mf)
    response.max_cycle = 50
    response.level_shift = 0
    raw = response.kernel()
    modes = thermo.harmonic_analysis(mol, raw, imaginary_freq=False)
    return dict(
        **case, pyscf=pyscf.__version__, basis=mol.basis, cart=mol.cart, charge=mol.charge,
        spin=mol.spin, init_guess=mf.init_guess, conv_tol=mf.conv_tol,
        conv_tol_grad=mf.conv_tol_grad, conv_tol_cpscf=mf.conv_tol_cpscf,
        cphf_max_cycle=response.max_cycle, cphf_level_shift=response.level_shift,
        converged=mf.converged, iterations=mf.cycles, energy_hartree=mf.e_tot,
        hessian=raw.transpose(0, 2, 1, 3).reshape(3 * mol.natm, -1).tolist(),
        masses_amu=mol.atom_mass_list(isotope_avg=True).tolist(),
        frequencies_cm_inv=modes["freq_wavenumber"].tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    for system in json.loads(parser.parse_args().input.read_text()):
        print(json.dumps(pin(system), allow_nan=False), flush=True)
