"""Print independent Cartesian LSDA Hessian pins for the two SCF archives."""

import argparse
import json

import numpy as np
import pyscf
from pin_scf import _HA_TO_EV, _mol
from pyscf import dft
from pyscf.dft import gen_grid, radi
from pyscf.tools import finite_diff


def pin(case, step, mode):
    spin = {"o2": 2, "water": 0}[case]
    mol = _mol(case, "sto-3g", 0, spin, True)
    matched = mode == "matched"

    def solve(geometry):
        mf = (dft.UKS if spin else dft.RKS)(geometry)
        mf.xc = "LDA,VWN"
        mf.conv_tol = 1e-12
        if matched:
            mf.grids.level = 3
            mf.grids.prune = gen_grid.nwchem_prune
            mf.grids.radi_method = radi.treutler_ahlrichs
            mf.grids.radii_adjust = radi.treutler_atomic_radii_adjust
            mf.grids.becke_scheme = gen_grid.original_becke
            mf.small_rho_cutoff = 0
            mf.conv_tol_grad = 1e-8
            mf.max_cycle = 200
            mf.init_guess = "minao"
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"{case} SCF failed")
        return mf

    mf = solve(mol)
    gradient = mf.nuc_grad_method()
    size = 3 * mol.natm
    if matched:
        gradient.grid_response = True
        tensor = finite_diff.kernel(gradient, displacement=step)
        matrix = tensor.transpose(0, 2, 1, 3).reshape(size, size)
    else:
        # The archived deck starts an independent SCF for each sign.
        matrix = np.empty((size, size))
        for index in range(size):
            gradients = []
            for delta in (step, -step):
                coords = mol.atom_coords().copy()
                coords.flat[index] += delta
                displaced = mol.copy()
                displaced.set_geom_(coords, unit="Bohr")
                displaced.build(0, 0)
                gradients.append(solve(displaced).nuc_grad_method().kernel())
            matrix[index] = (gradients[0] - gradients[1]).ravel() / (2 * step)
        matrix = (matrix + matrix.T) / 2
    return {
        "case": case,
        "mode": mode,
        "pyscf": pyscf.__version__,
        "basis": mol.basis,
        "cartesian": mol.cart,
        "spin": spin,
        "geometry_angstrom": mol.atom,
        "xc": mf.xc,
        "grid_level": mf.grids.level,
        "small_rho_cutoff": mf.small_rho_cutoff,
        "grid_response": gradient.grid_response,
        "step_bohr": step,
        "conv_tol": mf.conv_tol,
        "conv_tol_grad": mf.conv_tol_grad,
        "max_cycle": mf.max_cycle,
        "converged": mf.converged,
        "iterations": mf.cycles,
        "energy_hartree": mf.e_tot,
        "hessian_ev_a2": (matrix * (_HA_TO_EV / 0.529177210903**2)).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="water,o2")
    parser.add_argument(
        "--mode", choices=["matched", "archived", "both"], default="both"
    )
    parser.add_argument("--step-bohr", type=float, default=1e-4)
    args = parser.parse_args()
    for case in args.cases.split(","):
        for mode in ("matched", "archived") if args.mode == "both" else (args.mode,):
            print(
                json.dumps(pin(case, args.step_bohr, mode), allow_nan=False), flush=True
            )
