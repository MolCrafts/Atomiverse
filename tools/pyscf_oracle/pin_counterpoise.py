"""Five independent Cartesian PySCF RHF calculations, coordinates in angstrom."""

import argparse
import json

import numpy as np
import pyscf
from pyscf import gto, scf

DIMER = [
    [-1.551007, -0.114520, 0],
    [-1.934259, 0.762503, 0],
    [-0.599677, 0.040712, 0],
    [1.350625, 0.111469, 0],
    [1.680398, -0.373741, -0.758561],
    [1.680398, -0.373741, 0.758561],
]


def calculate(xyz, tol=1e-12, grad_tol=1e-8, max_cycle=200, defaults=False):
    """Split an even number of OHH waters in half, retaining center order."""

    def converged(env):
        # RHF uses total density. Any complete S-orthonormal MO rotation
        # preserves the Frobenius norm used by DIISMixer::error_into.
        residual = scf.diis.get_err_vec_orth(
            env["s1e"], env["dm"], env["fock"], env["mo_coeff"]
        )
        return bool(
            abs(env["e_tot"] - env["last_hf_e"]) < tol
            and np.linalg.norm(residual) < grad_tol
        )

    half = len(xyz) // 2
    labels = list("OHH" * (len(xyz) // 3))
    ghosts = ["ghost:" + symbol for symbol in labels[:half]]
    legs = {}
    energies = {}
    for name, symbols, coords in [
        ("e_dimer", labels, xyz),
        ("e_a", labels[:half], xyz[:half]),
        ("e_b", labels[half:], xyz[half:]),
        ("e_a_ghost", labels[:half] + ghosts, xyz),
        ("e_b_ghost", ghosts + labels[half:], xyz),
    ]:
        mol = gto.M(
            atom=list(zip(symbols, coords, strict=True)),
            basis="6-31g*",
            cart=True,
            unit="Angstrom",
            verbose=0,
            max_memory=4000,
        )
        mf = scf.RHF(mol)
        if not defaults:
            mf.init_guess = "1e"
            mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = tol, grad_tol, max_cycle
            mf.diis_space, mf.diis_start_cycle = 8, 1
            mf.check_convergence, mf.conv_check = converged, False
        energies[name] = float(mf.kernel())
        if not mf.converged:
            raise RuntimeError(f"{name} did not converge")
        legs[name] = dict(
            labels=symbols,
            nao=mol.nao,
            electrons=mol.nelectron,
            iterations=mf.cycles,
            converged=True,
        )
    ab, a, b, ag, bg = energies.values()
    energies.update(
        e_int_raw=ab - a - b, e_int_cp=ab - ag - bg, bsse=(ag - a) + (bg - b)
    )
    return dict(
        pyscf=pyscf.__version__,
        geometry_angstrom=xyz,
        legs=legs,
        hartree=energies,
        settings=dict(
            basis=mol.basis,
            cart=mol.cart,
            charge=mol.charge,
            spin=mol.spin,
            max_memory_mb=mol.max_memory,
            guess=mf.init_guess,
            tol=mf.conv_tol,
            grad_tol=mf.conv_tol_grad,
            max_cycle=mf.max_cycle,
            damping=mf.damp,
            level_shift=mf.level_shift,
            diis_space=mf.diis_space,
            diis_start_cycle=mf.diis_start_cycle,
            conv_check=mf.conv_check,
            density_change=None,
            residual="default" if defaults else "orthogonal commutator",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", choices=["water-dimer-631gs"], default="water-dimer-631gs"
    )
    parser.add_argument("--tol", type=float, default=1e-12)
    parser.add_argument("--grad-tol", type=float, default=1e-8)
    parser.add_argument("--max-cycle", type=int, default=200)
    parser.add_argument("--defaults", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            calculate(DIMER, args.tol, args.grad_tol, args.max_cycle, args.defaults),
            allow_nan=False,
        )
    )
