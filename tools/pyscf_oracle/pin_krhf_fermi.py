"""Print converged PySCF periodic restricted Fermi pins as JSON lines."""

import argparse
import json

import numpy as np
import pyscf
from pin_scf import _h2_cell, _kmesh_arg
from pyscf.pbc import gto, scf
from pyscf.scf.smearing import _fermi_smearing_occ, _smearing_optimize


def pin(cell, mesh, sigma, args, max_cycle=50):
    kpts = cell.make_kpts(mesh, wrap_around=False)
    nk = len(kpts)
    mf = scf.KRHF(cell, kpts, exxdiv="ewald")
    mf.init_guess = "1e"
    mf.diis = False
    mf.max_cycle = max_cycle
    mf.conv_tol = args.conv_tol
    mf.conv_tol_grad = args.conv_tol_grad
    if sigma:
        scf.addons.smearing_(mf, sigma, method="fermi", mu0=None)
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"Unconverged KRHF {mesh=} {sigma=}")
    occ = np.asarray(mf.mo_occ)
    mu = None
    if sigma:
        mu, f = _smearing_optimize(
            _fermi_smearing_occ,
            np.hstack(mf.mo_energy),
            cell.tot_electrons(nk) // 2,
            sigma,
        )
        np.testing.assert_allclose(2 * f, occ.ravel(), atol=1e-12, rtol=0)
    print(
        json.dumps(
            {
                "pyscf": pyscf.__version__,
                "method": "KRHF",
                "df": type(mf.with_df).__name__,
                "atom": cell.atom,
                "lattice_bohr": cell.a.tolist(),
                "basis": cell.basis,
                "charge": cell.charge,
                "spin": cell.spin,
                "precision": cell.precision,
                "mesh": cell.mesh.tolist(),
                "rcut_bohr": cell.rcut,
                "exxdiv": mf.exxdiv,
                "kmesh": mesh,
                "kpts": kpts.tolist(),
                "guess": mf.init_guess,
                "diis": mf.diis,
                "max_cycle": mf.max_cycle,
                "conv_tol": mf.conv_tol,
                "conv_tol_grad": mf.conv_tol_grad,
                "converged": bool(mf.converged),
                "sigma_ha": sigma,
                "mu_ha": mu,
                "eigenvalues_ha": np.asarray(mf.mo_energy).tolist(),
                "occupations": occ.tolist(),
                "weighted": (occ / nk).tolist(),
                "electrons": occ.sum() / nk,
                "entropy": mf.entropy if sigma else 0,
                "e_tot": mf.e_tot,
                "e_free": mf.e_free if sigma else mf.e_tot,
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kmesh", nargs="+", required=True)
    parser.add_argument("--sigma-ha", nargs="+", type=float, required=True)
    parser.add_argument("--conv-tol", type=float, default=1e-12)
    parser.add_argument("--conv-tol-grad", type=float, default=1e-8)
    args = parser.parse_args()
    for text in args.kmesh:
        for width in args.sigma_ha:
            pin(_h2_cell(0), _kmesh_arg(text, []), width, args)

    chain = gto.M(
        atom="H 0 0 0; H 0 0 2; H 0 0 4; H 0 0 6",
        a=np.diag([4.0, 4.0, 8.0]),
        unit="Bohr",
        basis="sto-3g",
        precision=1e-8,
        mesh=np.array([31, 31, 61]),
        verbose=0,
    )
    pin(chain, [1, 1, 2], 0.10, args, max_cycle=120)
