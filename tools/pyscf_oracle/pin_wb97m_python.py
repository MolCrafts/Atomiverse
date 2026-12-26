"""Regenerate dispersion-free molecular WB97M energies and forces as JSON Lines."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import dft, gto


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", default="water,water-cation")
    parser.add_argument("--basis", default="def2-tzvppd", choices=["def2-tzvppd"])
    parser.add_argument("--xc", default="wb97m-v", choices=["wb97m-v"])
    parser.add_argument("--nlc", type=int, default=0, choices=[0])
    parser.add_argument("--grid-level", type=int, default=3, choices=[3])
    parser.add_argument("--grid-response", action="store_true", required=True)
    args = parser.parse_args()
    if pyscf.__version__ != "2.15.1":
        parser.error("These pins require PySCF 2.15.1")
    pins = Path(__file__).with_name("pins")
    geometry = json.loads((pins / "gaussian_complete_water.json").read_text())[
        "geometry"
    ]
    for name in args.systems.split(","):
        charge = {"water": 0, "water-cation": 1}[name]
        mol = gto.M(
            atom=geometry,
            unit="Bohr",
            basis=args.basis,
            cart=False,
            charge=charge,
            spin=charge,
            verbose=0,
        )
        mf = (dft.UKS if charge else dft.RKS)(mol)
        mf.xc, mf.nlc, mf.disp = args.xc, args.nlc, None
        coeff = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
        np.testing.assert_allclose(coeff, [0.3, 1.0, 0.15], atol=1e-14, rtol=0)
        assert not mf.do_nlc()
        mf.init_guess = "minao"
        mf.small_rho_cutoff = 0
        mf.grids.level, mf.grids.alignment = args.grid_level, 1
        mf.grids.build(sort_grids=False)
        runs = []
        density = None
        for mf.conv_tol, mf.conv_tol_grad, mf.max_cycle in [
            (1e-11, 1e-7, 100),
            (1e-12, 1e-8, 150),
        ]:
            mf.kernel(dm0=density)
            assert mf.converged
            density = mf.make_rdm1()
            runs.append(
                dict(
                    energy_ha=mf.e_tot,
                    iterations=mf.cycles,
                    conv_tol=mf.conv_tol,
                    conv_tol_grad=mf.conv_tol_grad,
                    max_cycle=mf.max_cycle,
                )
            )
        grad = mf.nuc_grad_method()
        grad.grid_response = args.grid_response
        gradient = grad.kernel()
        prefix = "uks" if charge else "rks"
        lines = (pins / "wb97m_gradient.h").read_text().splitlines()
        line = next(s for s in lines if f" {prefix}_gradient[]" in s)
        original = np.fromstring(line.split("{")[1].split("}")[0], sep=",")
        np.testing.assert_allclose(gradient.ravel(), original, atol=3e-6, rtol=0)
        print(
            json.dumps(
                dict(
                    pyscf=pyscf.__version__,
                    libxc=dft.libxc.__version__,
                    system=name,
                    geometry_bohr=geometry,
                    charge=charge,
                    spin=mol.spin,
                    nao=mol.nao,
                    basis=args.basis,
                    cart=mol.cart,
                    xc=mf.xc,
                    do_nlc=mf.do_nlc(),
                    disp=mf.disp,
                    omega_alpha_hybrid=coeff,
                    grid_level=mf.grids.level,
                    alignment=mf.grids.alignment,
                    sort_grids=False,
                    small_rho_cutoff=mf.small_rho_cutoff,
                    grid_points=len(mf.grids.weights),
                    grid_response=grad.grid_response,
                    runs=runs,
                    forces_ha_bohr=(-gradient).tolist(),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
