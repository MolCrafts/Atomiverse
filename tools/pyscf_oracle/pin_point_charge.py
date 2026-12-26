"""Pin molecular RHF energies and analytic QM and MM gradients, excluding MM-MM."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, qmmm, scf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    deck = json.loads(parser.parse_args().input.read_text())
    scale = deck["angstrom_in_bohr"]
    atoms = [(z, np.array(xyz) * scale) for z, *xyz in deck["nuclei_angstrom"]]
    settings = {"unit": "Bohr", "basis": "sto-3g", "cart": True, "charge": 0, "spin": 0}
    mol = gto.M(atom=atoms, verbose=0, **settings)
    # grad_hcore_mm creates spherical auxiliary sites. The s/p AO order and
    # normalization are identical in both conventions for this basis.
    if any(mol.bas_angular(i) > 1 for i in range(mol.nbas)):
        raise ValueError("MM gradient requires an s/p-only deck")
    derivative_mol = mol.copy()
    derivative_mol.cart = False
    for name, sites in deck["sites_angstrom_e"].items():
        mf = scf.RHF(mol)
        if sites:
            data = np.asarray(sites, dtype=float)
            mf = qmmm.mm_charge(mf, data[:, :3] * scale, data[:, 3], unit="Bohr")
        mf.conv_tol = 1e-12
        mf.conv_tol_grad = 1e-6
        mf.max_cycle = 200
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"{name}: RHF failed to converge")
        grad = mf.nuc_grad_method()
        qm = grad.kernel()
        mm = np.empty((0, 3))
        if sites:
            mm = (
                grad.grad_hcore_mm(mf.make_rdm1(), mol=derivative_mol)
                + grad.grad_nuc_mm()
            )
        forces = -np.vstack((qm, mm))
        record = {
            "case": name,
            "pyscf": pyscf.__version__,
            "molecule": settings,
            "mm_derivative_cart": False,
            "angstrom_in_bohr": scale,
            "nuclei_angstrom": deck["nuclei_angstrom"],
            "sites_angstrom_e": sites,
            "conv_tol": mf.conv_tol,
            "conv_tol_grad": mf.conv_tol_grad,
            "max_cycle": mf.max_cycle,
            "converged": mf.converged,
            "energy_ha": mf.e_tot,
            "qm_gradient_ha_bohr": qm.tolist(),
            "mm_gradient_ha_bohr": mm.tolist(),
            "forces_ha_bohr": forces.tolist(),
            "total_force_ha_bohr": forces.sum(axis=0).tolist(),
        }
        print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
