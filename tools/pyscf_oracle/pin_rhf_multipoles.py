"""Print RHF moments about the nuclear charge centre and a fixed ion origin."""

import json

import numpy as np
import pyscf
from pyscf import gto, scf


def main():
    water = np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]])
    rotation = np.array([[1, 8, 4], [8, 1, -4], [-4, 4, -7]]) / 9
    ion = np.array(
        [[0, 0, 0], [0.91, 0.14, 0.34], [-0.53, 0.77, 0.31], [-0.39, -0.86, 0.27]]
    )
    shift = np.array([1.2, -0.7, 0.5])
    for name, xyz, charge in (
        ("water", water, 0),
        ("rotated_water", water @ rotation.T + shift, 0),
        ("hydronium", ion, 1),
        ("translated_hydronium", ion + shift, 1),
    ):
        atoms = list(zip("OHHH" if charge else "OHH", xyz.tolist(), strict=True))
        mol = gto.M(
            atom=atoms,
            unit="Angstrom",
            basis="6-31g*",
            cart=True,
            spin=0,
            charge=charge,
            verbose=0,
        )
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-12
        mf.conv_tol_grad = 1e-6
        mf.max_cycle = 200
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"{name} did not converge")
        dm = mf.make_rdm1()
        z = mol.atom_charges()
        origins = {"nuclear": z @ mol.atom_coords() / z.sum()}
        if charge:
            origins["fixed"] = np.array([0.4, -0.3, 0.2])
        for convention, origin in origins.items():
            args = dict(unit="AU", origin=origin, verbose=0)
            print(
                json.dumps(
                    {
                        "program": "PySCF",
                        "version": pyscf.__version__,
                        "case": name,
                        "atoms_angstrom": atoms,
                        "charge": charge,
                        "spin": mol.spin,
                        "basis": mol.basis,
                        "cart": mol.cart,
                        "conv_tol": mf.conv_tol,
                        "conv_tol_grad": mf.conv_tol_grad,
                        "max_cycle": mf.max_cycle,
                        "cycles": mf.cycles,
                        "energy_ha": mf.e_tot,
                        "origin": convention,
                        "origin_bohr": origin.tolist(),
                        "dipole_au": scf.hf.dip_moment(mol, dm, **args).tolist(),
                        "quadrupole_au": scf.hf.quad_moment(mol, dm, **args).tolist(),
                    },
                    allow_nan=False,
                )
            )


if __name__ == "__main__":
    main()
