"""Print spherical RHF/def2-SVP scalar ECP pins as JSON Lines."""

import json

import pyscf
from pyscf import gto, scf

for name, atom, element, expected, cores in [
    ("I2", "I 0 0 0; I 0 0 2.666", "I", 50, [28, 28]),
    ("AuH", "Au 0 0 0; H 0 0 1.524", "Au", 20, [60, 0]),
]:
    mol = gto.M(
        atom=atom,
        unit="Angstrom",
        basis="def2-svp",
        ecp={element: "def2-svp"},
        cart=False,
        charge=0,
        spin=0,
        verbose=0,
    )
    core = [int(mol.atom_nelec_core(i)) for i in range(mol.natm)]
    assert core == cores and mol.nelectron == expected
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 200
    mf.chkfile = None
    mf.kernel()
    assert mf.converged
    print(
        json.dumps(
            dict(
                version=pyscf.__version__,
                case=name,
                atom=atom,
                basis="def2-svp",
                ecp="def2-svp",
                core=core,
                electrons=int(mol.nelectron),
                nuclear_Ha=float(mol.energy_nuc()),
                total_Ha=float(mf.e_tot),
                cycles=int(mf.cycles),
                converged=bool(mf.converged),
            )
        )
    )
