"""Print a fixed occupied column, physical Fock and HeH+ gradient in atomic units."""

import json

import pyscf
from pyscf import gto, scf

mol = gto.M(atom="He 0 0 0; H 0.9 0 0", charge=1, basis="sto-3g", cart=True, verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-14, conv_tol_grad=1e-12)
if not mf.converged:
    raise RuntimeError("HeH+ did not converge")
p = mf.make_rdm1()
grad = mf.nuc_grad_method()
print(
    json.dumps(
        {
            "pyscf": pyscf.__version__,
            "occupied": mf.mo_coeff[:, 0].tolist(),
            "fock": mf.get_fock(dm=p).tolist(),
            "gradient": grad.kernel().tolist(),
            "two_electron_x": [
                2 * (grad.get_veff(dm=p)[0, i] * p[i]).sum() for i in range(mol.natm)
            ],
        }
    )
)
