"""Water/STO-3G singlets from the pair-symmetric block of PySCF's EE matrix."""

import json

import numpy as np
import pyscf
from pyscf import adc, gto, scf
from pyscf.adc.radc_ee import RADCEE

mol = gto.M(
    atom="O 0 0 0; H 0 .757 .587; H 0 -.757 .587",
    cart=True,
    basis="sto-3g",
    verbose=0,
)
mf = scf.RHF(mol)
mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-8, 200
mf.chkfile = None
mf.kernel()
assert mf.converged

# Ten singles followed by ordered (i,j,a,b) doubles in RADCEE.
swap = np.r_[
    np.arange(10), np.arange(10, 110).reshape(5, 5, 2, 2).transpose(1, 0, 3, 2).ravel()
]
basis = np.eye(110)[:, np.arange(110) <= swap]
basis += basis[swap]
basis /= np.linalg.norm(basis, axis=0)
for name, method in (("adc2", "adc(2)"), ("adc2x", "adc(2)-x")):
    solver = adc.ADC(mf)
    solver.method_type, solver.method = "ee", method
    solver.compute_properties = False
    solver.kernel_gs()
    action, diag = RADCEE(solver).gen_matvec()
    matrix = np.column_stack([action(x) for x in np.eye(len(diag))])
    images = matrix @ basis
    np.testing.assert_allclose(images[swap], images, rtol=0, atol=1e-12)
    roots = np.linalg.eigvals(basis.T @ images)
    assert np.max(np.abs(roots.imag)) < 1e-8
    print(
        json.dumps(
            {
                "pyscf": pyscf.__version__,
                "geom": "water",
                "method": name,
                "nstates": 10,
                "converged": mf.converged,
                "e_tot_ha": mf.e_tot,
                "e_corr_mp2_ha": solver.e_corr,
                "excitation_ev": (np.sort(roots.real)[:10] * 27.211386245988).tolist(),
            }
        )
    )
