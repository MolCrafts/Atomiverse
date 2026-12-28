"""Print single-root Cartesian STO-3G gradient pins in Ha/Bohr."""

import json

import numpy as np
import pyscf
from pyscf import gto, lib, mcscf, scf

lib.num_threads(1)
for name, atoms, a in [
    ("h2", "H 0 0 0; H 0 0 .74", 2),
    ("water", "O 0 0 0; H .12 .75 .59; H -.08 -.78 .61", 2),
    ("chain", [("H", (0, 0, 2.1 * (i // 2) + 0.8 * (i % 2))) for i in range(12)], 4),
]:
    m = gto.M(
        atom=atoms,
        unit="Angstrom",
        basis="sto-3g",
        cart=True,
        symmetry=False,
        verbose=0,
    )
    mf = scf.RHF(m).run(conv_tol=1e-12, conv_tol_grad=1e-9)
    assert mf.converged
    mc = mcscf.CASSCF(mf, a, a)
    mc.conv_tol = 1e-12
    mc.conv_tol_grad = 1e-9
    mc.max_cycle_macro = 150
    # Resolve small orbital steps before the next exact CI solve.
    mc.max_cycle_micro = 1
    mc.ah_conv_tol = 1e-15
    mc.ah_lindep = 1e-24
    mc.ah_start_tol = 1e-10
    mc.fcisolver.conv_tol = 1e-16
    mc.kernel()
    r = float(np.max(np.abs(mc.get_grad()), initial=0.0))
    assert mc.converged and r <= 1e-8
    g = mc.nuc_grad_method().kernel()
    print(
        json.dumps(
            dict(
                version=pyscf.__version__,
                case=name,
                atoms=atoms,
                cas=[a, a],
                energy_Ha=mc.e_tot,
                residual=r,
                gradient_Ha_Bohr=g.tolist(),
            ),
            allow_nan=False,
        )
    )
