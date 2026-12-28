"""Pin three N2 roots and verify their order against the full CI spectrum."""

import json

import numpy as np
import pyscf
from pyscf import fci, gto, lib, mcscf, scf

lib.num_threads(16)
for d in (1.10, 1.40, 1.70):
    for w in ([0.6, 0.2, 0.2], [0.4, 0.3, 0.3]):
        mol = gto.M(
            atom=[("N", (0, 0, 0)), ("N", (0, 0, d))],
            unit="Angstrom",
            basis="sto-3g",
            cart=True,
            symmetry=False,
            verbose=0,
        )

        mf = scf.RHF(mol)
        mf.conv_tol = 1e-12
        mf.conv_tol_grad = 1e-8
        mf.kernel()
        mc = mcscf.CASSCF(mf, 6, 6)
        mc.fcisolver = fci.direct_spin1.FCI(mol)
        mc.state_average_(w)
        mc.conv_tol = 1e-12
        mc.conv_tol_grad = 1e-8
        mc.max_cycle_macro = 500
        mc.fcisolver.conv_tol = 1e-13
        mc.fcisolver.conv_tol_residual = 1e-11
        mc.fcisolver.lindep = 1e-24
        hist = []
        mc.callback = lambda x, hist=hist: hist.append(int(x["imacro"]))
        mc.kernel()
        roots = np.asarray(mc.e_states).copy()
        dm = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)
        res = float(np.linalg.norm(mc.get_grad(mc.mo_coeff, dm)))
        h1, ec = mc.get_h1eff()
        h2 = mc.get_h2eff()
        _, H = fci.direct_spin1.pspace(h1, h2, 6, (3, 3), np=400)
        direct = np.linalg.eigvalsh(H)[:5] + ec
        assert mf.converged and mc.converged and res <= 1e-8
        assert abs(roots @ w - mc.e_tot) < 1e-12
        assert np.max(abs(roots - direct[:3])) < 1e-10
        print(
            json.dumps(
                {
                    "version": pyscf.__version__,
                    "N2_A": d,
                    "basis": mol.basis,
                    "cas": [6, 6],
                    "weights": w,
                    "roots_Ha": roots.tolist(),
                    "total_Ha": float(mc.e_tot),
                    "residual_Ha": res,
                    "macro": max(hist),
                    "rhf_cycles": mf.cycles,
                    "ok": bool(mf.converged and mc.converged),
                    "lowest": direct.tolist(),
                }
            ),
            flush=True,
        )
