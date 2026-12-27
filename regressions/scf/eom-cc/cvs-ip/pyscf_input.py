"""Independent restricted CVS-IP projection, PySCF 2.15.1."""

import json

import numpy as np
import pyscf
from pyscf import cc, gto, scf
from scipy.linalg import eig

for name, geometry, cores in [
    ("water", "O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692", [1, 5]),
    ("formaldehyde", "O 0 0 1.21; C 0 0 0; H .94 .01 -.59; H -.93 0 -.58", [1, 2]),
]:
    mol = gto.M(atom=geometry, basis="sto-3g", cart=True, verbose=0)
    mf = scf.RHF(mol).run(max_cycle=300, conv_tol=1e-12, conv_tol_grad=1e-10)
    ground = cc.CCSD(mf).run(max_cycle=300, conv_tol=1e-12, conv_tol_normt=1e-11)
    assert mf.converged and ground.converged, (name, mf.converged, ground.converged)
    ip = ground.eomip_method()
    imds = ip.make_imds()
    o = int(ip.nocc)
    v = int(ip.nmo) - o
    for c in cores:
        keep = list(range(c)) + [
            o + (i * o + j) * v + a
            for i in range(o)
            for j in range(o)
            for a in range(v)
            if i < c or j < c
        ]
        n = len(keep)
        assert n == c + c * (2 * o - c) * v
        assert c != o or keep == list(range(ip.vector_size()))

        def action(x):
            full = np.zeros(ip.vector_size())
            full[keep] = x
            return ip.matvec(full, imds)[keep]

        w, vectors = eig(np.column_stack([action(x) for x in np.eye(n)]))
        roots = sorted(np.flatnonzero(w.imag == 0), key=w.real.__getitem__)[:4]
        residuals = []
        for k in roots:
            x = vectors[:, k].real
            x = x / np.linalg.norm(x)
            residuals.append(float(np.linalg.norm(action(x) - w[k].real * x)))
        print(
            json.dumps(
                dict(
                    version=pyscf.__version__,
                    name=name,
                    angstrom=geometry,
                    basis="sto-3g",
                    cart=True,
                    core=c,
                    occupied=o,
                    mo_ha=mf.mo_energy.tolist(),
                    dimension=n,
                    indices=keep,
                    scf_tol=[1e-12, 1e-10],
                    cc_tol=[1e-12, 1e-11],
                    total_ha=ground.e_tot,
                    corr_ha=ground.e_corr,
                    ip_ha=w.real[roots].tolist(),
                    residual_ha=residuals,
                ),
                allow_nan=False,
            )
        )
