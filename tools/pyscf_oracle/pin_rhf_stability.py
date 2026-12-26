"""Pin PySCF's real RHF stability operators and certify their lowest roots."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyscf
from pyscf import gto, lib, scf
from pyscf.scf import stability
from pyscf.tdscf.rhf import get_ab
from scipy.linalg import eigh


def pin(basis, xyz):
    mol = gto.M(
        atom=[("H", r) for r in xyz],
        unit="Angstrom",
        basis=basis,
        cart=True,
        symmetry=False,
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.chkfile = None
    mf.init_guess = "1e"
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"Unconverged RHF for {xyz}")

    davidson = lib.davidson
    channels = {}

    def record(hop, *args, **kwargs):
        raw, vector = davidson(hop, *args, **kwargs)
        name, divisor = {
            "hessian_x": ("internal", 4),
            "hop_real2complex": ("complex", 1),
            "hop_rhf2uhf": ("external", 1),
        }[hop.__name__]
        matrix = np.column_stack([hop(e) for e in np.eye(vector.size)])
        roots, modes = eigh(matrix)
        residual = np.linalg.norm(hop(vector) - raw * vector)
        if residual > 1e-6 or abs(roots[0] - raw) > 1e-8:
            raise ValueError((xyz, name, raw, roots, residual))
        channels[name] = dict(
            raw=raw,
            divisor=divisor,
            hartree=raw / divisor,
            spectrum=(roots / divisor).tolist(),
            residual=residual,
            modes=modes[:, roots - roots[0] <= divisor * 1e-8].T.tolist(),
        )
        return raw, vector

    with patch.object(lib, "davidson", record):
        _, (alpha, _), internal, external = stability.rhf_stability(
            mf, internal=True, external=True, return_status=True, nroots=1, tol=1e-12
        )
    # Cross-check the factor of four against PySCF's native TDHF blocks.
    a, b = get_ab(mf)
    size = a.shape[0] * a.shape[1]
    singlet = eigh((a + b).reshape(size, size), eigvals_only=True)
    np.testing.assert_allclose(
        channels["internal"]["spectrum"], singlet, atol=1e-7, rtol=0
    )
    for name, stable in (("internal", internal), ("external", external)):
        root = channels[name]["hartree"]
        if abs(root) <= 1e-5 or bool(stable) != (root > 0):
            raise ValueError(f"Ambiguous or inconsistent {name} classification")
        channels[name]["stable"] = bool(stable)
    return dict(
        pyscf=pyscf.__version__,
        basis=basis,
        cart=True,
        symmetry=False,
        hydrogen_angstrom=xyz,
        init_guess=mf.init_guess,
        conv_tol=mf.conv_tol,
        conv_tol_grad=mf.conv_tol_grad,
        converged=bool(mf.converged),
        cycles=mf.cycles,
        energy=mf.e_tot,
        davidson_tol=1e-12,
        channels=channels,
        overlap=mf.get_ovlp().tolist(),
        coefficients=mf.mo_coeff.tolist(),
        alpha=alpha.tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases = [
        (basis, [[0, 0, 0], [0, 0, r]])
        for basis, r in [("STO-3G", 0.735), ("STO-3G", 1.5), ("6-31G", 1.5)]
    ]
    cases.append(("STO-3G", [[0, 0, 0], [0, 0, 0.76], [1.6, 0.1, 0], [1.7, 0, 1.5]]))
    cases.append(("STO-3G", [[0, 0, 0], [0, 0, 1.5], [1.6, 0, 0], [1.6, 0, 1.5]]))
    lines = []
    for case in cases:
        line = json.dumps(pin(*case), allow_nan=False)
        print(line)
        lines.append(line)
    args.output.write_text("\n".join(lines) + "\n")
