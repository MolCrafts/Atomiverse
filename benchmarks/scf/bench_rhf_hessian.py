"""Analytic Cartesian RHF force constants against live PySCF nuclear response."""

import json
from pathlib import Path

from benchmarks.framework.specification import Check, Method, System
from benchmarks.scf import hf

_DECK = Path(__file__).resolve().parents[2] / "regressions/response/vibrations/rhf_hessian.json"
_small = hf.row("RHF", "631gs.hessian", "hessian", "6-31G*", [])
_small.systems = [System(**case, tiers=["acceptance"]) for case in json.loads(_DECK.read_text())]
_chain = hf.row("RHF", "sto3g.hessian", "hessian", "STO-3G", ["water_chain16"], guess="minao")
for _row in (_small, _chain):
    _row.capability = "hf.rhf.hessian"
    _row.cuda_only = False
    _row.participants = [p for p in _row.participants if p.backend == "cpu"]
    _row.model.update(conv_tol_grad=1e-10, conv_tol_cpscf=1e-12)
    _row.checks.append(Check(
        observable="hessian", unit="Ha/Bohr²", atol=1e-6,
        justification="Every unprojected Cartesian second derivative against PySCF RHF CPHF.",
    ))

SPEC = Method(id="rhf_hessian", rows=[_small, _chain])


def checked_matrix(matrix, natoms):
    import numpy as np

    if matrix.shape != (3 * natoms, 3 * natoms) or not np.isfinite(matrix).all():
        raise hf.ScientificFailure("Invalid RHF Cartesian Hessian")
    if np.max(np.abs(matrix - matrix.T)) > 1e-6:
        raise hf.ScientificFailure("RHF Hessian violates permutation symmetry")
    for axis in range(3):
        if np.max(np.abs(matrix[:, axis::3].sum(axis=1))) > 1e-6:
            raise hf.ScientificFailure(f"RHF Hessian violates translation along {'xyz'[axis]}")
    return matrix.tolist()
