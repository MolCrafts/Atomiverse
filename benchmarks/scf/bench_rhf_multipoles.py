"""Permanent moments from a fresh Cartesian RHF determinant."""

from benchmarks.framework.specification import Check, Method
from benchmarks.scf import hf

_row = hf.row("RHF", "multipoles", "multipoles", "6-31G*", ["water"])
_row.systems.append(hf.eight_water_chain())
_row.capability = "hf.rhf.multipoles"
_row.cuda_only = False
_row.participants = [p for p in _row.participants if p.backend == "cpu" or p.id == "atv.cuda"]
_row.model.update(conv_tol_grad=1e-6, conv_tol_dm=_row.model["conv_tol"])
for observable, unit in (("dipole", "e Bohr"), ("quadrupole", "e Bohr^2")):
    _row.checks.append(
        Check(
            observable=observable,
            unit=unit,
            atol=1e-6,
            justification="Component tolerance in regressions/scf/properties/REFERENCE.md.",
        )
    )
SPEC = Method(id="rhf_multipoles", rows=[_row])
