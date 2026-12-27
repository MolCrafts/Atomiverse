"""Fresh RHF C-PCM calculations with the archived water cavity settings."""

from benchmarks.framework.specification import Check, Method
from benchmarks.scf import hf

_row = hf.row(
    "RHF", "631gs.cpcm", "cpcm", "6-31G*", ["water", "water_chain16"], guess="minao"
)
_row.systems.insert(1, hf.eight_water_chain())
_row.capability = "multiscale.cpcm"
_row.cuda_only = False
_row.participants = [p for p in _row.participants if p.backend == "cpu"]
_row.model.update(
    conv_tol=1e-10, conv_tol_grad=1e-5, max_cycle=100,
    eps=78.4, radii_scale=1.2, lebedev_order=29,
)
_row.checks = [
    Check(
        observable="solvent_hartree_per_water",
        unit="Ha",
        atol=0.1 / 627.5094740631,
        justification="Water electrostatic energy tolerance in regressions/scf/solvation. "
        "Hard burial and PySCF SWIG give different cavity surfaces.",
    )
]
SPEC = Method(id="cpcm", rows=[_row])
