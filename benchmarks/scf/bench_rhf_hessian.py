"""Analytic Cartesian RHF force constants against live PySCF nuclear response."""

import json
from pathlib import Path

from benchmarks.framework.specification import Check, Method, System
from benchmarks.scf import hf

_DECK = Path(__file__).resolve().parents[2] / "regressions/response/vibrations/rhf_hessian.json"
_small = hf.row("RHF", "631gs.hessian", "hessian", "6-31G*", [])
_small.systems = [System(**case, tiers=["acceptance"]) for case in json.loads(_DECK.read_text())]
_chain = hf.row("RHF", "sto3g.hessian", "hessian", "STO-3G", ["water_chain16"], guess="minao")
_eight = hf.row("RHF", "631gs.hessian.minao", "hessian", "6-31G*", [], guess="minao")
_eight.systems = [hf.eight_water_chain()]
_rows = [_small, _eight, _chain]
for _row in _rows:
    _row.capability = "hf.rhf.hessian"
    _row.cuda_only = False
    _row.participants = [p for p in _row.participants if p.backend == "cpu"]
    _row.model.update(conv_tol_grad=1e-10, conv_tol_cpscf=1e-12)
    _row.checks.append(Check(
        observable="hessian", unit="Ha/Bohr²", atol=1e-6,
        justification="Every unprojected Cartesian second derivative against PySCF RHF CPHF.",
    ))

SPEC = Method(id="rhf_hessian", rows=_rows)
