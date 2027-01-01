"""GFN0-xTB: systems, calls and rows."""

from __future__ import annotations

import atomiverse as atv
from model import _ISOLATED, _SQM, FORCE, SYMMETRY, Method, evaluator
from systems import (
    chlorofluoromethane,
    phosphine_sulfide,
    water,
)

# fmt: off
METHODS = [
    Method("gfn0", water, evaluator(lambda: atv.semiempirical.GFN0()), _ISOLATED, (_SQM,)),
    Method("gfn0-f-cl", chlorofluoromethane, evaluator(lambda: atv.semiempirical.GFN0()), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn0-fermi", water, evaluator(lambda: atv.semiempirical.GFN0(electronic_temperature=20000)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn0-ps", phosphine_sulfide, evaluator(lambda: atv.semiempirical.GFN0()), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn0-spin", water, evaluator(lambda: atv.semiempirical.GFN0(charge=1, multiplicity=2)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
]
# fmt: on
