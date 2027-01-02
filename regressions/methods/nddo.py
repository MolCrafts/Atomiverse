"""AM1, RM1, MNDO and PM3: systems, calls and rows."""

from __future__ import annotations

import atomiverse as atv
from model import _ISOLATED, _SQM, FORCE, SYMMETRY, Method, _tilted_methylene, classical, evaluator
from systems import (
    methanoate,
    water,
)

# fmt: off
METHODS = [
    # semiempirical methods
    Method("am1", water, evaluator(lambda: atv.semiempirical.AM1()), _ISOLATED, (_SQM,)),
    Method("am1-uhf", _tilted_methylene, classical(None, lambda: atv.semiempirical.AM1(multiplicity=3)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("rm1", water, evaluator(lambda: atv.semiempirical.RM1()), _ISOLATED, (_SQM,)),
    Method("mndo", water, evaluator(lambda: atv.semiempirical.MNDO()), _ISOLATED, (_SQM,)),
    Method("mndo-charge", methanoate, evaluator(lambda: atv.semiempirical.MNDO(charge=-1)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("pm3", water, evaluator(lambda: atv.semiempirical.PM3()), _ISOLATED, (_SQM,)),
    Method("pm3-charge", methanoate, evaluator(lambda: atv.semiempirical.PM3(charge=-1)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
]
# fmt: on
