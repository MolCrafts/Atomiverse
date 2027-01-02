"""AM1, RM1, MNDO and PM3: systems, calls and rows."""

from __future__ import annotations

import atomiverse as atv
from model import _ISOLATED, _SQM, Method, evaluator
from systems import (
    water,
)

# fmt: off
METHODS = [
    # semiempirical methods
    Method("am1", water, evaluator(lambda: atv.semiempirical.AM1()), _ISOLATED, (_SQM,)),
    Method("rm1", water, evaluator(lambda: atv.semiempirical.RM1()), _ISOLATED, (_SQM,)),
    Method("mndo", water, evaluator(lambda: atv.semiempirical.MNDO()), _ISOLATED, (_SQM,)),
    Method("pm3", water, evaluator(lambda: atv.semiempirical.PM3()), _ISOLATED, (_SQM,)),
]
# fmt: on
