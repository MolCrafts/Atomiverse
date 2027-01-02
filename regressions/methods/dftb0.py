"""DFTB0: systems, calls and rows."""

from __future__ import annotations

import atomiverse as atv
from model import _CRYSTAL, _ISOLATED, _SQM, FORCE, SIZE, SYMMETRY, Method, _skew_water, evaluator
from systems import (
    methanoate,
    water,
    water_box,
)


def _dftb0_periodic_fermi(sk_set="mio"):
    se = atv.semiempirical
    method = se.DFTB0(se.DftbBoundary.lattice, sk_set=getattr(se.DftbSkSet, sk_set), electronic_temperature=30000.0)
    method.set_k_points(se.MonkhorstPack((3, 1, 1)))
    return method


# fmt: off
METHODS = [
    Method("dftb0", water, evaluator(lambda: atv.semiempirical.DFTB0()), _ISOLATED, (_SQM,)),
    Method("dftb0-cuda", water, evaluator(lambda: atv.semiempirical.DFTB0(device="cuda")), _ISOLATED, (_SQM, "ATV_BUILD_CUDA")),
    Method("dftb0-fermi", water, evaluator(lambda: atv.semiempirical.DFTB0(electronic_temperature=20000.)), _ISOLATED, (_SQM,)),
    Method("dftb0-3ob", water, evaluator(lambda: atv.semiempirical.DFTB0(sk_set=atv.semiempirical.DftbSkSet.threeob)), _ISOLATED, (_SQM,)),
    Method("dftb0-charge", methanoate, evaluator(lambda: atv.semiempirical.DFTB0(charge=-1)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb0-periodic", water_box, evaluator(lambda: atv.semiempirical.DFTB0(atv.semiempirical.DftbBoundary.lattice)), _CRYSTAL - {SIZE}, (_SQM,)),
    Method("dftb0-3ob-lattice", water_box, evaluator(lambda: atv.semiempirical.DFTB0(atv.semiempirical.DftbBoundary.lattice, atv.semiempirical.DftbSkSet.threeob)), _CRYSTAL - {SIZE}, (_SQM,)),
    Method("dftb0-periodic-fermi", _skew_water, evaluator(_dftb0_periodic_fermi), _CRYSTAL - {SIZE}, (_SQM,)),
    Method("dftb0-3ob-periodic-fermi", _skew_water, evaluator(lambda: _dftb0_periodic_fermi("threeob")), _CRYSTAL - {SIZE}, (_SQM,)),
]
# fmt: on
