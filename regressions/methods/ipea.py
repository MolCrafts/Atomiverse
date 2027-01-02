"""IPEA-xTB: systems, calls and rows."""

from __future__ import annotations

import atomiverse as atv
from model import _ISOLATED, _SQM, FORCE, SYMMETRY, Case, Method, classical, evaluator
from systems import (
    bromoiodomethane,
    chlorofluoromethane,
    phosphine_sulfide,
    silylborane_ipea,
    water,
    water_pair,
)


class IpeaObservables(Case):
    """The water cation in its doublet ground state, with both vertical gaps."""

    name = "ipea-observables"
    needs = (_SQM,)

    def evaluate(self, system):
        method = atv.semiempirical.IPEA(charge=1, multiplicity=2)
        method.set_convergence(2e-9)
        method.set_compute_vip(True)
        method.set_compute_vea(True)
        method.calc_energy(system.frame())
        return method.last_bond_orders(), method.last_dipole()


def _ipea_vertical():
    method = atv.semiempirical.IPEA()
    method.set_compute_vip(True)
    method.set_compute_vea(True)
    return method


# fmt: off
METHODS = [
    Method("ipea", water, evaluator(lambda: atv.semiempirical.IPEA()), _ISOLATED, (_SQM,)),
    Method("ipea-b-si", silylborane_ipea, evaluator(lambda: atv.semiempirical.IPEA()), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("ipea-br-i", bromoiodomethane, evaluator(lambda: atv.semiempirical.IPEA()), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("ipea-f-cl", chlorofluoromethane, evaluator(lambda: atv.semiempirical.IPEA()), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("ipea-neighbors", water_pair, classical(6., _ipea_vertical), frozenset({FORCE, SYMMETRY}), (_SQM, "ATV_BUILD_NEIGHBOR", "ATV_BUILD_EVALUATE")),
    Method("ipea-open-shell", water, evaluator(lambda: atv.semiempirical.IPEA(charge=1, multiplicity=2)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("ipea-polar", water, evaluator(lambda: atv.semiempirical.IPEA(device="cuda")), frozenset({FORCE, SYMMETRY}), (_SQM, "ATV_BUILD_CUDA")),
    Method("ipea-ps", phosphine_sulfide, evaluator(lambda: atv.semiempirical.IPEA()), frozenset({FORCE, SYMMETRY}), (_SQM,)),
]
# fmt: on


class IpeaOrbitals(Case):
    """Vertical removal and attachment from the water radical cation."""

    name = "ipea-orbitals"
    needs = (_SQM,)

    def parent(self):
        return atv.semiempirical.IPEA(charge=1, multiplicity=2)
