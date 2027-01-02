"""GFN1-xTB: systems, calls and rows."""

from __future__ import annotations

import atomiverse as atv
from model import _ISOLATED, _SQM, FORCE, STRESS, SYMMETRY, Case, Method, energy_only, evaluator
from systems import (
    bromoiodomethane_water,
    chlorofluoromethane_gfn1,
    phosphine_sulfide,
    water,
    water_box,
)


class Gfn1Dipole(Case):
    """Molecular dipole of the water cation at the input origin."""

    name = "gfn1-dipole"
    needs = (_SQM,)

    def dipole(self, system):
        method = atv.semiempirical.GFN1(charge=1, multiplicity=2)
        method.set_convergence(2e-9)
        method.calc_energy(system.frame())
        return method.last_dipole()


def gfn1_field():
    method = atv.semiempirical.GFN1()
    method.set_electric_field((0.001, -0.001, 0.0005))
    return method


def _gfn1_alpb():
    method = atv.semiempirical.GFN1(electronic_temperature=300)
    method.set_solvation(atv.semiempirical.ALPB("water"))
    return method


def _gfn1_gbsa():
    method = atv.semiempirical.GFN1(electronic_temperature=300)
    method.set_solvation(atv.semiempirical.GBSA("water"))
    return method


def _gfn1_gap(frame):
    method = atv.semiempirical.GFN1(electronic_temperature=10000)
    method.set_convergence(1e-11)
    method.calc_energy(frame)
    return method.last_homo_lumo_gap()


# fmt: off
METHODS = [
    Method("gfn1", water, evaluator(lambda: atv.semiempirical.GFN1()), _ISOLATED, (_SQM,)),
    Method("gfn1-alpb", water, evaluator(_gfn1_alpb), frozenset({FORCE}), (_SQM,)),
    Method("gfn1-br-i", bromoiodomethane_water, evaluator(lambda: atv.semiempirical.GFN1(electronic_temperature=300)), _ISOLATED, (_SQM,)),
    Method("gfn1-f-cl", chlorofluoromethane_gfn1, evaluator(lambda: atv.semiempirical.GFN1(electronic_temperature=300)), _ISOLATED, (_SQM,)),
    Method("gfn1-field", water, evaluator(gfn1_field), frozenset({FORCE}), (_SQM,)),
    Method("gfn1-gbsa", water, evaluator(_gfn1_gbsa), frozenset({FORCE}), (_SQM,)),
    Method("gfn1-orbitals", water, energy_only(_gfn1_gap), frozenset({SYMMETRY}), (_SQM,)),
    Method("gfn1-periodic", water_box, evaluator(lambda: atv.semiempirical.GFN1(boundary=atv.semiempirical.DftbBoundary.lattice)), frozenset({FORCE}), (_SQM,)),
    Method("gfn1-ps", phosphine_sulfide, evaluator(lambda: atv.semiempirical.GFN1(electronic_temperature=300)), _ISOLATED, (_SQM,)),
    Method("gfn1-stress", water_box, evaluator(lambda: atv.semiempirical.GFN1(boundary=atv.semiempirical.DftbBoundary.lattice)), frozenset({STRESS}), (_SQM,)),
]
# fmt: on
