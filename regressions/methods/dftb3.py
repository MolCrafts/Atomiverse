"""DFTB3: systems, calls and rows."""

from __future__ import annotations

import atomiverse as atv
from model import (
    _ISOLATED,
    _SQM,
    FORCE,
    STRESS,
    SYMMETRY,
    Method,
    _skew_water,
    _tilted_methylene,
    energy_only,
    evaluator,
)
from systems import (
    methanoate,
    phosphine_sulfide,
    water,
    water_box,
)


def dftb3_d3(method):
    periodic = method.boundary == atv.semiempirical.DftbBoundary.lattice
    method.set_dispersion(atv.semiempirical.DftbD3(periodic=periodic, three_body=True, cutoff=8.0))
    return method


def dftb3_stress():
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice)
    method.set_hubbard_derivatives(se.k3obHubbardDerivsHa)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    return method


def dftb3_diagonal(method=None):
    if method is None:
        method = dftb3()
    method.set_third_order(atv.semiempirical.DftbThirdOrder.diagonal)
    return method


def dftb3_k_stress():
    method = dftb3_stress()
    method.set_k_points(atv.semiempirical.MonkhorstPack((2, 2, 2)))
    return method


def dftb3_kmesh():
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice)
    method.set_hubbard_derivatives(se.k3obHubbardDerivsHa)
    method.set_k_points(se.MonkhorstPack((3, 1, 1)))
    method.set_convergence(1e-11)
    method.set_max_iter(200)
    return method


def dftb3_periodic_fermi():
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice, electronic_temperature=20000)
    method.set_k_points(se.MonkhorstPack((3, 1, 1)))
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    return method


def dftb3_spin():
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob, multiplicity=3)
    method.set_spin(se.kDftbSpinConstantsPbeHa, shell_resolved=True)
    method.set_convergence(1e-10)
    method.set_max_iter(300)
    return method


def dftb3(exponent=4.0):
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    method.set_hydrogen_damping(exponent)
    method.set_convergence(1e-11)
    return method


# fmt: off
METHODS = [
    # The third singlet is coupled.
    Method("td-dftb3", water, energy_only(lambda frame: dftb3().td_casida(frame, 3).energy_ev[2]), frozenset({SYMMETRY}), (_SQM,)),
    Method("dftb3", water, evaluator(dftb3), _ISOLATED, (_SQM,)),
    Method("dftb3-3ob-elements", phosphine_sulfide, evaluator(dftb3), _ISOLATED, (_SQM,), separation=800.0),
    Method("dftb3-charge", methanoate, evaluator(lambda: atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob, charge=-1)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb3-d3", water, evaluator(lambda: dftb3_d3(dftb3())), _ISOLATED, (_SQM,)),
    Method("dftb3-d3-lattice", water_box, evaluator(lambda: dftb3_d3(dftb3_kmesh())), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb3-d3-stress", _skew_water, evaluator(lambda: dftb3_d3(dftb3_stress())), frozenset({STRESS}), (_SQM,)),
    Method("dftb3-diagonal", water, evaluator(dftb3_diagonal), _ISOLATED, (_SQM,)),
    Method("dftb3-diagonal-gamma-stress", _skew_water, evaluator(lambda: dftb3_diagonal(dftb3_stress())), frozenset({STRESS}), (_SQM,)),
    Method("dftb3-diagonal-k-stress", _skew_water, evaluator(lambda: dftb3_diagonal(dftb3_k_stress())), frozenset({STRESS}), (_SQM,)),
    Method("dftb3-fermi", water, evaluator(lambda: atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob, electronic_temperature=10000)), _ISOLATED, (_SQM,)),
    Method("dftb3-fractional", water, evaluator(lambda: dftb3(3.5)), _ISOLATED, (_SQM,)),
    Method("dftb3-k-stress", _skew_water, evaluator(dftb3_k_stress), frozenset({STRESS}), (_SQM,)),
    Method("dftb3-kmesh", water_box, evaluator(dftb3_kmesh), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb3-periodic-fermi", _skew_water, evaluator(dftb3_periodic_fermi), frozenset({FORCE, STRESS}), (_SQM,)),
    Method("dftb3-spin", _tilted_methylene, evaluator(dftb3_spin), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb3-stress", _skew_water, evaluator(dftb3_stress), frozenset({STRESS}), (_SQM,)),
    Method("dftb3-undamped", water, evaluator(lambda: dftb3(None)), _ISOLATED, (_SQM,)),
]
# fmt: on
