"""DFTB3: systems, calls and rows."""

from __future__ import annotations

import atomiverse as atv
from model import (
    _ISOLATED,
    _SQM,
    FORCE,
    STRESS,
    SYMMETRY,
    Case,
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


def dftb3_reuse(frame, want):
    """Compare forces after switching order with energy slopes from fresh diagonal calculations."""
    if FORCE in want:
        method = dftb3()
        method.calc_energy(frame)
        method.set_third_order(atv.semiempirical.DftbThirdOrder.diagonal)
        assert method.last_charges().size == 0
        method.calc_forces(frame)
    else:
        dftb3_diagonal().calc_energy(frame)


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


def molecular_gap(frame):
    method = dftb3()
    method.calc_energy(frame)
    return method.last_homo_lumo_gap()


def dftb3_spin(temperature=0):
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob, multiplicity=3, electronic_temperature=temperature)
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


def dftb3_triplet(frame):
    method = dftb3()
    method.set_spin(atv.semiempirical.kDftbSpinConstantsPbeHa)
    return method.td_casida(frame, 3, channel=atv.semiempirical.TdDftbChannel.triplet).energy_ev[2]


class Dftb3ElectronCount(Case):
    name = "dftb3-electron-count"
    needs = (_SQM,)

    def counts(self):
        frame = _skew_water().frame()
        cluster = dftb3()
        cluster.calc_energy(frame)
        lattice = dftb3_stress()
        lattice.calc_energy(frame)
        gamma = lattice.last_electron_count()
        lattice.set_k_points(atv.semiempirical.KPointList([[0, 0, 0], [0.25, 0, 0]], [1, 3]))
        lattice.calc_energy(frame)
        return cluster.last_occupations().sum(), gamma, lattice.last_electron_count()


# fmt: off
METHODS = [
    # The third singlet is coupled.
    Method("td-dftb3", water, energy_only(lambda frame: dftb3().td_casida(frame, 3).energy_ev[2]), frozenset({SYMMETRY}), (_SQM,)),
    Method("td-dftb3-triplet", water, energy_only(dftb3_triplet), frozenset({SYMMETRY}), (_SQM,)),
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
    Method("dftb3-ion-fermi", methanoate, evaluator(lambda: atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob, charge=-1, electronic_temperature=10000)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb3-k-stress", _skew_water, evaluator(dftb3_k_stress), frozenset({STRESS}), (_SQM,)),
    Method("dftb3-kmesh", water_box, evaluator(dftb3_kmesh), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb3-molecular-orbitals", water, energy_only(molecular_gap), frozenset({SYMMETRY}), (_SQM,)),
    Method("dftb3-periodic-fermi", _skew_water, evaluator(dftb3_periodic_fermi), frozenset({FORCE, STRESS}), (_SQM,)),
    Method("dftb3-reuse", water, dftb3_reuse, frozenset({FORCE}), (_SQM,)),
    Method("dftb3-spin", _tilted_methylene, evaluator(dftb3_spin), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb3-spin-fermi", _tilted_methylene, evaluator(lambda: dftb3_spin(10000)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("dftb3-stress", _skew_water, evaluator(dftb3_stress), frozenset({STRESS}), (_SQM,)),
    Method("dftb3-undamped", water, evaluator(lambda: dftb3(None)), _ISOLATED, (_SQM,)),
]
# fmt: on
