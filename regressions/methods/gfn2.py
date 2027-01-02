"""GFN2-xTB and sTDA-xTB: systems, calls and rows."""

from __future__ import annotations

import atomiverse as atv
import numpy as np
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
    classical,
    differenced,
    energy_only,
    evaluator,
)
from systems import (
    System,
    hydrogen,
    phosphine_sulfide,
    water,
    water_box,
    water_pair,
)


def gfn2_alpb():
    # The doublet water cation exercises the net-charge shape derivative.
    # With aqueous parameters the 0.005 A stencil crosses cavity switch endpoints.
    method = atv.semiempirical.GFN2(charge=1, multiplicity=2)
    method.set_solvation(atv.semiempirical.ALPB("acetone"))
    return method


def gfn2_cpcmx(frame):
    method = atv.semiempirical.GFN2()
    method.set_solvation(atv.semiempirical.CPCMX("water"))
    method.calc_energy(frame)
    return method.last_energy()


def gfn2_gbsa():
    method = atv.semiempirical.GFN2()
    method.set_solvation(atv.semiempirical.GBSA("water"))
    return method


def gfn2_field():
    method = atv.semiempirical.GFN2()
    method.set_electric_field((0.001, -0.001, 0.0005))
    return method


def gfn2_spin_doublet():
    method = atv.semiempirical.GFN2(charge=1, multiplicity=2)
    method.set_spin_polarization(1.0)
    return method


def gfn2_lattice(temperature=0):
    method = atv.semiempirical.GFN2(boundary=atv.semiempirical.DftbBoundary.lattice, electronic_temperature=temperature)
    method.set_convergence(1e-10)
    method.set_max_iter(250)
    return method


class Gfn2Matrices(Case):
    """Molecular density and overlap in the same atomic orbital basis."""

    name = "gfn2-matrices"
    needs = (_SQM,)

    def matrices(self, system, *, neutral=False):
        method = atv.semiempirical.GFN2() if neutral else gfn2_spin_doublet()
        method.set_max_iter(250)
        method.set_convergence(2e-9)
        method.calc_energy(system.frame())
        return method.last_density_matrix(), method.last_overlap_matrix()


def _gfn2_gap(frame):
    method = atv.semiempirical.GFN2(electronic_temperature=10000)
    method.set_convergence(1e-11)
    method.calc_energy(frame)
    return method.last_homo_lumo_gap()


def _gfn2_spin_gap_difference(frame):
    method = gfn2_spin_doublet()
    method.set_convergence(1e-11)
    method.calc_energy(frame)
    return method.last_alpha_homo_lumo_gap() - method.last_beta_homo_lumo_gap()


# fmt: off
METHODS = [
    Method("stda-xtb", water, differenced(lambda frame: atv.semiempirical.StdaXtb(frame, 12.0).solve(1).energy_ev[0], step=0.00125), frozenset({SYMMETRY}), (_SQM,)),
    Method("gfn2", water, evaluator(lambda: atv.semiempirical.GFN2()), _ISOLATED, (_SQM,)),
    Method("gfn2-na-water", lambda: System(
        np.array([11, 8, 1, 1]),
        np.array([[2.35, 0.17, -0.12], [0., 0., 0.], [-0.59, 0.76, 0.03], [-0.61, -0.71, 0.09]]),
    ), evaluator(lambda: atv.semiempirical.GFN2(charge=1)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn2-neighbors", water_pair, classical(6., lambda: atv.semiempirical.GFN2()), frozenset({FORCE, SYMMETRY}), (_SQM, "ATV_BUILD_NEIGHBOR", "ATV_BUILD_EVALUATE")),
    Method("gfn2-molecular-pairs", phosphine_sulfide, classical(4., lambda: atv.semiempirical.GFN2()), frozenset({FORCE, SYMMETRY}), (_SQM, "ATV_BUILD_NEIGHBOR", "ATV_BUILD_EVALUATE")),
    Method("gfn2-b-cl", lambda: System(
        np.array([5, 17, 9, 9]),
        np.array([[0.03, -0.02, 0.06], [1.76, 0.17, -0.11], [-0.74, 1.09, 0.19], [-0.58, -1.23, -0.09]]),
    ), evaluator(lambda: atv.semiempirical.GFN2()), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn2-br-i", lambda: System(
        np.array([6, 53, 1, 1, 35]),
        np.array([[0., 0., 0.], [0.08, -0.06, 2.16], [1.03, 0.06, -0.37], [-0.50, 0.91, -0.33], [-0.95, -1.54, -0.65]]),
    ), evaluator(lambda: atv.semiempirical.GFN2(electronic_temperature=300)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    # Doubling a doublet at fixed multiplicity gives the wrong electron parity.
    Method("gfn2-open-shell", lambda: System(
        np.array([6, 1, 1, 1]),
        np.array([[0, 0, 0], [1.09, 0.03, 0.02], [-0.56, 0.94, -0.04], [-0.51, -0.96, 0.05]]),
    ), evaluator(lambda: atv.semiempirical.GFN2(multiplicity=2)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn2-spin", _tilted_methylene, evaluator(lambda: atv.semiempirical.GFN2(multiplicity=3, spin_scale=1.0)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn2-spin-doublet", water, evaluator(gfn2_spin_doublet), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    # The H3PS dipole interaction falls as R^-3 and still exceeds the energy bound at 400 Å.
    Method("gfn2-ps", phosphine_sulfide, evaluator(lambda: atv.semiempirical.GFN2()), _ISOLATED, (_SQM,), separation=800.0),
    Method("gfn2-spinp-fermi", _tilted_methylene, evaluator(lambda: atv.semiempirical.GFN2(multiplicity=3, spin_scale=0.5, electronic_temperature=10000)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn2-spin-fermi", _tilted_methylene, evaluator(lambda: atv.semiempirical.GFN2(multiplicity=3, electronic_temperature=10000)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn2-fermi", lambda: hydrogen(2.5), evaluator(lambda: atv.semiempirical.GFN2(electronic_temperature=10000)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn2-orbitals", water, energy_only(_gfn2_gap), frozenset({SYMMETRY}), (_SQM,)),
    Method("gfn2-spin-spectra", water, energy_only(_gfn2_spin_gap_difference), frozenset({SYMMETRY}), (_SQM,)),
    Method("gfn2-alpb", water, evaluator(gfn2_alpb), frozenset({FORCE}), (_SQM,)),
    Method("gfn2-cpcmx", water_box, energy_only(gfn2_cpcmx), frozenset({SYMMETRY}), (_SQM,)),
    Method("gfn2-gbsa", water, evaluator(gfn2_gbsa), frozenset({FORCE}), (_SQM,)),
    Method("gfn2-field", water, evaluator(gfn2_field), frozenset({FORCE}), (_SQM,)),
    Method("gfn2-periodic", _skew_water, evaluator(gfn2_lattice), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn2-periodic-fermi", lambda: System(
        np.ones(4, dtype=int),
        np.array([[1., 2., 2.], [3.15, 2., 2.], [3.90, 2.03, 2.], [6., 2.04, 2.02]]),
        np.diag([8., 6., 6.]),
    ), evaluator(lambda: gfn2_lattice(3000)), frozenset({FORCE, STRESS}), (_SQM,)),
    Method("gfn2-stress", water_box, evaluator(gfn2_lattice), frozenset({FORCE, STRESS}), (_SQM,)),
]
# fmt: on
