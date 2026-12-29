"""The Hessian is the derivative of the forces and knows the motions that cost nothing."""

from collections.abc import Callable
from dataclasses import dataclass

import atomiverse as atv
import numpy as np
import pytest
from catalog import FORCE, method, needs
from systems import System, argon_crystal, chain, water


def _rhf(system):
    return atv.scf.RHFHessian(atv.scf.RHF("6-31G*", tol=1e-12)).run(system.frame())


def _mp2(system):
    return atv.scf.MP2Hessian(atv.scf.MP2(atv.scf.RHF("6-31G*", tol=1e-12))).run(system.frame())


def _am1(system):
    driver = atv.vibration.Hessian()
    driver.set_evaluator(atv.semiempirical.AM1())
    return driver.run(system.frame()).hessian


def _rrho_springs(system):
    temperature = 298.15
    driver = atv.vibration.Hessian(temperature=temperature)
    driver.set_evaluator(atv.potentials.bond.Harmonic([0.0, 2.0], [0.0, 0.0]))
    result = driver.run(system.frame())
    kb = (result.h_tot - result.u_tot) / temperature
    cv, cp = result.heat_capacities(temperature)
    assert cp - cv == pytest.approx(kb, rel=1e-12, abs=0)
    # The connected zero-rest network has positive curvature on all internal
    # modes. At high T each contributes kB, in addition to 3 kB for rigid motion.
    hot_cv, _ = result.heat_capacities(1e9)
    assert hot_cv == pytest.approx((3 * len(system.numbers) - 3) * kb, rel=1e-10, abs=0)
    return result.hessian


def _phonon(system):
    driver = atv.vibration.Phonon()
    driver.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 8.5))
    driver.set_neighbor(atv.neighbor.NeighborList(8.5, 0.3))
    return driver.run(system.frame()).hessian


@dataclass(frozen=True)
class Curvature:
    name: str
    system: Callable[[], System]
    hessian: Callable[[System], np.ndarray]
    forces: str  # the row of the catalogue with the same energy
    extra: tuple[str, ...]  # Hessian requirements in addition to those of the force calculation
    error: float  # [eV/Å²]


ROWS = [
    Curvature("rhf-analytic", water, _rhf, "rhf", (), 1e-4),
    Curvature("mp2-analytic", water, _mp2, "mp2", (), 1e-4),
    Curvature("am1-displacements", water, _am1, "am1", ("ATV_BUILD_VIB",), 1e-3),
    Curvature("rrho-springs", chain, _rrho_springs, "rrho-springs", ("ATV_BUILD_VIB",), 1e-8),
    Curvature("lj-phonon", argon_crystal, _phonon, "lj", ("ATV_BUILD_VIB",), 1e-5),
]


@pytest.mark.parametrize(
    "row", [pytest.param(r, id=r.name, marks=needs(*method(r.forces).needs, *r.extra)) for r in ROWS]
)
def test_hessian_is_the_force_derivative_and_leaves_rigid_motions_free(row, baseline):
    system, solve = row.system(), method(row.forces)
    n = len(system.numbers)
    hessian = np.reshape(row.hessian(system), (3 * n, 3 * n))
    np.testing.assert_allclose(hessian, hessian.T, rtol=0, atol=row.error)

    direction = np.random.default_rng(19).normal(size=(n, 3))
    direction /= np.linalg.norm(direction)
    step = 1e-3 * direction
    slope = (solve(system.moved(step), FORCE).forces - solve(system.moved(-step), FORCE).forces) / 2e-3
    np.testing.assert_allclose(hessian @ direction.ravel(), -slope.ravel(), rtol=0, atol=row.error)

    # A shift of the whole system changes no force: the acoustic sum rule.
    shifts = np.tile(np.eye(3), (n, 1))
    np.testing.assert_allclose(hessian @ shifts, 0, atol=row.error * np.sqrt(n))
    if system.cell is None:
        # A turn takes the forces with it, at rest or not.
        start = baseline(solve) if row.system is solve.system else solve(system, FORCE)
        for axis in np.eye(3):
            turned = hessian @ np.cross(axis, system.xyz).ravel()
            np.testing.assert_allclose(turned, -np.cross(axis, start.forces).ravel(), rtol=0, atol=2 * row.error)
