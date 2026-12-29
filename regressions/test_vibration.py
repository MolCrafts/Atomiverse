"""The Hessian is the derivative of the forces and knows the motions that cost nothing."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import atomiverse as atv
import numpy as np
from catalog import FORCE, Case, Method, cases, evaluator, method, silicon_pw
from systems import System, argon_crystal, silicon_cell, water


def _rhf(system):
    return atv.scf.RHFHessian(atv.scf.RHF("6-31G*", tol=1e-12)).run(system.frame())


def _mp2(system):
    return atv.scf.MP2Hessian(atv.scf.MP2(atv.scf.RHF("6-31G*", tol=1e-12))).run(system.frame())


def _am1(system):
    driver = atv.vibration.Hessian()
    driver.set_evaluator(atv.semiempirical.AM1())
    return driver.run(system.frame()).hessian


def _phonon(system):
    driver = atv.vibration.Phonon()
    driver.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 8.5))
    driver.set_neighbor(atv.neighbor.NeighborList(8.5, 0.3))
    return driver.run(system.frame()).hessian


def _silicon_pair():
    cell = silicon_cell()
    return replace(cell.doubled(cell.cell[:, 0]), cell=cell.cell * [2, 1, 1])


# Grid translation affects PBE curvature. Use the same dense charge grid for
# the responses and the two displaced force calculations.
_dfpt_pw = partial(silicon_pw, density_factor=8)


def _dfpt(system):
    # Match the volume-scaled cutoff of the force row. The doubled cell's
    # electronic mesh unfolds to twice as many points along the first axis.
    primitive = silicon_cell()
    calc = atv.pw.DfptPhonon()
    blocks = []
    for q, nx in ((0.0, 4), (0.5, 2)):
        pw = _dfpt_pw(system.volume, nx)
        calc.set_q((q, 0, 0))
        result = calc.compute(pw, primitive.frame())
        assert result.scf_converged and result.response_converged
        blocks.append(result.force_constants)
    gamma, edge = blocks
    same, other = (gamma + edge) / 2, (gamma - edge) / 2
    return np.block([[same, other], [other, same]])


@dataclass(frozen=True)
class Curvature(Case):
    name: str
    system: Callable[[], System]
    hessian: Callable[[System], np.ndarray]
    forces: Method  # the force calculation with the same energy
    extra: tuple[str, ...]  # Hessian requirements in addition to those of the force calculation
    error: float  # [eV/Å²]

    @property
    def needs(self) -> tuple[str, ...]:
        return (*self.forces.needs, *self.extra)


_dfpt_forces = replace(method("pw"), system=_silicon_pair, solve=evaluator(partial(_dfpt_pw, _silicon_pair().volume)))


ROWS = [
    # Force noise from the XC grid and a 1e-3 Å central difference.
    Curvature("dfpt", _silicon_pair, _dfpt, _dfpt_forces, (), 1e-3),
    Curvature("rhf-analytic", water, _rhf, method("rhf"), (), 1e-4),
    Curvature("mp2-analytic", water, _mp2, method("mp2"), (), 1e-4),
    Curvature("am1-displacements", water, _am1, method("am1"), ("ATV_BUILD_VIB",), 1e-3),
    Curvature("lj-phonon", argon_crystal, _phonon, method("lj"), ("ATV_BUILD_VIB",), 1e-5),
]


@cases("row", ROWS)
def test_hessian_is_the_force_derivative_and_leaves_rigid_motions_free(row, baseline, check):
    system, solve = row.system(), row.forces
    n = len(system.numbers)
    hessian = np.reshape(row.hessian(system), (3 * n, 3 * n))
    check("asymmetry", abs(hessian - hessian.T), row.error, "eV/A^2")

    direction = np.random.default_rng(19).normal(size=(n, 3))
    direction /= np.linalg.norm(direction)
    step = 1e-3 * direction
    slope = (solve(system.moved(step), FORCE).forces - solve(system.moved(-step), FORCE).forces) / 2e-3
    check("slope", abs(hessian @ direction.ravel() + slope.ravel()), row.error, "eV/A^2")

    # A shift of the whole system changes no force: the acoustic sum rule.
    shifts = np.tile(np.eye(3), (n, 1))
    check("shift", abs(hessian @ shifts), row.error * np.sqrt(n), "eV/A^2")
    if system.cell is None:
        # A turn takes the forces with it, at rest or not.
        start = baseline(solve) if row.system is solve.system else solve(system, FORCE)
        for name, axis in zip("xyz", np.eye(3), strict=True):
            turned = hessian @ np.cross(axis, system.xyz).ravel()
            check(f"turn_{name}", abs(turned + np.cross(axis, start.forces).ravel()), 2 * row.error, "eV/A")
