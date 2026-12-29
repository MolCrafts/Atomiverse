"""The Hessian is the derivative of the forces and knows the motions that cost nothing."""

from collections.abc import Callable
from dataclasses import dataclass

import atomiverse as atv
import numpy as np
from catalog import FORCE, POLAR_SPRING, Case, PolarSpectrum, cases, method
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
    driver = atv.vibration.Hessian()
    driver.set_evaluator(atv.potentials.bond.Harmonic([0.0, 2.0], [0.0, 0.0]))
    return driver.run(system.frame()).hessian


def _phonon(system, *, acoustic_sum_rule=False):
    driver = atv.vibration.Phonon(acoustic_sum_rule=acoustic_sum_rule)
    driver.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 8.5))
    driver.set_neighbor(atv.neighbor.NeighborList(8.5, 0.3))
    return driver.run(system.frame()).hessian


def _sw_phonon(system):
    driver = atv.vibration.Phonon()
    sw = atv.potentials.StillingerWeber("Si")
    driver.set_evaluator(sw)
    driver.set_neighbor(atv.neighbor.NeighborList(sw.neighbor_cutoff, 0.3))
    return driver.run(system.frame()).hessian


@dataclass(frozen=True)
class Curvature(Case):
    name: str
    system: Callable[[], System]
    hessian: Callable[[System], np.ndarray]
    forces: str  # the row of the catalogue with the same energy
    extra: tuple[str, ...]  # Hessian requirements in addition to those of the force calculation
    error: float  # [eV/Å²]

    @property
    def needs(self) -> tuple[str, ...]:
        return (*method(self.forces).needs, *self.extra)


ROWS = [
    POLAR_SPRING,
    Curvature("rhf-analytic", water, _rhf, "rhf", (), 1e-4),
    Curvature("mp2-analytic", water, _mp2, "mp2", (), 1e-4),
    Curvature("am1-displacements", water, _am1, "am1", ("ATV_BUILD_VIB",), 1e-3),
    Curvature("rrho-springs", chain, _rrho_springs, "rrho-springs", ("ATV_BUILD_VIB",), 1e-8),
    Curvature("lj-phonon", argon_crystal, _phonon, "lj", ("ATV_BUILD_VIB",), 1e-5),
    Curvature(
        "lj-phonon-asr", argon_crystal, lambda s: _phonon(s, acoustic_sum_rule=True), "lj", ("ATV_BUILD_VIB",), 1e-5
    ),
    # Complex-step derivatives of the Si energy give directional errors of
    # 1.72e-6 and 4.29e-7 eV/Å² at h = 0.001 and 0.0005 Å on this crystal.
    Curvature("sw-phonon", method("sw").system, _sw_phonon, "sw", ("ATV_BUILD_VIB",), 2e-6),
]


@cases("row", (row for row in ROWS if isinstance(row, Curvature)))
def test_hessian_is_the_force_derivative_and_leaves_rigid_motions_free(row, baseline, check):
    system, solve = row.system(), method(row.forces)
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


@cases("row", (row for row in ROWS if isinstance(row, PolarSpectrum)))
def test_neutral_polar_correction_leaves_rigid_translations_free(row, check):
    unit = row.system.frame()
    h = np.kron([[2.0, -2.0], [-2.0, 2.0]], np.eye(3))
    result = atv.vibration.Phonon().run_from_cartesian(unit, h)
    w = atv.vibration.PhononDispersion().gamma_frequencies_cm(
        result,
        unit,
        directions=[[1, 2, 3], [-1, -2, -3]],
        born_charges=[np.eye(3), -np.eye(3)],
        dielectric=4 * np.eye(3),
    )
    # Compare squared frequencies so acoustic roundoff stays linear.
    squared = w * abs(w)
    scale = result.frequencies[-1] ** 2
    check("translation", abs(squared[:, :3]) / scale, 1e-12, "1")
    check("reversal", abs(squared[0] - squared[1]) / scale, 1e-12, "1")
    check("transverse", abs(squared[:, 3:5] / scale - 1), 1e-12, "1")
    check("positive_split", (squared[:, 5] <= scale).astype(float), 0, "1")
