"""Rigid translations cost no energy. The Hessian also gives the change in forces."""

from collections.abc import Callable
from dataclasses import dataclass

import atomiverse as atv
import numpy as np
from catalog import FORCE, Case, ElasticVibration, cases, method
from systems import System, argon_crystal, chain, water


def _rhf(system):
    return atv.scf.RHFHessian(atv.scf.RHF("6-31G*", tol=1e-12)).run(system.frame())


def _mp2(system):
    return atv.scf.MP2Hessian(atv.scf.MP2(atv.scf.RHF("6-31G*", tol=1e-12))).run(system.frame())


def _am1(system):
    driver = atv.vibration.Hessian()
    driver.set_evaluator(atv.semiempirical.AM1())
    return driver.run(system.frame()).hessian


def _rrho_springs(system, mobile=None):
    driver = atv.vibration.Hessian()
    driver.set_evaluator(atv.potentials.bond.Harmonic([0.0, 2.0], [0.0, 0.0]))
    frame = system.frame()
    if mobile is not None:
        fixed = np.ones(len(system.numbers), dtype=np.int32)
        fixed[list(mobile)] = 0
        frame["atoms"].insert("fixed", fixed)
        return driver.run_partial(frame).hessian
    return driver.run(frame).hessian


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
    mobile: tuple[int, ...] | None = None  # Frame rows, all axes

    @property
    def needs(self) -> tuple[str, ...]:
        return (*method(self.forces).needs, *self.extra)

    def translation_residual(self, hessian):
        # A shift of the whole system changes no force: the acoustic sum rule.
        n = hessian.shape[0] // 3
        shifts = np.tile(np.eye(3), (n, 1))
        return abs(hessian @ shifts), self.error * np.sqrt(n), "eV/A^2"


ROWS = [
    Curvature("rhf-analytic", water, _rhf, "rhf", (), 1e-4),
    Curvature("mp2-analytic", water, _mp2, "mp2", (), 1e-4),
    Curvature("am1-displacements", water, _am1, "am1", ("ATV_BUILD_VIB",), 1e-3),
    Curvature("partial-hessian", chain, _rrho_springs, "rrho-springs", ("ATV_BUILD_VIB",), 1e-8, (1, 2, 3)),
    Curvature("rrho-springs", chain, _rrho_springs, "rrho-springs", ("ATV_BUILD_VIB",), 1e-8),
    Curvature("lj-phonon", argon_crystal, _phonon, "lj", ("ATV_BUILD_VIB",), 1e-5),
    Curvature(
        "lj-phonon-asr", argon_crystal, lambda s: _phonon(s, acoustic_sum_rule=True), "lj", ("ATV_BUILD_VIB",), 1e-5
    ),
    # Complex-step derivatives of the Si energy give directional errors of
    # 1.72e-6 and 4.29e-7 eV/Å² at h = 0.001 and 0.0005 Å on this crystal.
    Curvature("sw-phonon", method("sw").system, _sw_phonon, "sw", ("ATV_BUILD_VIB",), 2e-6),
    ElasticVibration(),
]


@cases("row", ROWS)
def test_rigid_translations_cost_no_energy(row, baseline, check):
    if isinstance(row, Curvature):
        hessian = _check_hessian(row, baseline, check)
        if row.mobile is not None:
            return  # Anchors supply a restoring force under a uniform shift of the mobile rows.
        shift = row.translation_residual(hessian)
    else:
        shift = row.translation_residual()
    check("shift", *shift)


def _check_hessian(row, baseline, check):
    system, solve = row.system(), method(row.forces)
    n = len(system.numbers)
    selected = np.arange(n) if row.mobile is None else np.array(row.mobile)
    matrix = row.hessian(system) if row.mobile is None else row.hessian(system, row.mobile)
    hessian = np.reshape(matrix, (3 * len(selected), 3 * len(selected)))
    check("asymmetry", abs(hessian - hessian.T), row.error, "eV/A^2")

    direction = np.random.default_rng(19).normal(size=(n, 3))
    direction[np.setdiff1d(np.arange(n), selected)] = 0
    direction /= np.linalg.norm(direction)
    step = 1e-3 * direction
    slope = (solve(system.moved(step), FORCE).forces - solve(system.moved(-step), FORCE).forces) / 2e-3
    check("slope", abs(hessian @ direction[selected].ravel() + slope[selected].ravel()), row.error, "eV/A^2")

    if row.mobile is None and system.cell is None:
        # A turn takes the forces with it, at rest or not.
        start = baseline(solve) if row.system is solve.system else solve(system, FORCE)
        for name, axis in zip("xyz", np.eye(3), strict=True):
            turned = hessian @ np.cross(axis, system.xyz).ravel()
            check(f"turn_{name}", abs(turned + np.cross(axis, start.forces).ravel()), 2 * row.error, "eV/A")
    return hessian
