"""The Hessian is the derivative of the forces and knows the motions that cost nothing."""

from collections.abc import Callable
from dataclasses import dataclass

import atomiverse as atv
import numpy as np
from catalog import FORCE, Case, cases, method
from systems import MASS, System, argon_crystal, chain, water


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


def _check_supplied_ifc(system, h, check):
    supercell = system.frame()
    result = atv.vibration.Phonon().run_from_cartesian(supercell, h)
    mass = MASS[system.numbers[0]]
    unit = System(system.numbers[:4], system.xyz[:4], system.cell / 4, system.units)
    cells = np.indices((4, 4, 4)).reshape(3, -1).T
    path = atv.vibration.PhononDispersion()
    path.set_qfrac((cells / 4).tolist())
    bands = path.compute_from_cartesian(unit.frame(), supercell, h, 4, 4, 4, hessian_units=result.hessian_units)

    # The grid Fourier transform unitarily block-diagonalizes the periodic
    # extension of the home rows. Weyl bounds the effect of displacement
    # roundoff by the largest absolute row sum of the translation residual
    # divided by the common mass (also bounds its symmetric part by using
    # the larger of the row and column sums).
    offsets = (cells[None, :, :] - cells[:, None, :]) % 4
    indices = np.ravel_multi_index(offsets.transpose(2, 0, 1), (4, 4, 4))
    blocks = h.reshape(64, 12, 64, 12)
    periodic = blocks[0].transpose(1, 0, 2)[indices].transpose(0, 2, 1, 3).reshape(h.shape)
    residual = abs(h - periodic)
    bound = max(residual.sum(axis=0).max(), residual.sum(axis=1).max()) / mass
    # Include backward error of the two symmetric eigensolves, including
    # the three translations. Compare signed eigenvalues to avoid sqrt at zero.
    bound += len(h) * np.finfo(float).eps * np.linalg.norm(h, np.inf) / mass

    def spectrum(w):
        return np.sort((w * abs(w)).ravel()) / 521.4709003339824**2

    check("folding", abs(spectrum(bands.frequencies_cm) - spectrum(result.frequencies)), bound, "eV/A^2/amu")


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
    folding: Callable[[System, np.ndarray, Callable], None] | None = None

    @property
    def needs(self) -> tuple[str, ...]:
        return (*method(self.forces).needs, *self.extra)


ROWS = [
    Curvature("rhf-analytic", water, _rhf, "rhf", (), 1e-4),
    Curvature("mp2-analytic", water, _mp2, "mp2", (), 1e-4),
    Curvature("am1-displacements", water, _am1, "am1", ("ATV_BUILD_VIB",), 1e-3),
    Curvature("rrho-springs", chain, _rrho_springs, "rrho-springs", ("ATV_BUILD_VIB",), 1e-8),
    Curvature("lj-phonon", argon_crystal, _phonon, "lj", ("ATV_BUILD_VIB",), 1e-5),
    Curvature(
        "lj-phonon-asr", argon_crystal, lambda s: _phonon(s, acoustic_sum_rule=True), "lj", ("ATV_BUILD_VIB",), 1e-5
    ),
    Curvature("lj-phonon-supplied-ifc", argon_crystal, _phonon, "lj", ("ATV_BUILD_VIB",), 1e-5, _check_supplied_ifc),
    # Complex-step derivatives of the Si energy give directional errors of
    # 1.72e-6 and 4.29e-7 eV/Å² at h = 0.001 and 0.0005 Å on this crystal.
    Curvature("sw-phonon", method("sw").system, _sw_phonon, "sw", ("ATV_BUILD_VIB",), 2e-6),
]


@cases("row", ROWS)
def test_hessian_is_the_force_derivative_and_leaves_rigid_motions_free(row, baseline, check):
    system, solve = row.system(), method(row.forces)
    n = len(system.numbers)
    hessian = np.reshape(row.hessian(system), (3 * n, 3 * n))
    if row.folding is not None:
        row.folding(system, hessian, check)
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
