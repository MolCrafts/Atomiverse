"""Rigid translations cost no energy. The Hessian also gives the change in forces."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import atomiverse as atv
import numpy as np
from catalog import ElasticVibration, PolarSpectrum, cases, method
from methods.dftb3 import dftb3
from methods.pw import pw_mp3, silicon_pw
from methods.scf import _methylene, rhf_x2c, spherical_hf, uks_lsda, ump2
from model import FORCE, Case, Method, differenced, energy_only, evaluator
from systems import MASS, System, argon_crystal, chain, silicon_cell, water


def _rhf(system):
    return atv.scf.RHFHessian(atv.scf.RHF("6-31G*", tol=1e-12)).run(system.frame())


def _rhf_x2c(system):
    return atv.scf.RHFHessian(rhf_x2c()).run(system.frame())


def _rhf_svp(system):
    return atv.scf.RHFHessian(spherical_hf(False)).run(system.frame())


def _uhf_svp(system):
    return atv.scf.UHFHessian(spherical_hf(True)).run(system.frame())


def _triplet():
    ref = atv.scf.UHF("STO-3G", 5, 3, max_iter=200)
    ref.set_init_guess("minao")
    ref.set_convergence(1e-12, 1e-10)
    ref.set_diis(8, 1)
    ref.set_damping(0.0)
    return ref


def _uhf_triplet(system):
    return atv.scf.UHFHessian(_triplet()).run(system.frame())


def _mp2(system):
    return atv.scf.MP2Hessian(atv.scf.MP2(atv.scf.RHF("6-31G*", tol=1e-12))).run(system.frame())


def _ump2(system):
    return atv.scf.MP2Hessian(ump2()).run(system.frame())


def _dftb3(system):
    driver = atv.vibration.Hessian()
    driver.set_evaluator(dftb3())
    return driver.run(system.frame()).hessian


def _am1(system):
    driver = atv.vibration.Hessian()
    driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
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


_LJ_EPSILON, _LJ_SIGMA = 0.0104, 3.4  # eV, Å


def _lj_vibrations(driver, system):
    driver.set_evaluator(atv.potentials.pair.LJCut(_LJ_EPSILON, _LJ_SIGMA, 8.5))
    driver.set_neighbor(atv.neighbor.NeighborList(8.5, 0.3))
    return driver.run(system.frame())


def _phonon(system, *, acoustic_sum_rule=False):
    driver = atv.vibration.Phonon(acoustic_sum_rule=acoustic_sum_rule)
    return _lj_vibrations(driver, system).hessian


def _phonon_polarizations(system):
    # The first conventional cell of argon_crystal, in expand_supercell order.
    unit = replace(system, numbers=system.numbers[:4], xyz=system.xyz[:4], cell=system.cell / 4)
    result = _lj_vibrations(atv.vibration.Phonon(4, 4, 4), unit)
    cells = np.indices((4, 4, 4)).reshape(3, -1).T
    path = atv.vibration.PhononDispersion()
    path.set_qfrac((cells / 4).tolist())
    bands = path.compute(result, unit.frame(), with_modes=True)
    v, w = bands.normal_modes, bands.frequencies_cm
    # CODATA 2014 converts signed cm^-1 directly to eV/Å²/amu.
    roots = w * abs(w) / 521.4709003339824**2
    cartesian = MASS[18] * ((v * roots[:, None, :]) @ v.conj().transpose(0, 2, 1))
    # Undo the positive Fourier phase and expand H(R,S) = H(0,S-R).
    home = np.fft.fftn(cartesian.reshape(4, 4, 4, 12, 12), axes=(0, 1, 2), norm="forward")
    offsets = (cells[None, :, :] - cells[:, None, :]) % 4
    return np.real_if_close(home[tuple(offsets.transpose(2, 0, 1))]).transpose(0, 2, 1, 3)


def _lj_dimer():
    return System(np.array([1, 8]), np.array([[0.0, 0, 0], [3.2, 2.1, 1.3]]), units="metal")


def _heavy_dimer():
    r = 2 ** (1 / 6) * _LJ_SIGMA
    return System(np.array([26, 79]), np.array([[0.0, 0, 0], [r, 0, 0]]), units="metal")


def _mode_properties(system):
    result = _lj_vibrations(atv.vibration.Hessian(), system)
    masses = np.repeat([MASS[z] for z in system.numbers], 3)
    # Normalize independently so a common scale error in k and μ cannot cancel.
    u = result.normal_modes[:, 0] / np.sqrt(masses)
    u /= np.linalg.norm(u)
    stretch = result.force_constants[0] * np.outer(masses * u, masses * u) / result.reduced_masses[0] ** 2

    # Projection removes rotations. Away from equilibrium the central force
    # gives transverse curvature V'(r)/r in the relative coordinate.
    bond = system.xyz[1] - system.xyz[0]
    r = np.linalg.norm(bond)
    s = (_LJ_SIGMA / r) ** 6
    transverse = 24 * _LJ_EPSILON * s * (1 - 2 * s) / r**2 * (np.eye(3) - np.outer(bond, bond) / r**2)
    return stretch + np.block([[transverse, -transverse], [-transverse, transverse]])


def _dfpt_mp3(system):
    phonon = atv.pw.DfptPhonon()
    phonon.set_mixing(0.7)
    result = phonon.compute(pw_mp3(), system.frame())
    assert result.scf_converged and result.response_converged
    return result.force_constants


def _sw_phonon(system):
    driver = atv.vibration.Phonon()
    sw = atv.potentials.StillingerWeber("Si")
    driver.set_evaluator(sw)
    driver.set_neighbor(atv.neighbor.NeighborList(sw.neighbor_cutoff, 0.3))
    return driver.run(system.frame()).hessian


def _phonon_silicon():
    # Keep the first nucleus off the FFT origin. A common translation leaves
    # the bonds unchanged and avoids sampling a density minimum at the nucleus.
    system = silicon_cell()
    return system.moved(system.cell @ np.full(3, 1 / 128))


def _pw_phonon(system):
    frame = system.frame()
    driver = atv.vibration.Phonon()
    driver.set_evaluator(silicon_pw(frame.box.volume()))
    return driver.run(frame).hessian


def _silicon_pair():
    cell = silicon_cell()
    return replace(cell.doubled(cell.cell[:, 0]), cell=cell.cell * [2, 1, 1])


# Grid translation affects PBE curvature. Use the same dense charge grid for
# the responses and the two displaced force calculations.
_dfpt_pw = partial(silicon_pw, ecut_ry=12, density_factor=8)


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
    mobile: tuple[int, ...] | None = None  # Frame rows, all axes
    shift_error: float | None = None  # tighter bound for a co-moving grid [eV/Å²]

    @property
    def needs(self) -> tuple[str, ...]:
        return (*self.forces.needs, *self.extra)

    def translation_residual(self, hessian):
        # A shift of the whole system changes no force: the acoustic sum rule.
        n = hessian.shape[0] // 3
        shifts = np.tile(np.eye(3), (n, 1))
        bound = self.error * np.sqrt(n)
        if self.shift_error is not None:
            bound = min(bound, self.shift_error)
        return abs(hessian @ shifts), bound, "eV/A^2"


_dfpt_forces = replace(method("pw"), system=_silicon_pair, solve=evaluator(partial(_dfpt_pw, _silicon_pair().volume)))


class Gfn0Images(Case):
    """Wrapping a displacement leaves the molecular Hessian and its projected modes unchanged."""

    name = "gfn0-images"
    needs = ("ATV_BUILD_SEMIEMPIRICAL", "ATV_BUILD_NEIGHBOR", "ATV_BUILD_VIB")

    def check_images(self, check):
        # Oxygen lies on a face and the second hydrogen starts outside the cell.
        xyz = np.array([[0.0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
        system = System(np.array([8, 1, 1]), xyz, 20 * np.eye(3), units="metal")
        for skin in (0.3, 0.0):
            driver = atv.vibration.Hessian()
            driver.set_neighbor(atv.neighbor.NeighborList(22.0, skin))
            driver.set_evaluator(atv.semiempirical.GFN0())
            isolated = system.frame()
            isolated.box = None
            reference = driver.run(isolated)
            boxed = driver.run(system.frame())
            assert boxed.frequencies.shape == reference.frequencies.shape == (3,)
            assert boxed.hessian.shape == reference.hessian.shape == (9, 9)
            check(f"frequencies_{skin}", abs(boxed.frequencies - reference.frequencies), 1e-6, "cm^-1")
            check(f"hessian_{skin}", abs(boxed.hessian - reference.hessian), 1e-8, "eV/A^2")


ROWS = [
    Gfn0Images(),
    PolarSpectrum(),
    # The level-3 angular rule gives a ~0.035 eV/Å transverse rotation
    # residual in triplet O2. Translations carry the entire grid exactly.
    Curvature(
        "uks-lsda-hessian",
        method("uks-lsda-hessian").system,
        lambda s: atv.scf.Hessian(uks_lsda()).run(s.frame()),
        method("uks-lsda-hessian"),
        (),
        2e-2,
        shift_error=1e-7,
    ),
    # Force noise from the XC grid and a 1e-3 Å central difference.
    Curvature("dfpt", _silicon_pair, _dfpt, _dfpt_forces, (), 1e-3),
    Curvature("phonon", _phonon_silicon, _pw_phonon, method("pw"), ("ATV_BUILD_VIB",), 1e-3),
    Curvature("rhf-analytic", water, _rhf, method("rhf"), (), 1e-4),
    Curvature("rhf-svp-analytic", water, _rhf_svp, method("rhf-svp"), (), 1e-4),
    Curvature("rhf-x2c-analytic", water, _rhf_x2c, method("rhf-x2c"), (), 1e-4),
    Curvature("uhf-svp-analytic", water, _uhf_svp, method("uhf-svp"), (), 1e-4),
    Curvature(
        "uhf-triplet-analytic",
        _methylene,
        _uhf_triplet,
        replace(method("uhf-svp"), name="uhf-triplet", system=_methylene, solve=evaluator(_triplet)),
        (),
        1e-4,
    ),
    Curvature("mp2-analytic", water, _mp2, method("mp2"), (), 1e-4),
    Curvature("ump2-hessian", water, _ump2, method("ump2"), (), 1e-4),
    Curvature("am1-displacements", water, _am1, method("am1"), ("ATV_BUILD_VIB",), 1e-3),
    Curvature("dftb3-displacements", water, _dftb3, method("dftb3"), ("ATV_BUILD_VIB",), 1e-3),
    Curvature("partial-hessian", chain, _rrho_springs, method("rrho-springs"), ("ATV_BUILD_VIB",), 1e-8, (1, 2, 3)),
    Curvature("rrho-springs", chain, _rrho_springs, method("rrho-springs"), ("ATV_BUILD_VIB",), 1e-8),
    # r = √16.34 stays above 4 Å within √2 h. Each inverse power has its
    # largest fourth derivative radially, so the sum of the bounds is
    # 4ε [32760 (σ/4)^12 + 3024 (σ/4)^6] / 4^4 < 1 eV/Å⁴.
    # Projecting the three Cartesian stencil columns onto the bond costs
    # at most √3 in norm. Relative motion is at most √2, so the projected
    # and directional stencils together cost h² (√6 + (√2)^3) / 6
    # < 9e-7 eV/Å² for h = 0.001 Å.
    Curvature("mode-properties", _lj_dimer, _mode_properties, method("lj"), ("ATV_BUILD_VIB",), 1.5e-6),
    Curvature("lj-heavy-modes", _heavy_dimer, _mode_properties, method("lj"), ("ATV_BUILD_VIB",), 1e-5),
    Curvature("lj-phonon", argon_crystal, _phonon, method("lj"), ("ATV_BUILD_VIB",), 1e-5),
    Curvature(
        "lj-phonon-asr",
        argon_crystal,
        lambda s: _phonon(s, acoustic_sum_rule=True),
        method("lj"),
        ("ATV_BUILD_VIB",),
        1e-5,
    ),
    Curvature("lj-phonon-polarizations", argon_crystal, _phonon_polarizations, method("lj"), ("ATV_BUILD_VIB",), 1e-5),
    Curvature(
        "lj-phonon-supplied-ifc",
        argon_crystal,
        lambda s: atv.vibration.Phonon().run_from_cartesian(s.frame(), _phonon(s)).hessian,
        method("lj"),
        ("ATV_BUILD_VIB",),
        1e-5,
    ),
    # Complex-step derivatives of the Si energy give directional errors of
    # 1.72e-6 and 4.29e-7 eV/Å² at h = 0.001 and 0.0005 Å on this crystal.
    Curvature("sw-phonon", method("sw").system, _sw_phonon, method("sw"), ("ATV_BUILD_VIB",), 2e-6),
    Curvature("dfpt-mp3", method("mp3").system, _dfpt_mp3, method("mp3"), (), 1e-3),
    ElasticVibration(),
]


@cases("row", ROWS)
def test_rigid_translations_cost_no_energy(row, baseline, check):
    if isinstance(row, Gfn0Images):
        row.check_images(check)
        return
    if isinstance(row, Curvature):
        hessian = _check_hessian(row, baseline, check)
        if row.mobile is not None:
            return  # Anchors supply a restoring force under a uniform shift of the mobile rows.
        shift = row.translation_residual(hessian)
    else:
        shift = row.translation_residual()
    check("shift", *shift)


def _check_hessian(row, baseline, check):
    system, solve = row.system(), row.forces
    if isinstance(solve.solve, energy_only):
        solve = replace(solve, solve=differenced(solve.solve.energy))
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
