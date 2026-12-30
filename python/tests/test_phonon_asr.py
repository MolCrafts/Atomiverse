"""Supercell acoustic sum rule against a four-site alternating spring ring."""

import math

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_VIB")

import atomiverse as atv

# Two C,Si cells, basis 0,a/2. Each vector link contributes k=2 eV/Å²
# and the diagonal shift is delta=0.5 eV/Å². Scalar secular equation
# (d - m1 λ)(d - m2 λ) = 2(k+t)^2 (1+c), c=cos(2πq), d=2k+delta-t(1+c).
# t=0 raw or delta/4 projected. Roots at q=0,1/4,1/2 from Python 3.12.3
# math.sqrt with IUPAC 2013 masses. CODATA 2014, doi:10.1103/RevModPhys.88.035009.
RAW = np.array(
    [
        [0.024694691387806847, 0.5101897530788382],
        [0.07979723963727563, 0.4550872048293694],
        [0.16022787965105928, 0.37465656481558574],
    ]
)
PROJECTED = np.array(
    [
        [0.0, 0.5051686419962759],
        [0.06600809719674054, 0.4540184460347199],
        [0.16022787965105928, 0.37465656481558574],
    ]
)
FACTOR = math.sqrt(1.6021766208e-19 / (1e-20 * (1e-3 / 6.022140857e23))) / (2 * math.pi * 299792458 * 100)
MASS = np.repeat([12.011, 28.085] * 2, 3)
ZERO = 1e-12 * 4.5 / MASS.min()


def unit_cell(numbers=(6, 14), *, distorted=False, species=True):
    unit = molpy.Frame()
    unit.meta["units_style"] = "metal"
    unit.box = molpy.Box.ortho([4096.0 if distorted else 8.0, 20.0, 20.0])
    atoms = molpy.Block()
    if distorted:
        # Straddle a power of two so FD rounding differs between neighbors.
        atoms.insert("x", np.array([2044.0, 2048.17, 2052.0]))
        atoms.insert("y", np.array([0.0, 0.3, 0.0]))
    else:
        atoms.insert("x", 4.0 * np.arange(len(numbers)))
        atoms.insert("y", np.zeros(len(numbers)))
    atoms.insert("z", np.zeros(len(numbers)))
    if species:
        atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    atoms.insert("mass", np.ones(len(numbers)))  # ignored in favor of atomic numbers
    unit["atoms"] = atoms
    return unit


def ring(row):
    return np.kron([np.roll(row, i) for i in range(4)], np.eye(3))


def check_roots(w, expected):
    values = w * abs(w) / FACTOR**2
    expected = np.repeat(expected, 3, axis=-1)
    zero = expected == 0
    np.testing.assert_allclose(values[zero], 0, atol=ZERO)
    np.testing.assert_allclose(values[~zero], expected[~zero], rtol=1e-8, atol=0)


@pytest.mark.parametrize("options", [{}, {"acoustic_sum_rule": False}, {"acoustic_sum_rule": True}])
def test_run_from_cartesian_ring(options):
    unit = unit_cell()
    driver = atv.vibration.Phonon(na=2, **options)
    project = options.get("acoustic_sum_rule", False)
    assert driver.acoustic_sum_rule is project
    with pytest.raises(AttributeError):
        driver.acoustic_sum_rule = False
    raw = ring([4.5, -2, 0, -2])
    matrix = np.empty((12, 24))[:, ::-2]
    matrix[:] = raw
    result = driver.run_from_cartesian(unit, matrix)
    np.testing.assert_array_equal(matrix, raw)
    np.testing.assert_array_equal(unit["atoms"]["x"], [0, 4])
    matrix[:] = 0
    expected = ring([4.375, -2.125, -0.125, -2.125]) if project else raw
    assert (result.n_unit, result.n_atoms, result.na, result.nb, result.nc) == (2, 4, 2, 1, 1)
    np.testing.assert_array_equal(result.hessian, expected)
    np.testing.assert_array_equal(result.hessian, result.hessian.T)
    if project:
        assert abs(result.hessian.reshape(12, 4, 3).sum(axis=1)).max() <= 1e-12 * abs(raw).max()

    roots = PROJECTED if project else RAW
    folded = np.sort(roots[[0, 2]].ravel())
    check_roots(result.frequencies, folded)
    modes = result.normal_modes
    dyn = expected / np.sqrt(np.outer(MASS, MASS))
    np.testing.assert_allclose(modes.T @ modes, np.eye(12), rtol=0, atol=1e-12)
    np.testing.assert_allclose(dyn @ modes, modes * np.repeat(folded, 3), rtol=0, atol=ZERO)
    negative = driver.run_from_cartesian(unit, -raw)
    check_roots(negative.frequencies, -folded[::-1])
    result.hessian[:] = 0
    path = atv.vibration.PhononDispersion()
    path.set_qfrac([[q, 0, 0] for q in (0, 0.25, -0.25, 0.5)])
    bands = path.compute(result, unit)
    check_roots(bands.frequencies_cm, roots[[0, 1, 1, 2]])
    if project:
        # An implementation interpolating raw IFCs would miss this off-grid root.
        assert abs(bands.frequencies_cm[1, 0] ** 2 / FACTOR**2 - RAW[1, 0]) > 0.01


def test_run_from_cartesian_centers_dense_periodic_curvature():
    # For each axis P vvᵀ P = (Pv)(Pv)ᵀ, with Pv alternating between ±0.15.
    v = np.tile([1.0, 0.7], 256)
    raw = np.kron(np.outer(v, v), np.eye(3))
    driver = atv.vibration.Phonon(4, 8, 8, acoustic_sum_rule=True)
    h = driver.run_from_cartesian(unit_cell(), raw).hessian
    np.testing.assert_array_equal(h, h.T)
    assert abs(h.reshape(1536, 512, 3).sum(axis=1)).max() <= 1e-12 * abs(raw).max()
    np.testing.assert_allclose(h[0, ::3], np.tile([0.0225, -0.0225], 256), rtol=1e-12, atol=0)


@pytest.mark.parametrize("site", [0, 6])
def test_compute_averages_projected_origins(site):
    unit = unit_cell()
    h = ring([4, -2, 0, -2])
    h[site, site] += 0.5
    path = atv.vibration.PhononDispersion()
    path.set_qfrac([[q, 0, 0] for q in (0, 0.25, 0.5)])
    result = atv.vibration.Phonon(na=2, acoustic_sum_rule=True).run_from_cartesian(unit, h)
    w = path.compute(result, unit).frequencies_cm
    roots = w * abs(w) / FACTOR**2
    np.testing.assert_allclose(roots[0, :3], 0, atol=ZERO)

    # The x perturbation is 0.5 uuᵀ with u=(3,-1,-1,-1)/4 up to translation.
    # Averaging its two origins adds 1/16 to the Γ spring and 1/4 to C at X.
    # At q=1/4 the same-species intercell terms vanish and |C_CS|²=2(2+1/32)².
    mc, ms = MASS[0], MASS[3]
    inv_mass = 1 / mc + 1 / ms
    np.testing.assert_allclose(roots[0, 3:], np.array([4, 4, 4.0625]) * inv_mass, rtol=1e-8, atol=0)
    a, b = 4.15625 / mc, 4.03125 / ms
    split = math.hypot((a - b) / 2, math.sqrt(2 / (mc * ms)) * 2.03125)
    mid = (a + b) / 2
    half = 2 * inv_mass
    gap = math.hypot(2 / mc - 2 / ms, math.sqrt(8 / (mc * ms)))
    expected = sorted([half - gap, half + gap] * 2 + [mid - split, mid + split])
    np.testing.assert_allclose(roots[1], expected, rtol=1e-8, atol=0)
    np.testing.assert_allclose(roots[2], [4 / ms] * 3 + [4 / mc] * 2 + [4.25 / mc], rtol=1e-8, atol=0)

    # Raw interpolation samples only the home cell, even for inequivalent origins.
    raw = atv.vibration.Phonon(na=2).run_from_cartesian(unit, h)
    x = path.compute(raw, unit).frequencies_cm[2, -1]
    assert x**2 / FACTOR**2 == pytest.approx((4.5 if site == 0 else 4) / mc, rel=1e-8)


def test_run_from_cartesian_preserves_compliant_ifcs():
    driver = atv.vibration.Phonon(na=2, acoustic_sum_rule=True)
    exact = ring([4, -2, 0, -2])
    np.testing.assert_array_equal(driver.run_from_cartesian(unit_cell(), exact).hessian, exact)


def test_run_from_cartesian_rejects_invalid_input():
    with pytest.raises(TypeError):
        atv.vibration.Phonon(2, 1, 1, True)
    driver = atv.vibration.Phonon(na=2, acoustic_sum_rule=True)
    unit = unit_cell()
    with pytest.raises(ValueError, match="3N"):
        driver.run_from_cartesian(unit, np.eye(6))
    with pytest.raises(TypeError):
        driver.run_from_cartesian(unit, np.eye(12, dtype=np.float32))
    for bad in (np.triu(np.ones((12, 12))), np.full((12, 12), np.nan), np.full((12, 12), np.inf)):
        with pytest.raises(ValueError, match="finite and symmetric"):
            driver.run_from_cartesian(unit, bad)
    with pytest.raises(ValueError, match=r"unsupported atomic number Z=43\b"):
        driver.run_from_cartesian(unit_cell((6, 43)), np.eye(12))
    with pytest.raises(ValueError, match="atomic_number"):
        driver.run_from_cartesian(unit_cell(species=False), np.eye(12))
    with pytest.raises(ValueError, match="index range"):
        atv.vibration.Phonon(65536, 65536).run_from_cartesian(unit, np.eye(12))


@needs("ATV_BUILD_POTENTIALS")
@pytest.mark.skipif(not hasattr(atv.vibration.Phonon, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")
def test_run_projects_symmetrized_displacements():
    unit = unit_cell((6, 14, 6), distorted=True)

    def configured(project):
        driver = atv.vibration.Phonon(na=2, acoustic_sum_rule=project)
        driver.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 8.5))
        driver.set_neighbor(atv.neighbor.NeighborList(8.5, 0.3))
        return driver

    raw = configured(False).run(unit).hessian
    driver = configured(True)
    supplied = driver.run_from_cartesian(unit, raw)
    actual = driver.run(unit)
    assert np.max(abs(raw - supplied.hessian)) > 1e-12 * np.max(abs(raw))
    np.testing.assert_allclose(actual.hessian, supplied.hessian, rtol=0, atol=1e-12 * np.max(abs(raw)))
    np.testing.assert_array_equal(actual.hessian, actual.hessian.T)
    assert abs(actual.hessian.reshape(18, 6, 3).sum(axis=1)).max() <= 1e-12 * np.max(abs(raw))
    repeated = driver.run(unit)
    np.testing.assert_allclose(repeated.hessian, supplied.hessian, rtol=0, atol=1e-12 * np.max(abs(raw)))
