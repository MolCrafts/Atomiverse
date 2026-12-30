"""Directional Γ limits of a neutral Na/Cl vector spring in a 5 Å cube."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_VIB")

import atomiverse as atv

# Gonze & Lee, Phys. Rev. B 55, 10355 (1997), scalar calculation in Python 3.12.3.
# IUPAC 2013 masses 22.98976928 and 35.45 u, CODATA 2014, 1 Å = 1.8897261245650618 bohr.
# k S and 4π S |Bᵀd|²/(Ω dᵀεd) in atomic units, S = 1/m_Na + 1/m_Cl.
CM_PER_AU = 219474.63111558533
TO2 = 8.09616102829325e-7
ISO = 1.4650107018533206e-7
B = np.array([[2.0, 1, 0], [0, 3, 0], [0, 0, 1]])
EPS = np.array([[4.0, 1, 0], [1, 5, 0], [0, 0, 6]])
DIRECTIONS = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -1, 0]])
# Hand contractions for the five directions give 5/4, 9/5, 1/6, 20/11, 8/7.
SHIFTS = np.array(
    [7.325053509266603e-7, 1.054807705334391e-6, 9.766738012355471e-8, 1.0654623286205968e-6, 6.697191779900894e-7]
)
SPRING = np.kron([[2.0, -2], [-2, 2]], np.eye(3))


def cell(numbers=(11, 17)):
    unit = molpy.Frame()
    unit.meta["units_style"] = "metal"
    unit.box = molpy.Box.ortho([5.0] * 3)
    atoms = molpy.Block()
    for axis in "xyz":
        atoms.insert(axis, 2.5 * np.arange(len(numbers)))
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    unit["atoms"] = atoms
    return unit


def check_squared(w, expected):
    values = w * abs(w) / CM_PER_AU**2
    assert values.shape == expected.shape
    assert np.all(abs(values - expected) <= np.maximum(1e-12, 1e-8 * abs(expected)))
    return values


@pytest.mark.parametrize(
    "tensor,eps,shift",
    [(np.eye(3), 4 * np.eye(3), np.full(5, ISO)), (B, EPS, SHIFTS), (np.zeros_like(B), EPS, np.zeros(5))],
)
def test_directional_splitting(tensor, eps, shift):
    unit = cell()
    result = atv.vibration.Phonon().run_from_cartesian(unit, SPRING)
    path = atv.vibration.PhononDispersion()
    analytic = check_squared(result.frequencies, np.array([0.0, 0, 0, TO2, TO2, TO2]))
    expected = np.zeros((5, 6))
    expected[:, 3:] = TO2
    expected[:, 5] += shift
    for scale in (1.0, -1e200, 1e-200):
        rows = path.gamma_frequencies_cm(
            result, unit, directions=scale * DIRECTIONS, born_charges=[tensor, -tensor], dielectric=eps
        )
        values = check_squared(rows, expected)
        assert np.all(abs(values[:, 5] - analytic[5] - shift) <= np.maximum(1e-12, 1e-8 * shift))


def test_reversing_direction_preserves_the_longitudinal_split():
    unit = cell()
    result = atv.vibration.Phonon().run_from_cartesian(unit, SPRING)
    w = atv.vibration.PhononDispersion().gamma_frequencies_cm(
        result,
        unit,
        directions=[[1, 2, 3], [-1, -2, -3]],
        born_charges=[np.eye(3), -np.eye(3)],
        dielectric=4 * np.eye(3),
    )
    squared = w * abs(w)
    scale = result.frequencies[-1] ** 2
    assert np.all(abs(squared[0] - squared[1]) / scale <= 1e-12)
    assert np.all(abs(squared[:, 3:5] / scale - 1) <= 1e-12)
    assert np.all(squared[:, 5] > scale)


def test_oblique_projection_mixes_unequal_optical_modes():
    unit = cell()
    h = np.kron([[1, -1], [-1, 1]], np.diag([1.0, 3.0, 6.0]))
    result = atv.vibration.Phonon().run_from_cartesian(unit, h)
    w = atv.vibration.PhononDispersion().gamma_frequencies_cm(
        result, unit, directions=[[1, 0, 0]], born_charges=[B, -B], dielectric=EPS
    )
    # Bᵀx = (2, 1, 0), εxx = 4. The xy block gains ISO times [[4, 2], [2, 1]].
    xx, yy = TO2 / 2 + 4 * ISO, 1.5 * TO2 + ISO
    center = (xx + yy) / 2
    radius = np.hypot((xx - yy) / 2, 2 * ISO)
    check_squared(w, np.array([[0.0, 0, 0, center - radius, center + radius, 3 * TO2]]))


@pytest.mark.parametrize("project", [False, True])
def test_origin_convention_and_path_independence(project):
    unit = cell()
    # Two inequivalent origins with compliant springs k=1 and 3. The raw
    # home-cell block has k=1 and the projected origin average has k=2.
    h = np.kron(np.diag([0.5, 1.5]), SPRING)
    result = atv.vibration.Phonon(na=2, acoustic_sum_rule=project).run_from_cartesian(unit, h)
    path = atv.vibration.PhononDispersion()
    path.set_qfrac([[0, 0, 0], [0.25, 0, 0]])
    before = path.compute(result, unit)
    optical = TO2 if project else TO2 / 2
    expected = np.array([[0.0, 0, 0, optical, optical, optical]])
    check_squared(before.frequencies_cm[:1], expected)
    expected[0, 5] += SHIFTS[0]
    born = np.stack([B, -B])
    data = (DIRECTIONS[:1], born, EPS)
    saved = [x.copy() for x in data]
    for _ in range(2):
        w = path.gamma_frequencies_cm(result, unit, directions=data[0], born_charges=born, dielectric=EPS)
        check_squared(w, expected)
    for x, original in zip(data, saved, strict=True):
        np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(path.qfrac, before.qfrac)
    np.testing.assert_array_equal(path.compute(result, unit).frequencies_cm, before.frequencies_cm)
    np.testing.assert_array_equal(result.hessian, h)
    np.testing.assert_array_equal(unit["atoms"]["x"], [0.0, 2.5])


def test_unstable_signed_roots():
    unit = cell()
    result = atv.vibration.Phonon().run_from_cartesian(unit, -SPRING)
    w = atv.vibration.PhononDispersion().gamma_frequencies_cm(
        result, unit, directions=[[0, 0, 1]], born_charges=[B, -B], dielectric=EPS
    )
    check_squared(w, np.array([[-TO2, -TO2, -TO2 + SHIFTS[2], 0, 0, 0]]))


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("directions", [], "at least one"),
        ("directions", [[0, 0, 0]], "nonzero"),
        ("directions", [[1, np.inf, 0]], "finite"),
        ("born_charges", [B], "per unit atom"),
        ("born_charges", [B, -B + np.diag([0, 0, 1e-9])], "sum to zero"),
        ("born_charges", [B, -B + np.diag([0, 0, np.nan])], "finite"),
        ("dielectric", np.tril(EPS), "symmetric"),
        ("dielectric", np.diag([4, 5, np.nan]), "finite"),
        ("dielectric", np.diag([4, 5, 0]), "positive definite"),
        ("dielectric", np.diag([4, 5, -1]), "positive definite"),
    ],
)
def test_invalid_response(field, value, reason):
    unit = cell()
    result = atv.vibration.Phonon().run_from_cartesian(unit, SPRING)
    options = {"directions": [[1, 0, 0]], "born_charges": [B, -B], "dielectric": EPS}
    options[field] = value
    with pytest.raises(ValueError, match=reason):
        atv.vibration.PhononDispersion().gamma_frequencies_cm(result, unit, **options)


def test_wrong_unit_and_tensor_shapes():
    unit = cell()
    result = atv.vibration.Phonon().run_from_cartesian(unit, SPRING)
    gamma = atv.vibration.PhononDispersion().gamma_frequencies_cm
    with pytest.raises(ValueError, match="atom count"):
        gamma(result, cell((11,)), directions=DIRECTIONS, born_charges=[B, -B], dielectric=EPS)
    with pytest.raises(TypeError):
        gamma(result, unit, directions=DIRECTIONS, born_charges=[B, -B[:2]], dielectric=EPS)
    with pytest.raises(TypeError):
        gamma(result, unit, directions=DIRECTIONS, born_charges=[B, -B], dielectric=EPS[:2])
    with pytest.raises(TypeError):
        gamma(result, unit, directions=[[1, 0]], born_charges=[B, -B], dielectric=EPS)
