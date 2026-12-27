"""Public crystal spectra pinned by regressions/response/phonons/analytic_chain.py."""

import molpy
import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_VIB", "ATV_BUILD_POTENTIALS")

import atomiverse as av
from atomiverse._binding import _cpp
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut

DEVICES = ["cpu", "cuda"] if hasattr(_cpp, "_CudaHessian") else ["cpu"]

Q = [[q, 0, 0] for q in (0, 1 / 8, 1 / 4, 1 / 2)]
MONO = [
    [0, 0, 0],
    [2.9314551603409895, 2.9314551603409895, 6.665811188319797],
    [5.416622846227265, 5.416622846227265, 12.316813048946797],
    [7.660261491394556, 7.660261491394556, 17.418604059034475],
]
ALTERNATING = [
    [0, 0, 0, 6.472050654963578, 6.472050654963578, 14.716741450075746],
    [
        1.152949186602808,
        1.152949186602808,
        2.6216814405331856,
        6.368527918877832,
        6.368527918877832,
        14.481341972784891,
    ],
    [
        2.233510684905334,
        2.233510684905334,
        5.078761126587378,
        6.074443982853755,
        6.074443982853755,
        13.812626988644936,
    ],
    [
        3.5422643354418533,
        3.5422643354418533,
        5.416622846227265,
        5.416622846227265,
        8.054725024833031,
        12.316813048946797,
    ],
]


def chain(n):
    unit = molpy.Frame()
    unit.meta["units_style"] = "metal"
    unit.box = molpy.Box.ortho([64.0 * n, 256.0, 256.0])
    atoms = molpy.Block()
    atoms.insert("x", 64.0 * np.arange(n))
    atoms.insert("y", np.zeros(n))
    atoms.insert("z", np.zeros(n))
    atoms.insert("atomic_number", np.array([6, 14][:n], dtype=np.uint32))
    atoms.insert("mass", np.array([12.011, 28.085][:n]))
    unit["atoms"] = atoms
    return unit


def driver(na=4, nb=1, **options):
    phonon = av.Phonon(na=na, nb=nb, **options)
    phonon.set_evaluator(LJCut(1.0, 64 / 1.2, 96.0))
    phonon.set_neighbor(NeighborList(96.0, 0.3))
    return phonon


def check_spectrum(actual, expected, rtol=1e-6):
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    zero = expected == 0
    np.testing.assert_allclose(actual[zero], 0, atol=1e-4)
    np.testing.assert_allclose(actual[~zero], expected[~zero], rtol=rtol, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n, expected", [(1, MONO), (2, ALTERNATING)])
def test_crystal_spectrum(n, expected, device):
    unit = chain(n)
    columns = {
        key: np.array(unit["atoms"][key])
        for key in ("x", "y", "z", "atomic_number", "mass")
    }
    box = np.array(unit.box.matrix)
    result = driver(device=device).run(unit)
    assert isinstance(result, av.PhononResult)
    assert (result.n_unit, result.n_atoms) == (n, 4 * n)
    assert (result.na, result.nb, result.nc) == (4, 1, 1)
    assert result.frequency_units == "cm^-1"
    assert result.hessian_units == "eV/Angstrom^2"
    assert result.hessian.shape == result.normal_modes.shape == (12 * n, 12 * n)
    # Gamma of four repeats folds q = 0, ±1/4, 1/2.
    check_spectrum(
        result.frequencies, sorted(expected[0] + 2 * expected[2] + expected[3])
    )
    path = av.PhononDispersion(device=device)
    path.qfrac = Q
    result.hessian[:] = 0  # exported arrays are independent copies
    bands = path.compute(result, unit)
    assert isinstance(bands, av.PhononDispersionResult)
    assert (bands.n_atoms_unit, bands.n_branches) == (n, 3 * n)
    assert (bands.na, bands.nb, bands.nc) == (4, 1, 1)
    q, frequencies = bands.qfrac, bands.frequencies_cm
    del result, bands, path
    np.testing.assert_array_equal(q, Q)
    check_spectrum(frequencies, expected)
    for key, before in columns.items():
        np.testing.assert_array_equal(unit["atoms"][key], before)
    np.testing.assert_array_equal(unit.box.matrix, box)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n, expected", [(1, MONO), (2, ALTERNATING)])
def test_refined_force_constants(n, expected, device):
    # Diagonal entries of K from analytic_chain.py (Python 3.12.3).
    spring = np.diag(
        [0.003350315552562333, 0.0006479570338544173, 0.0006479570338544173]
    )
    count = 4 * n
    identity = np.eye(count)
    neighbors = np.roll(identity, 1, axis=1) + np.roll(identity, -1, axis=1)
    hessian = np.kron(2 * identity - neighbors, spring)
    folded = sorted(expected[0] + 2 * expected[2] + expected[3])
    unit = chain(n)
    path = av.PhononDispersion(device=device)
    path.qfrac = Q
    phonon = driver(device=device, displacement=2**-14, richardson=True)
    for _ in range(2):
        result = phonon.run(unit)
        actual = result.hessian
        vectors = result.normal_modes
        np.testing.assert_allclose(vectors.T @ vectors, np.eye(3 * count), atol=1e-12)
        # Compare eigenpairs without choosing a basis for degenerate subspaces.
        mass = np.repeat(np.tile([12.011, 28.085][:n], 4), 3)
        weighted = hessian / np.sqrt(np.outer(mass, mass))
        conversion = np.sqrt(1.6021766208e-19 * 1e20 * 6.022140857e23 * 1e3) / (
            2 * np.pi * 299792458 * 100
        )
        np.testing.assert_allclose(
            weighted @ vectors, vectors * (np.array(folded) / conversion) ** 2, atol=2e-13, rtol=0
        )
        if device == "cuda":
            cpu = driver(displacement=2**-14, richardson=True).run(unit)
            np.testing.assert_allclose(actual, cpu.hessian, atol=2e-13, rtol=0)
            nz = hessian != 0
            np.testing.assert_allclose(actual[nz], cpu.hessian[nz], atol=0, rtol=1e-9)
            check_spectrum(result.frequencies, [0] * 3 + list(cpu.frequencies[3:]), rtol=1e-9)
            reference = av.PhononDispersion()
            reference.qfrac = Q
            bands = reference.compute(cpu, unit).frequencies_cm
            bands[0, :3] = 0
            check_spectrum(path.compute(result, unit).frequencies_cm, bands, rtol=1e-9)
        np.testing.assert_allclose(actual, hessian, atol=2e-13, rtol=0)
        nonzero = hessian != 0
        np.testing.assert_allclose(actual[nonzero], hessian[nonzero], rtol=1e-9, atol=0)
        check_spectrum(result.frequencies, folded, rtol=1e-9)
        check_spectrum(path.compute(result, unit).frequencies_cm, expected, rtol=1e-9)


@pytest.mark.parametrize("step", [0, -0.1, np.inf, np.nan])
def test_invalid_displacement(step):
    with pytest.raises(ValueError, match="displacement"):
        av.Phonon(displacement=step)


def test_unsigned_image_fails_between_grid_points():
    # Using +3 instead of -1 cancels the +1 phase at q=1/8. The
    # Hermitian part then predicts the q=1/4 spectrum.
    q = Q[1][0]
    wrong = 2 - np.cos(2 * np.pi * q) - np.cos(6 * np.pi * q)
    unsigned = np.array(MONO[3]) * np.sqrt(wrong / 4)
    with pytest.raises(AssertionError):
        check_spectrum(unsigned, MONO[1])


@pytest.mark.parametrize("device", DEVICES)
def test_configuration_and_path_errors(device):
    with pytest.raises(ValueError):
        av.Phonon(0, device=device)
    oversized = driver(65536, 65536, device=device)
    with pytest.raises(ValueError, match="index range"):
        oversized.run(chain(1))
    p = driver(device=device)
    result = p.run(chain(1))
    with pytest.raises(RuntimeError):
        p.set_neighbor(NeighborList(96.0, 0.3))
    with pytest.raises(RuntimeError):
        p.set_evaluator(LJCut(1.0, 64 / 1.2, 96.0))
    path = av.PhononDispersion(device=device)
    with pytest.raises(TypeError):
        path.qfrac = [[0, 1]]
    with pytest.raises(ValueError, match="finite"):
        path.qfrac = [[0, np.inf, 0]]
    path.set_diamond_path(3)
    assert path.qfrac.shape == (11, 3)
    with pytest.raises(ValueError, match="atom count"):
        path.compute(result, chain(2))
