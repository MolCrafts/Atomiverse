"""Crystal spectra from a diatomic chain and zone folding in fcc argon."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_VIB", "ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut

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


def driver(na=4, nb=1):
    phonon = atv.vibration.Phonon(na=na, nb=nb)
    phonon.set_evaluator(LJCut(1.0, 64 / 1.2, 96.0))
    phonon.set_neighbor(NeighborList(96.0, 0.3))
    return phonon


def check_spectrum(actual, expected):
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    zero = expected == 0
    np.testing.assert_allclose(actual[zero], 0, atol=1e-4)
    np.testing.assert_allclose(actual[~zero], expected[~zero], rtol=1e-6, atol=0)


@pytest.mark.parametrize("n, expected", [(1, MONO), (2, ALTERNATING)])
def test_crystal_spectrum(n, expected):
    unit = chain(n)
    columns = {key: np.array(unit["atoms"][key]) for key in ("x", "y", "z", "atomic_number", "mass")}
    box = np.array(unit.box.matrix)
    result = driver().run(unit)
    assert isinstance(result, atv.vibration.PhononResult)
    assert (result.n_unit, result.n_atoms) == (n, 4 * n)
    assert (result.na, result.nb, result.nc) == (4, 1, 1)
    assert result.frequency_units == "cm^-1"
    assert result.hessian_units == "eV/Angstrom^2"
    assert result.hessian.shape == result.normal_modes.shape == (12 * n, 12 * n)
    # Gamma of four repeats folds q = 0, ±1/4, 1/2.
    check_spectrum(result.frequencies, sorted(expected[0] + 2 * expected[2] + expected[3]))
    path = atv.vibration.PhononDispersion()
    path.set_qfrac(Q)
    result.hessian[:] = 0  # exported arrays are independent copies
    bands = path.compute(result, unit)
    assert isinstance(bands, atv.vibration.PhononDispersionResult)
    assert (bands.n_atoms_unit, bands.n_branches) == (n, 3 * n)
    assert (bands.na, bands.nb, bands.nc) == (4, 1, 1)
    q, frequencies = bands.qfrac, bands.frequencies_cm
    del result, bands, path
    np.testing.assert_array_equal(q, Q)
    check_spectrum(frequencies, expected)
    for key, before in columns.items():
        np.testing.assert_array_equal(unit["atoms"][key], before)
    np.testing.assert_array_equal(unit.box.matrix, box)


def test_compute_from_cartesian_folds_argon_supercell():
    # The 64 commensurate q points must reproduce all 768 supercell modes.
    mass = 39.948
    basis = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    cells = np.indices((4, 4, 4)).reshape(3, -1).T
    xyz = (cells[:, None, :] + basis).reshape(-1, 3) * 5.3
    unit, supercell = molpy.Frame(), molpy.Frame()
    for frame, repeats, positions in ((unit, 1, xyz[:4]), (supercell, 4, xyz)):
        frame.meta["units_style"] = "metal"
        frame.box = molpy.Box.cube(5.3 * repeats)
        atoms = molpy.Block()
        for key, column in zip("xyz", positions.T, strict=True):
            atoms.insert(key, column.copy())
        atoms.insert("atomic_number", np.full(len(positions), 18, dtype=np.uint32))
        atoms.insert("mass", np.full(len(positions), mass))
        frame["atoms"] = atoms

    phonon = atv.vibration.Phonon()
    phonon.set_evaluator(LJCut(0.0104, 3.4, 8.5))
    phonon.set_neighbor(NeighborList(8.5, 0.3))
    h = phonon.run(supercell).hessian
    result = atv.vibration.Phonon().run_from_cartesian(supercell, h)
    path = atv.vibration.PhononDispersion()
    path.set_qfrac((cells / 4).tolist())
    bands = path.compute_from_cartesian(unit, supercell, h, 4, 4, 4, hessian_units=result.hessian_units)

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
        # CODATA 2014 conversion from cm^-1 to signed curvature in eV/Å²/amu.
        return np.sort((w * abs(w)).ravel()) / 521.4709003339824**2

    assert bands.frequencies_cm.shape == (64, 12)
    assert np.max(abs(spectrum(bands.frequencies_cm) - spectrum(result.frequencies))) <= bound


def test_configuration_and_path_errors():
    with pytest.raises(ValueError, match="supercell factors"):
        atv.vibration.Phonon(0)
    oversized = driver(65536, 65536)
    with pytest.raises(ValueError, match="index range"):
        oversized.run(chain(1))
    p = driver()
    result = p.run(chain(1))
    with pytest.raises(RuntimeError):
        p.set_neighbor(NeighborList(96.0, 0.3))
    with pytest.raises(RuntimeError):
        p.set_evaluator(LJCut(1.0, 64 / 1.2, 96.0))
    path = atv.vibration.PhononDispersion()
    with pytest.raises(TypeError):
        path.set_qfrac([[0, 1]])
    with pytest.raises(ValueError, match="finite"):
        path.set_qfrac([[0, np.inf, 0]])
    path.set_diamond_path(3)
    assert path.qfrac.shape == (11, 3)
    with pytest.raises(ValueError, match="atom count"):
        path.compute(result, chain(2))


def test_compute_complex_chain_modes():
    unit = chain(2)
    unit.box = molpy.Box.ortho([132.0, 256.0, 256.0])
    columns = {key: np.array(unit["atoms"][key]) for key in ("x", "y", "z", "atomic_number", "mass")}
    box = np.array(unit.box.matrix)
    phonon = atv.vibration.Phonon(4, 1, 1)
    phonon.set_evaluator(atv.potentials.pair.LJCut(1.0, 50.0, 96.0))
    phonon.set_neighbor(atv.neighbor.NeighborList(96.0, 0.3))
    result = phonon.run(unit)
    hessian = result.hessian
    path = atv.vibration.PhononDispersion()
    path.set_qfrac([[0.25, 0, 0]])
    with pytest.raises(TypeError):
        path.compute(result, unit, True)  # with_modes is keyword-only
    plain = path.compute(result, unit)
    assert plain.dynamical_matrices is plain.normal_modes is None
    bands = path.compute(result, unit, with_modes=True)
    d, v = bands.dynamical_matrices, bands.normal_modes
    for array in (d, v):
        assert array.dtype == np.complex128
        assert array.shape == (1, 6, 6)
        assert array.flags.c_contiguous
    with pytest.raises(AttributeError):
        bands.normal_modes = v
    bands.dynamical_matrices[:] = 0
    bands.normal_modes[:] = 0
    np.testing.assert_array_equal(d, bands.dynamical_matrices)
    np.testing.assert_array_equal(v, bands.normal_modes)
    np.testing.assert_array_equal(hessian, result.hessian)
    del bands, plain, path, result, phonon
    for key, before in columns.items():
        np.testing.assert_array_equal(unit["atoms"][key], before)
    np.testing.assert_array_equal(unit.box.matrix, box)
    # Longitudinal C–Si element in Hartree/Bohr²/amu from ComputeResolvesFiniteDisplacementLJModes.
    assert d[0, 0, 3] == pytest.approx(8.123790005817205e-7 - 1.32870179660493e-6j, rel=1e-8, abs=0)
    assert v.any()
