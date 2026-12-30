"""PySCF 2.15.1 FFTDF cell energies and forces, STO-3G, exxdiv='ewald'.

Full meshes at Gamma or ±1/4 along x, 1e-11 Ha, orbital norm 1e-8.
-grad.kernel() with the all-electron point limit [Z], 0, 0, [], 0.
get_pp equals get_nuc and bare-nucleus energy stencils confirm the sign.
"""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF")

_HA = 27.211386245988
_BOHR = 1 / 1.8897261245650618
_H2 = [[0.13, 0.28, 0.31], [0.42, 0.51, 1.66]]
_H4 = [[0.11, 0.23, 0.39], [0.55, 0.31, 1.87], [2.68, 2.03, 0.38], [3.03, 2.4, 2.31]]


def _frame(positions, length, numbers=None, units="electronic"):
    frame = molpy.Frame()
    frame.meta["units_style"] = units
    atoms = molpy.Block()
    for axis, col in zip("xyz", np.array(positions).T, strict=True):
        atoms.insert(axis, np.ascontiguousarray(col * _BOHR))
        atoms.insert("f" + axis, np.ones(len(positions)))
    atoms.insert("mass", np.ones(len(positions)))
    atoms.insert("atomic_number", np.asarray(numbers or [1] * len(positions), dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(length * _BOHR)
    return frame


@pytest.mark.parametrize(
    "nk,spin,energy,forces",
    [
        (
            1,
            0,
            -1.6584412257717998,
            [
                [-0.03855368878320547, -0.03055694463677884, -0.1772667061636271],
                [0.03855368878235678, 0.030556944636456126, 0.17726670616382045],
            ],
        ),
        (
            2,
            0,
            -1.4725858175676492,
            [
                [-0.014760210726216513, -0.023604942492936994, -0.14545578177844581],
                [0.014760210725067696, 0.023604942492376428, 0.14545578177871663],
            ],
        ),
        (
            1,
            2,
            -1.9626286942955866,
            [
                [0.009714977244994066, -0.00039441936859871407, -0.0110686797709037],
                [-0.024623727222009173, -0.019588085525575748, 0.03619141533416825],
                [-0.019713669733059793, -0.024606454636821026, -0.21914262071751675],
                [0.03462241971251086, 0.04458895953592422, 0.194019885154449],
            ],
        ),
        (
            2,
            4,
            -1.9037757843482483,
            [
                [0.012532030178977083, -0.000370242747333438, 0.019497117041360812],
                [-0.031581096051684104, -0.011887981982908101, -0.004814523255508907],
                [-0.028071371858153105, -0.038879184386515483, -0.22996850112561973],
                [0.047120437733395915, 0.05113740912176367, 0.2152859073394129],
            ],
        ),
    ],
)
def test_calc_forces_full_mesh(nk, spin, energy, forces):
    frame = _frame(_H4, 6) if spin else _frame(_H2, 4)
    method = atv.scf.KUHF("STO-3G", 3 * nk, nk, tol=1e-11, max_iter=150) if spin else atv.scf.KRHF("STO-3G", tol=1e-11)
    method.set_k_points(atv.scf.MonkhorstPack((nk, 1, 1), time_reversal=False))
    method.set_fft_mesh((47,) * 3 if spin else (31,) * 3)
    actual = method.calc_forces(frame)
    assert actual.shape == (len(forces), 3)
    np.testing.assert_allclose(actual * _BOHR / _HA, forces, rtol=0, atol=2e-6)
    np.testing.assert_allclose(actual.sum(axis=0) * _BOHR / _HA, 0, rtol=0, atol=2e-6)
    for d, axis in enumerate("xyz"):
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], actual[:, d])
    for key in ("energy", "energy_electronic"):
        assert frame.meta[key] / _HA == pytest.approx(energy, abs=1e-6)


def test_calc_forces_cartesian_p_at_fixed_quadrature():
    # PySCF 2.15.1, same settings, Gamma water. This coarse grid tests the
    # discrete derivative only. The large oxygen grid force must survive.
    xyz = [[2.7, 3.02, 2.34], [4.21, 3.0, 3.35], [1.25, 3.17, 3.44]]
    frame = _frame(xyz, 7, [8, 1, 1])
    method = atv.scf.KRHF("STO-3G", tol=1e-11)
    method.set_fft_mesh((35, 35, 35))
    expected = [
        [0.07919606443565468, -94.83562186672505, 222.20150829728126],
        [-0.007441261461798909, -0.021379903868015634, -0.09468641908316999],
        [0.004456517468118593, -0.02124514614003456, -0.09735030566977732],
    ]
    np.testing.assert_allclose(method.calc_forces(frame) * _BOHR / _HA, expected, rtol=0, atol=2e-6)


def test_calc_energy_preserves_force_columns():
    frame = _frame(_H2, 4)
    method = atv.scf.KRHF("STO-3G", tol=1e-11)
    assert method.fft_mesh is None
    assert method.calc_energy(frame).energy_ha == pytest.approx(-1.6584412257717998, abs=1e-6)
    for axis in "xyz":
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], np.ones(2))


def test_calc_forces_real_frame_keeps_return_in_ev_per_angstrom():
    frame = _frame(_H2, 4, units="real")
    forces = atv.scf.KRHF("STO-3G", tol=1e-11).calc_forces(frame)
    scale = 23.060547830619
    assert frame.meta["units_style"] == "real"
    assert forces[0, 2] * _BOHR / _HA == pytest.approx(-0.1772667061636271, abs=2e-6)
    np.testing.assert_allclose(frame["atoms"]["fz"], forces[:, 2] * scale)
    assert frame.meta["energy"] == pytest.approx(-1.6584412257717998 * _HA * scale)


def test_nested_accumulation():
    frame = _frame(_H2, 4, units="metal")
    driver = atv.Evaluate(units="metal")
    driver.set_evaluator(atv.scf.KRHF("STO-3G", tol=1e-11))
    driver.set_evaluator(atv.scf.KUHF("STO-3G", 1, 1, tol=1e-11))
    driver.run(frame)
    assert frame.meta["energy"] / _HA == pytest.approx(-2 * 1.6584412257717998, abs=2e-6)
    assert frame["atoms"]["fz"][0] * _BOHR / _HA == pytest.approx(-2 * 0.1772667061636271, abs=4e-6)


@pytest.mark.parametrize("unrestricted", [False, True])
def test_calc_forces_negative_ewald_weight(unrestricted):
    # PySCF 2.15.1 FFTDF, H2 in a 4 Bohr cube, shifted 8x1x1, 31^3.
    # KRHF and KUHF (8,8) agree to 14 decimals. Madelung = -1.11932887239271 Ha.
    frame = _frame(_H2, 4)
    method = atv.scf.KUHF("STO-3G", 8, 8, tol=1e-11) if unrestricted else atv.scf.KRHF("STO-3G", tol=1e-11)
    method.set_k_points(atv.scf.MonkhorstPack((8, 1, 1), time_reversal=False))
    method.set_fft_mesh((31,) * 3)
    forces = method.calc_forces(frame) * _BOHR / _HA
    assert method.converged()
    assert method.energy() == pytest.approx(-1.3990219195815108, abs=1e-6)
    expected = [
        [-0.0023522888839524886, -0.021791951904901463, -0.13762618157851902],
        [0.002352288882825085, 0.021791951904273826, 0.13762618157889067],
    ]
    np.testing.assert_allclose(forces, expected, rtol=0, atol=2e-6)


@pytest.mark.parametrize("unrestricted", [False, True])
@pytest.mark.parametrize("fft", [False, True])
def test_mesh_change_invalidates_solution_only_after_validation(unrestricted, fft):
    method = atv.scf.KUHF("STO-3G", 1, 1, tol=1e-11) if unrestricted else atv.scf.KRHF("STO-3G", tol=1e-11)
    method.set_fft_mesh((31,) * 3)
    result = method.calc_energy(_frame(_H2, 4))
    assert result.energy_ha == pytest.approx(-1.6584412257717998, abs=1e-6)
    if fft:
        with pytest.raises(ValueError, match="positive odd"):
            method.set_fft_mesh((32,) * 3)
        assert tuple(method.fft_mesh) == (31,) * 3
        method.set_fft_mesh((31,) * 3)
    else:
        with pytest.raises(ValueError, match="time_reversal"):
            method.set_k_points(atv.scf.MonkhorstPack((2, 1, 1)))
        assert tuple(method.k_points.mesh) == (1, 1, 1)
        method.set_k_points(atv.scf.MonkhorstPack(time_reversal=False))
    assert method.converged()
    assert method.energy() == result.energy_ha
    assert method.iterations() == result.iterations > 0
    if not unrestricted:
        assert method.occupations == [[2.0, 0.0]]

    if fft:
        method.set_fft_mesh((33,) * 3)
    else:
        method.set_k_points(atv.scf.MonkhorstPack((2, 1, 1), time_reversal=False))
    assert not method.converged()
    assert method.iterations() == 0
    assert method.energy() == 0
    if not unrestricted:
        assert method.occupations == []


@pytest.mark.parametrize("unrestricted", [False, True])
@pytest.mark.parametrize("nk,fft,k_axis", [(1, None, 36), (1, 31, 7), (2, 31, None)])
def test_unindexable_mesh_preserves_force_solution(unrestricted, nk, fft, k_axis):
    method = atv.scf.KUHF("STO-3G", nk, nk, tol=1e-11) if unrestricted else atv.scf.KRHF("STO-3G", tol=1e-11)
    method.set_k_points(atv.scf.MonkhorstPack((nk, 1, 1), time_reversal=False))
    if fft is not None:
        method.set_fft_mesh((fft,) * 3)
    method.calc_forces(_frame(_H2, 4))
    energy, iterations = method.energy(), method.iterations()
    assert method.converged() and iterations > 0

    # Exchange needs one grid per ordered pair of k points, even on a one-point grid.
    if k_axis is None:
        with pytest.raises(ValueError, match="index range"):
            method.set_fft_mesh((813,) * 3)
    else:
        with pytest.raises(ValueError, match="index range"):
            method.set_k_points(atv.scf.MonkhorstPack((k_axis,) * 3, time_reversal=False))

    assert tuple(method.k_points.mesh) == (nk, 1, 1)
    assert not method.k_points.time_reversal
    if fft is None:
        assert method.fft_mesh is None
    else:
        assert tuple(method.fft_mesh) == (fft,) * 3
    assert method.converged()
    assert method.energy() == energy
    assert method.iterations() == iterations
    if not unrestricted:
        assert method.occupations == [[2.0, 0.0]] * nk
