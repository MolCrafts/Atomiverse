"""DFTB3 hydrogen damping in clusters and lattices."""

from pathlib import Path

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
import molpy
from _dftb3 import _molecule
from _dftb3 import water as water


def test_hydrogen_damping_contract():
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    assert method.hydrogen_damping == 4.0
    with pytest.raises(AttributeError):
        method.hydrogen_damping = 3.5
    method.set_hydrogen_damping(3.5)
    for invalid in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="finite and positive"):
            method.set_hydrogen_damping(invalid)
        assert method.hydrogen_damping == 3.5
    mio = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.mio)
    mio.set_hydrogen_damping(None)
    with pytest.raises(ValueError, match="ThreeOb"):
        mio.set_hydrogen_damping(4.0)
    assert mio.hydrogen_damping is None


# DFTB+ 26.1, neutral restricted 3ob-3-1, 0 K, ThirdOrderFull, no dispersion,
# DivideAndConquer, SCC tolerance 1e-10 e, 200 iterations. HCorrection=Damping
# (4, 3.5) or absent. Coordinates below in Å. get_energy * 27.211386245988,
# get_gross_charges, -get_gradients * 27.211386245988 * 1.8897261245650618.
# Dimer array axes: exponent, (H, O) Hubbard derivative pair in Ha, then
# [energy in eV, six charges in e, atom-major xyz forces in eV/Å].
@pytest.mark.parametrize("variant, dh, do", [(0, -0.1857, -0.1575), (1, -0.1657, -0.1575), (2, -0.1857, -0.1375)])
def test_damping_water_dimer(variant, dh, do):
    data = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/dftb3_damping.npy")
    frame = _molecule(
        [8, 1, 1, 8, 1, 1],
        [
            [0.0, 0.0, 0.0],
            [0.98, 0.02, -0.03],
            [-0.26, 0.96, 0.12],
            [2.85, 0.08, -0.06],
            [3.16, 0.82, 0.48],
            [3.20, -0.72, 0.32],
        ],
    )
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    du = list(atv.semiempirical.k3obHubbardDerivsHa)
    du[1], du[8] = dh, do
    method.set_hubbard_derivatives(du)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    for step, row in enumerate((0, 1, 2, 0)):
        if step:
            method.set_hydrogen_damping((4.0, 3.5, None)[row])
        expected = data[row, variant]
        forces = method.calc_forces(frame)
        np.testing.assert_allclose(frame.meta["energy"], expected[0], rtol=0, atol=1e-5)
        np.testing.assert_allclose(frame["atoms"]["charge"], expected[1:7], rtol=0, atol=1e-5)
        np.testing.assert_allclose(forces, expected[7:].reshape(6, 3), rtol=0, atol=1e-4)
        result = method.calc_energy(frame)
        np.testing.assert_allclose(result.energy_ha * 27.211386245988, expected[0], rtol=0, atol=1e-5)
        np.testing.assert_allclose(frame.meta["energy"], expected[0], rtol=0, atol=1e-5)


def test_damping_neutral_h2():
    # Same DFTB+ 26.1 settings as the dimer, 0.74 Å, dU_H = -0.1857 Ha.
    frame = _molecule([1, 1], [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    method.set_hydrogen_damping(3.5)
    forces = method.calc_forces(frame)
    np.testing.assert_allclose(frame.meta["energy"], -18.246618609148758, atol=1e-5, rtol=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], [0.0, 0.0], atol=1e-5, rtol=0)
    fx = 0.10731694517048128
    np.testing.assert_allclose(forces, [[-fx, 0.0, 0.0], [fx, 0.0, 0.0]], atol=1e-4, rtol=0)
    method.calc_energy(frame)
    np.testing.assert_allclose(frame.meta["energy"], -18.246618609148758, atol=1e-5, rtol=0)


def test_damping_lattice_reuse(water):
    water.box = molpy.Box.cube(4.8)
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob, atv.semiempirical.DftbBoundary.lattice)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    original = method.calc_forces(water).copy()
    for exponent in (3.5, None):
        method.set_hydrogen_damping(exponent)
        assert np.max(np.abs(method.calc_forces(water) - original)) > 1e-4
    method.set_hydrogen_damping(4.0)
    np.testing.assert_allclose(method.calc_forces(water), original, atol=1e-9, rtol=0)
