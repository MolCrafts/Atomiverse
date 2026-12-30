"""HF nuclear Hessians from the two public response drivers."""

import gc
from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import h2_frame, water_frame

# PySCF 2.15.1 RHF / UHF, def2-SVP, cart=False, MINAO, max_cycle=200,
# conv_tol=1e-11, conv_tol_grad=1e-8, conv_tol_cpscf=1e-12/3.
# O H H coordinates below in Å times 1.8897261245650618 for input in Bohr.
# e_tot and Hessian().kernel().transpose(0,2,1,3).reshape(9,9) in atomic units.
_DATA = Path(__file__).resolve().parents[2] / "tests/data/reference/hf_water_svp_hessian.npy"


@pytest.mark.parametrize("charge, energy", [(0, -75.95979397295355), (1, -75.56302475608027)])
def test_spherical_hessian_run(charge, energy):
    frame = water_frame()
    atoms = frame["atoms"]
    for axis, coord in zip("xyz", [[0.05, 0.03, -0.06], [0.02, 0.80, -0.72], [0.11, -0.47, -0.51]], strict=True):
        np.asarray(atoms[axis])[:] = coord
        atoms.insert("f" + axis, np.array([1.0, 2.0, 3.0]))
    ref = atv.scf.UHF("def2-SVP", 5, 4, charge=1, max_iter=200) if charge else atv.scf.RHF("def2-SVP", max_iter=200)
    ref.set_convergence(1e-11, 1e-8)
    ref.set_init_guess("minao")
    driver = (atv.scf.UHFHessian if charge else atv.scf.RHFHessian)(ref)
    del ref
    gc.collect()
    matrix = driver.run(frame)
    del driver
    gc.collect()
    assert matrix.shape == (9, 9) and matrix.dtype == np.float64
    assert np.isfinite(matrix).all()
    h = matrix / (27.211386245988 * 1.8897261245650618**2)
    np.testing.assert_allclose(h, h.T, atol=1e-10, rtol=0)
    np.testing.assert_allclose(h, np.load(_DATA)[charge], atol=1e-6 if charge else 2e-6, rtol=0)
    assert frame.meta["energy"] / 27.211386245988 == pytest.approx(energy, abs=1e-8, rel=0)
    for axis in "xyz":
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], [1.0, 2.0, 3.0])


# PySCF 2.15.1, neutral Cartesian STO-3G UHF, geometries below in Å
# converted to Bohr as above. MINAO, exact J/K, SCF settings below.
# UCPHF max_cycle=400, level_shift=0, each Krylov residual <= 1e-12.
# Concatenated Hessian.kernel().transpose(0,2,1,3).ravel() for CH2 and OH.
@pytest.mark.parametrize(
    "beta, energy, s2, entries",
    [
        (3, -38.43389947068611, 2.0201757831451683, slice(81)),
        (4, -74.36266919476726, 0.7532619423456777, slice(81, None)),
    ],
)
@pytest.mark.parametrize("memory", [0.0, 4000.0])
def test_uhf_hessian_cartesian_run(beta, energy, s2, entries, memory):
    if beta == 3:
        frame = water_frame()
        atoms = frame["atoms"]
        atoms["atomic_number"][0] = 6
        atoms["mass"][0] = 12.011
        for axis, coord in zip("xyz", [[0.0, 1.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.4, 0.4]], strict=True):
            np.asarray(atoms[axis])[:] = coord
            atoms.insert("f" + axis, np.array([1.0, 2.0, 3.0]))
    else:
        frame = h2_frame(0.97)
        frame["atoms"]["atomic_number"][0] = 8
        frame["atoms"]["mass"][0] = 15.999
    forces = [np.array(frame["atoms"]["f" + axis], copy=True) for axis in "xyz"]
    ref = atv.scf.UHF("STO-3G", 5, beta, max_iter=200)
    ref.set_max_memory_mb(memory)
    ref.set_init_guess("minao")
    ref.set_convergence(1e-12, 1e-10)
    ref.set_damping(0.0)
    ref.set_diis(8, 1)
    driver = atv.scf.UHFHessian(ref)
    matrix = driver.run(frame)
    assert ref.converged() and (ref.n_alpha, ref.n_beta) == (5, beta)
    assert ref.spin_square() == pytest.approx(s2, abs=1e-8, rel=0)
    del ref
    gc.collect()
    other = driver.run(frame)
    del driver
    gc.collect()
    n = 3 * len(forces[0])
    assert matrix.shape == (n, n) and matrix.dtype == np.float64
    assert not np.shares_memory(matrix, other)
    expected = np.load(_DATA.with_name("uhf_cartesian_hessian.npy"))[entries].reshape(n, n)
    for result in (matrix, other):
        assert np.isfinite(result).all()
        h = result / (27.211386245988 * 1.8897261245650618**2)
        np.testing.assert_allclose(h, expected, atol=1e-6, rtol=0)
        np.testing.assert_allclose(h, h.T, atol=1e-10, rtol=0)
    assert frame.meta["energy"] / 27.211386245988 == pytest.approx(energy, abs=1e-8, rel=0)
    for axis, initial in zip("xyz", forces, strict=True):
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], initial)
    if beta == 4:
        assert -2025 < frame.meta["energy"] < -2022
        assert 73 < matrix[2, 2] < 74
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-9, rtol=0)


def test_uhf_hessian_run_rejects_incomplete_scf():
    with pytest.raises(RuntimeError, match="did not converge"):
        atv.scf.UHFHessian(atv.scf.UHF("STO-3G", 1, 1, max_iter=1)).run(h2_frame())
