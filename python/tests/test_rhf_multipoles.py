"""Evaluate owns the observer and keeps its borrowed RHF alive."""

import gc

import atomiverse as av
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF")

from test_hf_bindings import h2_frame

KEYS = ("dipole", "quadrupole", "multipole_origin")


def test_set_evaluator_rejects_unsupported_and_duplicate_sources():
    driver = av.Evaluate(units="metal")
    with pytest.raises(ValueError, match="CPU RHF"):
        driver.set_evaluator(av.UHF("STO-3G", 1, 1), multipoles=True)
    with pytest.raises(ValueError, match="ECP"):
        driver.set_evaluator(av.RHF("def2-TZVPPD"), multipoles=True)
    driver.set_evaluator(av.RHF("STO-3G"), multipoles=True)
    with pytest.raises(ValueError, match="one multipole"):
        driver.set_evaluator(av.RHF("STO-3G"), multipoles=True)


def test_run_refreshes_opt_in_metadata_and_clears_it_on_nonconvergence():
    frame = h2_frame()
    frame.meta["units_style"] = "metal"
    av.Evaluate(units="metal").set_evaluator(av.RHF("STO-3G")).run(frame)
    assert all(key not in frame.meta for key in KEYS)
    driver = av.Evaluate(units="metal").set_evaluator(av.RHF("STO-3G"), multipoles=True)
    gc.collect()
    for shift in (0.0, 1.0):
        np.asarray(frame["atoms"]["z"])[:] += shift
        driver.run(frame)
        np.testing.assert_allclose(frame.meta["multipole_origin"], [0, 0, 0.37 + shift])
        np.testing.assert_allclose(frame.meta["dipole"], np.zeros(3), atol=1e-12)
        xx, xy, xz, yy, yz, zz = frame.meta["quadrupole"]
        np.testing.assert_allclose([xy, xz, yz, xx - yy, xx + yy + zz], 0, atol=1e-12)
        assert zz > 0
    # Move the second nucleus by one cell. RHF still sees the same molecule.
    np.asarray(frame["atoms"]["z"])[1] += 20.0
    previous = {key: frame.meta[key] for key in KEYS}
    driver.run(frame)
    for key in KEYS:
        np.testing.assert_allclose(frame.meta[key], previous[key], rtol=0, atol=1e-12)
    method = av.RHF("STO-3G", max_iter=1)
    av.Evaluate(units="metal").set_evaluator(method, multipoles=True).run(frame)
    assert not method.converged()
    assert all(key not in frame.meta for key in KEYS)


def test_run_rejects_ecp_added_after_registration_and_removes_old_moments():
    frame = h2_frame()
    frame.meta["units_style"] = "metal"
    method = av.RHF("STO-3G")
    driver = av.Evaluate(units="metal").set_evaluator(method, multipoles=True)
    driver.run(frame)
    assert all(key in frame.meta for key in KEYS)
    method.ecp = "def2-ECP"
    with pytest.raises(ValueError, match="ECP"):
        driver.run(frame)
    assert all(key not in frame.meta for key in KEYS)


def test_with_gradient_controls_nested_forces_without_changing_moments():
    method = av.RHF("STO-3G")
    moments = []
    for enabled in (None, False, True):
        if enabled is not None:
            assert method.with_gradient(enabled) is method
        frame = h2_frame()
        frame.meta["units_style"] = "metal"
        av.Evaluate(units="metal").set_evaluator(method, multipoles=True).run(frame)
        assert method.converged()
        moments.append(np.concatenate([frame.meta[key] for key in KEYS]))
        if enabled is False:
            np.testing.assert_array_equal(frame["atoms"]["fz"], 0)
        else:
            assert np.linalg.norm(frame["atoms"]["fz"]) > 0
    np.testing.assert_allclose(moments[1:], [moments[0]] * 2, atol=1e-12, rtol=0)


@pytest.fixture
def cuda_rhf():
    from atomiverse import scf

    if "CudaRHF" not in scf.__all__:
        pytest.skip("requires CUDA HF")
    return scf.CudaRHF


def test_cuda_run_refreshes_moments_and_can_disable_publication(cuda_rhf):
    method = cuda_rhf("STO-3G").with_multipoles()
    frame = h2_frame()
    frame.meta["units_style"] = "metal"
    for distance in (0.74, 1.0):
        np.asarray(frame["atoms"]["z"])[1] = distance
        method.run(frame)
        np.testing.assert_allclose(frame.meta["multipole_origin"], [0, 0, distance / 2])
        assert all(key in frame.meta for key in KEYS)
    fresh = h2_frame()
    fresh.meta["units_style"] = "metal"
    method.with_multipoles(False).run(fresh)
    assert all(key not in fresh.meta for key in KEYS)


@pytest.mark.parametrize("basis", ["STO-3G", "6-31G*", "def2-SVP"])
def test_cuda_run_matches_cpu_moments(basis, cuda_rhf):
    from test_scf import _make_frame

    results = []
    for cls in (av.RHF, cuda_rhf):
        frame = _make_frame(
            [8, 1, 1], [16, 1, 1], [(1, 2, 3), (1.4, 2.8, 3.4), (0.1, 2.1, 3.3)]
        )
        frame.meta["units_style"] = "metal"
        method = cls(basis, tol=1e-13, max_iter=200)
        if cls is av.RHF:
            method.with_gradient(False)
            method.conv_tol_dm = method.tol
        driver = av.Evaluate(device="cpu" if cls is av.RHF else "cuda", units="metal")
        driver.set_evaluator(method, multipoles=True).run(frame)
        results.append(np.concatenate([frame.meta[key] for key in KEYS]))
    np.testing.assert_allclose(*results, atol=1e-6, rtol=0)
    np.testing.assert_allclose(results[1], results[0], atol=0, rtol=1e-9)


def test_cuda_evaluate_refreshes_reflection_zeros(cuda_rhf):
    from test_scf import _h2o_pyscf_frame

    frame = _h2o_pyscf_frame()
    frame.meta["units_style"] = "metal"
    driver = av.Evaluate(device="cuda", units="metal")
    driver.set_evaluator(cuda_rhf("6-31G*", tol=1e-12, max_iter=200), multipoles=True)
    for shift in (0.0, 1.0):
        np.asarray(frame["atoms"]["z"])[:] += shift
        driver.run(frame)
        np.testing.assert_array_equal(frame.meta["dipole"][:2], 0)
        np.testing.assert_array_equal(np.asarray(frame.meta["quadrupole"])[[1, 2, 4]], 0)
