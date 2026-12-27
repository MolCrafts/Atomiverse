"""Standalone DFTB0 publication on a reused molpy Frame."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as av
from atomiverse._binding import require_cpp


@pytest.fixture
def frame():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([6, 8], dtype=np.uint32))
    atoms.insert("x", np.array([0.0, 1.2]))
    atoms.insert("y", np.array([0.0, 0.15]))
    atoms.insert("z", np.zeros(2))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(30.0)
    return frame


def test_device_selection(monkeypatch):
    native = require_cpp()
    assert type(av.DFTB0()) is type(av.DFTB0(device="cpu")) is native.DFTB0
    assert av.DFTB0().device == "cpu"
    with pytest.raises(ValueError, match="Unknown device"):
        av.DFTB0(device="unknown")
    monkeypatch.delattr(native, "_CudaDFTB0", raising=False)
    with pytest.raises(ValueError, match="CUDA binding .* unavailable"):
        av.DFTB0(device="cuda")


def test_forces_overwrites_and_publishes_one_result(frame):
    method = av.DFTB0(device="cpu")
    forces = method.forces(frame)
    assert forces.shape == (2, 3)
    energy, charges = method.last_energy(), method.last_charges()
    assert frame.meta["energy"] == energy < 0
    assert charges[0] > 0 > charges[1]
    np.testing.assert_array_equal(frame["atoms"]["charge"], charges)
    for key, column in zip(("fx", "fy", "fz"), forces.T):
        np.testing.assert_array_equal(frame["atoms"][key], column)
    frame.meta["energy"] = 42.0
    for key in ("fx", "fy", "fz", "charge"):
        frame["atoms"][key] = np.full(2, 42.0)
    np.testing.assert_allclose(method.forces(frame), forces, atol=1e-12, rtol=0)
    assert abs(frame.meta["energy"] - energy) < 1e-12
    np.testing.assert_allclose(frame["atoms"]["charge"], charges, atol=1e-12, rtol=0)


def test_run_preserves_forces_and_owned_results(frame):
    method = av.DFTB0()
    forces = method.forces(frame)
    charges = method.last_charges()
    previous = forces.copy(), charges.copy()
    frame["atoms"]["x"] = np.array([0.0, 1.35])
    method.run(frame)
    assert method.last_charges() != charges
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
    for key, column in zip(("fx", "fy", "fz"), previous[0].T):
        np.testing.assert_array_equal(frame["atoms"][key], column)
    method.forces(frame)
    np.testing.assert_array_equal(forces, previous[0])
    assert charges == previous[1]


def test_forces_rejects_coincident_atoms_without_publication(frame):
    method = av.DFTB0()
    method.forces(frame)
    frame["atoms"]["x"] = np.zeros(2)
    frame["atoms"]["y"] = np.zeros(2)
    frame.meta["energy"] = 42.0
    for key in ("fx", "fy", "fz", "charge"):
        frame["atoms"][key] = np.full(2, 42.0)
    with pytest.raises(ValueError, match="coincident"):
        method.forces(frame)
    assert frame.meta["energy"] == 42.0
    for key in ("fx", "fy", "fz", "charge"):
        np.testing.assert_array_equal(frame["atoms"][key], np.full(2, 42.0))


def test_evaluate_accepts_selected_method(frame):
    method = av.DFTB0(device="cpu")
    frame.meta["units_style"] = "metal"
    av.Evaluate(units="metal").set_evaluator(method).run(frame)
    assert frame.meta["energy"] == method.last_energy() < 0
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
    attached = np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])
    np.testing.assert_allclose(attached, method.forces(frame), atol=1e-10, rtol=0)


@pytest.mark.skipif(
    getattr(require_cpp(), "_cuda_precision", None) != "double",
    reason="requires the FP64 CUDA extension",
)
def test_cuda_forces_match_cpu_and_attach_to_evaluate(frame):
    cpu = av.DFTB0()
    method = av.DFTB0(device="cuda")
    # Reflection in the molecular plane makes Fz zero. Use the archived
    # numerical-zero criterion only there, then exercise every axis off plane.
    planar = cpu.forces(frame)
    actual = method.forces(frame)
    np.testing.assert_allclose(actual[:, :2], planar[:, :2], rtol=1e-9, atol=0)
    assert np.all(np.abs(planar[:, 2]) < 1e-10)
    np.testing.assert_allclose(actual[:, 2], planar[:, 2], rtol=0, atol=1e-9)
    frame["atoms"]["z"] = np.array([0.0, 0.12])
    expected = cpu.forces(frame)
    assert np.all(np.abs(expected) > 1e-10)
    assert method.device == "cuda"
    np.testing.assert_allclose(method.forces(frame), expected, rtol=1e-9, atol=0)
    method.run(frame)
    assert method.last_energy() == pytest.approx(cpu.last_energy(), rel=1e-9, abs=0)
    np.testing.assert_allclose(method.last_charges(), cpu.last_charges(), rtol=1e-9, atol=0)
    frame.meta["units_style"] = "metal"
    av.Evaluate(device="cuda", units="metal").set_evaluator(method).run(frame)
    assert frame.meta["energy"] == pytest.approx(cpu.last_energy(), rel=1e-9, abs=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], cpu.last_charges(), rtol=1e-9, atol=0)
    attached = np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])
    np.testing.assert_allclose(attached, expected, rtol=1e-9, atol=0)
