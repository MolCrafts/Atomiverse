"""Hartree-Fock as the evaluator of ``MD(device="cuda")``."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from atomiverse._binding import _cpp, extension_available

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_HF")
if not extension_available() or not hasattr(_cpp, "_CudaMD"):
    pytest.skip("needs ATV_BUILD_CUDA", allow_module_level=True)

import atomiverse as atv


def _h2():
    atoms = {key: np.zeros(2) for key in ("x", "y", "vx", "vy", "vz")}
    atoms |= {"atomic_number": np.ones(2, dtype=np.uint32), "mass": np.full(2, 1.008), "z": np.array([0.0, 0.80])}
    frame = molpy.Frame({"atoms": atoms})
    frame.box = molpy.Box.cube(20)
    frame.meta["units_style"] = "metal"
    return frame


def _md(method):
    md = atv.md.MD(device="cuda", units="metal")
    md.set_evaluator(method)
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.0001))
    return md


@pytest.mark.parametrize("name", ["CudaRHF", "CudaUHF"])
def test_run_integrates_the_forces_of_the_method(name):
    def make():
        spins = (1, 1) if name == "CudaUHF" else ()
        return getattr(atv.scf, name)("STO-3G", *spins, tol=1e-10)

    reference = _h2()
    expected = make().calc_forces(reference)
    frame = _h2()
    md = _md(make())
    md.run(frame, 0)
    total = frame.meta["energy"]
    assert total == pytest.approx(reference.meta["energy"], abs=1e-6)
    np.testing.assert_allclose(frame["atoms"]["fz"], expected[:, 2], atol=1e-4)
    assert abs(expected[0, 2]) > 0.1
    md.run(frame, 40)
    assert frame.meta["kinetic"] > 1e-3
    assert frame.meta["energy"] + frame.meta["kinetic"] == pytest.approx(total, abs=1e-3)


def test_calc_energy_of_a_mounted_method_leaves_the_forces():
    method = atv.scf.CudaRHF("STO-3G")
    _md(method).run(_h2(), 0)
    frame = _h2()
    frame["atoms"].insert("fz", np.array([7.0, 8.0]))
    method.calc_energy(frame)
    np.testing.assert_array_equal(frame["atoms"]["fz"], [7.0, 8.0])


def test_set_evaluator_names_the_methods_with_forces_on_the_device():
    with pytest.raises(TypeError, match=r"CUDA MD does not support CudaRKS.*CudaRHF"):
        _md(atv.scf.CudaRKS("STO-3G", "LSDA"))


def test_set_evaluator_requires_a_method_of_the_same_device():
    with pytest.raises(ValueError, match="same device"):
        atv.md.MD(device="cpu").set_evaluator(atv.scf.CudaRHF("STO-3G"))
