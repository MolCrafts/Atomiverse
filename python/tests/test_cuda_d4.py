"""Python boundary for isolated CUDA D4."""

import numpy as np
import pytest
from test_scf import _make_frame

import atomiverse as av
from atomiverse._binding import _cpp

pytestmark = pytest.mark.skipif(
    not hasattr(_cpp, "CudaRHF"), reason="extension built without CUDA HF"
)


def test_constructor():
    from atomiverse.scf import CudaD4

    assert av.CudaD4 is CudaD4
    with pytest.raises(TypeError):
        CudaD4(1)
    cpu, gpu = av.D4(), CudaD4()
    options = dict(s6=0.9, s8=1.2, a1=0.4, a2=5, ga=2, gc=3, wf=5, charge=1, s9=1)
    custom = CudaD4(**options)
    for key, value in options.items():
        assert getattr(gpu, key) == getattr(cpu, key)
        assert getattr(custom, key) == value
        with pytest.raises(AttributeError):
            setattr(custom, key, value)


def test_energy_forwards_charge_and_atm():
    frame = _make_frame([8, 6, 35], [16, 12, 80], [(0, 0, 0), (2, 0, 0), (1, 3, 1)])
    energies = []
    for options in ({}, {"charge": 1}, {"charge": 1, "s9": 1}):
        energy = av.CudaD4(**options).energy(frame)
        assert energy == pytest.approx(av.D4(**options).energy(frame), rel=1e-9, abs=0)
        energies.append(energy)
    assert len(set(energies)) == 3


def test_forces_reuse_workspace_and_own_result():
    xyz = np.array([(0, 0, 0), (1.6, 0.2, 0.1), (0.3, 2, 0.4)])
    frame = _make_frame([8, 6, 1], [16, 12, 1], xyz)
    method = av.CudaD4(s9=1)
    forces = method.forces(frame)
    assert forces.shape == (3, 3) and forces.dtype == np.float64
    for k, axis in enumerate("xyz"):
        np.testing.assert_array_equal(frame["atoms"][axis], xyz[:, k])
    assert "fx" not in frame["atoms"] and "energy" not in frame.meta
    moved = _make_frame([8, 6, 1], [16, 12, 1], xyz * 1.2)
    np.testing.assert_allclose(
        method.forces(moved), av.D4(s9=1).forces(moved), rtol=1e-9, atol=0
    )
    reverse = _make_frame([1, 6, 8], [1, 12, 16], xyz[::-1] * 1e-10)
    reverse.meta["units_style"] = "si"
    reordered = method.forces(reverse)
    del method, frame, reverse
    assert np.any(forces)
    np.testing.assert_allclose(forces, reordered[::-1], rtol=1e-9, atol=0)


@pytest.mark.parametrize("numbers", [[95, 1], [1, 1]])
def test_invalid_input(numbers):
    frame = _make_frame(numbers, [1, 1], [(0, 0, 0), (int(numbers[0] == 95), 0, 0)])
    method = av.CudaD4()
    for call in (method.energy, method.forces):
        with pytest.raises(
            RuntimeError, match="D4: element" if numbers[0] == 95 else "D4: invalid"
        ):
            call(frame)
