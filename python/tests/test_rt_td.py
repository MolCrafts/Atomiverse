"""Python ownership, controls and snapshot layout for RT-TDHF."""

import atomiverse as atv
import numpy as np
import pytest
from _precision import tolerance
from atomiverse._binding import _cpp, extension_available


@pytest.mark.parametrize("prefix", ["", "Cuda"])
@pytest.mark.parametrize("frozen", [False, True])
def test_rt_td(prefix, frozen):
    if not extension_available() or not hasattr(_cpp, prefix + "RHF"):
        pytest.skip("requires the corresponding HF build")
    import molpy

    reference = getattr(atv.scf, prefix + "RHF")
    propagate = getattr(atv.scf, prefix + "RTTDHF")
    with pytest.raises(ValueError, match="stride"):
        propagate(reference("STO-3G"), 0.01, 3, [0, 0, 0], stride=0)

    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for name in ("x", "y"):
        atoms.insert(name, np.zeros(2))
    atoms.insert("z", np.array([-0.37, 0.37]))
    atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
    atoms.insert("mass", np.ones(2))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    pulse = (0.01, 3, [0, 0, 1e-4], frozen, 2)
    method = propagate(reference("STO-3G"), *pulse)
    trace = method.run(frame)
    assert isinstance(trace, atv.scf.RTTrajectory)
    assert trace.nao == 2
    samples = trace.samples
    assert [s.time for s in samples] == [0, 0, 0.01, 0.02, 0.03]
    assert [len(s.density) for s in samples] == [4, 4, 0, 4, 4]
    assert isinstance(samples[1], atv.scf.RTSample)
    assert samples[1].density[1].imag != 0
    assert samples[1].density[1] == pytest.approx(samples[1].density[2].conjugate())
    assert samples[-1].electrons == pytest.approx(2)
    energy = frame.meta["energy"]
    assert energy < 0
    with pytest.raises(AttributeError):
        samples[0].time = 1

    if prefix == "Cuda":
        cpu = atv.scf.RTTDHF(atv.scf.RHF("STO-3G"), *pulse).run(frame)
        assert frame.meta["energy"] == pytest.approx(energy, rel=1e-9)
        # The density follows the rounded bond of 0.74 Å: P = 1 / (1 + S), |dP/dR| < 1 / Å.
        bound = tolerance("cuda", 1e-10, 0.74, "integration")
        for actual, expected in zip(samples, cpu.samples, strict=True):
            assert actual.time == expected.time
            assert actual.dipole == pytest.approx(expected.dipole, rel=1e-9, abs=bound)
            assert actual.density == pytest.approx(expected.density, rel=1e-9, abs=bound)
            assert actual.electrons == pytest.approx(expected.electrons, abs=1e-10)
            assert actual.hermiticity <= 1e-11
            assert actual.idempotency <= 1e-9


def test_default_reference_is_stationary_without_kick():
    if not extension_available() or not hasattr(_cpp, "RHF"):
        pytest.skip("requires HF")
    import molpy

    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    xyz = np.array([[0, 0, 0], [0, 1.43, -1.1], [0, -1.5, -1.1]])
    for axis, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, values / 1.8897261245650618)
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    atoms.insert("mass", np.array([16.0, 1.0, 1.0]))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)

    hf = atv.scf.RHF("STO-3G")
    original = hf.residual_tol
    samples = atv.scf.RTTDHF(hf, 0.01, 1000, [0, 0, 0]).run(frame).samples
    assert hf.residual_tol == original
    for field in ("density", "dipole"):
        values = np.array([getattr(sample, field) for sample in samples])
        assert np.max(np.abs(values - values[0])) <= 1e-8

    limited = atv.scf.RHF("STO-3G", max_iter=1)
    limited.set_convergence(limited.tol, residual=1e-6)
    with pytest.raises(RuntimeError):
        atv.scf.RTTDHF(limited, 0.01, 1, [0, 0, 0]).run(frame)
    assert limited.residual_tol == 1e-6
