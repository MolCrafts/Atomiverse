"""Python ownership, controls and snapshot layout for RT-TDHF."""

import numpy as np
import pytest

from atomiverse._binding import _cpp, extension_available


@pytest.mark.parametrize("prefix", ["", "Cuda"])
@pytest.mark.parametrize("frozen", [False, True])
def test_rt_td(prefix, frozen):
    if not extension_available() or not hasattr(_cpp, prefix + "RHF"):
        pytest.skip("requires the corresponding HF build")
    import atomiverse as atv
    import molpy

    reference = getattr(atv, prefix + "RHF")
    propagate = getattr(atv, prefix + "RTTDHF")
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
    assert isinstance(trace, atv.RTTrajectory)
    assert trace.nao == 2
    samples = trace.samples
    assert [s.time for s in samples] == [0, 0, 0.01, 0.02, 0.03]
    assert [len(s.density) for s in samples] == [4, 4, 0, 4, 4]
    assert isinstance(samples[1], atv.RTSample)
    assert samples[1].density[1].imag != 0
    assert samples[1].density[1] == pytest.approx(samples[1].density[2].conjugate())
    assert samples[-1].electrons == pytest.approx(2)
    energy = frame.meta["energy"]
    assert energy < 0
    with pytest.raises(AttributeError):
        samples[0].time = 1

    if prefix == "Cuda":
        cpu = atv.RTTDHF(atv.RHF("STO-3G"), *pulse).run(frame)
        assert frame.meta["energy"] == pytest.approx(energy, rel=1e-9)
        for actual, expected in zip(samples, cpu.samples, strict=True):
            assert actual.time == expected.time
            assert actual.dipole == pytest.approx(expected.dipole, rel=1e-9, abs=1e-10)
            assert actual.density == pytest.approx(expected.density, rel=1e-9, abs=1e-10)
            assert actual.electrons == pytest.approx(expected.electrons, abs=1e-10)
            assert actual.hermiticity <= 1e-11
            assert actual.idempotency <= 1e-9
