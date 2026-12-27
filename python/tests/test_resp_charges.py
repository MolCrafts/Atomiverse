"""Public single-stage charge fit on a molpy Frame."""

import molpy
import numpy as np
import pytest

from atomiverse._binding import _cpp, extension_available


@pytest.mark.skipif(
    not extension_available() or not hasattr(_cpp, "RHF"), reason="requires HF"
)
@pytest.mark.parametrize(
    "name",
    ["RESPCharges"]
    + (
        ["CudaRESPCharges"]
        if extension_available() and hasattr(_cpp, "CudaRESPCharges")
        else []
    ),
)
def test_fit_potential(name):
    from atomiverse import scf

    RESPCharges = getattr(scf, name)

    frame = molpy.Frame()
    frame.meta["units_style"] = "electron"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1], dtype=np.uint32))
    atoms.insert("x", np.array([0.0, 1.0]))
    atoms.insert("y", np.zeros(2))
    atoms.insert("z", np.zeros(2))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(30.0)
    grid = [[-1.0, 0.0, 0.0]]
    volts = [0.1 * 27.211386245988]
    q = RESPCharges().fit_potential(volts, grid, frame, q_tot=0.0)
    both = RESPCharges(ihfree=False).fit_potential(volts, grid, frame, 0.0)
    assert 0 < both[0] < q[0] < 0.2
    assert sum(q) == pytest.approx(0.0, abs=1e-10)
    assert RESPCharges(qwt=0.0).fit_potential(volts, grid, frame, 0.0) == pytest.approx(
        [0.2, -0.2]
    )
    with pytest.raises(ValueError, match="qwt"):
        RESPCharges(-1.0)
    with pytest.raises(ValueError, match="probe"):
        RESPCharges().fit_potential([], grid, frame, 0.0)
