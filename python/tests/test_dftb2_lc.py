"""LC-DFTB settings, energy and forces at the public interface."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv


def test_range_separation():
    se = atv.semiempirical
    model = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.array([1, 1], dtype=np.uint32),
                "x": np.array([0.0, 0.74]),
                "y": np.zeros(2),
                "z": np.zeros(2),
            }
        }
    )
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    with pytest.raises(ValueError, match="omega"):
        model.set_range_separation(0.4)
    model.set_range_separation(omega=0.3)
    assert model.range_separation == 0.3
    energy = model.calc_energy(frame)
    assert frame.meta["energy"] == pytest.approx(energy.energy_ha * 27.211386245988)
    assert model.last_e_exchange() < 0
    assert model.last_homo_lumo_gap() > 0
    np.testing.assert_array_equal(frame["atoms"]["charge"], model.last_charges())
    forces = model.calc_forces(frame)
    assert forces.shape == (2, 3)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")]))
    assert frame.meta["energy"] == pytest.approx(energy.energy_ha * 27.211386245988)
    np.testing.assert_array_equal(frame["atoms"]["charge"], model.last_charges())
    with pytest.raises(ValueError, match="stress"):
        model.calc_stress(frame)
    model.set_range_separation(None)
    assert model.range_separation is None
    model.calc_energy(frame)
    assert model.last_e_exchange() == 0
    assert model.last_homo_lumo_gap() is None
