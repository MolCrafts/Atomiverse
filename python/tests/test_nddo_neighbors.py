"""Public molecular neighbor contract for mounted NDDO methods."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL", "ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp


@pytest.mark.parametrize("name", ["AM1", "RM1", "MNDO", "PM3"])
def test_cuda_molecular_neighbors(name):
    new_method = getattr(atv.semiempirical, name)
    if not hasattr(_cpp, "_Cuda" + name):
        with pytest.raises(ValueError, match="CUDA"):
            new_method(device="cuda")
        return
    method = new_method(device="cuda")
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.ones(2, dtype=np.uint32),
                "x": np.zeros(2),
                "y": np.zeros(2),
                "z": np.array([0.0, 0.76]),
            }
        }
    )
    frame.meta["units_style"] = "metal"
    assert method.calc_energy(frame).converged
    saved = method.calc_forces(frame).copy()
    energy = frame.meta["energy"]
    for radius in (None, 0.5, 2.0):
        driver = atv.Evaluate(device="cuda", units="metal")
        if radius is not None:
            driver.set_neighbor(atv.neighbor.NeighborList(radius, 0.0))
        driver.set_evaluator(method)
        if radius == 2.0:
            driver.run(frame)
            assert method.last_charges().shape == (2,)
            assert np.isfinite(method.last_energy())
        else:
            with pytest.raises(ValueError if radius is None else RuntimeError):
                driver.run(frame)
            assert np.isnan(method.last_energy())
            assert method.last_charges().size == 0
            assert frame.meta["energy"] == energy
            np.testing.assert_array_equal(frame["atoms"]["fz"], saved[:, 2])
