"""Periodic harmonic bonds in a tilted cell through CUDA Evaluate."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

from atomiverse import Evaluate
from atomiverse._binding import _cpp
from atomiverse.potentials.bond import Harmonic

pytestmark = pytest.mark.skipif(
    not hasattr(_cpp, "_CudaEvaluate"), reason="requires CUDA Evaluate"
)


@pytest.mark.parametrize("shift", [-1, 0, 1])
def test_planar_bond_preserves_zero_normal_force(shift):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.from_lengths_tilts([16, 20, 24], [2, 1, 3])
    atoms = molpy.Block()
    # Cross the a face from either side while leaving y constant.
    x = {-1: [15.5, 0.5], 0: [8, 9], 1: [0.5, 15.5]}[shift]
    for key, values in zip("xyz", (x, [2, 2], [1, 2]), strict=True):
        atoms.insert(key, np.array(values, dtype=float))
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, value in zip(("atomi", "atomj", "type_id"), (0, 1, 0), strict=True):
        bonds.insert(key, np.array([value], dtype=np.uint32))
    frame["bonds"] = bonds
    Evaluate(device="cuda", units="metal").set_evaluator(Harmonic([2.0], [2.5])).run(
        frame
    )
    np.testing.assert_array_equal(frame["atoms"]["fy"], [0, 0])
    np.testing.assert_array_equal(np.asarray(frame.meta["stress"])[[1, 3, 5]], 0)
    assert frame.meta["energy"] == pytest.approx(2 * (np.sqrt(2) - 2.5) ** 2)
