"""Public single-step checks for mass-weighted descent."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MINIMIZER")

import atomiverse as av


@pytest.mark.parametrize(
    "cap, fractions", [(None, [0.5, 0.125]), (0.75, [0.15, 0.125])]
)
def test_step_scales_by_mass_and_clips_each_vector(cap, fractions):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(32)
    atoms = molpy.Block()
    initial = np.array([[2.0, 2.0, 2.0], [5.0, 6.0, 2.0], [5.0, 6.0, 2.0]])
    for key, values in zip("xyz", initial.T, strict=True):
        atoms.insert(key, values.copy())
        atoms.insert("v" + key, np.arange(3, dtype=float))
    atoms.insert("mass", np.array([12.0, 1.0, 4.0]))
    atoms.insert("fixed", np.array([1, 0, 0], dtype=np.int32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, values in (("atomi", [0, 0]), ("atomj", [1, 2]), ("type_id", [0, 0])):
        bonds.insert(key, np.array(values, dtype=np.uint32))
    frame["bonds"] = bonds
    opt = av.Minimize(device="cpu", units="lj")
    opt.set_optimizer(av.SteepestDescent(0.5, device="cpu", max_step=cap))
    opt.set_evaluator(av.BondHarmonic([0.5], [0.0]))
    opt.add_criterion(av.ForceConverged())
    result = opt.run(frame, 1)
    assert result.iterations == 1 and not result.converged and not result.stop_reason
    expected = initial.copy()
    expected[1:] -= np.outer(fractions, [3.0, 4.0, 0.0])
    force = expected[0] - expected
    force[0] = -force[1:].sum(axis=0)
    out = frame["atoms"]
    for i, axis in enumerate("xyz"):
        np.testing.assert_allclose(out[axis], expected[:, i], atol=1e-12, rtol=0)
        np.testing.assert_allclose(out["f" + axis], force[:, i], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(out["v" + axis], np.arange(3))
    np.testing.assert_array_equal(out["fixed"], [1, 0, 0])
    np.testing.assert_array_equal(out["mass"], [12, 1, 4])


def test_constructor_rejects_invalid_steps_and_cuda_cap():
    with pytest.raises(ValueError, match="alpha"):
        av.SteepestDescent(0, device="cpu")
    with pytest.raises(ValueError, match="max_step"):
        av.SteepestDescent(device="cpu", max_step=np.nan)
    with pytest.raises(ValueError, match="max_step"):
        av.SteepestDescent(max_step=1)
