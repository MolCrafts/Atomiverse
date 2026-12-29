"""Public single-step checks for mass-weighted descent."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from _precision import tolerance

skip_module_unless("ATV_BUILD_MINIMIZER")

import atomiverse as atv
from atomiverse._binding import _cpp

pytestmark = pytest.mark.parametrize("device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaMinimize") else ["cpu"])


@pytest.mark.parametrize(
    "cap, fractions",
    [(None, [0.5, 0.125]), (0.75, [0.15, 0.125]), (0.625, [0.125, 0.125])],
)
def test_step_scales_by_mass_and_clips_each_vector(device, cap, fractions):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(32)
    atoms = molpy.Block()
    initial = np.array([[2.0, 2.0, 2.0], [5.0, 6.0, 2.0], [5.0, 6.0, 2.0]])
    for key, values in zip("xyz", initial.T, strict=True):
        atoms.insert(key, values.copy())
        atoms.insert("v" + key, np.arange(3, dtype=float))
    atoms.insert("mass", np.array([0.0, 1.0, 4.0]))
    atoms.insert("fixed", np.array([1, 0, 0], dtype=np.int32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, values in (("atomi", [0, 0]), ("atomj", [1, 2]), ("type_id", [0, 0])):
        bonds.insert(key, np.array(values, dtype=np.uint32))
    frame["bonds"] = bonds
    opt = atv.minimizer.Minimize(device=device, units="lj")
    opt.set_optimizer(atv.minimizer.SteepestDescent(0.5, device=device, max_step=cap))
    opt.set_evaluator(atv.potentials.bond.Harmonic([0.5], [0.0]))
    opt.add_criterion(atv.minimizer.ForceConverged())
    result = opt.run(frame, 1)
    assert result.iterations == 1 and not result.converged and not result.stop_reason
    expected = initial.copy()
    expected[1:] -= np.outer(fractions, [3.0, 4.0, 0.0])
    force = expected[0] - expected
    force[0] = -force[1:].sum(axis=0)
    # A step rounds the force and its share of the step length; the position
    # reaches 6. The force follows from the moved position, K = 0.5 twice.
    largest = np.abs(force).max()
    x_bound = max(1e-12, tolerance(device, 0.0, 2 * largest) + tolerance(device, 0.0, 6.0, "integration"))
    f_bound = max(1e-12, x_bound + tolerance(device, 0.0, 6.0 + largest))
    out = frame["atoms"]
    for i, axis in enumerate("xyz"):
        np.testing.assert_allclose(out[axis], expected[:, i], atol=x_bound, rtol=0)
        np.testing.assert_allclose(out["f" + axis], force[:, i], atol=f_bound, rtol=0)
        np.testing.assert_array_equal(out["v" + axis], np.arange(3))
    np.testing.assert_array_equal(out["fixed"], [1, 0, 0])
    np.testing.assert_array_equal(out["mass"], [0, 1, 4])


@pytest.mark.parametrize("bad", [0, -1, np.inf, np.nan])
def test_constructor_rejects_invalid_steps(device, bad):
    with pytest.raises(ValueError, match="alpha"):
        atv.minimizer.SteepestDescent(bad, device=device)
    with pytest.raises(ValueError, match="max_step"):
        atv.minimizer.SteepestDescent(device=device, max_step=bad)


@pytest.mark.parametrize("mask,mass,error", [(2, 1, "fixed"), (0, 0, "mass"), (0, np.nan, "mass")])
def test_run_rejects_invalid_mask_or_mobile_mass(device, mask, mass, error):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(32)
    atoms = molpy.Block()
    for key in "xyz":
        atoms.insert(key, np.array([2.0, 3.0]))
    atoms.insert("mass", np.array([12.0, mass]))
    atoms.insert("fixed", np.array([1, mask], dtype=np.int32))
    frame["atoms"] = atoms
    opt = atv.minimizer.Minimize(device=device, units="lj")
    opt.set_optimizer(atv.minimizer.SteepestDescent(device=device, max_step=0.5))
    opt.set_evaluator(atv.potentials.bond.Harmonic([0.5], [0.0]))
    with pytest.raises(ValueError, match=error):
        opt.run(frame, 1)
