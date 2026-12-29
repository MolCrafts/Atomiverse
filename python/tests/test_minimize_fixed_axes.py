"""Cartesian projection on grounded springs with analytic reactions."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MINIMIZER")

import atomiverse as atv

START = np.array([[1, 2, 3], [3.25, 6, 3.75], [4.75, 7.25, 5], [7, 8, 9]])
MASK = np.array([[93, 0, 0, 1], [7, 0, 1, 0], [41, 1, 0, 0]], dtype=np.int32)


def chain(order, mask=MASK, whole=True, tags=(41, 7, 93, 12)):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(32)
    atoms = molpy.Block()
    for key, values in zip("xyz", START.T, strict=True):
        atoms.insert(key, values[order])
    atoms.insert("mass", np.ones(4))
    if tags is not None:
        atoms.insert("tag", np.array(tags, dtype=np.int32)[order])
    if whole:
        atoms.insert("fixed", np.array([1, 0, 0, 1], dtype=np.int32)[order])
    frame["atoms"] = atoms
    bonds = molpy.Block()
    rows = np.argsort(order).astype(np.uint32)
    bonds.insert("atomi", rows[:-1].copy())
    bonds.insert("atomj", rows[1:].copy())
    bonds.insert("type_id", np.zeros(3, dtype=np.uint32))
    frame["bonds"] = bonds
    axes = molpy.Block()
    for key, values in zip(("tag", "fixed_x", "fixed_y", "fixed_z", "extra"), mask.T, strict=False):
        axes.insert(key, values.copy())
    frame["fixed_axes"] = axes
    return frame


def driver(method, stiffness=0.5):
    opt = atv.minimizer.Minimize(device="cpu", units="lj")
    opt.set_optimizer(method)
    opt.set_evaluator(atv.potentials.bond.Harmonic([stiffness], [0.0]))
    opt.add_criterion(atv.minimizer.ForceConverged(1e-10, 1e-10, 1e-10, 1e-10, 1e-12))
    return opt


@pytest.mark.parametrize("order,mask", [([0, 1, 2, 3], MASK), ([2, 0, 3, 1], MASK), ([0, 1, 2, 3], MASK[::-1])])
@pytest.mark.parametrize(
    "method",
    [
        atv.minimizer.CG(),
        atv.minimizer.LBFGS(max_ls=40),
        atv.minimizer.FIRE(dt0=0.1, dt_max=0.3),
        atv.minimizer.SteepestDescent(0.25, device="cpu"),
    ],
)
def test_run_grounded_chain(method, order, mask):
    frame = chain(order, mask)
    result = driver(method).run(frame, 1000)
    assert result.converged, result.stop_reason
    # Exact Dirichlet solution of E = sum |q[i+1]-q[i]|²/2. Each free
    # coordinate interpolates its nearest two anchors. F = -Kq includes
    # the forces on the anchors, opposite to the external holding forces.
    positions = np.column_stack([frame["atoms"][d] for d in "xyz"])[np.argsort(order)]
    forces = np.column_stack([frame["atoms"]["f" + d] for d in "xyz"])[np.argsort(order)]
    locked = np.array([[1, 1, 1], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=bool)
    np.testing.assert_array_equal(positions[locked].view(np.uint64), START[locked].view(np.uint64))
    np.testing.assert_allclose(positions, [[1, 2, 3], [3, 6, 4], [5, 7, 5], [7, 8, 9]], atol=1e-8, rtol=0)
    np.testing.assert_allclose(frame.meta["energy"], 24, rtol=1e-8, atol=0)
    expected = np.array([[2, 4, 1], [0, -3, 0], [0, 0, 3], [-2, -1, -4]])
    np.testing.assert_allclose(forces[locked], expected[locked], rtol=1e-8, atol=0)
    np.testing.assert_allclose(forces[~locked], 0, rtol=0, atol=1e-8)
