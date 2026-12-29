"""Cartesian projection on grounded springs with analytic reactions."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MINIMIZER")

import atomiverse as atv

START = np.array([[1, 2, 3], [3.25, 6, 3.75], [4.75, 7.25, 5], [7, 8, 9]])
MASK = np.array([[93, 0, 0, 1], [7, 0, 1, 0], [41, 1, 0, 0]], dtype=np.int32)


def chain(order, mask=MASK, whole=True, tags=(41, 7, 93, 12), start=START):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(32)
    atoms = molpy.Block()
    for key, values in zip("xyz", start.T, strict=True):
        atoms.insert(key, values[order])
    atoms.insert("mass", np.ones(len(start)))
    if tags is not None:
        atoms.insert("tag", np.array(tags, dtype=np.int32)[order])
    if whole:
        fixed = np.zeros(len(start), dtype=np.int32)
        fixed[[0, -1]] = 1
        atoms.insert("fixed", fixed[order])
    frame["atoms"] = atoms
    bonds = molpy.Block()
    rows = np.argsort(order).astype(np.uint32)
    bonds.insert("atomi", rows[:-1].copy())
    bonds.insert("atomj", rows[1:].copy())
    bonds.insert("type_id", np.zeros(len(start) - 1, dtype=np.uint32))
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
    assert all(key not in frame["atoms"] for key in ("ix", "iy", "iz"))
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


@pytest.mark.parametrize("order", [[0, 1, 2, 3, 4], [3, 4, 1, 0, 2]])
@pytest.mark.parametrize("whole", [False, True])
def test_run_cg_resolves_free_motion_near_nonzero_minimum(order, whole):
    # Linear interpolation between anchors gives increments 2 in x,
    # (3,3,1,1) in y and (3,2,2,2) in z. E = (16 + 20 + 21)/2.
    target = np.array([[1.0, 1, 1], [3, 4, 4], [5, 7, 6], [7, 8, 8], [9, 9, 10]])
    start = target.copy()
    start[1:4] += [[0.125, -0.25, 0], [0.25, 0, 0.125], [-0.125, 0.25, -0.125]]
    mask = [[89, 0, 1, 0], [14, 0, 0, 1]]
    if whole:
        mask.append([21, 0, 1, 0])
    else:
        mask.extend([[21, 1, 1, 1], [44, 1, 1, 1]])
    frame = chain(order, np.array(mask, dtype=np.int32), whole, (21, 14, 89, 35, 44), start)
    result = driver(atv.minimizer.CG()).run(frame, 1000)
    assert result.converged, result.stop_reason
    rows = np.argsort(order)
    positions = np.column_stack([frame["atoms"][d] for d in "xyz"])[rows]
    forces = np.column_stack([frame["atoms"]["f" + d] for d in "xyz"])[rows]
    # Right increment minus left. Every locked component has a nonzero reaction.
    expected = np.array([[2, 3, 3], [0, 0, -1], [0, -2, 0], [0, 0, 0], [-2, -1, -2]])
    locked = expected != 0
    np.testing.assert_array_equal(positions[locked].view(np.uint64), start[locked].view(np.uint64))
    np.testing.assert_allclose(positions, target, atol=1e-8, rtol=0)
    np.testing.assert_allclose(forces[locked], expected[locked], atol=0, rtol=1e-8)
    np.testing.assert_allclose(forces[~locked], 0, atol=1e-8, rtol=0)
    np.testing.assert_allclose(frame.meta["energy"], 28.5, atol=0, rtol=1e-8)


def test_run_fixed_fletcher_reeves_projects_first_step_without_whole_locks():
    frame = chain([0, 1, 2, 3], whole=False)
    method = atv.minimizer.CG(
        0.25, formula=atv.minimizer.CGFormula.fletcher_reeves, line_search=atv.minimizer.LineSearchMode.fixed
    )
    assert driver(method).run(frame, 1).iterations == 1
    # Each free coordinate takes one quarter of the discrete Laplacian.
    projected = np.array([[0, 4, 0.75], [-0.75, 0, 0.5], [0.75, -0.5, 0], [-2.25, -0.75, -4]])
    positions = np.column_stack([frame["atoms"][d] for d in "xyz"])
    np.testing.assert_allclose(positions, START + 0.25 * projected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("explicit_images", [False, True])
def test_run_rejected_lbfgs_trial_returns_original_reactions(explicit_images):
    mask = np.array([[7, 0, 1, 1], [93, 1, 1, 1]], dtype=np.int32)
    frame = chain([0, 1, 2, 3], mask)
    images = {"ix": [2, 1, -1, 0], "iy": [0, 0, 0, 0], "iz": [-3, 0, 2, 1]}
    if explicit_images:
        for key, values in images.items():
            frame["atoms"].insert(key, np.array(values, dtype=np.int32))
    # B.x starts 1/32 beyond (Ax+Cx)/2. The 0.2 trial overshoots.
    frame["atoms"]["x"][1] = 2.90625
    result = driver(atv.minimizer.LBFGS(max_ls=1), 16).run(frame, 1)
    assert not result.converged and "lbfgs_line_search_failed" in result.stop_reason
    for key, values in images.items():
        if explicit_images:
            np.testing.assert_array_equal(frame["atoms"][key], values)
        else:
            assert key not in frame["atoms"]
    assert frame["atoms"]["x"][1] == 2.90625
    assert frame["atoms"]["y"][1] == 6
    np.testing.assert_allclose(frame["atoms"]["fx"][1], -2, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame["atoms"]["fy"][1], -88, rtol=1e-8, atol=0)


@pytest.mark.parametrize(
    "mask",
    [
        MASK[:, :3],
        np.column_stack([MASK, np.zeros(3, dtype=np.int32)]),
        MASK.astype(float),
        np.array([[41, 2, 0, 0]], dtype=np.int32),
        np.array([[7, 1, 0, 0], [7, 0, 0, 1]], dtype=np.int32),
        np.array([[999, 0, 0, 0]], dtype=np.int32),
    ],
)
def test_run_rejects_malformed_axis_block(mask):
    with pytest.raises((RuntimeError, ValueError), match="fixed_axes"):
        driver(atv.minimizer.CG()).run(chain([0, 1, 2, 3], mask), 1)


@pytest.mark.parametrize("tags", [None, (41, 7, 93, 7)])
def test_run_requires_unique_explicit_atom_tags(tags):
    with pytest.raises((RuntimeError, ValueError), match="tag"):
        driver(atv.minimizer.CG()).run(chain([0, 1, 2, 3], tags=tags), 1)


def test_run_rejects_axis_unit_conversion():
    frame = chain([0, 1, 2, 3])
    frame.meta["units_style"] = "metal"
    with pytest.raises(ValueError, match="units"):
        driver(atv.minimizer.CG()).run(frame, 1)


@pytest.mark.parametrize("method", [atv.minimizer.InternalCoordinates(), atv.minimizer.IsotropicCellRelax()])
def test_run_rejects_incompatible_updates(method):
    with pytest.raises(ValueError, match="fixed_axes"):
        driver(method).run(chain([0, 1, 2, 3]), 1)
