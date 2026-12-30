"""Static coupling at prescribed coordinates, pinned by Hooke's law and stationarity."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_FEM", "ATV_BUILD_MD")

fem = atv.finite_element


def _check(actual, expected):
    # Relative on every nonzero component. Absolute roundoff in these units at zero.
    expected = np.asarray(expected)
    np.testing.assert_array_less(
        np.abs(np.asarray(actual) - expected), np.where(expected == 0, 1e-12, 1e-8 * abs(expected))
    )


def _frame(tags, positions, reference, connectivity, held, axes="x"):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    atoms, nodes, elements = molpy.Block(), molpy.Block(), molpy.Block()
    atoms["tag"] = np.array(tags, dtype=np.int32)
    for i, axis in enumerate("xyz"):
        atoms[axis] = np.array(positions, dtype=float)[:, i].copy()
        nodes[axis] = np.array(reference, dtype=float)[:, i].copy()
    for axis in axes:
        nodes["u" + axis] = np.zeros(len(held))
        nodes[f"u{axis}_held"] = np.array(held, dtype=np.int32)
        nodes[f"u{axis}_load"] = np.zeros(len(held))
    elements["nodes"] = np.array(connectivity, dtype=np.uint64)
    frame["atoms"], frame["nodes"], frame["elements"] = atoms, nodes, elements
    return frame


def _coupling(element, form, stiffness, solver=None):
    problem = fem.StaticProblem()
    problem.set_element(element)
    problem.set_weak_form(form)
    problem.set_linear_solver(solver or fem.BandCholesky())
    return atv.multiscale.StaticContinuumTie(problem, stiffness)


def _bar(point=2.0, position=2.25):
    frame = _frame([17], [[position, 0, 0]], [[0, 0, 0], [2, 0, 0]], [[0, 1]], [1, 0])
    element = fem.LinearSegment()
    atv.multiscale.add_ties(frame, element, [17], [[point, 0, 0]])
    return frame, _coupling(element, fem.AxialBar(8), 12)


def test_constructor_rejects_rigid_plane_contact():
    _, tie = _bar()
    problem = tie.problem
    problem.set_contact(fem.RigidPlane((-1, 0, 0), -2))
    with pytest.raises(ValueError, match="without rigid-plane contact"):
        atv.multiscale.StaticContinuumTie(problem, tie.stiffness)
    problem.set_contact(None)
    assert atv.multiscale.StaticContinuumTie(problem, tie.stiffness).problem.contact is None


def test_calc_energy_replaces_results_and_keeps_prescribed_data():
    # K = EA/L = 4 in series with k = 12 gives 3. Initial extension 1/4.
    frame, tie = _bar()
    nodes = frame["nodes"]
    nodes["vx"] = np.array([3.0, 4.0])
    nodes["ux"] = np.array([0.0, 7.0])
    frame["nodes"] = nodes
    _check(tie.calc_energy(frame), 3 / 32)
    _check(frame.meta["stored_energy"], 3 / 32)
    _check(frame["nodes"]["ux"], [0, 3 / 16])
    _check(frame["nodes"]["fx"], [0, 3 / 4])
    _check(frame["nodes"]["reaction_x"], [-3 / 4, 0])
    _check(tie.calc_forces(frame), [[-3 / 4, 0, 0]])
    np.testing.assert_array_equal(frame["nodes"]["vx"], [3, 4])
    np.testing.assert_array_equal(frame["nodes"]["x"], [0, 2])
    np.testing.assert_array_equal(frame["atoms"]["x"], [2.25])
    np.testing.assert_array_equal(frame["atoms"]["tag"], [17])
    atoms = frame["atoms"]
    atoms["x"] = np.array([2.0])
    frame["atoms"] = atoms
    _check(tie.calc_energy(frame), 0)
    _check(frame["atoms"]["fx"], [0])
    _check(frame["nodes"]["reaction_x"], [0, 0])
    _check(frame["nodes"]["ux"], [0, 0])


@pytest.mark.parametrize("reverse", [False, True])
def test_calc_forces_couples_free_nodes_by_tag(reverse):
    # Two unit bars, EA=4. Midpoint and tip springs give the free matrix
    # [[9,-3],[-3,9]] and rhs (1/2,0). Its determinant is 72.
    order = slice(None, None, -1 if reverse else 1)
    frame = _frame(
        [91, 17][order],
        [[15 / 8, 0, 0], [7 / 4, 0, 0]][order],
        [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
        [[0, 1], [1, 2]],
        [1, 0, 0],
    )
    element = fem.LinearSegment()
    atv.multiscale.add_ties(frame, element, [17, 91], [[1.5, 0, 0], [2, 0, 0]])
    tie = _coupling(element, fem.AxialBar(4), 4, fem.ConjugateGradient(1e-13, 20))
    _check(tie.calc_forces(frame), [[7 / 12, 0, 0], [-5 / 6, 0, 0]][order])
    _check(frame["atoms"]["fx"], [7 / 12, -5 / 6][order])
    _check(frame.meta["energy"], 9 / 64)
    _check(frame["nodes"]["ux"], [0, 1 / 16, 1 / 48])
    _check(frame["nodes"]["fx"], [0, 5 / 12, -1 / 6])
    _check(frame["nodes"]["reaction_x"], [-1 / 4, 0, 0])


def test_calc_energy_subtracts_load_work_with_a_moving_support():
    # Midpoint: (4+12/4)u = 4/8 + 1/2 + 6(1/4-1/16).
    frame, tie = _bar(1, 1.25)
    nodes = frame["nodes"]
    nodes["ux"] = np.array([1 / 8, 0.0])
    nodes["ux_load"] = np.array([0.0, 1 / 2])
    frame["nodes"] = nodes
    _check(tie.calc_energy(frame), -9 / 112)
    _check(frame.meta["energy"], -9 / 112)
    _check(frame.meta["stored_energy"], 1 / 14)
    _check(frame["nodes"]["ux"], [1 / 8, 17 / 56])
    _check(frame["nodes"]["ux_load"], [0, 1 / 2])
    _check(frame["atoms"]["fx"], [-3 / 7])
    _check(frame["nodes"]["fx"], [3 / 14, 3 / 14])
    _check(frame["nodes"]["reaction_x"], [-13 / 14, 0])


def test_calc_forces_at_tetrahedron_centroid():
    # E=24, nu=0, V=1/6 and grad N1=e1 give diag(4,2,2).
    # The centroid adds 4/16 to each diagonal and d=(1/8,-1/4,1/2) to rhs.
    frame = _frame(
        [17], [[3 / 8, 0, 3 / 4]], [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 1, 2, 3]], [1, 0, 1, 1], "xyz"
    )
    element = fem.LinearTetrahedron()
    atv.multiscale.add_ties(frame, element, [17], [[0.25] * 3])
    tie = _coupling(element, fem.Elasticity(24, 0), 4)
    _check(tie.calc_forces(frame), [[-8 / 17, 8 / 9, -16 / 9]])
    _check(frame.meta["energy"], 179 / 306)
    nodes = frame["nodes"]
    for axis, u, q in zip("xyz", [1 / 34, -1 / 9, 2 / 9], [2 / 17, -2 / 9, 4 / 9], strict=True):
        _check(nodes["u" + axis], [0, u, 0, 0])
        _check(nodes["f" + axis], [q] * 4)
        _check(nodes["reaction_" + axis][1], 0)
        _check(sum(nodes["reaction_" + axis]), -4 * q)


def test_repeated_signed_ties_accumulate_on_the_same_atom():
    # Rigid nodes at rest, two attachments at x=2.5 and x=2 with k=12.
    # The atom at 2.75 pulls with 3 and 9. The transverse supports
    # cancel both loads from the atom at y=0.25.
    frame, tie = _bar(position=2.75)
    atoms = frame["atoms"]
    atoms["y"] = np.array([0.25])
    frame["atoms"] = atoms
    nodes = frame["nodes"]
    nodes["ux_held"] = np.ones(2, dtype=np.int32)
    frame["nodes"] = nodes
    ties = molpy.Block()
    ties["atom"] = np.array([17, 17], dtype=np.int32)
    ties["nodes"] = np.array([[0, 1], [0, 1]], dtype=np.uint64)
    ties["weights"] = np.array([[-0.25, 1.25], [0, 1.0]])
    frame["ties"] = ties
    _check(tie.calc_forces(frame), [[-12, -6, 0]])
    _check(frame.meta["energy"], 4.5)
    _check(frame["nodes"]["fx"], [-0.75, 12.75])
    _check(frame["nodes"]["fy"], [-0.75, 6.75])
    _check(frame["nodes"]["reaction_y"], [0.75, -6.75])


@pytest.mark.parametrize("key", ["ux", "ux_load"])
def test_calc_forces_rejects_wide_displacement_and_load_columns(key):
    frame, tie = _bar()
    nodes = frame["nodes"]
    nodes[key] = np.zeros((2, 2))
    frame["nodes"] = nodes
    with pytest.raises(ValueError, match="one value per node"):
        tie.calc_forces(frame)


@pytest.mark.parametrize(
    "block,key,values,reason",
    [
        ("atoms", "x", [np.nan], "finite"),
        ("nodes", "ux_load", [0, np.inf], "finite"),
        ("ties", "weights", [[0.0, 1.0, 0.0]], "same width"),
        ("ties", "weights", [[np.nan, 1.0]], "instead of 1"),
        ("ties", "weights", [[0.5, 1.0]], "instead of 1"),
    ],
)
def test_calc_energy_rejects_bad_data(block, key, values, reason):
    frame, tie = _bar()
    data = frame[block]
    data[key] = np.array(values)
    frame[block] = data
    with pytest.raises(ValueError, match=reason):
        tie.calc_energy(frame)


def test_calc_forces_rejects_duplicate_atom_tags():
    frame = _frame([17, 17], [[2.25, 0, 0], [0, 0, 0]], [[0, 0, 0], [2, 0, 0]], [[0, 1]], [1, 0])
    element = fem.LinearSegment()
    atv.multiscale.add_ties(frame, element, [17], [[2, 0, 0]])
    with pytest.raises(RuntimeError, match="duplicate atom tag"):
        _coupling(element, fem.AxialBar(8), 12).calc_forces(frame)
