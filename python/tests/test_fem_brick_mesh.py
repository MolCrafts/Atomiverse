"""Structured bricks and the exact affine solution of steady conduction."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_FEM")
fem = atv.finite_element
COUNTS = (2, 3, 4)
LOWER = (1, 2, 3)
UPPER = (5, 11, 19)


@pytest.mark.parametrize(
    "element, size, width, free",
    [(fem.LinearHexahedron(), 60, 8, 6), (fem.QuadraticHexahedron(), 193, 20, 35)],
)
def test_add_brick_mesh_affine_conduction(element, size, width, free):
    # Tensor product of 3 x 4 x 5 corners, plus 40 + 45 + 48 edge
    # midpoints for Hex20. Excluding endpoints leaves 6 corners and
    # 12 + 9 + 8 interior edge nodes.
    frame = molpy.Frame()
    assert fem.add_brick_mesh(frame, element, counts=COUNTS, lower=LOWER, upper=UPPER) is None
    nodes = frame["nodes"]
    xyz = np.column_stack([nodes[d] for d in "xyz"])
    ids = frame["elements"]["nodes"]
    assert xyz.shape == (size, 3)
    assert xyz.dtype == np.float64
    assert ids.shape == (24, width)
    assert ids.dtype == np.uint64
    np.testing.assert_array_equal(np.unique(ids), np.arange(size))
    np.testing.assert_array_equal(xyz.min(axis=0), LOWER)
    np.testing.assert_array_equal(xyz.max(axis=0), UPPER)

    # Constant conductivity and zero heat sources give Laplace's equation.
    # This affine harmonic field is in both finite element spaces.
    held = np.any((xyz == LOWER) | (xyz == UPPER), axis=1)
    assert np.count_nonzero(~held) == free
    exact = 10 + xyz @ [2, 3, 5]
    nodes["temperature"] = np.where(held, exact, 0.0)
    nodes["temperature_held"] = held.astype(np.int32)
    nodes["temperature_load"] = np.zeros(size)
    problem = fem.StaticProblem(tol=1e-10)
    problem.set_element(element)
    problem.set_weak_form(fem.Conduction(1.0))
    problem.set_linear_solver(fem.BandCholesky())
    assert problem.run(frame) < 1e-10
    actual = frame["nodes"]["temperature"]
    np.testing.assert_allclose(actual[~held], exact[~held], rtol=1e-8, atol=0)
    np.testing.assert_array_equal(actual[held], exact[held])


def test_add_brick_mesh_preserves_other_data():
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(25.0)
    frame.meta["energy"] = 12.5
    for key in ("atoms", "other"):
        block = molpy.Block()
        block["x"] = np.array([1.5, 2.5])
        frame[key] = block
    fem.add_brick_mesh(frame, fem.LinearHexahedron(fem.HexahedronStrain.Enhanced), (1, 1, 1), LOWER, UPPER)
    for key in ("atoms", "other"):
        np.testing.assert_array_equal(frame[key]["x"], [1.5, 2.5])
    np.testing.assert_array_equal(frame.box.matrix, 25.0 * np.eye(3))
    assert frame.meta["energy"] == 12.5


@pytest.mark.parametrize("key, absent", [("nodes", "elements"), ("elements", "nodes")])
def test_add_brick_mesh_rejects_occupied_blocks(key, absent):
    frame = molpy.Frame()
    block = molpy.Block()
    block["value"] = np.array([4.0])
    frame[key] = block
    with pytest.raises(ValueError, match="without nodes or elements"):
        fem.add_brick_mesh(frame, fem.LinearHexahedron(), COUNTS, LOWER, UPPER)
    assert absent not in frame
    np.testing.assert_array_equal(frame[key]["value"], [4.0])


def test_add_brick_mesh_requires_frame():
    with pytest.raises(RuntimeError, match=r"molpy\.Frame"):
        fem.add_brick_mesh({}, fem.LinearHexahedron(), COUNTS, LOWER, UPPER)
