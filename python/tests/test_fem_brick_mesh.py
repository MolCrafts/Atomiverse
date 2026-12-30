"""Structured bricks written into a molpy Frame."""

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
    "element, size, width",
    [(fem.LinearHexahedron(), 60, 8), (fem.QuadraticHexahedron(), 193, 20)],
)
def test_add_brick_mesh_writes_nodes_and_elements(element, size, width):
    # Tensor product of 3 x 4 x 5 corners, plus 40 + 45 + 48 edge
    # midpoints for Hex20.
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
