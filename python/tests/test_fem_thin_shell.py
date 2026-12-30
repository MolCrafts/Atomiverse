"""Thin-shell material and one loaded patch with a free interior node."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs

_FIELDS = ("ux", "uy", "uz", "slope_x", "slope_y")
_TRIANGLES = np.array(
    [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [3, 4, 7], [3, 7, 6], [4, 5, 8], [4, 8, 7]], dtype=np.uint64
)


@needs("ATV_BUILD_FEM")
def test_shell_material_properties_are_read_only():
    shell = atv.finite_element.ThinShell(72.3e9, -0.17, 0.0037)
    for name, value in (("youngs_modulus", 72.3e9), ("poisson_ratio", -0.17), ("thickness", 0.0037)):
        assert getattr(shell, name) == value
        with pytest.raises(AttributeError):
            setattr(shell, name, 2 * value)


@needs("ATV_BUILD_FEM")
def test_run_exact_shell_patch():
    # Timoshenko & Woinowsky-Krieger, Theory of Plates and Shells (1959), pure
    # bending. For E=11250, nu=1/4, h=1/25, N=9/40 and M=1/125000 the strain is
    # N/Eh=1/2000 and the curvature M/D=1/8000. Both loads act together.
    fem = atv.finite_element
    xy = np.array([(x, y) for y in (0, 0.5, 1) for x in (0, 1, 2)])
    x, y = xy.T
    rotation = np.array([[0.8, -0.6], [0.6, 0.8]])
    n, m, nu, h = 9 / 40, 1 / 125000, 1 / 4, 1 / 25
    eps, k = 1 / 2000, 1 / 8000
    expected = np.zeros((9, 5))
    loads = np.zeros_like(expected)
    # Constant tractions on the two vertical edges, and moments on all four.
    # Each endpoint takes half of the segment length. Myy = nu Mxx prevents
    # anticlastic curvature.
    expected[:, 0] = eps * x
    expected[:, 1] = -nu * eps * y
    expected[:, 2] = k * x * x / 2
    expected[:, 3] = k * x
    loads[:, 0] = n * (x - 1) * np.where(y == 0.5, 0.5, 0.25)
    loads[:, 3] = m * (x - 1) * np.where(y == 0.5, 0.5, 0.25)
    loads[:, 4] = nu * m * (2 * y - 1) * np.where(x == 1, 1, 0.5)

    for field in (expected, loads):
        field[:, :2] = field[:, :2] @ rotation.T
        field[:, 3:] = field[:, 3:] @ rotation.T
    held = np.zeros_like(expected, dtype=np.int32)
    held[0, :] = 1
    held[2, 1] = 1
    frame = molpy.Frame()
    nodes, elements = molpy.Block(), molpy.Block()
    for axis, column in zip("xy", (xy @ rotation.T).T, strict=True):
        nodes[axis] = column.copy()
    nodes["z"] = np.zeros(9)
    for j, name in enumerate(_FIELDS):
        nodes[name] = held[:, j] * expected[:, j]
        nodes[name + "_load"] = loads[:, j].copy()
        nodes[name + "_held"] = held[:, j].copy()
    elements["nodes"] = _TRIANGLES.copy()
    frame["nodes"], frame["elements"] = nodes, elements
    problem = fem.StaticProblem(tol=1e-10)
    problem.set_element(fem.LinearTriangle())
    problem.set_weak_form(fem.ThinShell(youngs_modulus=11250, poisson_ratio=nu, thickness=h))
    problem.set_linear_solver(fem.BandCholesky())
    assert problem.run(frame) < 1e-10
    q = np.column_stack([frame["nodes"][name] for name in _FIELDS])
    scale = np.max(np.abs(expected))
    nonzero = expected != 0
    np.testing.assert_allclose(q[nonzero], expected[nonzero], rtol=1e-8, atol=0)
    np.testing.assert_allclose(q[~nonzero], 0, atol=1e-9 * scale)
