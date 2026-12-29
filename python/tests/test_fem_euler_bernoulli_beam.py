"""Euler–Bernoulli cantilever with L=5, EA=30000, EI=1000 and a joint at s=2.

Integrating EI w'' = P(L-s) + M from a clamp gives
w = [P s²(3L-s)/6 + M s²/2]/EI and theta = [P s(2L-s)/2 + M s]/EI.
U = [P w(L) + M theta(L)]/2. The transverse normal is (-4/5, 3/5).
"""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs


@needs("ATV_BUILD_FEM")
def test_beam_properties_are_read_only():
    beam = atv.finite_element.EulerBernoulliBeam(axial_stiffness=30000, flexural_rigidity=1000)
    for name, value in (("axial_stiffness", 30000), ("flexural_rigidity", 1000)):
        assert getattr(beam, name) == value
        with pytest.raises(AttributeError):
            setattr(beam, name, 2 * value)


@needs("ATV_BUILD_FEM")
@pytest.mark.parametrize("last_segment", [(1, 2), (2, 1)])
@pytest.mark.parametrize(
    "loads, w, theta, energy",
    [
        ((-0.48, 0.36, 0.0), (0.0052, 0.025), (0.0048, 0.0075), 0.0075),
        ((0.0, 0.0, 1.0), (0.002, 0.0125), (0.002, 0.005), 0.0025),
    ],
)
def test_run_rotated_cantilever(last_segment, loads, w, theta, energy):
    fem = atv.finite_element
    frame = molpy.Frame()
    nodes, elements = molpy.Block(), molpy.Block()
    nodes["x"] = np.array([0.0, 1.2, 3.0])
    nodes["y"] = np.array([0.0, 1.6, 4.0])
    nodes["z"] = np.zeros(3)
    fields = ("ux", "uy", "rotation_z")
    for name, load in zip(fields, loads, strict=True):
        nodes[name] = np.zeros(3)
        nodes[name + "_load"] = np.array([0.0, 0.0, load])
        nodes[name + "_held"] = np.array([1, 0, 0], dtype=np.int32)
    elements["nodes"] = np.array([(0, 1), last_segment], dtype=np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    problem = fem.StaticProblem(tol=1e-10)
    problem.set_element(fem.LinearSegment())
    problem.set_weak_form(fem.EulerBernoulliBeam(30000, 1000))
    problem.set_linear_solver(fem.BandCholesky())
    assert problem.run(frame) < 1e-10

    q = np.column_stack([frame["nodes"][field] for field in fields])
    normal = np.array([-0.8, 0.6])
    np.testing.assert_allclose(q[0, :2], 0, atol=1e-10 * w[-1])
    assert abs(q[0, 2]) <= 1e-10 * theta[-1]
    np.testing.assert_allclose(q[1:, :2], np.outer(w, normal), rtol=1e-8, atol=0)
    np.testing.assert_allclose(q[1:, :2] @ normal, w, rtol=1e-8, atol=0)
    np.testing.assert_allclose(q[1:, 2], theta, rtol=1e-8, atol=0)
    np.testing.assert_allclose(q[-1] @ loads / 2, energy, rtol=1e-8, atol=0)
