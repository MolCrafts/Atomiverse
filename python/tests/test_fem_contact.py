"""Signorini contact and Hooke's law for an axial bar and an affine solid patch."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_FEM")
fe = atv.finite_element


def _problem(element, form, plane, solver=None):
    problem = fe.StaticProblem(tol=1e-11)
    problem.set_element(element)
    problem.set_weak_form(form)
    problem.set_linear_solver(solver or fe.BandCholesky())
    problem.set_contact(plane)
    return problem


def _bar(mask=(1, 0, 0)):
    frame = molpy.Frame()
    nodes, elements = molpy.Block(), molpy.Block()
    nodes["x"] = np.arange(3, dtype=float)
    nodes["y"] = np.zeros(3)
    nodes["z"] = np.zeros(3)
    nodes["ux"] = np.array([0.0, 0.0, -0.03])
    nodes["ux_load"] = np.zeros(3)
    nodes["ux_held"] = np.array([0, 0, 1], dtype=np.int32)
    if mask is not None:
        nodes["contact_candidate"] = np.array(mask, dtype=np.int32)
    elements["nodes"] = np.array([[0, 1], [1, 2]], dtype=np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    return frame


def _pin(actual, expected, scale):
    actual, expected = np.broadcast_arrays(actual, expected)
    nonzero = expected != 0
    np.testing.assert_allclose(actual[nonzero], expected[nonzero], rtol=1e-8, atol=0)
    assert np.all(np.abs(actual[~nonzero]) / scale < 1e-10)


def _forces(nodes, normal, displacement, offsets, force_scale):
    position = np.column_stack([nodes[k] for k in "xyz"])
    gap = (position + displacement) @ normal - offsets
    assert np.max(np.abs(nodes["contact_gap"] - gap)) / 2 < 1e-10
    candidate = nodes["contact_candidate"] == 1
    contact = np.column_stack([nodes["contact_f" + k] for k in "xyz"])
    support = np.column_stack([nodes["support_f" + k] for k in "xyz"])
    load = np.zeros_like(contact)
    for j, k in enumerate("xyz"):
        if "u" + k + "_load" in nodes:
            load[:, j] = nodes["u" + k + "_load"]
    reaction = contact @ normal
    assert np.min(gap[candidate]) / 2 > -1e-10
    assert np.min(reaction) / force_scale > -1e-10
    _pin(gap * reaction, 0, 2 * force_scale)
    _pin(contact - reaction[:, None] * normal, 0, force_scale)
    _pin((contact + support + load).sum(axis=0), 0, force_scale)
    return contact, support


@pytest.mark.parametrize("solver", [fe.BandCholesky(), fe.SparseCholesky(), fe.ConjugateGradient(1e-13, 100)])
def test_run_bar_closes_and_reopens(solver):
    # EA/L = 100, d = 0.01. Minimize 50(v+D)^2 + Pv for v >= -d.
    # R = 100(v+D)+P, S = -100(v+D). Both segments have equal strain.
    frame = _bar((1, 1, 0))
    plane = fe.RigidPlane((2, 0, 0), -0.01)
    problem = _problem(fe.LinearSegment(), fe.AxialBar(200), plane, solver)
    for drive, load, tip, gap, reaction, support in (
        (0.005, 0, -0.005, 0.005, 0, 0),
        (0.01, 0, -0.01, 0, 0, 0),
        (0.03, 0, -0.01, 0, 2, -2),
        (0.005, 0, -0.005, 0.005, 0, 0),
        (0.005, 1, -0.01, 0, 0.5, 0.5),
    ):
        frame["nodes"]["ux"] = np.array([0.0, 0.0, -drive])
        frame["nodes"]["ux_load"] = np.array([-float(load), 0.0, 0.0])
        assert problem.run(frame) < 1e-10
        nodes = frame["nodes"]
        scale = 1 + load + 100 * drive
        ux = np.array([tip, (tip - drive) / 2, -drive])
        _pin(nodes["ux"], ux, 2)
        _pin(nodes["contact_gap"], [gap, 1.01 + ux[1], 2.01 - drive], 2)
        u = np.column_stack([nodes["ux"], np.zeros((3, 2))])
        r, s = _forces(nodes, np.array(plane.normal), u, plane.offset, scale)
        _pin(r, [[reaction, 0, 0], [0, 0, 0], [0, 0, 0]], scale)
        _pin(s, [[0, 0, 0], [0, 0, 0], [support, 0, 0]], scale)
        np.testing.assert_array_equal(nodes["ux_load"], [-load, 0, 0])
        np.testing.assert_array_equal(nodes["ux_held"], [0, 0, 1])
        np.testing.assert_array_equal(nodes["contact_candidate"], [1, 1, 0])


@pytest.mark.parametrize(
    "drive, load, tip, reaction, support",
    [(0.03, 0, -0.01, 2, -2), (0.005, 1, -0.01, 0.5, 0.5), (0.005, 0, -0.005, 0, 0)],
)
@pytest.mark.parametrize("hold_x", [False, True])
def test_run_rotated_sliding_brick(drive, load, tip, reaction, support, hold_x):
    # L=2, area=1, E=200, nu=0. Only axial stress survives. Each bilinear
    # face shape integrates to 1/4. At D=.03 each tip gets (.3,.4,0) N.
    n, t = np.array([0.6, 0.8, 0]), np.array([-0.8, 0.6, 0])
    w = 0.004 * t + [0, 0, 0.003]
    element = fe.LinearHexahedron()
    xyz = element.nodes()
    end = xyz[:, 0] == 1
    position = xyz @ np.array([2 * n, t, [0, 0, 1]])
    exact = np.where(end, -drive, tip)[:, None] * n + w
    frame = molpy.Frame()
    nodes, elements = molpy.Block(), molpy.Block()
    nodes["contact_candidate"] = (~end).astype(np.int32)
    for d, k in enumerate("xyz"):
        held = end | (hold_x and d == 0)
        nodes[k] = position[:, d].copy()
        nodes["u" + k] = held * exact[:, d]
        nodes["u" + k + "_held"] = held.astype(np.int32)
        nodes["u" + k + "_load"] = (~end) * (-load * n[d] / 4)
    elements["nodes"] = np.arange(8, dtype=np.uint64).reshape(1, 8)
    frame["nodes"], frame["elements"] = nodes, elements
    plane = fe.RigidPlane((3, 4, 0), -0.01)
    problem = _problem(element, fe.Elasticity(200, 0), plane)
    assert problem.run(frame) < 1e-10
    nodes = frame["nodes"]
    u = np.column_stack([nodes["u" + k] for k in "xyz"])
    _pin(u, exact, 2)
    _pin(u @ t, 0.004, 2)
    _pin(nodes["contact_gap"], np.where(end, 2.01 - drive, 0.01 + tip), 2)
    scale = 1 + load + 100 * drive
    r, s = _forces(nodes, n, u, plane.offset, scale)
    _pin(r, (~end)[:, None] * (reaction * n / 4), scale)
    _pin(s, end[:, None] * (support * n / 4), scale)
    _pin(r.sum(axis=0), reaction * n, scale)
    _pin(s.sum(axis=0), support * n, scale)


def test_run_releases_initially_tight_tip():
    frame = _bar()
    frame["nodes"]["ux"] = np.array([0.0, 0.0, 0.01])
    problem = _problem(fe.LinearSegment(), fe.AxialBar(200), fe.RigidPlane((1, 0, 0), 0))
    assert problem.run(frame) < 1e-10
    _pin(frame["nodes"]["ux"], 0.01, 2)
    _pin(frame["nodes"]["contact_fx"], 0, 1)


def test_run_no_free_coordinate_after_closure():
    frame = _bar()
    frame["nodes"]["ux_held"] = np.array([0, 1, 1], dtype=np.int32)
    frame["nodes"]["ux"] = np.array([0.0, -0.02, -0.03])
    problem = _problem(fe.LinearSegment(), fe.AxialBar(200), fe.RigidPlane((1, 0, 0), -0.01))
    assert problem.run(frame) < 1e-10
    _pin(frame["nodes"]["ux"], [-0.01, -0.02, -0.03], 2)
    _pin(frame["nodes"]["contact_fx"], [2, 0, 0], 4)
    _pin(frame["nodes"]["support_fx"], [0, 0, -2], 4)


def test_set_contact_is_optional():
    problem = fe.StaticProblem()
    assert problem.contact is None
    problem.set_contact(fe.RigidPlane((3, 4, 0), -0.01))
    plane = problem.contact
    _pin(plane.normal, [0.6, 0.8, 0], 1)
    with pytest.raises(AttributeError):
        plane.offset = 0
    problem.set_contact(None)
    assert problem.contact is None
    assert plane.offset == -0.01
    problem.set_element(fe.LinearSegment())
    problem.set_weak_form(fe.AxialBar(200))
    problem.set_linear_solver(fe.BandCholesky())
    frame = _bar(None)
    assert problem.run(frame) < 1e-10
    _pin(frame["nodes"]["ux"], -0.03, 2)
    assert "contact_gap" not in frame["nodes"]


@pytest.mark.parametrize("mask", [None, [2, 0, 0], [0, 0, 1]])
def test_run_rejects_bad_selection(mask):
    problem = _problem(fe.LinearSegment(), fe.AxialBar(200), fe.RigidPlane((1, 0, 0), -0.01))
    frame = _bar(mask)
    with pytest.raises(ValueError, match="contact_candidate"):
        problem.run(frame)
    assert "contact_gap" not in frame["nodes"]
    np.testing.assert_array_equal(frame["nodes"]["ux"], [0, 0, -0.03])


def test_run_rejects_incompatible_geometry_and_form():
    frame = _bar()
    problem = _problem(fe.LinearSegment(), fe.AxialBar(200), fe.RigidPlane((1, 1, 0), 0))
    with pytest.raises(ValueError, match="x-normal"):
        problem.run(frame)
    problem.set_weak_form(fe.Conduction(200))
    for suffix in ("", "_load", "_held"):
        frame["nodes"]["temperature" + suffix] = np.array(frame["nodes"]["ux" + suffix])
    with pytest.raises(ValueError, match="Elasticity"):
        problem.run(frame)


def test_run_rejects_wrong_mask_type():
    frame = _bar(None)
    frame["nodes"]["contact_candidate"] = np.array([1.0, 0.0, 0.0])
    problem = _problem(fe.LinearSegment(), fe.AxialBar(200), fe.RigidPlane((1, 0, 0), -0.01))
    with pytest.raises(ValueError, match="contact_candidate"):
        problem.run(frame)


def test_run_rejects_nonfinite_load():
    frame = _bar()
    frame["nodes"]["ux_load"] = np.array([np.inf, 0.0, 0.0])
    problem = _problem(fe.LinearSegment(), fe.AxialBar(200), fe.RigidPlane((1, 0, 0), -0.01))
    with pytest.raises(ValueError, match="finite"):
        problem.run(frame)
    assert "contact_gap" not in frame["nodes"]


def test_run_contact_cannot_replace_support():
    # Two disconnected segments. The plane would stabilize the first segment
    # at zero gap, but it can still translate freely when contact opens.
    frame = molpy.Frame()
    nodes, elements = molpy.Block(), molpy.Block()
    nodes["x"] = np.arange(4, dtype=float)
    nodes["y"] = np.zeros(4)
    nodes["z"] = np.zeros(4)
    nodes["ux"] = np.zeros(4)
    nodes["ux_load"] = np.zeros(4)
    nodes["ux_held"] = np.array([0, 0, 0, 1], dtype=np.int32)
    nodes["contact_candidate"] = np.array([1, 0, 0, 0], dtype=np.int32)
    elements["nodes"] = np.array([[0, 1], [2, 3]], dtype=np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    problem = _problem(fe.LinearSegment(), fe.AxialBar(200), fe.RigidPlane((1, 0, 0), 0))
    with pytest.raises(RuntimeError, match="positive definite"):
        problem.run(frame)
    assert "contact_gap" not in frame["nodes"]
