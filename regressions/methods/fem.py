"""Finite elements: systems, calls and rows."""

from __future__ import annotations

import atomiverse as atv
import molpy
import numpy as np
from model import FORCE, Method, _attach_bar
from systems import (
    three_atoms,
)


def _continuum_static(frame, want):
    fem = atv.finite_element
    problem = fem.StaticProblem()
    problem.set_element(_attach_bar(frame, load=0.5))
    problem.set_weak_form(fem.AxialBar(8.0))
    problem.set_linear_solver(fem.BandCholesky())
    coupling = atv.multiscale.StaticContinuumTie(problem, 5.0)
    if FORCE in want:
        coupling.calc_forces(frame)
    else:
        coupling.calc_energy(frame)


def _tet4_nodal(frame, want):
    """Apply the two relative z positions as loads on unequal tetrahedra."""
    fe = atv.finite_element
    z = frame["atoms"]["z"]
    load = np.array([z[0] - z[1], z[2] - z[1]])
    nodes, elements = molpy.Block(), molpy.Block()
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -2]], dtype=float)
    for axis, pos in zip("xyz", points.T, strict=True):
        nodes[axis] = pos.copy()
        nodes[f"u{axis}"] = np.zeros(5)
        nodes[f"u{axis}_held"] = np.ones(5, dtype=np.int32)
        nodes[f"u{axis}_load"] = np.zeros(5)
    nodes["uz_held"] = np.array([1, 1, 1, 0, 0], dtype=np.int32)
    nodes["uz_load"] = np.r_[np.zeros(3), load]
    elements["nodes"] = np.array([[0, 1, 2, 3], [0, 2, 1, 4]], dtype=np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    problem = fe.StaticProblem(tol=1e-10)
    problem.set_element(fe.LinearTetrahedron())
    problem.set_weak_form(fe.Elasticity(1.499, 0.499, fe.VolumetricStrain.Nodal))
    problem.set_linear_solver(fe.BandCholesky())
    problem.run(frame)
    # At stationarity Π = -fᵀu/2 and -dΠ/dz = (df/dz)ᵀu.
    up, um = frame["nodes"]["uz"][3:]
    frame.meta["energy"] = -0.5 * (load[0] * up + load[1] * um)
    if FORCE in want:
        frame["atoms"]["fx"] = np.zeros(3)
        frame["atoms"]["fy"] = np.zeros(3)
        frame["atoms"]["fz"] = np.array([up, -up - um, um])


def _j2_plasticity(frame, want):
    """Differentiate one tensile plastic increment from the virgin state."""
    fem = atv.finite_element
    x = frame["atoms"]["x"]
    strain = 0.001 * (x[2] - x[0])
    element = fem.LinearTetrahedron()
    nodes, elements, points = molpy.Block(), molpy.Block(), molpy.Block()
    for axis, position in zip("xyz", element.nodes().T, strict=True):
        nodes[axis] = position.copy()
        nodes["u" + axis] = strain * position if axis == "x" else np.zeros(4)
        nodes[f"u{axis}_held"] = ((position == 0) | (axis == "x")).astype(np.int32)
        nodes[f"u{axis}_load"] = np.zeros(4)
    elements["nodes"] = np.arange(4, dtype=np.uint64).reshape(1, 4)
    for suffix in ("xx", "yy", "zz", "xy", "yz", "xz"):
        points["plastic_" + suffix] = np.zeros(1)
    points["equivalent_plastic_strain"] = np.zeros(1)
    frame["nodes"], frame["elements"], frame["j2"] = nodes, elements, points
    young, initial, hardening = 200000, 200, 20000
    problem = fem.J2Plasticity(young, 0.3, initial, hardening)
    problem.set_element(element)
    problem.set_linear_solver(fem.BandCholesky())
    problem.run(frame)
    stress = frame["j2"]["stress_xx"][0]
    alpha = frame["j2"]["equivalent_plastic_strain"][0]
    # The minimized incremental potential includes dissipation Y Δα.
    volume = 1 / 6
    frame.meta["energy"] = volume * (stress**2 / (2 * young) + hardening * alpha**2 / 2 + initial * alpha)
    if FORCE in want:
        frame["atoms"]["fx"] = volume * stress * np.array([0.001, 0, -0.001])
        frame["atoms"]["fy"] = np.zeros(3)
        frame["atoms"]["fz"] = np.zeros(3)


def _thin_shell(frame, want):
    """Minimize qᵀ K q / 2 − fᵀ q with f = P (R − R0) on a clamped strip."""
    fem = atv.finite_element
    position = np.column_stack([frame["atoms"][k] for k in "xyz"])
    # Consistent reduced units. P has units of force per length.
    coupling = np.array([5.0, 5.0, 0.25])
    load = coupling * (position - [[4, 5, 5], [6, 5, 5], [8, 5, 5]])
    nodes, elements = molpy.Block(), molpy.Block()
    nodes["x"] = np.repeat([0.0, 1.0], 3)
    nodes["y"] = np.tile([0.0, 0.5, 1.0], 2)
    nodes["z"] = np.zeros(6)
    for j, name in enumerate(("ux", "uy", "uz", "slope_x", "slope_y")):
        nodes[name] = np.zeros(6)
        nodes[name + "_held"] = np.array([1, 1, 1, 0, 0, 0], dtype=np.int32)
        nodes[name + "_load"] = np.r_[np.zeros(3), load[:, j]] if j < 3 else np.zeros(6)
    elements["nodes"] = np.array([[0, 3, 4], [0, 4, 1], [1, 4, 5], [1, 5, 2]], dtype=np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    problem = fem.StaticProblem(tol=1e-10)
    problem.set_element(fem.LinearTriangle())
    problem.set_weak_form(fem.ThinShell(11250, 0.25, 0.1))
    problem.set_linear_solver(fem.BandCholesky())
    problem.run(frame)
    # At equilibrium Kq = f, so the potential is −fᵀq/2 and stationarity gives F = Pᵀq.
    q = np.column_stack([frame["nodes"]["u" + k][3:] for k in "xyz"])
    frame.meta["energy"] = float(-0.5 * np.vdot(load, q))
    if FORCE in want:
        for k, column in zip("xyz", (coupling * q).T, strict=True):
            frame["atoms"].insert("f" + k, column.copy())


def _rigid_plane_contact(frame, want):
    """Vary plane position inside closure. The contact reaction is dU/dh."""
    fem = atv.finite_element
    z = frame["atoms"]["z"]
    offset = -0.01 + 0.01 * (z[0] - z[1])
    nodes, elements = molpy.Block(), molpy.Block()
    nodes["x"] = np.arange(3, dtype=float)
    nodes["y"] = np.zeros(3)
    nodes["z"] = np.zeros(3)
    nodes["ux"] = np.array([0.0, 0.0, -0.03])
    nodes["ux_load"] = np.zeros(3)
    nodes["ux_held"] = np.array([0, 0, 1], dtype=np.int32)
    nodes["contact_candidate"] = np.array([1, 0, 0], dtype=np.int32)
    elements["nodes"] = np.array([[0, 1], [1, 2]], dtype=np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    problem = fem.StaticProblem(tol=1e-11)
    problem.set_element(fem.LinearSegment())
    problem.set_weak_form(fem.AxialBar(200))
    problem.set_linear_solver(fem.BandCholesky())
    problem.set_contact(fem.RigidPlane((1, 0, 0), offset))
    problem.run(frame)
    # Two unit segments, each storing EA (Δu)² / (2 Δx).
    frame.meta["energy"] = float(100 * np.sum(np.diff(frame["nodes"]["ux"]) ** 2))
    if FORCE in want:
        reaction = frame["nodes"]["contact_fx"][0]
        frame["atoms"].insert("fx", np.zeros(3))
        frame["atoms"].insert("fy", np.zeros(3))
        frame["atoms"].insert("fz", np.array([-0.01, 0.01, 0]) * reaction)


def _brick_mesh(frame, want):
    """Uniform axial traction q on a clamped prism at zero Poisson ratio."""
    q = float(frame["atoms"]["x"][1] - frame["atoms"]["x"][0])
    length, width, height, young = 3.0, 2.0, 1.0, 100.0
    area = width * height
    # Uniform strain q/E minimizes the potential for every q.
    frame.meta["energy"] = -(q**2) * area * length / (2 * young)
    if FORCE not in want:
        return

    fem = atv.finite_element
    element = fem.QuadraticHexahedron()
    counts = (3, 2, 2)
    fem.add_brick_mesh(frame, element, counts, (0, 0, 0), (length, width, height))
    nodes = frame["nodes"]
    x = nodes["x"]
    rows = frame["elements"]["nodes"]
    p = np.zeros_like(x)
    face_area = area / (counts[1] * counts[2])
    for face in element.faces():
        end = np.all(x[rows[:, [node for node, _ in face]]] == length, axis=1)
        for node, share in face:
            np.add.at(p, rows[end, node], face_area * share)
    for axis in "xyz":
        nodes["u" + axis] = np.zeros_like(x)
        nodes[f"u{axis}_held"] = (x == 0).astype(np.int32)
        nodes[f"u{axis}_load"] = q * p if axis == "x" else np.zeros_like(x)
    problem = fem.StaticProblem(tol=1e-10)
    problem.set_element(element)
    problem.set_weak_form(fem.Elasticity(young, 0))
    problem.set_linear_solver(fem.BandCholesky())
    problem.run(frame)
    # At equilibrium -dΠ/dq = pᵀu, including the negative corner shares.
    work = float(p @ frame["nodes"]["ux"])
    frame["atoms"].insert("fx", np.array([-work, work, 0.0]))
    frame["atoms"].insert("fy", np.zeros(3))
    frame["atoms"].insert("fz", np.zeros(3))


def _euler_bernoulli_beam(frame, want):
    """A clamped beam driven by a tip moment M linear in the atomic y coordinates."""
    weights = np.array([1.0, -2.0, 1.0])
    moment = float(weights @ frame["atoms"]["y"])
    length, rigidity = 2.0, 10.0
    # Minimized potential in reduced units, with tip rotation ML/EI.
    frame.meta["energy"] = -(moment**2) * length / (2 * rigidity)
    if FORCE not in want:
        return

    fem = atv.finite_element
    nodes, elements = molpy.Block(), molpy.Block()
    nodes["x"] = np.array([0.0, length / 2, length])
    nodes["y"] = np.zeros(3)
    nodes["z"] = np.zeros(3)
    for field in ("ux", "uy", "rotation_z"):
        nodes[field] = np.zeros(3)
        nodes[field + "_held"] = np.array([1, 0, 0], dtype=np.int32)
        nodes[field + "_load"] = np.array([0.0, 0.0, moment if field == "rotation_z" else 0.0])
    elements["nodes"] = np.array([[0, 1], [2, 1]], dtype=np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    problem = fem.StaticProblem(tol=1e-10)
    problem.set_element(fem.LinearSegment())
    problem.set_weak_form(fem.EulerBernoulliBeam(100, rigidity))
    problem.set_linear_solver(fem.BandCholesky())
    problem.run(frame)
    # The computed tip rotation is conjugate to the applied moment.
    frame["atoms"].insert("fx", np.zeros(3))
    frame["atoms"].insert("fy", weights * frame["nodes"]["rotation_z"][2])
    frame["atoms"].insert("fz", np.zeros(3))


def _enhanced_hex8(frame, want, solver=None):
    """A clamped brick under an end couple controlled by three y coordinates."""
    weights = np.array([1.0, -2.0, 1.0])
    q = float(weights @ frame["atoms"]["y"])
    # Pure bending at zero Poisson ratio, with a unit square cross section.
    length, young, inertia = 2.0, 100.0, 1.0 / 12
    frame.meta["energy"] = -(q**2) * length / (2 * young * inertia)
    if FORCE not in want:
        return

    fem = atv.finite_element
    element = fem.LinearHexahedron(strain=fem.HexahedronStrain.Enhanced)
    xyz = element.nodes() * [length, 1, 1]
    p = (xyz[:, 0] == length) * (0.5 - xyz[:, 2])
    nodes, elements = molpy.Block(), molpy.Block()
    for d, axis in enumerate("xyz"):
        nodes[axis] = xyz[:, d].copy()
        nodes["u" + axis] = np.zeros(8)
        nodes[f"u{axis}_held"] = (xyz[:, 0] == 0).astype(np.int32)
        nodes[f"u{axis}_load"] = q * p if axis == "x" else np.zeros(8)
    elements["nodes"] = np.arange(8, dtype=np.uint64).reshape(1, 8)
    frame["nodes"], frame["elements"] = nodes, elements
    problem = fem.StaticProblem()
    problem.set_element(element)
    problem.set_weak_form(fem.Elasticity(young, 0))
    problem.set_linear_solver(fem.BandCholesky() if solver is None else solver)
    problem.run(frame)
    # For the nodal load q p, the end rotation p^T u is -dV/dq.
    rotation = float(p @ frame["nodes"]["ux"])
    frame["atoms"].insert("fx", np.zeros(3))
    frame["atoms"].insert("fy", weights * rotation)
    frame["atoms"].insert("fz", np.zeros(3))


# fmt: off
METHODS = [
    Method("continuum-static", three_atoms, _continuum_static, frozenset({FORCE}), ("ATV_BUILD_FEM", "ATV_BUILD_MD")),
    Method("tet4-nodal", three_atoms, _tet4_nodal, frozenset({FORCE}), ("ATV_BUILD_FEM",)),
    Method("brick-mesh", three_atoms, _brick_mesh, frozenset({FORCE}), ("ATV_BUILD_FEM",)),
    Method("enhanced-hex8", three_atoms, _enhanced_hex8, frozenset({FORCE}), ("ATV_BUILD_FEM",)),
    Method("rigid-plane-contact", three_atoms, _rigid_plane_contact, frozenset({FORCE}), ("ATV_BUILD_FEM",)),
    Method("sparse-cholesky", three_atoms, lambda frame, want: _enhanced_hex8(frame, want, atv.finite_element.SparseCholesky()), frozenset({FORCE}), ("ATV_BUILD_FEM",)),
    Method("euler-bernoulli-beam", three_atoms, _euler_bernoulli_beam, frozenset({FORCE}), ("ATV_BUILD_FEM",)),
    Method("j2-plasticity", three_atoms, _j2_plasticity, frozenset({FORCE}), ("ATV_BUILD_FEM",)),
    Method("thin-shell", three_atoms, _thin_shell, frozenset({FORCE}), ("ATV_BUILD_FEM",)),
]
# fmt: on
