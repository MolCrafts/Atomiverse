#!/usr/bin/env python3
"""Compare volume integration rules for nearly incompressible pure bending.

Run with python examples/python/tet4_bending.py. The exact displacement is
κ(-xy, (x²-z²)/2, yz) on [0,2] × [-1/2,1/2] × [0,1/2]. Its strain is
κ diag(-y,0,y), with zero trace. For μ = 1 the tip moves by 2κ and the
applied loads do work 4κ² ∫ y² dV = κ²/3 at the final displacement.
"""

import atomiverse as atv
import molpy
import numpy as np
from cantilever import cells

fe = atv.finite_element
KAPPA = 0.001


def bending_mesh(m: int) -> tuple[molpy.Frame, int]:
    """Build six tetrahedra per cube of side 1/m, numbered along x."""
    element = fe.LinearTetrahedron()
    count = np.array([2 * m, m, m // 2])
    grid = np.indices(count + 1).reshape(3, -1).T
    origins = np.indices(count).reshape(3, -1).T
    corners = origins[:, None, None, :] + cells(element).astype(int)
    rows = np.ravel_multi_index(corners.reshape(-1, 3).T, count + 1).reshape(-1, 4)
    position = grid / m
    position[:, 1] -= 0.5

    # Symmetry planes and one pin at the origin remove all rigid motions.
    x, y, z = grid.T
    held = (x == 0, (x == 0) & (2 * y == m) & (z == 0), z == 0)
    tip = np.flatnonzero((x == 2 * m) & (2 * y == m) & (z == 0)).item()
    load = np.zeros_like(position)
    area = 0.5 / m**2
    for face in element.faces():
        triangle = rows[:, [i for i, _ in face]]
        for d, slope in ((0, -2 * KAPPA), (2, 2 * KAPPA)):
            boundary = triangle[np.all(grid[triangle, d] == count[d], axis=1)]
            traction = slope * position[boundary, 1]
            # Exact integral of N_i t for linear traction over a triangle.
            np.add.at(load[:, d], boundary, area * (traction + traction.sum(axis=1, keepdims=True)) / 12)

    nodes, elements = molpy.Block(), molpy.Block()
    for d, axis in enumerate("xyz"):
        nodes[axis] = position[:, d].copy()
        nodes[f"u{axis}"] = np.zeros(len(grid))
        nodes[f"u{axis}_held"] = held[d].astype(np.int32)
        nodes[f"u{axis}_load"] = load[:, d].copy()
    elements["nodes"] = rows.astype(np.uint64)
    frame = molpy.Frame()
    frame["nodes"], frame["elements"] = nodes, elements
    return frame, tip


def main() -> None:
    problem = fe.StaticProblem(tol=1e-10)
    problem.set_element(fe.LinearTetrahedron())
    problem.set_linear_solver(fe.BandCholesky())
    print("   m    tets     rule    tip error   work error    residual")
    previous = (np.inf, np.inf)
    for m in (4, 8, 12, 16):
        frame, tip = bending_mesh(m)
        for rule in (fe.VolumetricStrain.Element, fe.VolumetricStrain.Nodal):
            problem.set_weak_form(fe.Elasticity(2.998, 0.499, volumetric_strain=rule))
            residual = problem.run(frame)
            nodes = frame["nodes"]
            work = sum(np.dot(nodes[f"u{k}"], nodes[f"u{k}_load"]) for k in "xyz")
            tip_error = abs(nodes["uy"][tip] / (2 * KAPPA) - 1)
            work_error = abs(work / (KAPPA**2 / 3) - 1)
            print(f"{m:4} {6 * m**3:7} {rule.name:>8} {tip_error:12.4%} {work_error:12.4%} {residual:11.3e}")
            if rule == fe.VolumetricStrain.Nodal:
                if not (tip_error < previous[0] and work_error < previous[1]):
                    raise RuntimeError("Nodal tip and work errors must decrease with refinement")
                previous = tip_error, work_error
    if max(previous) >= 0.02:
        raise RuntimeError("Refine the mesh until both nodal errors are below 2%")


if __name__ == "__main__":
    main()
