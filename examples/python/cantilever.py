#!/usr/bin/env python3
"""Static finite elements: a cantilever, against beam theory.

A square aluminium beam ten times as long as it is wide is clamped at one end
and loaded sideways at the other. Beam theory gives the deflection of the end,

    F L^3 / (3 E I) + F L / (kappa G A).

The script solves the same beam with linear and quadratic tetrahedra on three
meshes. A linear tetrahedron has one strain for its whole volume, so it cannot
bend and the beam comes out too stiff; the quadratic one agrees with beam
theory on the coarsest mesh.

It shows the parts of ``atomiverse.finite_element`` (an element, a weak form
and a linear solver, each set on its own) and the mesh as a ``molpy.Frame``.
It exits nonzero if the finest quadratic mesh is more than 0.1 % off.

Run with an Atomiverse that carries the ``fem`` module::

    python examples/python/cantilever.py
"""

from __future__ import annotations

import itertools
import sys

import molpy
import numpy as np

from atomiverse.finite_element import (
    BandCholesky,
    Elasticity,
    LinearTetrahedron,
    QuadraticTetrahedron,
    StaticProblem,
)

YOUNGS_MODULUS = 70e9  # [Pa]
# Beam theory ignores the sideways contraction that a clamp prevents.
POISSON_RATIO = 0.0
LENGTH, WIDTH = 1.0, 0.1  # [m]
FORCE = 1000.0  # [N]


def beam_theory() -> float:
    """Deflection of the loaded end [m]."""
    area, inertia = WIDTH**2, WIDTH**4 / 12
    shear = YOUNGS_MODULUS / (2 * (1 + POISSON_RATIO))
    kappa = 10 * (1 + POISSON_RATIO) / (12 + 11 * POISSON_RATIO)
    return FORCE * LENGTH**3 / (3 * YOUNGS_MODULUS * inertia) + FORCE * LENGTH / (
        kappa * shear * area
    )


def mesh(element, across: int) -> tuple[np.ndarray, np.ndarray]:
    """Cut the beam into cubes and every cube into six tetrahedra.

    Returns the node positions, numbered along the beam, and the node rows of
    each element.
    """
    cells = np.array([10 * across, across, across])
    # One tetrahedron per order in which the three axes are walked.
    tetrahedra = []
    for axes in itertools.permutations(range(3)):
        edges = np.cumsum(np.eye(3)[list(axes)], axis=0)
        if np.linalg.det(edges) < 0:
            edges = edges[[0, 2, 1]]
        tetrahedra.append(element.nodes() @ edges)
    origins = np.stack(np.meshgrid(*map(np.arange, cells), indexing="ij"), axis=-1)
    points = origins.reshape(-1, 1, 1, 3) + np.array(tetrahedra)
    # Nodes sit on a grid that is `order` times finer than the cells.
    grid = np.rint(element.order() * points).astype(np.int64).reshape(-1, 3)
    unique, rows = np.unique(grid, axis=0, return_inverse=True)
    position = unique * np.array([LENGTH, WIDTH, WIDTH]) / (element.order() * cells)
    return position, rows.reshape(-1, len(element.nodes())).astype(np.uint64)


def end_load(
    element, position: np.ndarray, rows: np.ndarray, across: int
) -> np.ndarray:
    """Spread FORCE evenly over the end x = LENGTH."""
    load = np.zeros(len(position))
    per_triangle = FORCE / (2 * across**2)
    for face in element.faces():
        nodes = rows[:, [node for node, _ in face]]
        on_end = np.all(position[nodes, 0] == LENGTH, axis=1)
        for node, share in face:
            np.add.at(load, rows[on_end, node], per_triangle * share)
    return load


def deflection(element, across: int) -> tuple[int, float]:
    """Solve one mesh; return its number of elements and the deflection [m]."""
    position, rows = mesh(element, across)
    load = end_load(element, position, rows, across)
    clamped = (position[:, 0] == 0).astype(np.int32)

    nodes = molpy.Block()
    for d, axis in enumerate("xyz"):
        nodes[axis] = position[:, d].copy()
        nodes[f"u{axis}"] = np.zeros(len(position))
        nodes[f"u{axis}_load"] = load if axis == "z" else np.zeros(len(position))
        nodes[f"u{axis}_held"] = clamped
    elements = molpy.Block()
    elements["nodes"] = rows
    frame = molpy.Frame()
    frame["nodes"] = nodes
    frame["elements"] = elements

    problem = StaticProblem()
    problem.set_element(element)
    problem.set_weak_form(Elasticity(YOUNGS_MODULUS, POISSON_RATIO))
    problem.set_linear_solver(BandCholesky())
    problem.run(frame)
    return len(rows), float(frame["nodes"]["uz"][-1])


def main() -> int:
    exact = beam_theory()
    print(f"beam theory: {1e3 * exact:.4f} mm\n")
    print(f"{'element':<22} {'elements':>8} {'deflection':>13} {'error':>9}")
    error = float("nan")
    for element in (LinearTetrahedron(), QuadraticTetrahedron()):
        for across in (1, 2, 4):
            count, end = deflection(element, across)
            error = end / exact - 1
            print(
                f"{type(element).__name__:<22} {count:>8} {1e3 * end:>10.4f} mm {error:>+9.2%}"
            )
    return 0 if abs(error) < 1e-3 else 1


if __name__ == "__main__":
    sys.exit(main())
