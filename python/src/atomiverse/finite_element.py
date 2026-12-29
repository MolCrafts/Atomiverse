"""Static finite elements and elastic modes (mirrors the ``cpu/finite_element/`` backend dir).

A ``StaticProblem`` solves ``K u = f`` on a mesh and is assembled from three
parts, each replaceable on its own::

    problem = StaticProblem()
    problem.set_element(QuadraticTetrahedron())
    problem.set_weak_form(Elasticity(youngs_modulus=70e9, poisson_ratio=0.33))
    problem.set_linear_solver(BandCholesky())
    residual = problem.run(frame)

====================  ========================================================
``set_element``       ``LinearSegment``, ``LinearTetrahedron``,
                      ``QuadraticTetrahedron``, ``LinearHexahedron``,
                      ``QuadraticHexahedron``
``set_weak_form``     ``AxialBar``, ``Elasticity``, ``Conduction``
``set_linear_solver`` ``ConjugateGradient``, ``BandCholesky``
====================  ========================================================

For free vibrations, set the element and elastic weak form on
``ElasticModes(density)``. Its ``run(frame)`` returns angular frequencies and
mass-normalized modes without changing the mesh. Held components are zero.

The mesh is a ``molpy.Frame``
-----------------------------
============  ============  =======  =======================================
block         column        dtype    content
============  ============  =======  =======================================
``nodes``     ``x y z``     float64  position
``nodes``     ``X``         float64  the unknown: input where held, solution
                                     elsewhere
``nodes``     ``X_load``    float64  applied load
``nodes``     ``X_held``    int32    nonzero where the unknown is held
``elements``  ``nodes``     uint64   node rows, shape (elements, nodes per
                                     element), in the order of
                                     ``element.nodes()``
============  ============  =======  =======================================

``X`` is ``ux``, ``uy``, ``uz`` [m] with forces [N] for ``Elasticity``, only
``ux`` for ``AxialBar`` (a bar of ``LinearSegment`` along x), and
``temperature`` [K] with a heat flow [W] for ``Conduction``. Every column of
the chosen weak form is required. Any consistent unit system works.

``element.faces()`` gives the share of a uniform flux that each node of a face
carries, which turns a pressure into node loads.

The linear tetrahedron and hexahedron are too stiff in bending; use
``QuadraticTetrahedron`` or ``QuadraticHexahedron`` there.

CPU only: there is no ``device=`` argument. The names exist on an extension
built with the ``fem`` module (``ATV_BUILD_FEM=ON``); on one built without it,
importing this module raises ``MissingDomainError`` (an ``ImportError``).
"""

from __future__ import annotations

from atomiverse._binding import _cpp, require_domain

require_domain(__name__, "fem")

#: Mesh problems.
StaticProblem = _cpp.StaticProblem
ElasticModes = _cpp.ElasticModes

#: Elements — ``cpu::fem::Element``.
LinearSegment = _cpp.LinearSegment
LinearTetrahedron = _cpp.LinearTetrahedron
QuadraticTetrahedron = _cpp.QuadraticTetrahedron
LinearHexahedron = _cpp.LinearHexahedron
QuadraticHexahedron = _cpp.QuadraticHexahedron

#: Weak forms — ``cpu::fem::WeakForm``.
AxialBar = _cpp.AxialBar
Elasticity = _cpp.Elasticity
Conduction = _cpp.Conduction

#: Linear solvers — ``cpu::fem::LinearSolver``.
ConjugateGradient = _cpp.ConjugateGradient
BandCholesky = _cpp.BandCholesky

__all__ = [
    "AxialBar",
    "BandCholesky",
    "Conduction",
    "ConjugateGradient",
    "ElasticModes",
    "Elasticity",
    "LinearHexahedron",
    "LinearSegment",
    "LinearTetrahedron",
    "QuadraticHexahedron",
    "QuadraticTetrahedron",
    "StaticProblem",
]
