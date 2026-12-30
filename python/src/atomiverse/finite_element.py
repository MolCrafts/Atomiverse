"""Static finite elements and elastic modes (mirrors the ``cpu/finite_element/`` backend dir).

A ``StaticProblem`` solves ``K u = f`` on a mesh and is assembled from three
parts, each replaceable on its own::

    problem = StaticProblem()
    problem.set_element(QuadraticTetrahedron())
    problem.set_weak_form(Elasticity(youngs_modulus=70e9, poisson_ratio=0.33))
    problem.set_linear_solver(BandCholesky())
    residual = problem.run(frame)

====================  ========================================================
``set_element``       ``LinearSegment``, ``LinearTriangle``,
                      ``LinearTetrahedron``, ``QuadraticTetrahedron``,
                      ``LinearHexahedron``, ``QuadraticHexahedron``
``set_weak_form``     ``AxialBar``, ``Elasticity``, ``ThinShell``,
                      ``EulerBernoulliBeam``, ``Conduction``
``set_linear_solver`` ``ConjugateGradient``, ``BandCholesky``,
                      ``SparseCholesky``
====================  ========================================================

For one load increment of a small-strain solid, set the element and linear
solver on ``J2Plasticity(E, nu, Y, H)``. Supply E, Y and H in Pa, displacements
in m and total nodal forces in N, or use consistent units. Its ``run(frame)``
returns the scaled free force imbalance. The ``j2`` block stores dimensionless
``plastic_xx``, ``plastic_yy``, ``plastic_zz``, ``plastic_xy``, ``plastic_yz``,
``plastic_xz`` (tensor shear) and ``equivalent_plastic_strain``. Initialize these
float64 fields to zero, with ``element.points_per_element`` consecutive rows
per element. Success writes ``stress_*`` in Pa and commits the new history.
Restart on a copy of the Frame with unchanged mesh and point order. A failed
solve leaves the previous state intact.

For frictionless contact on a ``StaticProblem``, use
``problem.set_contact(RigidPlane((1, 0, 0), -0.01))``
and mark candidates with ``nodes.contact_candidate`` (int32, 1 or 0). The plane
constrains their displaced positions to the positive side of the unit normal.
Read ``contact_gap`` [m], ``contact_fx``, ``contact_fy``, ``contact_fz`` and the
corresponding ``support_fx``, ``support_fy``, ``support_fz`` [N] from the nodes.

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
``temperature`` [K] with a heat flow [W] for ``Conduction``. For ``ThinShell`` on xy
triangles, supply all three displacements with forces and the positive
derivatives of ``uz``, ``slope_x`` and ``slope_y``, with moments [N m].
For ``EulerBernoulliBeam`` on xy segments, supply ``ux``, ``uy`` [m] with forces [N]
and ``rotation_z`` [rad] with moments [N m], positive counterclockwise about +z.
Every column of the chosen weak form is required. Any consistent unit system works.

For ``Conduction(k)``, optionally add a ``heat_flux`` block with one row per
affine exterior face of a tetrahedron or hexahedron. Use zero-based int32
``element_row`` and ``face`` indices into the mesh and ``element.faces()``, and
float64 ``flux`` [W/m²], positive inward. These powers add to the required
``temperature_load`` [W]. Omit the block for nodal loads alone.

Use ``add_brick_mesh(frame, element, counts, lower, upper)`` to add positions
and connectivity to a frame without either mesh block. It returns None.
Give three positive cell counts and increasing bounds in xyz order for a
uniform box of linear or quadratic hexahedra.

``element.faces()`` gives the share of a uniform flux that each node of a face
carries, which turns a pressure into node loads.

For nearly incompressible materials with ``LinearTetrahedron``, use
``Elasticity(2.998, 0.499, volumetric_strain=VolumetricStrain.Nodal)``.
This averages volume change at vertices and keeps shear local. The default
``VolumetricStrain.Element`` integrates the full energy in each element.

For solid bending, check mesh convergence and consider quadratic elements or
``LinearHexahedron(strain=HexahedronStrain.Enhanced)`` with ``Elasticity``.
The default ``HexahedronStrain.Standard`` also supports conduction.

CPU only: there is no ``device=`` argument. The names exist on an extension
built with the ``fem`` module (``ATV_BUILD_FEM=ON``); on one built without it,
importing this module raises ``MissingDomainError`` (an ``ImportError``).
"""

from __future__ import annotations

from atomiverse._binding import _cpp, require_domain

require_domain(__name__, "fem")

#: Mesh problems.
add_brick_mesh = _cpp.add_brick_mesh
StaticProblem = _cpp.StaticProblem
RigidPlane = _cpp.RigidPlane
ElasticModes = _cpp.ElasticModes
J2Plasticity = _cpp.J2Plasticity

#: Elements — ``cpu::fem::Element``.
LinearSegment = _cpp.LinearSegment
LinearTriangle = _cpp.LinearTriangle
LinearTetrahedron = _cpp.LinearTetrahedron
QuadraticTetrahedron = _cpp.QuadraticTetrahedron
HexahedronStrain = _cpp.HexahedronStrain
LinearHexahedron = _cpp.LinearHexahedron
QuadraticHexahedron = _cpp.QuadraticHexahedron

#: Weak forms — ``cpu::fem::WeakForm``.
AxialBar = _cpp.AxialBar
EulerBernoulliBeam = _cpp.EulerBernoulliBeam
Elasticity = _cpp.Elasticity
VolumetricStrain = _cpp.VolumetricStrain
ThinShell = _cpp.ThinShell
Conduction = _cpp.Conduction

#: Linear solvers — ``cpu::fem::LinearSolver``.
ConjugateGradient = _cpp.ConjugateGradient
BandCholesky = _cpp.BandCholesky
SparseCholesky = _cpp.SparseCholesky

__all__ = [
    "AxialBar",
    "BandCholesky",
    "Conduction",
    "ConjugateGradient",
    "ElasticModes",
    "Elasticity",
    "EulerBernoulliBeam",
    "HexahedronStrain",
    "J2Plasticity",
    "LinearHexahedron",
    "LinearSegment",
    "LinearTetrahedron",
    "LinearTriangle",
    "QuadraticHexahedron",
    "QuadraticTetrahedron",
    "RigidPlane",
    "SparseCholesky",
    "StaticProblem",
    "ThinShell",
    "VolumetricStrain",
    "add_brick_mesh",
]
