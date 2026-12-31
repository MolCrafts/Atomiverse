"""Atoms tied to a static or moving finite-element solid.

For equilibrium at prescribed atom positions, call ``add_ties`` and then
``StaticContinuumTie(problem, stiffness).calc_forces(frame)`` with a configured
``atv.finite_element.StaticProblem``. The returned forces differentiate
``frame.meta["energy"]`` with a minus sign. The elastic and spring energy
before load work is ``frame.meta["stored_energy"]``.

Maps to the C++ backend directory ``cpu/multiscale/``. The solid is a mesh in
the ``molpy.Frame`` that holds the atoms (``help(atomiverse.finite_element)``
gives its columns), and both components are added to an ``MD`` run::

    from atomiverse.finite_element import Elasticity, QuadraticHexahedron
    from atomiverse.multiscale import ContinuumTie, ElasticSolid, add_ties

    element = QuadraticHexahedron()
    add_ties(frame, element, atoms=[0, 1], points=[[0.2, 0.3, 1], [0.7, 0.6, 1]])

    solid = ElasticSolid(density=0.5)
    solid.set_element(element)
    solid.set_weak_form(Elasticity(youngs_modulus=30, poisson_ratio=0.25))
    tie = ContinuumTie(stiffness=20)

    sim.set_observer(solid)     # sim is an atomiverse.md.MD
    sim.set_observer(tie)
    sim.run(frame, 1000)

``add_ties`` writes the block ``ties``: the tag of each atom (``atom``) and the
nodes (``nodes``) and weights (``weights``) of the point it is tied to. Any
weights that add up to 1 are accepted, so the block may also be written by hand.
For a surface mesh, use ``add_surface_ties(frame, faces, atoms, points)`` with
three or four node rows per face, in cyclic order. Both calls write the same
block for dynamic and static coupling.

``run`` updates ``ux``, ``uy`` and ``uz`` of the nodes, their velocities ``vx``,
``vy`` and ``vz``, and the combined forces of ties and contact ``fx``, ``fy`` and ``fz``. Between
two calls the loads, the held nodes and the velocities may be changed; a change
of the mesh or of a displacement starts a new trajectory.

Everything is in the units of the run. With a barostat the solid follows the
box and enters the pressure. The energies are ``solid.last_energy``,
``solid.last_kinetic_energy`` and ``tie.last_energy``; the temperature is that
of the atoms alone.

For a mass-weighted constraint on a small group, register only
``ElasticSolid(density, coupling=SolidCoupling.MassProjection)``. Supply a full
frame, a fixed box, ordinary velocity Verlet and a three-dimensional elastic
mesh with free participating nodes. Initial positions must match in the
mass-weighted mean. Call ``sim.run(frame, 0)`` before measuring the initial
energy because the velocity projection can remove kinetic energy. Changes
to loads refresh reactions and changes to velocities request a new projection.
Use a fresh Frame to change the mesh, ties or displacements in this mode.

For unilateral contact use a LinearTetrahedron mesh with ux, uy and uz and
register ``sim.set_observer(ContinuumContact(stiffness=20))``. Interior atoms
push on the nearest exterior point. Contact ends at the surface.

CPU only, outside the MPI launcher. C++ ties also run on several ranks.
Contact requires one rank. The names exist on an extension built with the ``fem`` and
``md`` modules; on one built without them, importing this module raises
``MissingDomainError`` (an ``ImportError``).
"""

from __future__ import annotations

from atomiverse._binding import _cpp, require_domain

require_domain(__name__, "fem")
require_domain(__name__, "md")

#: Frictionless contact with a linear tetrahedral solid.
ContinuumContact = _cpp.ContinuumContact

#: Springs between atoms and points of the solid — ``cpu::ContinuumTie``.
ContinuumTie = _cpp.ContinuumTie

#: The solid — ``cpu::ElasticSolid``.
ElasticSolid = _cpp.ElasticSolid

#: Use external forces or a mass-orthogonal constraint on the tied group.
SolidCoupling = _cpp.SolidCoupling

#: Equilibrium at prescribed atom positions.
StaticContinuumTie = _cpp.StaticContinuumTie

#: Tie atoms to points of a mesh — ``cpu::add_ties``.
add_ties = _cpp.add_ties

#: Tie atoms to points on triangular and quadrilateral faces.
add_surface_ties = _cpp.add_surface_ties

__all__ = [
    "ContinuumContact",
    "ContinuumTie",
    "ElasticSolid",
    "SolidCoupling",
    "StaticContinuumTie",
    "add_surface_ties",
    "add_ties",
]
