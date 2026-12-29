# Finite elements

`StaticProblem` solves the static problem `K u = f` on a mesh: how a body
deforms under a load, or how heat spreads through it. There is no time step and
no driver loop. [`ElasticSolid`](#tie-atoms-to-a-moving-solid) moves an elastic
mesh together with atoms. What is available on which backend is on the
[roadmap page](../roadmap/finite-elements.md).

## Assemble a problem

A problem has three parts. Each has its own setter and can be replaced without
touching the other two.

| Setter | Part | Choices |
|---|---|---|
| `set_element` | shape functions, quadrature points, faces | `LinearSegment`, `LinearTetrahedron`, `QuadraticTetrahedron`, `LinearHexahedron`, `QuadraticHexahedron` |
| `set_weak_form` | unknowns at a node, material | `AxialBar`, `Elasticity`, `Conduction` |
| `set_linear_solver` | solution of `K u = f` | `ConjugateGradient`, `BandCholesky` |

=== "Python"

    ```python
    from atomiverse.finite_element import (
        BandCholesky,
        Elasticity,
        QuadraticTetrahedron,
        StaticProblem,
    )

    problem = StaticProblem()
    problem.set_element(QuadraticTetrahedron())
    problem.set_weak_form(Elasticity(youngs_modulus=70e9, poisson_ratio=0.33))
    problem.set_linear_solver(BandCholesky())
    residual = problem.run(frame)
    ```

=== "C++"

    ```cpp
    using namespace ATV::cpu::fem;

    StaticProblem problem;
    problem.set_element(std::make_shared<QuadraticTetrahedron>());
    problem.set_weak_form(std::make_shared<Elasticity>(70e9, 0.33));
    problem.set_linear_solver(std::make_shared<BandCholesky>());
    const double residual = problem.run(frame);
    ```

`run` writes the solution to the frame and returns the relative residual, which
it computes itself. It throws when the residual exceeds the tolerance given to
`StaticProblem`; the usual cause is a body that is still free to move.

Linear tetrahedra and hexahedra can be too stiff in bending. Use quadratic
elements or check the [nodal rule](#nearly-incompressible-linear-tetrahedra)
for nearly incompressible tetrahedra.

`BandCholesky` needs memory in proportion to the bandwidth, so number the nodes
along the longest side of the body. `ConjugateGradient` needs memory for the
nonzero entries only.

## Nearly incompressible linear tetrahedra

When Poisson's ratio approaches 0.5, the bulk modulus grows large. Penalizing
every tetrahedron's change of volume separately can make a bent mesh much too
stiff (volumetric locking). With `LinearTetrahedron`, select
`VolumetricStrain.Nodal` to average volume change at shared vertices.

```python
import atomiverse as atv

fe = atv.finite_element
problem = fe.StaticProblem(tol=1e-10)
problem.set_element(fe.LinearTetrahedron())
material = fe.Elasticity(2.998, 0.499, volumetric_strain=fe.VolumetricStrain.Nodal)
problem.set_weak_form(material)
problem.set_linear_solver(fe.BandCholesky())
print(material.bulk_modulus)  # 1499 / 3 in the units of Young's modulus
```

The default `VolumetricStrain.Element` integrates the entire elastic energy
within each element. The nodal rule keeps the deviatoric strain local. For
each vertex $p$ it averages the dilation $\theta_e=\nabla\cdot u_e$ of
incident tetrahedra with weights $w_e=V_e/4$. The total strain energy is

$$
W_p=\sum_{e\ni p}w_e,\qquad
\bar\theta_p=\frac{1}{W_p}\sum_{e\ni p} w_e\theta_e,\qquad
U=\mu\sum_e V_e\,\mathrm{dev}\,\varepsilon_e:\mathrm{dev}\,\varepsilon_e
+\frac{B}{2}\sum_p W_p\bar\theta_p^2 .
$$

The bulk modulus is $B=E/[3(1-2\nu)]$. Computing it directly from Young's
modulus and Poisson's ratio avoids cancellation in $\lambda+2\mu/3$ near
$\nu=-1$. The nodal rule uses the small-strain average nodal pressure
formulation of Bonet and Burton (1998). For affine displacements all dilations
agree, so both rules give the same forces. Otherwise the bulk energy decreases
by the weighted variance $B\sum_p\sum_{e\ni p}w_e(\theta_e-\bar\theta_p)^2/2$.
Nodes on different elements sharing a vertex can now couple, increasing the
matrix bandwidth. The rule requires a finite bulk modulus ($-1<\nu<0.5$)
and only accepts four-node tetrahedra.

Run [`python examples/python/tet4_bending.py`](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/python/tet4_bending.py)
from the repository root. The example builds the Frame and compares both
rules on successive meshes at $\nu=0.499$. For curvature $\kappa=0.001$,
the exact displacement $\kappa(-xy,(x^2-z^2)/2,yz)$ gives a tip displacement
of $2\kappa$ and load work of $\mu\kappa^2/3$. The example checks both
errors against 2% on the finest nodal mesh. A small linear solver residual
alone gives no bound on the discretization error.

## The mesh is a Frame

Python takes a `molpy.Frame`, C++ a `cpu::Frame`, with the same blocks and
columns. All columns of the chosen weak form are required.

| Block | Column | molpy dtype | Content |
|---|---|---|---|
| `nodes` | `x`, `y`, `z` | float64 | position |
| | `X` | float64 | the unknown: input where held, solution elsewhere |
| | `X_load` | float64 | applied load |
| | `X_held` | int32 | nonzero where the unknown is held |
| `elements` | `nodes` | uint64 | node rows, shape (elements, nodes per element) |

| Weak form | `X` | Load |
|---|---|---|
| `Elasticity` | `ux`, `uy`, `uz` [m] | force [N] |
| `AxialBar` | `ux` [m] | force [N] |
| `Conduction` | `temperature` [K] | heat flow [W] |

SI units are named here, but any consistent unit system works.

The nodes of an element follow the order of `element.nodes()`, which is that of
VTK. A pressure becomes node loads through `element.faces()`: every node of a
loaded face takes its share of pressure × area.

[`examples/python/cantilever.py`](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/python/cantilever.py)
builds the meshes, loads them and compares the deflection with beam theory.

## Tie atoms to a moving solid

Two components join molecular dynamics to a solid, and each works without the
other. `ContinuumTie` holds atoms to points of the solid with springs. A point is
known by the weights `w` of the nodes that carry it, so atoms and nodes need not
match:

$$U_\text{tie}=\sum_t \frac k2\Bigl|x_t-\sum_a w_{ta}\,(X_a+u_a)\Bigr|^2$$

`ElasticSolid` moves the nodes with finite elements. They carry lumped masses,
take the velocity Verlet step of the atoms and add
`uᵀKu/2 − f·u` to the energy. Atoms and nodes feel the exact gradient of the
total, which conserves energy and total force. Both run on the CPU.

=== "Python"

    ```python
    from atomiverse.finite_element import Elasticity, QuadraticHexahedron
    from atomiverse.multiscale import ContinuumTie, ElasticSolid, add_ties

    element = QuadraticHexahedron()
    add_ties(frame, element, atom_tags, points)  # weights from the mesh

    tie = ContinuumTie(stiffness=50)
    solid = ElasticSolid(density=1)
    solid.set_element(element)
    solid.set_weak_form(Elasticity(youngs_modulus=100, poisson_ratio=0.25))

    sim.set_observer(solid)
    sim.set_observer(tie)
    ```

=== "C++"

    ```cpp
    using namespace ATV;
    namespace fem = cpu::fem;

    const auto element = std::make_shared<fem::QuadraticHexahedron>();
    cpu::add_ties(frame, *element, atom_tags, points); // weights from the mesh

    cpu::ContinuumTie tie{/*stiffness=*/50};
    cpu::ElasticSolid solid{/*density=*/1};
    solid.set_element(element);
    solid.set_weak_form(std::make_shared<fem::Elasticity>(100, 0.25));

    sim.set_observer_ref(solid);
    sim.set_observer_ref(tie);
    ```

The Frame of the atoms also holds the mesh and the ties:

| Block | Column | Content |
|---|---|---|
| `nodes` | as above | position, `ux` `uy` `uz` with their `_load` and `_held` |
| | `vx`, `vy`, `vz` | velocity |
| | `fx`, `fy`, `fz` | force of the ties, written at every force evaluation |
| `elements` | `nodes` | node rows |
| `ties` | `atom` | tag of the tied atom |
| | `nodes`, `weights` | nodes that carry its point, and their weights |

`add_ties` writes the block `ties` from the shape functions of the element around
each point. Write it yourself for any other interpolation. The weights of a tie
must add up to one; fill short rows with a node of weight zero.

- Everything is in the units of the run. Moduli are energies per volume: in
  `metal` units 1 GPa is 0.00624 eV/Å³.
- In one dimension use `LinearSegment` with `AxialBar` along x. The stiffness is
  then a force (modulus times cross-section) and the density a mass per length.
  Across the bar the ties are rigid.
- The time step must also resolve the solid. `ElasticSolid` refuses a step that
  is certain to be unstable. The bound is not sharp, so check the energy.
- Total energy is `kEnergy + kKinetic + solid.last_kinetic_energy()`. The motion of
  the solid does not count towards the temperature of the atoms.
- Between two runs on the same Frame you may change the loads, the held nodes
  and the velocities. A new mesh or displacement needs a new trajectory; Python
  starts one by itself.
- With a barostat the solid, held nodes included, follows the box affinely like
  the atoms. The springs, the elastic forces and the motion of the nodes enter
  the pressure; the loads do not. The change of the box strains the solid.
- Under MPI (from C++) every rank carries the whole solid and evaluates the
  ties of its own atoms. This suits a solid that is small next to the atoms.
  The Python launcher does not carry the coupling.

[`12_continuum_1d.cpp`](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/cpp/12_continuum_1d.cpp)
follows an exact vibration through the junction of a chain and a bar;
[`13_continuum_3d.cpp`](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/cpp/13_continuum_3d.cpp)
strikes a crystal that stands on a block.

### Use another solid solver

Leave out `ElasticSolid`. A component of your own sets `ux`, `uy`, `uz` in the
force phase, before the tie (`add_ref(motion, /*order=*/-1)`), and reads the
forces on the nodes from `fx`, `fy`, `fz`. No elements are needed. With a
barostat it must also move the nodes with the box, and on several ranks it must
set the same displacements on each.
[`continuum_coupling/`](https://github.com/MolCrafts/Atomiverse/tree/dev/examples/extensions/continuum_coupling)
does this for a solver in another process, over a small text protocol.

## Add a part

In C++, derive from `WeakForm` or `LinearSolver` and pass the object to its
setter; nothing else changes. A new element is only a table: its nodes, the
monomials that its shape functions span, quadrature points, faces and sides.
`Element` works out the shape functions. The
[API reference](../api/finite-elements.md) lists what each has to provide.
