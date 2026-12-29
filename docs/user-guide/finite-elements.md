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
| `set_linear_solver` | solution of `K u = f` | `ConjugateGradient`, `BandCholesky`, `SparseCholesky` |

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

### Bending with eight nodes

Standard linear hexahedra can predict too little bending because the
trilinear displacement field introduces spurious shear. For an eight-node
mesh, choose enhanced strain with `Elasticity` to reduce this effect.

```python
import atomiverse as atv

fem = atv.finite_element
element = fem.LinearHexahedron(strain=fem.HexahedronStrain.Enhanced)
problem = fem.StaticProblem()
problem.set_element(element)
problem.set_weak_form(fem.Elasticity(youngs_modulus=12e9, poisson_ratio=0.0))
problem.set_linear_solver(fem.BandCholesky())
```

Use the same mesh, displacements [m] and forces [N] as for the standard
brick. Read the choice from `element.strain`. The default
`HexahedronStrain.Standard` also supports conduction. Quadratic elements
remain an option for bending, especially on tetrahedral meshes.

The enhanced brick integrates eight Gauss points. Three vector modes
supply the missing changes of slope within each cell. Their gradients
are proportional to the centered reference coordinates, with the
center Jacobian determinant divided by the local determinant. This makes
their volume averages zero even for warped cells, so a uniform stress
does no work on them. Eliminating the nine amplitudes in each cell
leaves the same 24 nodal unknowns. The modes change only the stiffness.
Mass and interpolation at ties still use the trilinear shape functions.

For a rectangular beam under a pure end moment $M$ with Poisson ratio
zero, the exact tip deflection is $M L^2/(2 E I)$. The
[cantilever example](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/python/cantilever.py)
uses a transverse force instead, so its reference includes shear deflection.
Run `python examples/python/cantilever.py` to compare both brick formulations
on the same meshes.

### Choosing a solver

`BandCholesky` needs memory in proportion to the bandwidth, so number the nodes
along the longest side of the body. `ConjugateGradient` needs memory for the
nonzero entries only.

Use `SparseCholesky()` for a direct solve when connected nodes can be far
apart in the Frame. For example, the middle of this two-segment bar is
stored last. The end displacements give a linear field, and the unit
point load adds another 0.5 m at the middle.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
nodes, elements = molpy.Block(), molpy.Block()
nodes["x"] = np.array([0.0, 2.0, 1.0])
nodes["y"] = np.zeros(3)
nodes["z"] = np.zeros(3)
nodes["ux"] = np.array([2.0, 3.0, 0.0])
nodes["ux_held"] = np.array([1, 1, 0], dtype=np.int32)
nodes["ux_load"] = np.array([0.0, 0.0, 1.0])
elements["nodes"] = np.array([[0, 2], [2, 1]], dtype=np.uint64)
frame["nodes"], frame["elements"] = nodes, elements

fem = atv.finite_element
problem = fem.StaticProblem(tol=1e-10)
problem.set_element(fem.LinearSegment())
problem.set_weak_form(fem.AxialBar(axial_stiffness=1.0))
problem.set_linear_solver(fem.SparseCholesky())
residual = problem.run(frame)
np.testing.assert_allclose(frame["nodes"]["ux"], [2.0, 3.0, 3.0])
```

The solver reorders only the free equations. In each connected component
it eliminates the two sides of a breadth-first level before that level
(George, 1973, nested dissection). It factors $P K P^T = L D L^T$ with
unit lower triangular $L$ and diagonal $D$ (Davis, 2005, Algorithm 849).
Triangular solves and inverse permutation restore the original node order.
For $n$ equations and $c_j$ entries below the diagonal in factor column
$j$, storage and substitution cost $O(n + \sum_j c_j)$ and numerical
factorization costs $O(n + \sum_j c_j^2)$. Elimination can create new
entries (fill), so a heavily connected mesh can still need substantial memory.

Constrain every component to remove rigid motion or an arbitrary temperature
offset. The reduced matrix must be positive definite. For example, fixing
one bar still leaves any disconnected, unsupported bar free to translate.
`SparseCholesky` accounts for roundoff in earlier pivots when checking each
diagonal update. A nonpositive pivot or one indistinguishable from roundoff
raises `RuntimeError` even at zero load and leaves the Frame unchanged.
The solver applies no regularization. `StaticProblem` checks the reduced
residual before writing any solution.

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
