# Finite elements

`StaticProblem` solves the static problem `K u = f` on a mesh: how a body
deforms under a load, or how heat spreads through it. There is no time step and
no driver loop. [`ElasticModes`](#find-the-vibration-modes) computes natural
frequencies and mode shapes. [`ElasticSolid`](#tie-atoms-to-a-moving-solid) moves an elastic
mesh together with atoms. What is available on which backend is on the
[roadmap page](../roadmap/finite-elements.md).

## Assemble a problem

A static problem has three parts. Each has its own setter and can be replaced without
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

Linear tetrahedra and hexahedra are too stiff in bending. Use quadratic ones
there.

`BandCholesky` needs memory in proportion to the bandwidth, so number the nodes
along the longest side of the body. `ConjugateGradient` needs memory for the
nonzero entries only.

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

## Find the vibration modes

Use `ElasticModes` to find the natural frequencies and displacement shapes
of an undamped mesh. For a straight bar along x, pair `LinearSegment` with
`AxialBar` and give mass per length in kg/m. For a solid, pair a volume
element with `Elasticity` and give mass per volume in kg/m³.

This bar has eight equal segments, one fixed end and a free tip.

```python
import atomiverse as atv
import molpy
import numpy as np

fem = atv.finite_element
nodes = molpy.Block()
nodes["x"] = 0.5 * np.arange(9)
for key in ("y", "z", "ux", "ux_load"):
    nodes[key] = np.zeros(9)
nodes["ux_held"] = (np.arange(9) == 0).astype(np.int32)
elements = molpy.Block()
j = np.arange(8, dtype=np.uint64)
elements["nodes"] = np.column_stack((j, j + 1))
frame = molpy.Frame()
frame["nodes"] = nodes
frame["elements"] = elements

problem = fem.ElasticModes(density=4.0)
problem.set_element(fem.LinearSegment())
problem.set_weak_form(fem.AxialBar(axial_stiffness=18.0))
omega, modes = problem.run(frame)
print(omega[0])  # about 0.831703 rad/s
print(modes[0])  # nine displacements, starting with zero
```

A nonzero `X_held` fixes the increment of that component to zero. Leave at
least one component free. The displacement and load columns are required
but their values do not enter the linear vibration problem. The mesh stays
unchanged. You can change the holds and call `run` again.

For $f$ free components out of $D$ total, `omega` has shape `(f,)` and
`modes` has shape `(f, D)`. Rows follow increasing angular frequency
(rad/s in SI), including zero-frequency rigid motions. Each row lists the
components of each node in order (`ux` for bars or `ux, uy, uz` for solids).
The rows have unit modal mass and units of kg⁻¹ᐟ² in SI. Their signs
are arbitrary and a repeated frequency can have different orthonormal bases.

The solver assembles the full stiffness and lumped nodal masses before
restricting to free components. Each component shares its node's mass.
For the reduced matrices $K_f$ and $M_f$, it diagonalizes
$A=M_f^{-1/2}K_f M_f^{-1/2}$. An orthonormal eigenvector $q$ gives
$\phi_f=M_f^{-1/2}q$ with $K_f\phi_f=\omega^2 M_f\phi_f$.
These are continuous-time frequencies of the discrete mesh.
Squared frequencies within $8 f \epsilon \lVert A\rVert_\infty$ of zero
are set to zero, where $\epsilon$ is double-precision machine epsilon.
Larger negative values raise an error. The dense eigensolve takes
$O(f^3)$ time and $O(f^2)$ workspace, plus $O(fD)$ storage for the result.

With 32-bit LAPACK integers, the workspace length $1 + 6f + 2f^2$ limits
the solve to **32,766 free displacement components**, even if more memory
is available. Count one component per bar node or three per solid node,
then subtract each held component. For example, a solid with 10,923 nodes
and three held components has exactly 32,766 free components.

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
