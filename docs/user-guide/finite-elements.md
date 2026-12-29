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

### Hold the atoms fixed and equilibrate the solid

Use `StaticContinuumTie` to find the displacement and the force on each
prescribed atom in one static solve. This bar of length 2 Å has axial
stiffness $EA=8$ eV/Å. A spring of stiffness 12 eV/Å² connects its tip to an
atom 0.25 Å beyond it.

```python
import atomiverse as atv
import molpy
import numpy as np

fem = atv.finite_element
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(20.0)
atoms, nodes, elements = molpy.Block(), molpy.Block(), molpy.Block()
atoms["tag"] = np.array([17], dtype=np.int32)
for axis, x in zip("xyz", (2.25, 0.0, 0.0), strict=True):
    atoms[axis] = np.array([x])
    nodes[axis] = np.array([0.0, 2.0 if axis == "x" else 0.0])
nodes["ux"] = np.zeros(2)
nodes["ux_load"] = np.zeros(2)
nodes["ux_held"] = np.array([1, 0], dtype=np.int32)
elements["nodes"] = np.array([[0, 1]], dtype=np.uint64)
frame["atoms"], frame["nodes"], frame["elements"] = atoms, nodes, elements

segment = fem.LinearSegment()
atv.multiscale.add_ties(frame, segment, [17], [[2.0, 0.0, 0.0]])
problem = fem.StaticProblem()
problem.set_element(segment)
problem.set_weak_form(fem.AxialBar(8.0))
problem.set_linear_solver(fem.BandCholesky())
tie = atv.multiscale.StaticContinuumTie(problem, stiffness=12.0)
print(tie.calc_energy(frame))  # 0.09375 eV
print(tie.calc_forces(frame))  # [[-0.75  0.  0.]] eV/Å
print(frame["nodes"]["ux"])  # [0.  0.1875] Å
```

Each call solves afresh and writes all results. Use either call when you
need both energy and forces. The method copies the configured problem,
including its solver and residual tolerance. Use `AxialBar` along x or
`Elasticity` in three dimensions, with the usual supports and all atoms
on one rank. Supply one consistent unit system for mesh, loads and atoms.
No velocity, mass or time step is needed.

Let $N_t$ interpolate the reference nodes $X$ at attachment $t$.
Choose the nearest image of $d_t=x_{i(t)}-N_t X$ and keep it fixed.
With $g_t=d_t-N_t u$, the stored energy and potential are

$$
U=\tfrac12 u^T K u+\tfrac k2\sum_t |g_t|^2,
\qquad \Pi=U-f^T u .
$$

Stationarity adds $k N_t^T N_t$ to the stiffness and $k N_t^T d_t$ to
the load on each displacement axis. Held displacements move to the right
hand side. For a row of width $W$ with $m$ nonzero weights on free nodes,
assembly scans $O(W + mW)$ weights per axis, including padding, and
updates $m^2$ matrix entries. All rows share one sparse solve.
An image change at equilibrium
raises an error. Keep the reference points fixed between calls and move
the atoms to probe another configuration.

- `frame.meta["stored_energy"]` holds $U$ and `frame.meta["energy"]` holds
  $\Pi$, the return value of `calc_energy`.
- `calc_forces` returns the atom forces in row order, also in `atoms.fx`,
  `fy` and `fz`. Each tie contributes $-k g_t$ to its atom by tag and
  $N_t^T k g_t$ to the node forces $q$ in `nodes.fx`, `fy` and `fz`.
- `nodes.reaction_x`, `reaction_y` and `reaction_z` give the forces of the
  supports on the mesh, $K u-f-q$. Free rows vanish to solver accuracy.
  The transverse axes of a bar are rigid and their reactions equal $-q$.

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
