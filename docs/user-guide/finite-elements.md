# Finite elements

`StaticProblem` solves the static problem `K u = f` on a mesh of tetrahedra:
how a body deforms under a load, or how heat spreads through it. There is no
time step and no driver loop. What is available on which backend is on the
[roadmap page](../roadmap/finite-elements.md).

## Assemble a problem

A problem has three parts. Each has its own setter and can be replaced without
touching the other two.

| Setter | Part | Choices |
|---|---|---|
| `set_element` | shape functions, quadrature points, faces | `LinearTetrahedron`, `QuadraticTetrahedron` |
| `set_weak_form` | unknowns at a node, material | `Elasticity`, `Conduction` |
| `set_linear_solver` | solution of `K u = f` | `ConjugateGradient`, `BandCholesky` |

=== "Python"

    ```python
    from atomiverse.finite_element import (
        BandCholesky, Elasticity, QuadraticTetrahedron, StaticProblem,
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

Linear tetrahedra are too stiff in bending. Use quadratic ones there.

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
| `Conduction` | `temperature` [K] | heat flow [W] |

SI units are named here, but any consistent unit system works.

The nodes of an element follow the order of `element.nodes()`, which is that of
VTK. A pressure becomes node loads through `element.faces()`: every node of a
loaded face takes its share of pressure × area.

[`examples/python/cantilever.py`](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/python/cantilever.py)
builds a mesh, loads it and compares the deflection with beam theory.

## Add a part

In C++, derive from `Element`, `WeakForm` or `LinearSolver` and pass the object
to its setter; nothing else changes. The [API reference](../api/finite-elements.md)
lists what each has to provide.
