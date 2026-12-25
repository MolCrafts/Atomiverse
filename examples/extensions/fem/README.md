# An external CPU finite-element solver

Two elements, two weak forms and two linear solvers, each replaceable on its
own. This separate C++20 project solves the static problem `K u = f` on a mesh
stored in a `Frame`.

```cpp
StaticProblem problem;
problem.set_element(std::make_shared<QuadraticTetrahedron>());
problem.set_weak_form(std::make_shared<Elasticity>(70e9, 0.33));
problem.set_linear_solver(std::make_shared<BandCholesky>());
problem.run(frame);
```

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/install
cmake --build build
./build/fem-extension cantilever  # linear against quadratic elements
./build/fem-extension checks      # exact solutions and refused inputs
```

## Parts

Each interface has its own file and its own setter, and each has two
implementations.

| Interface | Setter | Owns | Implementations |
|---|---|---|---|
| `Element` | `set_element` | shape functions, quadrature points, faces | `LinearTetrahedron`, `QuadraticTetrahedron` |
| `WeakForm` | `set_weak_form` | unknowns at a node, integrand at a point | `Elasticity`, `Conduction` |
| `LinearSolver` | `set_linear_solver` | `K u = f` for a sparse matrix | `ConjugateGradient`, `BandCholesky` |

None of the three knows the other two. `StaticProblem` joins them: it numbers
the unknowns, assembles the matrix, keeps held values and checks the residual.
To add a part, derive from its interface; nothing else changes.

## The mesh is a Frame

| Block | Column | Content |
|---|---|---|
| `nodes` | `x y z` | position [m] |
| | `X` | the unknown: input where held, solution elsewhere |
| | `X_load` | applied load |
| | `X_held` | 1 where the unknown is held |
| `elements` | `nodes` | node rows, in the order of `Element::nodes` |

| Weak form | `X` | Load |
|---|---|---|
| `Elasticity` | `ux`, `uy`, `uz` [m] | force [N] |
| `Conduction` | `temperature` [K] | heat flow [W] |

## The cantilever

A square beam ten times as long as it is wide is clamped at one end and loaded
sideways at the other. Beam theory gives 0.5749 mm.

| Tetrahedra | Linear | Quadratic |
|---:|---:|---:|
| 60 | 0.1388 mm (−75.86 %) | 0.5740 mm (−0.15 %) |
| 480 | 0.3142 mm (−45.34 %) | 0.5748 mm (−0.01 %) |
| 3840 | 0.4728 mm (−17.75 %) | 0.5749 mm (+0.01 %) |

A linear tetrahedron has one strain for its whole volume, so it cannot bend and
the beam comes out too stiff. Use quadratic tetrahedra for bending.
