# Finite elements

Two elements, two weak forms and two linear solvers, each replaceable on its
own. This separate C++20 project solves the static problem `K u = f` on a mesh
stored in a `Frame`.

```cpp
StaticProblem problem;
problem.set_element(std::make_shared<QuadraticTetrahedron>());
problem.set_weak_form(std::make_shared<LinearElasticity>(70e9, 0.33));
problem.set_solver(std::make_shared<BandCholesky>());
problem.run(frame);
```

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/install
cmake --build build
./build/fem-main    # a cantilever, linear against quadratic elements
./build/fem-checks  # exact solutions and refused inputs
```

## Parts

| File | Owns | Knows nothing of |
|---|---|---|
| `mesh.h` | mesh columns | everything else |
| `element.h` | shape functions, quadrature, faces | weak forms, solvers |
| `weak_form.h` | unknowns at a node, integrand at a point | element shapes, assembly, solvers |
| `linear_solver.h` | sparse matrix, `K u = f` | meshes, elements, weak forms |
| `static_problem.h` | numbering, assembly, held values, residual check | which parts it was given |

- **New element:** derive from `Element`. It gives the reference nodes, the
  quadrature points and the shape-function gradients. See
  `QuadraticTetrahedron`.
- **New weak form:** derive from `WeakForm`. `unknowns()` names the node columns,
  `add()` adds the integrand at one point. See `HeatConduction`.
- **New solver:** derive from `LinearSolver` and implement `solve(K, f)`. See
  `BandCholesky`.

## The mesh is a Frame

| Block | Column | Content |
|---|---|---|
| `nodes` | `x y z` | position [m] |
| | `ux uy uz`, `temperature` | input where held, solution elsewhere |
| | `fx fy fz`, `heat` | applied force [N], heat flow [W] |
| | `heldx heldy heldz`, `heldt` | 1 where the value is held |
| `elements` | `nodes` | node rows, 4 or 10 per tetrahedron |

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
