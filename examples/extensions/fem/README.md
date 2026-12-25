# Finite elements

One mesh, two weak forms and two linear solvers, each replaceable on its own. The
separate C++20 project solves the static problem `K u = f` with linear
tetrahedra on a mesh stored in a `Frame`.

```cpp
StaticProblem problem;
problem.set_weak_form(std::make_shared<LinearElasticity>(70e9, 0.33));
problem.set_solver(std::make_shared<BandCholesky>());
problem.run(frame);
```

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/install
cmake --build build
./build/fem-main    # a pulled bar and a heated bar
./build/fem-checks  # exact solutions and refused inputs
```

## Parts

| File | Owns | Knows nothing of |
|---|---|---|
| `mesh.h` | mesh columns, element geometry | weak forms, solvers |
| `weak_form.h` | unknowns at a node, element matrix | assembly, solvers |
| `linear_solver.h` | sparse matrix, `K u = f` | meshes, weak forms |
| `static_problem.h` | numbering, assembly, held values, residual check | which weak form or solver it was given |

- **New weak form:** derive from `WeakForm`. `unknowns()` names the node columns,
  `stiffness()` writes the matrix of one element. See `HeatConduction`.
- **New solver:** derive from `LinearSolver` and implement `solve(K, f)`. See
  `BandCholesky`.

## The mesh is a Frame

| Block | Column | Content |
|---|---|---|
| `nodes` | `x y z` | position [m] |
| | `ux uy uz`, `temperature` | input where held, solution elsewhere |
| | `fx fy fz`, `heat` | applied force [N], heat flow [W] |
| | `heldx heldy heldz`, `heldt` | 1 where the value is held |
| `elements` | `nodes` | four node rows per tetrahedron |

## Limits

Linear tetrahedra are the only element. They reproduce the two bars exactly,
because both solutions are linear in position, but they are too stiff in
bending.
