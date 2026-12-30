# Finite Elements

Guide: [Finite elements](../user-guide/finite-elements.md).

`cpu::fem::StaticProblem` solves `K u = f` on a mesh held by a Frame. An
element, a weak form and a linear solver are set separately. The domain is
CPU-only, and `StaticProblem` is serial. Legend: [Roadmap index](index.md).

## 1. Problems

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Linear elasticity (small strain, isotropic) | ✓ | ○ | Cantilever within 0.1 % of beam theory, `examples/python/cantilever.py` |
| Steady heat conduction | ✓ | ○ | Exact for uniform heat flow in unit tests; no end-to-end pin until the tilted slab test. Prescribed inward flux on affine solid faces now agrees with Fourier’s law on coarse and refined meshes. [evidence](../../python/tests/test_fem.py) [evidence](../../tests/cpu/finite_element/internal/test_heat_flux.cpp) |
| Several materials in one mesh | ○ | ○ | |
| Body forces, thermal strain | ○ | ○ | Node loads only |
| Plasticity, large strain, contact | ◐ | ○ | Small-strain associative J2 with linear isotropic hardening. Separately, `StaticProblem` supports [frictionless nodal contact](../../python/tests/test_fem_contact.py) with one rigid plane. Large strain and general contact remain open. [evidence](../../python/tests/test_fem.py) |
| Dynamics, vibration modes | ✓ | ○ | Verlet with lumped masses inside `ElasticSolid` only; no modes are discarded by `ElasticModes`, which retains all free rigid motions under the prescribed constraints. [evidence](../../python/tests/test_fem_modes.py) |
| Stress and flux output | ◐ | ○ | Only the unknowns are written back by `StaticProblem` unless contact is enabled, in which case it also writes nodal gaps, contact forces and support forces. `J2Plasticity` writes all six stress components at each integration point. General linear stress recovery and heat flux remain open. [evidence](../../python/tests/test_fem.py) |

## 2. Elements

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Quadratic tetrahedron (10 nodes) | ✓ | ○ | |
| Quadratic hexahedron (20 nodes) | ✓ | ○ | 0.12 % from beam theory with ten elements [evidence](../../examples/python/cantilever.py) |
| Linear tetrahedron (4 nodes) | ✓ | ○ | Exact for uniform strain; 18 % too stiff in the finest cantilever mesh with full integration. Nodal volume averaging at ν=0.499 gives tip and work errors below 2% in refined pure bending. [evidence](../../examples/python/tet4_bending.py) |
| Structured brick meshes | ✓ | ○ | Uniform axis-aligned Hex8 and Hex20 meshes. Mesh file import remains open. [evidence](../../python/tests/test_fem_brick_mesh.py) |
| Linear segment (2 nodes) | ✓ | ○ | With `AxialBar`; stretch only [evidence](../../examples/cpp/12_continuum_1d.cpp) `EulerBernoulliBeam` adds axial stretch and bending in the xy plane. [evidence](../../python/tests/test_fem_euler_bernoulli_beam.py) |
| Linear hexahedron (8 nodes) | ✓ | ○ | Exact for uniform strain; too stiff in bending, 3 % in the finest cantilever mesh with standard strain. Enhanced strain relieves shear locking in elastic bending. [evidence](../../python/tests/test_enhanced_hex8.py) |
| Shells, beams | ◐ | ○ | Flat isotropic triangular shell with membrane and Kirchhoff bending loads. Beams and curved shells remain open. [evidence](../../python/tests/test_fem_thin_shell.py) December 2026 update — `EulerBernoulliBeam` supports planar extension, bending and joint moments. Curved shells remain open. [evidence](../../python/tests/test_fem_euler_bernoulli_beam.py) |

## 3. Linear solvers

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Band Cholesky (LAPACK `dpbsv`) | ✓ | ○ | Memory grows with the bandwidth |
| Jacobi-preconditioned conjugate gradient | ◐ | ○ | Unit tests only |
| Sparse direct, multigrid | ◐ | ○ | Sparse direct LDLᵀ implemented. Multigrid remains open. [evidence](../../python/tests/test_sparse_cholesky.py) |

## Gaps

- Assembly runs on one thread and is repeated on every `run`.
- Mesh generation is limited to uniform, axis-aligned Hex8 and Hex20 meshes.
  Supply other meshes directly on the Frame. Mesh file import is unavailable.
