# Getting Started

From a clean checkout to a built library and a first runnable example.
This page is **install and run** only. For Driver / Component vocabulary see
[Core concepts](concepts.md); for theory and literature numbers see the
[Tutorial](../tutorial/).

Requires **C++20** and **CMake ≥ 3.25**.
To reproduce a Linux development build, follow the
[compiler selection examples](../developer/project-contract.md#compiler-selection).

## 1. Dependencies

| Need | Why |
|---|---|
| C++20 compiler + CMake ≥ 3.25 | build |
| BLAS/LAPACK (OpenBLAS) | dense linear algebra in SCF |
| Rust toolchain | molpy's CXX bridge (`molcxx`) is built via corrosion |
| FFTW3 *(optional)* | plane-wave DFT / k-space (`ATV_BUILD_PW`) |
| CUDA toolkit 12.4 or later + GPU *(optional)* | CUDA backend (`ATV_BUILD_CUDA`) |

### CMake options you will use

| Option | Turns on |
|---|---|
| `ATV_BUILD_HF` | Gaussian SCF (Hartree–Fock, Kohn–Sham DFT, post-HF); needs OpenMP |
| `ATV_BUILD_PW` | Plane-wave DFT (needs FFTW3) |
| `ATV_BUILD_GPW` | GPW DFT (needs HF + PW) |
| `ATV_BUILD_CUDA` | CUDA backend |
| `ATV_BUILD_HIP` | HIP backend (requires ROCm) |
| `ATV_BUILD_EXAMPLES` | example programs under `examples/` |
| `ATV_BUILD_TESTS` | unit test suite |

## 2. Libraries outside the system paths

Skip this step if the compiler, OpenBLAS and CMake come from the system.

If they come from environment modules or a private prefix, name OpenBLAS for
CMake and give the runtime loader the same directories as the linker.
Otherwise a program stops with a missing `libopenblas.so.0` or `GLIBCXX_*`:

```bash
export OPENBLAS_ROOT=/path/to/openblas
export LD_LIBRARY_PATH="$LIBRARY_PATH:$LD_LIBRARY_PATH"
```

## 3. Configure and build

Smallest useful start — Gaussian SCF + examples, CPU only:

```bash
export ATV_MOLPY_PATH=/absolute/path/to/molpy   # default: ../molpy
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DATV_BUILD_CUDA=OFF -DATV_BUILD_HF=ON -DATV_BUILD_EXAMPLES=ON \
      -DBLA_VENDOR=OpenBLAS
cmake --build build --target 01_rhf -j
```

Add `-DATV_BUILD_PW=ON` for plane-wave, `-DATV_BUILD_TESTS=ON` for tests.

For a HIP build, put the ROCm toolchain on `PATH` and set the target architecture
(`gfx90a` for MI250X):

```bash
cmake -B build-hip -DCMAKE_BUILD_TYPE=Release -DATV_BUILD_HIP=ON \
      -DCMAKE_HIP_ARCHITECTURES=gfx90a
cmake --build build-hip -j
```

The HIP build also needs rocSOLVER, which the ROCm installation contains. HIP MD
uses eager submission by default. Start the process with `ATV_HIP_MD_GRAPHS=1` to
opt in to step-graph replay.

rocFFT compiles its kernels at first use and keeps them in an SQLite file in the
home directory. On a network file system the locks of that file delay each start.
Set `ROCFFT_RTC_CACHE_PATH` to a file on a local disk of the node.

With ROCm 6.3.4 a process can abort with `double free or corruption` after `main`
returned, when the results are complete. The fault is in the ROCm runtime, which
frees its cache of kernel stack memory twice. `HSA_SCRATCH_SINGLE_LIMIT=0` turns
that cache off.

Each start of a HIP test program takes 5 to 12 s when four GPUs are visible, close to
or above the limit of 10 s that `ctest` gives a test. Run the programs themselves, which
start once for all their tests: `build-hip/tests/atv_tests_cuda_multigpu`, for example.

> **molpy source:** configure against the local MolCrafts/molpy checkout
> with `ATV_MOLPY_PATH` (environment variable or CMake option).
> The default is the sibling `../molpy` directory.
> The repository must contain `molcxx/`, `molpy/` and `crates/molrs-ffi/`.
> Build the Python wheel and CXX bridge from this same
> checkout. Configuring reports the optional bridge parts it finds.

## 4. Run a first example

Native CLI (LAMMPS-shaped input, no Python):

```bash
cmake --build build --target atomiverse_cli
./build/app/atomiverse/atomiverse -in examples/cli/in.lj
```

Or a compiled example:

```bash
./build/examples/01_rhf
```

H₂ / STO-3G restricted Hartree–Fock. You should see a converged total energy
and a small iteration count. [Chapter 2](../tutorial/ch02-rhf.md) explains the
theory and plots the density and HOMO of the same calculation. The other
examples are listed with the build flags they need in `examples/README.md`
(`09_pw` needs `ATV_BUILD_PW`, `10_gpw` needs `ATV_BUILD_GPW`). A target whose
flags are off does not exist.

Full catalog and scientific context: [Tutorial index](../tutorial/).

The `atomiverse` binary itself is the LAMMPS-shaped driver (`-in`), not
only an example wrapper. See [The atomiverse driver](launcher.md).

## 5. Minimal user code shape

Every calculation looks like this — fill a **Frame**, pick a **preset**,
attach **components**, `build` + `run`:

```cpp
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
using namespace ATV;

cpu::md::MD sim;
sim.set_units("metal");                                  // eV, Å, ps
sim.set_evaluator(cpu::PairLJCut{0.0104, 3.4, 6.8});     // eps, sigma, cutoff
sim.set_neighbor(cpu::NeighborList<>{6.8, 0.3});         // cutoff, skin
sim.set_integrator(cpu::md::VelocityVerlet{0.001});      // 1 fs
sim.build();
sim.run(frame, 1000);
```

Header paths follow the **directory** a type lives in, not its namespace:
`cpu::md::MD` is `atomiverse/cpu/dynamics/md.h`, `cpu::minimizer::Minimize` is
`atomiverse/cpu/minimize/minimize.h`.

Numbers are in the unit style of the run. Without `set_units` the style is
`lj` (reduced units). `frame.meta.get(ATV::kEnergy)` holds the potential energy
in that style, here eV. Details:
[Core concepts](concepts.md) · [Methods](methods.md).

## 6. Recommended path

1. This page — build and run something.
2. [Core concepts](concepts.md) — Driver / Component / Frame / Criterion.
3. [Methods](methods.md) — which preset for your job.
4. [Tutorial](../tutorial/) — the method you care about (MD, SCF, PW, …).
5. [Developer](../developer/) — only when you need internals or extensions.
