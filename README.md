<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/atomiverse-wordmark-on-dark.svg">
    <img src="docs/assets/brand/atomiverse-wordmark.svg" alt="Atomiverse" width="360">
  </picture>
</h1>

[![CI](https://img.shields.io/github/actions/workflow/status/MolCrafts/Atomiverse/test.yml?label=CI)](https://github.com/MolCrafts/Atomiverse/actions)
[![License](https://img.shields.io/badge/license-GPL--2.0--only-blue)](LICENSE)

Atomiverse is a C++20 engine for atomistic simulation of molecules, liquids,
and solids. Its drivers share a system representation, the `Frame`, so you can
use the same geometry to compare energy models or reuse an evaluator in a
dynamics or optimization workflow. Use it from C++, Python, or the
`atomiverse` command with LAMMPS-style input.

[User guide](docs/user-guide/index.md) · [Examples](examples/README.md) ·
[Tutorials](docs/tutorial/index.md) · [Backend coverage](docs/roadmap/index.md)

## Build and run your first calculation

The CPU example needs a C++20 compiler, CMake 3.18 or later, Rust, OpenMP,
and OpenBLAS for BLAS and LAPACK. Clone [molpy](https://github.com/MolCrafts/molpy)
beside Atomiverse so CMake can find its C++ bridge. For a checkout elsewhere,
set `ATV_MOLPY_PATH`.

```bash
git clone https://github.com/MolCrafts/molpy.git
git clone https://github.com/MolCrafts/Atomiverse.git
cd Atomiverse
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBLA_VENDOR=OpenBLAS \
  -DATV_BUILD_CUDA=OFF -DATV_BUILD_HF=ON -DATV_BUILD_EXAMPLES=ON
cmake --build build --target 01_rhf -j
./build/examples/01_rhf
```

The example runs restricted Hartree–Fock on H₂ at 0.74 Å in the STO-3G basis.
It should converge near **−1.1168 Hartree**. You can read the complete
[C++ example](examples/cpp/01_rhf.cpp) or follow the
[Hartree–Fock tutorial](docs/tutorial/ch02-rhf.md) to inspect the resulting orbitals.

On macOS with Apple Clang, install `libomp` and `openblas` with Homebrew.
If CMake cannot locate OpenBLAS, add
`-DCMAKE_PREFIX_PATH="$(brew --prefix openblas)"` to the configure command.

To use Python, install the interface with `pip install -e 'python/[dev,native]'`,
then use the `config`, `compile`, and `install` stages of `python -m atomiverse`
to build the native extension with the methods you need. The
[Python guide](docs/user-guide/python.md) walks through that setup and links to
runnable examples.

The [build guide](docs/user-guide/getting-started.md) covers MPI, CUDA, FFTW3,
selecting method domains, and running the CLI.

## How calculations fit together

A driver advances or evaluates a `Frame`. Components provide the work the
driver calls into, such as a neighbor list, an energy and force evaluator, an
integrator, or an optimizer. A single-point calculation evaluates the frame
once. A dynamics run calls its evaluator as the atoms move. Use the same
interface to express either calculation, with the components that support
your chosen method and backend.

The [core concepts guide](docs/user-guide/concepts.md) explains the driver and
component interfaces. The
[backend guide](docs/user-guide/backend-switching.md) explains how to choose a build. The [coverage tables](docs/roadmap/index.md#backends)
describe CPU and CUDA support.

## Validation

Atomiverse checks methods through their public interfaces against analytic
results or independent implementations.
[Regression cases](regressions) contain reference inputs and results.
[Benchmarks](benchmarks) record accuracy and timing for specific systems and
hardware. Coverage varies by method, observable, and backend. Consult the
[coverage tables](docs/roadmap/index.md) before relying on a calculation.

## Documentation and source

- [Developer manual](docs/developer/index.md), [C++ API reference](docs/api/index.md), and [Validation and CI](docs/developer/ci.md)
- [Headers](include/atomiverse), [implementations](src), [Python bindings](python),
  and [command-line application](app)
- [Unit tests](tests) and [reference-calculation tools](tools)

Atomiverse is under active development and distributed under the
[GNU General Public License v2.0 only](LICENSE).

## Methods

This index groups the method families. Each linked chapter records the
current validation status and backend limits.

- **[Force fields](docs/roadmap/force-fields.md)** · Lennard–Jones, Buckingham, Morse, bonded terms, EAM, Stillinger–Weber, Ewald, PME, PPPM, and constraints.
- **[Molecular dynamics](docs/roadmap/molecular-dynamics.md)** · Velocity Verlet, Langevin and Brownian dynamics, thermostats, barostats, ab initio dynamics, and path integrals.
- **[Molecular electronic structure](docs/roadmap/hartree-fock.md)** · Gaussian-basis Hartree–Fock and [DFT](docs/roadmap/dft.md), from LDA and GGA to hybrid functionals, with gradients, Hessians, and continuum solvation.
- **[Correlation](docs/roadmap/post-hf.md) and [excited states](docs/roadmap/excited-states.md)** · MPn, coupled cluster, FCI, CASSCF, NEVPT2, TDHF, TDDFT, ADC, EOM-CCSD, and many-body approaches.
- **[Periodic electronic structure](docs/roadmap/dft.md)** · Plane-wave and GPW DFT, k-point sampling, stress, bands, Berry-phase polarization, and phonons.
- **[Semiempirical and tight binding](docs/roadmap/semiempirical.md)** · MNDO, AM1, PM3, RM1, DFTB, and GFN-xTB.
- **[Sampling and free energy](docs/roadmap/sampling.md)** · Equilibrium Monte Carlo, umbrella sampling, metadynamics, replica exchange, and thermodynamic integration.
- **[Optimization and reaction paths](docs/roadmap/optimization.md)** · L-BFGS, conjugate gradient, FIRE, NEB, dimer, growing string, and IRC.
- **[Electrochemistry](docs/roadmap/electrodes.md) and [multiscale methods](docs/roadmap/multiscale.md)** · Constant-potential and constant-charge electrodes, electric fields, QM/MM, and ONIOM.
- **[Properties](docs/roadmap/observables.md)** · Atomic charges, vibrational modes, thermochemistry, and trajectory observables.
