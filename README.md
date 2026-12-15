<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/atomiverse-wordmark-on-dark.svg">
    <img src="docs/assets/brand/atomiverse-wordmark.svg" alt="Atomiverse" width="360">
  </picture>
</h1>

Atomiverse is a C++20 engine for atomistic simulation of molecules, liquids,
and solids. Its drivers share a system representation, the `Frame`, so you can
use the same geometry to compare energy models or reuse an evaluator in a
dynamics or optimization workflow. Use it through the C++ and Python
interfaces or from the `atomiverse` command.

[User guide](docs/user-guide/index.md) · [Examples](examples/README.md) ·
[Tutorials](docs/tutorial/index.md) · [Backend coverage](docs/roadmap/index.md)

## Run your first calculation

Follow the [build guide](docs/user-guide/getting-started.md) to build the
`01_rhf` example, then run it from your checkout.

```sh
./build/examples/01_rhf
```

The example runs restricted Hartree–Fock on H₂ at 0.74 Å in the STO-3G basis.
It should converge near **−1.1168 Hartree**. Read the
[C++ example](examples/cpp/01_rhf.cpp) or follow the
[Hartree–Fock tutorial](docs/tutorial/ch02-rhf.md) to inspect the resulting orbitals.
The [Python guide](docs/user-guide/python.md) covers the bindings and runnable
examples.

## How calculations fit together

A driver advances or evaluates a `Frame`. Components provide the work the
driver calls into, such as a neighbor list, an energy and force evaluator, an
integrator, or an optimizer. A single-point calculation evaluates the frame
once. A dynamics run calls its evaluator as the atoms move. Use the same
interface to express either calculation, with the components that support
your chosen method and backend.

The [core concepts guide](docs/user-guide/concepts.md) explains the driver and
component interfaces. Use the [backend guide](docs/user-guide/backend-switching.md)
to choose a build and the [coverage tables](docs/roadmap/index.md#backends) to
check its supported methods.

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
