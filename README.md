<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/atomiverse-wordmark-on-dark.svg">
    <img src="docs/assets/brand/atomiverse-wordmark.svg" alt="Atomiverse" width="360">
  </picture>
</h1>

## Vision

A new way to calculate forces should open up new experiments. A researcher
who develops a better model of a material should be able to use it to find
an equilibrium structure, study vibrations or follow atoms in motion.

Atomiverse is an atomistic simulation engine built around that goal. It
lets researchers combine physical models with the algorithms that use them.
To study how a model changes a prediction, keep the system, integrator and
measurements fixed and change the source of the forces.

[User guide](docs/user-guide/index.md) · [Examples](examples/README.md) ·
[Architecture](docs/developer/architecture.md) · [Tutorials](docs/tutorial/index.md)

## From a single point to molecular dynamics

Displace one atom in a silicon crystal by 0.08 Å. What happens when you let
it go? Use [molpy](https://github.com/MolCrafts/molpy) to read the primitive
cell, then run a plane-wave density functional theory (DFT) calculation.
Pass the same solver to the dynamics driver and follow the first 1.5 fs of motion.

This example uses the [Python interface](docs/user-guide/python.md) with
the `pw` and `md` modules enabled.

```python
import molpy as mp
import atomiverse as av
from atomiverse.pw import PW, GthPseudopotential

silicon = mp.io.read_xyz(mp.io.Text("""2
Lattice="0 2.715 2.715 2.715 0 2.715 2.715 2.715 0"
Si 0       0       0
Si 1.4375  1.3575  1.3575
"""))
mp.Element.fill_atomic_numbers(silicon)
mp.Element.fill_masses(silicon)

potential = GthPseudopotential(14, "GTH-PBE-q4")
dft = PW(potentials=[potential], ecut_ry=8.0, k_mesh=1)
dft.tol = 1e-6
initial = dft.run(silicon)
assert initial.converged
print(f"Initial energy: {initial.energy_ha:.6f} Ha")

md = av.MD(units="metal")
md.set_evaluator(dft)
md.set_integrator(av.VelocityVerlet(0.0005))  # 0.5 fs
md.run(silicon, 3)
print(f"Kinetic energy after 3 steps: {silicon.meta['kinetic']:.6f} eV")
```

The atoms start at rest. After three steps, their kinetic energy reaches
about **0.00324 eV** as the crystal releases some of the energy stored in
the displacement. The 8 Ry cutoff and single k-point keep this example
small. For quantitative work, check convergence with respect to both.

## How the solver fits into the simulation

The key line is `md.set_evaluator(dft)`. Each time the integrator needs
forces at a new geometry, the solver converges the electron density and
computes forces on the nuclei. That nested loop gives you Born–Oppenheimer
molecular dynamics.

- **Compose a calculation.** The dynamics driver schedules force evaluation,
  integration, and observation. A classical pair potential and a full
  electronic solver can occupy the same force stage. Each method owns its
  parameters and working memory.
- **Build the execution plan once.** The driver orders the components by
  stage before the first step. Subsequent steps reuse that plan. You can
  add a temperature observer or a trajectory recorder independently of the
  integrator.
- **Choose where the work runs.** CPU and GPU backends share the same
  execution model. Each controls its own memory layout and scheduling,
  so a GPU simulation can keep its working data on the device between steps.

[Execution model](docs/developer/md-execution-model.md) ·
[Writing a component](docs/developer/extending-components.md) ·
[Backend coverage](docs/roadmap/index.md#backends)

## Working with molpy

molpy handles structure preparation, topology, force-field assignment,
and trajectory analysis. Atomiverse runs the calculation and writes the
updated positions, forces, and observables back to the system you passed in.
In the example above, you can inspect `silicon["atoms"]["x"]` immediately
after the run to see how far each atom moved.

For a molecular example, follow the [parameterization workflow](examples/python/gaff_parameterize.py)
to combine atom types assigned by molpy with partial charges calculated by
Atomiverse.

## Documentation and validation

- [Build Atomiverse](docs/user-guide/getting-started.md) · [Python guide](docs/user-guide/python.md) · [API reference](docs/api/index.md)
- [Regression cases](regressions) check physical results against reference values. [Benchmarks](benchmarks) report accuracy and timing for specific systems and hardware.
- [Developer manual](docs/developer/index.md) · [Source](src) · [Tests](tests) · [GNU General Public License v2.0 only](LICENSE)

## Methods

This index groups the method families. Each linked chapter records the
current validation status and backend limits.

- **[Force fields](docs/roadmap/force-fields.md)** · Lennard–Jones, Buckingham, Morse, bonded and class II terms, EAM, Stillinger–Weber, Ewald, PME, PPPM, and constraints.
- **[Molecular dynamics](docs/roadmap/molecular-dynamics.md)** · Velocity Verlet, Langevin and Brownian dynamics, thermostats, barostats, rRESPA, ab initio dynamics, and path integrals.
- **[Molecular electronic structure](docs/roadmap/hartree-fock.md)** · Gaussian-basis Hartree–Fock and [DFT](docs/roadmap/dft.md), from LDA and GGA to hybrid functionals, with gradients, Hessians, and continuum solvation.
- **[Correlation](docs/roadmap/post-hf.md) and [excited states](docs/roadmap/excited-states.md)** · MPn, coupled cluster, FCI, CASSCF, NEVPT2, TDHF, TDDFT, ADC, EOM-CCSD, and many-body approaches.
- **[Periodic electronic structure](docs/roadmap/dft.md)** · Plane-wave and GPW DFT, k-point sampling, stress, bands, Berry-phase polarization, and phonons.
- **[Semiempirical and tight binding](docs/roadmap/semiempirical.md)** · MNDO, AM1, PM3, RM1, DFTB, and GFN-xTB.
- **[Sampling and free energy](docs/roadmap/sampling.md)** · Equilibrium and kinetic Monte Carlo, umbrella sampling, metadynamics, replica exchange, and thermodynamic integration.
- **[Optimization and reaction paths](docs/roadmap/optimization.md)** · L-BFGS, conjugate gradient, FIRE, NEB, dimer, growing string, and IRC.
- **[Electrochemistry](docs/roadmap/electrodes.md) and [multiscale methods](docs/roadmap/multiscale.md)** · Constant-potential and constant-charge electrodes, electric fields, QM/MM, and ONIOM.
- **[Properties](docs/roadmap/observables.md)** · Atomic charges, vibrational modes, thermochemistry, and trajectory observables.
