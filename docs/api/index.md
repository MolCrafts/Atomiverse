# API Reference

This page maps tasks to the classes and functions that implement them. Each
link opens the rendered reference of that symbol, generated from its header
comments (`@brief`, `@param` with units, `@return`) by the C++ handler of
`molcrafts-zensical-theme`.

All public code examples in Atomiverse assume **C++20 or later**.

Use this page when you know the task you want to perform, but not yet the exact
class or function name.

## Entry Points By Task

### Describe a system

Start with these types:

- [`cpu::Frame`](frame.md)
- [`Mat3`](frame.md)
- [`StorageReal` / `WorkReal` / `AccReal`](frame.md)
- [`LocalInt` / `TagInt` / `ImageInt` / `BigInt`](frame.md)

### Build staged workflows

Start with these headers (`core/` holds the device-independent contracts; the
CPU loop node lives under `cpu/driver/`):

- [`cpu::Driver<PhaseEnum>` — the loop node every CPU preset derives from](workflow.md)
- [`Driver<PhaseEnum, DeviceTag>` — the backend-independent dispatch template](workflow.md)
- [`Plan`](workflow.md)
- [`Phase` enums + `slot_of` / `slot_count`](workflow.md)
- [`Verdict` / `ConvergenceMetrics`](workflow.md) — the vocabulary termination is decided in
- [`IterationStatus`](workflow.md) — the per-loop status a driver owns

### Decide when a run stops

The loop node (`cpu::Driver<P>`, which every CPU driver derives from) has two
policy slots. Both are user-definable from outside the library:

- [`cpu::Criterion`](workflow.md) —
  *should the loop stop?* A Component the driver polls once per iteration:
  `driver.add_criterion(c)`, plural. Ships `ForceConverged`,
  `AllReplicasConverged`, `StopOnNaN`
  ([`cpu/driver/criteria.h`](workflow.md)).
- [`cpu::OutcomePolicy`](workflow.md) —
  *does this iteration count?* `driver.set_outcome(p)`, singular. Ships `Metropolis`.
- [`cpu::DriverNode`](workflow.md) —
  the erased node interface that lets a Plan slot hold a nested driver instead
  of a component; the child runs on the parent's runtime. No wrapper is needed: a Driver *is* an executable node.

### Run molecular dynamics and minimization

Start with these CPU driver and component headers (the ones the tutorials
use; each has a CUDA counterpart under `cuda/` with the same name):

- [`cpu::md::MD`](dynamics.md)
- [`cpu::md::VelocityVerlet`](dynamics.md)
- [`cpu::NeighborList`](dynamics.md)
- [`cpu::PairLJCut`](dynamics.md)
- [`cpu::minimizer::Minimize`](dynamics.md) + `LBFGS` / `CG`

The CUDA equivalents are `cuda::md::MD` (`cuda/dynamics/md.cuh`),
`cuda::PairLJCut`, `cuda::minimizer::Minimize`, etc. — same API, GPU-resident.

### Solve a finite-element problem

- [`cpu::fem::StaticProblem`](finite-elements.md) joins the three parts and solves
- [`cpu::fem::J2Plasticity`](finite-elements.md) equilibrates one small-strain load increment and commits point history
- [`cpu::fem::ElasticModes`](finite-elements.md) returns angular frequencies and mass-normalized displacement modes
- [`cpu::fem::Element`](finite-elements.md), [`WeakForm`](finite-elements.md) and
  [`LinearSolver`](finite-elements.md) are the interfaces to derive from

### Run electronic-structure calculations on the CPU

Start with these CPU headers:

- [`methods.h` — RHF / UHF / RKS / UKS (`calc_energy(frame)`, `energy()`, `converged()`, `determinant()`)](electronic.md)
- [`slater_determinant.h` — SlaterDeterminant (per-spin orbitals, `homo()`/`lumo()`, densities, `spin_contamination()`)](electronic.md)
- [`scf_enums.h` — SpinType / MeanFieldType / InitGuess](electronic.md)
- [`scf_guess.h` — SCFInitialGuess](electronic.md)
- [`gradient_result.h` — GradientResult (the `calc_forces()` return)](electronic.md)
- [`XCType`](electronic.md)
- [`cpu::pw::PW`](electronic.md) — plane-wave DFT
- [`cpu::gpw::GpwDft`](electronic.md) — GPW DFT with `calc_energy` / `calc_forces` / `calc_stress`; mount the method directly for Born–Oppenheimer work. [`GPWEvaluator`](electronic.md) wraps it for the electronic propagators.
- [`cpu::semiempirical::AM1` / `RM1`](electronic.md) — NDDO
- [`cpu::semiempirical::DFTB2`](electronic.md) (also `DFTB0`, `DFTB3`) — SCC-DFTB on in-tree Slater-Koster tables
- [`cpu::semiempirical::GFN1`](electronic.md) (also `GFN0`, `GFN2`, `IPEA`) — extended tight binding with analytic forces.
  See the [GFN1 roadmap row](../roadmap/semiempirical.md#3-extended-tight-binding-xtb) for elements by backend
  and the [CH₂FCl vacuum cluster example](../tutorial/methods/semiempirical-gfn1-xtb.md#fluorine-and-chlorine-in-vacuum) for boundary and solvent restrictions.
  Isolated GFN0, GFN1 and GFN2 molecules can contain F and Cl.
  See the GFN0 example for [methyl bromide and methyl iodide](../tutorial/methods/semiempirical-gfn0-xtb.md#methyl-bromide-and-methyl-iodide).
  Molecular GFN2 also covers [boron](../tutorial/methods/semiempirical-gfn2-xtb.md#boron-and-chlorine)
  and [bromine and iodine](../tutorial/methods/semiempirical-gfn2-xtb.md#bromine-and-iodine).
  For an explicit water ligand, see [lithium and sodium](../tutorial/methods/semiempirical-gfn2-xtb.md#lithium-and-sodium).
  The [IPEA methyl halide example](../tutorial/methods/semiempirical-ipea-xtb.md#vertical-gaps-of-methyl-halides) covers F, Cl, Br and I.

Gaussian `calc_energy(frame)` requests energy and preserves unrequested forces;
`calc_forces(frame)` explicitly requests the analytic nuclear forces.

### Extend molecular CPU exchange–correlation

Implement [`electronic::XcFunctional`](electronic.md)
and pass a `shared_ptr<const XcFunctional>` to RKS or UKS. The callback evaluates
one batch of physical density samples; the existing SCF Driver owns iteration,
grids and analytic nuclear forces. The checked `evaluate` entry validates
shapes and complete finite outputs; providers override `evaluate_batch`.
Energy output is per volume (Ha/Bohr³), with spin-resolved first derivatives.

The [independent consumer example](https://github.com/MolCrafts/Atomiverse/tree/dev/examples/extensions/xc)
uses only installed headers and `find_package(Atomiverse CONFIG REQUIRED
COMPONENTS HF EVALUATE)`. Rho/sigma are supported for CPU molecular KS;
tau/Laplacian, custom hybrid operators, second-order response kernels and CUDA
callbacks are not supported.

### Run SCF workflows on the CUDA backend

CUDA SCF presents the same public shape as CPU —
`cuda::scf::RHF{basis}.calc_energy(frame)` / `.calc_forces(frame)` and
`cuda::scf::UHF{basis, n_alpha, n_beta, charge}.calc_energy(frame)` / `.calc_forces(frame)`,
`Frame` in and out. `set_evaluator` mounts the method in one Plan slot. See the [HF roadmap](../roadmap/hartree-fock.md)
for basis and gradient coverage. See also
[Switching backends](../user-guide/backend-switching.md). Start with these
headers:

- [`cuda::scf::RHF`](cuda.md)
- [`cuda::scf::UHF`](cuda.md)
- [`cuda::scf::D4`](cuda.md)
- [`cuda::scf::MP2`](cuda.md)
- [`cuda::Evaluate`](cuda.md)
- [`cuda::single_point`](cuda.md)

`cuda::scf::MP2{cuda_rhf}.calc_energy(frame)` performs canonical closed-shell
correlation on the live device RHF workspace with optional frozen core.
Use `cuda::scf::MP2{cuda_uhf}.calc_energy(frame, &guess)` for standalone all-electron
UMP2 with initial alpha and beta AO densities, or omit the guess to use
the UHF default. Both methods accept OS/SS scaling and compute energy only. Mutable calls publish the
correlated total in the Frame [eV] and return spin channels and energies
[Hartree]. The extra correlation scratch budget defaults to 512 MiB,
excluding HF and library contexts. See the [CUDA MP2 example](../tutorial/methods/scf-mp2.md#cuda-closed-shell-mp2)
and the `atv_perf` case `scf.mp2-cuda` (`benchmarks/perf/scf/mp2.cu`).

### Record output and analyze results

Start with these types:

- [`cpu::Thermo`](output.md)
- [`cpu::write_xyz_frame` / `cpu::write_mrec_frame` (molpy-backed single-frame writers; the latter writes a `*.mrec` checkpoint)](output.md)
- [`cpu::MrecRecorder` (streaming `*.mrec` MD trajectory Recorder — `set_record`, step stride, `time` axis from the integrator; needs molpy's `MrecWriter` bridge)](output.md)
- [`cpu::MrecWriter` (bare streaming writer beneath the Recorder)](output.md)
- [`ATV::RDF`, `ATV::MSD` and `ATV::VACF`](output.md#streaming-trajectory-observers)
- [trajectory analysis (`cpu::compute::*` streaming accumulators — push frame by frame, no batch form)](output.md)
- [`cpu::XyzRecorder` (MD trajectory Recorder — `set_record`, step stride)](output.md)
- [`cpu::XYZ` (bare XYZ writer beneath the Recorder)](output.md)
- [`mulliken_charge` and related helpers](output.md)
- [`DensityGrid`](output.md)

## When To Leave The API Reference

If you need a conceptual explanation of what the software does, go back to the
[User Guide](../user-guide/index.md).

If you need to understand why the code is structured this way or where to place
a new feature, switch to the [Developer Manual](../developer/index.md).
