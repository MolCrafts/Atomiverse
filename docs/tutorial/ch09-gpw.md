# Gaussian and Plane Waves

Status tables: [DFT roadmap](../roadmap/dft.md).

Localized orbitals and regular grids solve different representation problems
well. GPW uses Gaussian orbitals for chemical structure and a grid-compatible
density representation for efficient electrostatic and functional operations.
Understanding this division helps us diagnose errors without changing
unrelated settings.

**Learning goals.** Distinguish orbital and density resolutions, understand
collocation, and test a water calculation under controlled boundaries.

**Before you begin.** [Basis Sets](ch04-basis-sets.md),
[Density Functional Theory](ch05-kohn-sham-dft.md), and
[Plane Waves](ch08-plane-wave.md).

## Two representations of one state

For real AO functions the density is

$$\rho(\mathbf r)=\sum_{\mu\nu}P_{\mu\nu}
\chi_\mu(\mathbf r)\chi_\nu(\mathbf r).$$

Placing these basis products on a grid is often called collocation. Their
spatial widths differ from the parent functions, so density resolution needs
its own convergence test. Grid potentials are integrated back against basis
products to produce matrix contributions. GPW is not a plane-wave orbital
calculation with a Gaussian correction added afterward.

Orbital basis, density grid, and SCF tolerance control distinct errors.
Periodic systems also require cell and k-point checks. More grid points
cannot provide absent orbital flexibility; a large basis on a coarse grid
can instead make forces noisy. Compatible pseudopotentials and valence
bases remain part of the Hamiltonian definition.

Set `ngrids` to the number of density grids and `rel_cutoff` (Ry) to select
a grid for each Gaussian product. The default relative cutoff is 40 Ry.
Atomiverse starts with one grid. Set `ngrids = 4` and pass 280 Ry to the
constructor to use the CP2K 2026.2 default grid hierarchy. Successive levels
divide the finest density cutoff by `progression_factor` at each step. For example, a 384 Ry cutoff
and three levels give 384, 128 and 42⅔ Ry with the default factor of 3.

To choose each coarser grid explicitly, pass its cutoff in Ry as the fourth
constructor argument. For example, `GpwDft{kinds, 384.0, xc, {144.0, 72.0}}`
creates the levels 384, 144 and 72 Ry. Set `rel_cutoff` to select where Gaussian
products are evaluated. The density and XC calculations use the 384 Ry grid.

Set `commensurate = true` to halve the point count on each axis from one
level to the next. The cutoff ratio is then four. With a 384 Ry cutoff,
three levels and a 12 × 11 × 9.4 Bohr cell, the default CP2K FFTSG lengths
give 80 × 72 × 60, 40 × 36 × 30 and 20 × 18 × 15 points.
Explicit subgrid cutoffs require `commensurate = false`.

Orbital
transformation methods optimize orbitals under overlap constraints rather
than relying on the same diagonalization at every step. These choices
change the numerical procedure, not the meaning of an electron density.

## Practice plan

Begin with water at a fixed geometry and compatible oxygen and hydrogen
data. Supply the hydrogen kind omitted in a short fragment. Verify what
the selected nonperiodic treatment actually changes, and record the cell.

At fixed orbital basis refine the density cutoff. Translate the whole
molecule by a fraction of a grid spacing: residual energy changes reveal
grid-related translation error. Then enlarge the basis and repeat. Before
dynamics, check displaced forces; before cell optimization, check stress
against controlled strains. Match all these conventions in an external comparison.

## Orbital and density representations

The Kohn-Sham energy has terms that live most naturally in *different* bases.

The **kinetic energy** and the **short-range pseudopotential** are cheap and
accurate in a small Gaussian basis — a handful of contracted functions per atom,
exactly as in the molecular DFT of [Density Functional Theory](ch05-kohn-sham-dft.md). But the **Hartree
term** — the classical electron-electron Coulomb repulsion — is the expensive
one for Gaussians, because it couples every basis-function pair to every other.

Plane waves invert this. The Hartree potential is trivial in reciprocal space:
solve Poisson's equation by dividing the density's Fourier coefficients by
$G^2$, an FFT away. GPW therefore does the following each SCF iteration:

1. Build the density matrix in the **Gaussian** basis.
2. **Collocate** it onto a uniform real-space **grid** — map the compact
   Gaussian density $\rho(\mathbf r)$ onto grid points.
3. FFT to reciprocal space, solve Poisson for the Hartree potential, evaluate
   the XC potential on the grid — all $\mathcal{O}(N \log N)$.
4. **Integrate** the resulting potential back against the Gaussian basis
   functions to form the potential matrix contribution.
5. Add kinetic + pseudopotential (Gaussian side), diagonalize, rebuild the
   density — the familiar SCF loop.

Core electrons are removed by **GTH (Goedecker-Teter-Hutter) pseudopotentials**,
the same analytic norm-conserving form used in the plane-wave chapter, which
keeps the required grid cutoff modest. The "plane-wave cutoff" here is the
resolution of that real-space grid, set in Rydberg.

The result: Gaussian compactness for the wavefunction, plane-wave-grid scaling
for the electrostatics. This is why Quickstep can run condensed-phase DFT and
AIMD on thousands of atoms.

## Electronic solve and evaluator

GPW follows the exact architecture of the other electronic-structure methods in
this manual. The concrete method is `cpu::gpw::GpwDft` — a
`cpu::Driver<gpw::Phase>` loop node (KS build → mix → diagonalize → density →
check), Frame in / Frame out, the same shape as [`cpu::scf::RHF`](ch02-rhf.md).
It owns per-element kinds, cutoff and XC as constructor identity, with SCF/grid
controls as public members;
`dft.run(frame)` writes the total energy to `frame.meta.get(kEnergy)` in eV and
`dft.forces(frame)` additionally writes `kAtom_fx/fy/fz` in eV/Å.

For Born–Oppenheimer outer-loop use (Evaluate, MD, Minimize), mount `GpwDft`
directly on the parent Driver. It runs on the parent's Runtime, accumulates
energy/forces, and assembles stress when the parent plan consumes it.
`cpu::gpw::GPWEvaluator` remains for electronic propagators and callers
awaiting migration; examples using that wrapper show the transitional path.

## A GPW water calculation

For a complete program see `examples/cpp/10_gpw.cpp`. To run the three
blocks below, include `atomiverse/cpu/gpw/gpw_solver.h` and place them
in order inside `main()`.

**Step 1 — build the Frame.** GPW reads `frame.span(kAtom_atomic_number)` as the atomic number
$Z$ and needs a cell (`cpu::Box`); an isolated molecule sits in a box large
enough to avoid its images:

```cpp
using namespace ATV;
cpu::Frame f(3);
const int    z[3]  = {8, 1, 1};                    // O, H, H
const double x[3]  = {5.0000, 5.7586, 4.2414};     // Å
const double y[3]  = {5.0000, 5.0000, 5.0000};
const double zc[3] = {5.0000, 5.5043, 5.5043};
for (int i = 0; i < 3; ++i) {
    f.span(kAtom_atomic_number)[i] = z[i];
    f.span(kAtom_x)[i] = x[i];
    f.span(kAtom_y)[i] = y[i];
    f.span(kAtom_z)[i] = zc[i];
}
f.box = cpu::Box::cubic(10.0);                   // 10 Å box
```

**Step 2 — declare a `Kind` per element.** A `cpu::gpw::Kind` is CP2K's
`&KIND` concept: one chemical element (`molrs::Element`, the molpy
periodic-table enum) paired with its contracted Gaussian basis and GTH
pseudopotential, both from the in-tree data tables:

```cpp
const cpu::gpw::Kind O{molrs::Element::O,
                       cpu::gpw::GaussianBasis(molrs::Element::O, "DZVP-MOLOPT-GTH"),
                       cpu::gpw::GthPotential(molrs::Element::O, "GTH-PBE-q6")};
const cpu::gpw::Kind H{molrs::Element::H,
                       cpu::gpw::GaussianBasis(molrs::Element::H, "DZVP-MOLOPT-GTH"),
                       cpu::gpw::GthPotential(molrs::Element::H, "GTH-PBE-q1")};
```

The `q6`/`q1` suffixes are the valence electron counts the pseudopotential keeps
(6 for oxygen, 1 for hydrogen) — the core is replaced by the GTH form.

**Step 3 — construct and run.** `GpwDft` takes the kinds, the density cutoff
and the functional in its constructor; SCF/grid knobs are public members (no
public Config bag):

```cpp
cpu::gpw::GpwDft dft{{O, H},
                     400.0,                   // real-space grid resolution [Ry]
                     cpu::xc::XCType::PBE};  // PADE (LDA) or PBE (GGA)
dft.max_iter    = 200;
dft.tol         = 1e-7;
dft.residual_tol = 1e-5;
dft.mix         = 0.3;
dft.nonperiodic = true;                    // isolated: Martyna-Tuckerman electrostatics

dft.build(f);                              // fail-fast validation
const cpu::gpw::GpwResult& r = dft.run(f); // kEnergy now set (eV)

const double e_ha = r.e_total;             // total energy (Hartree)
const bool   ok   = r.converged;
const int    n    = r.iters;
```

Set `nonperiodic = false` for a periodic cell. Use `dft.forces(f)` to
request forces with the SCF calculation.

### Isolated forces in Python

Pass `nonperiodic=True` to use Martyna–Tuckerman electrostatics. The
orthorhombic box still defines the integration grid. Centre the molecule
and leave at least 15% of each edge between every nucleus and either
face. Increase the padding until the forces are stable. The margin only
checks nuclear positions, so diffuse basis functions may need more space.

```python
import molpy
import numpy as np
from atomiverse.gpw import GpwDft, Kind

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
xyz = np.array([[5., 5., 5.], [5.7586, 5., 5.5043], [4.2414, 5., 5.5043]])
for axis, column in zip("xyz", xyz.T):
    atoms.insert(axis, column.copy())
    atoms.insert("f" + axis, np.zeros(3))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(10.)
kinds = [Kind(8, "DZVP-MOLOPT-GTH", "GTH-PBE-q6"),
         Kind(1, "DZVP-MOLOPT-GTH", "GTH-PBE-q1")]
method = GpwDft(kinds, 400., "PBE", nonperiodic=True, max_iter=200,
                tol=1e-10, residual_tol=1e-10)
method.build(frame)
forces = method.forces(frame)
print(method.last_result.e_total, forces)  # Hartree and eV/Å
```

To use the device solver, import `CudaGpwDft` from `atomiverse.gpw`
and use it in place of `GpwDft`. Keep the single density grid, restricted
closed shell, default Γ point, grid local potential and DIIS. The
isolated calculation uses the same `Kind` objects and Frame. Call
`run(frame)` for energy alone and check the returned `converged` flag.
The Python stress operation requires periodic boundaries.

Standalone single-grid isolated restricted forces assume a symmetry-preserving
electronic state. When reflection across a cell midplane exactly permutes
the nuclei by element, the solver averages the forces with their reflection.
This removes directional bias from clipping on the finite grid. A nucleus
on that plane then has zero force normal to it. This convention does not
describe a symmetry-broken electronic state.

### How DIIS stops

The first KS build establishes the energy reference. On later builds,
GPW keeps the current density when **both** of these strict tests pass.

- The absolute change in energy is below `tol` in Hartree.
- Every entry of $X^\dagger(HPS-SPH)X$ has magnitude below
  `residual_tol` in Hartree, across all spins and k-points. Here $X$
  orthonormalizes the retained basis, so $X^\dagger S X=I$.

When both tests pass, the method skips mixing, diagonalization and the
density update. The driver still polls every registered criterion. A stop
request takes precedence, and all convergence requirements must agree.
If another requirement needs another iteration, it starts from the same
density. The final energy uses the physical KS matrix at that density.

Multigrid Γ-point RKS and isolated single-grid CUDA RKS regularize the DIIS residual Gram matrix
$B$. Both backends solve $(B + 2^{-26} \operatorname{diag}(B))c =
\lambda \mathbf{1}$ with $\sum_i c_i = 1$. The diagonal shift limits
roundoff amplification when residuals are nearly dependent. If the
shifted solve fails, DIIS keeps the latest physical Hamiltonian.
The stopping thresholds stay the same.

Check `r.converged` before using derivatives. The count `r.iters` includes
the last KS build. Reaching `max_iter` alone does not establish convergence.

### Periodic GPW on CUDA

Compile this example as CUDA C++ with the GPW, HF, PW and CUDA modules
enabled. It runs periodic H₂ with one occupied orbital and prints the
number of completed KS builds and the energy in Hartree.

```cpp
#include "atomiverse/cuda/gpw/gpw_solver.cuh"
#include <iostream>

int main() {
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(12.0 * units::kBohrInAngstrom);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = (5.5 + i) * units::kBohrInAngstrom;
        frame.span(kAtom_y)[i] = 6.0 * units::kBohrInAngstrom;
        frame.span(kAtom_z)[i] = 6.0 * units::kBohrInAngstrom;
    }
    const auto h = molrs::Element::H;
    cuda::gpw::GpwDft method{
        {{h, cpu::gpw::GaussianBasis(h, "DZV-GTH-PADE"),
          cpu::gpw::GthPotential(h, "GTH-PADE-q1")}},
        80.0, cpu::xc::XCType::PADE};
    method.nonperiodic = false;
    method.build(frame);
    const auto& result = method.run(frame);
    if (!result.converged)
        return 1;
    std::cout << result.iters << " builds, " << result.e_total << " Ha\n";
}
```

For fixed occupations, the CUDA driver submits up to four SCF iterations
at a time and keeps at most two chunks in flight. The device freezes the
accepted orbitals, density, mixing history and metrics at the first stop.
A conditional graph skips later KS builds. At most seven extra orbital
solves can run in scratch storage, even for a large `max_iter`.
`result.iters` counts only completed iterations through the stop.
Set `ATV_GPW_CUDA_TRACE=1` to print those records in order as chunks finish.
Driver energy and energy change use eV. The SCF thresholds and
commutator residual use Hartree.

Use a periodic orthorhombic cell. The restricted calculation supports
one grid or multiple grids. Collinear unrestricted calculations use one
grid and take `n_alpha` and `n_beta`. At Γ the two spin channels share
one Pulay solve. With multiple k-points each channel has its own mixing
history. A multi-k Pulay pivot below 1e-14 causes that spin channel to
use its latest Hamiltonian. Single-grid Γ calculations use the same
screened basis values for the density and potential integrals. Multigrid
calculations use the grid spacing to round product windows outwards.
For retained ranks up to 256, setup requires a batched
FP64 eigensolver with zero host workspace. Larger ranks require CUDA
cooperative launch for the device Jacobi solver.

The SCF interval excludes geometry setup, final result retrieval and
derivatives. A nested invocation borrows the parent stream and retrieves
geometry for setup. At Γ the accepted density fixes the energy and KS potential. The reported
density matrix and derivatives use the occupied orbitals of that final
physical Hamiltonian. Single-grid Γ RKS forces stay on
that stream. Other force paths, multi-k orbital output and stress still
involve host work.

**CUDA GPW requires device votes.** SCF setup rejects extra phase components
and criteria that implement only `verdict()`. For a custom criterion, use
[`device_policy()`](../api/workflow.md) to enqueue a vote on the driver stream.
Write the vote only when the enable flag is set. The driver checks every
convergence requirement and reports the first stop in registration order.

## Using GPW in workflows

The three electronic-structure families share the outer Driver interface:

| concrete method | basis | electrostatics | chapter |
|---|---|---|---|
| `RHF` / `UHF` / `RKS` / `UKS` | Gaussian | analytic ERIs | [2](ch02-rhf.md)–[6](ch06-hybrid-dft.md) |
| `PW` | plane wave | reciprocal-space FFT | [8](ch08-plane-wave.md) |
| `GpwDft` | Gaussian + grid | grid FFT (Poisson) | 9 (this) |

Each concrete method owns its electronic loop and writes Frame energy through
`run(frame)`. Mount it on the parent's force phase for Born–Oppenheimer MD or
geometry optimization; the parent requests forces/stress and the nested method
accumulates those quantities. `GPWEvaluator` is retained for electronic
propagators and unmigrated callers. No public `role()` / `capabilities()`
inspection is required.
This is "swap the evaluator, keep the driver" ([Comparing Models](ch15-cross-method.md))
paying off for a *third* electronic-structure family.

## Scope and Status

The example uses a closed-shell Γ calculation. For an unrestricted
calculation set `n_alpha` and `n_beta` to the valence populations of the
two spins. See the [DFT roadmap](../roadmap/dft.md) for the supported
combinations of spin, k-point sampling, functionals and derivatives.

For the periodic plane-wave method GPW builds on, see
[Plane Waves](ch08-plane-wave.md); for the molecular Gaussian DFT it shares a basis with,
see [Density Functional Theory](ch05-kohn-sham-dft.md).

## Reference results for isolated water

With the geometry and settings above, the example converged in nine
iterations. The CP2K Quickstep energy comes from the isolated water
record in `regressions/gpw/rks/REFERENCE.md`.

| Quantity | Atomiverse | CP2K reference |
|---|---:|---:|
| Total energy (Ha) | −17.21234123 | −17.21233714 |
| Absolute difference (Ha) | 0.00000409 | — |

Analytic forces must match finite differences; a known pitfall is
`local_pp_on_grid` (member on `GpwDft`) — energy and gradient both read it
(see `cpu/gpw/internal/local_pp.h`).

The manual has now presented the two great basis families of electronic
structure. The molecular chapters ([Hartree–Fock Theory](ch02-rhf.md) through
[Hybrid Functionals](ch06-hybrid-dft.md)) used **atom-centered Gaussians** — compact,
few functions per atom, but the two-electron Coulomb term costs formally
$\mathcal{O}(N^4)$ integrals. [Plane Waves](ch08-plane-wave.md) used **plane waves** —
a uniform basis that makes the Hartree potential an $\mathcal{O}(N \log N)$ FFT,
but needs hundreds of functions per atom.

**GPW — Gaussian and Plane Waves** — is the method that takes the best of each.
It is the electronic-structure engine behind CP2K's *Quickstep*, and Atomiverse
reproduces its numbers for the same input.

> **The GPW idea.** Keep the *wavefunction* in a small Gaussian basis, but
> represent the *density* on a uniform real-space grid. The Kohn-Sham matrix is
> built in the Gaussian basis (like [Density Functional Theory](ch05-kohn-sham-dft.md)); the Hartree and
> exchange-correlation potentials are evaluated on the grid by FFT (like
> [Plane Waves](ch08-plane-wave.md)). A dual representation, bridged by mapping the Gaussian
> density onto the grid and back.

You will learn:

1. **The concept** — the dual Gaussian/grid representation and why it scales
   better than pure Gaussians for the electrostatics.
2. **The representation** — the `GpwDft` Driver node (Frame in / Frame out),
   mounted directly into outer drivers for Born–Oppenheimer work, with
   `GPWEvaluator` retained for electronic propagators and unmigrated callers.
3. **The C++ API** — `Element`, `Kind`, `GpwDft` (kinds + public members), and `run(frame)`,
   walked through for an isolated water molecule.
4. **The expected result** — comparison with CP2K Quickstep at the recorded
   basis/grid settings and tolerances.
5. **The validation** — against CP2K, and the honest experimental scope.
6. **The recurring pattern** — an electronic method that drops into the same
   Evaluate / MD / Minimize drivers as the Gaussian and plane-wave ones.

GPW needs FFTW3. Configure CMake with `-DATV_BUILD_HF=ON`,
`-DATV_BUILD_PW=ON` and `-DATV_BUILD_GPW=ON`.

## Reference comparison

The isolated water calculation uses a 1 mHa energy tolerance against
the CP2K value in `regressions/gpw/rks/REFERENCE.md`. For a closer look,
compare the energy terms in `GpwResult`, including `e_kinetic`,
`e_nonlocal` and `e_xc`. The SCF energy threshold controls the change
between iterations within a solve. It does not bound the difference
between two programs.

## Matched GPW validation

The isolated water example uses a CP2K reference of −17.21233714 Ha.
For periodic systems, `benchmarks/periodic/bench_gpw.py` compares total
energy, every Cartesian force and the three diagonal stresses with CP2K
Quickstep. The H₂, H₃ and Si₄ decks cover Γ and k-point sampling.
The inputs, units and tolerances are recorded in
`regressions/gpw/pbe-family/REFERENCE.md`. Mixing algorithms can take
different numbers of iterations to reach the same physical state.

## Frozen bands and Gaussian DOS

With GPW and benchmarks enabled in a build directory named `build`, run
these Si comparisons from the repository root.

```bash
python3 -m benchmarks.periodic.gpw_spectra build/bin/atv_periodic_dft si-path si-weighted uks-mesh
```

Each native and Python record reports the SCF step count in `iterations`.
The first case converges a density on a 2 × 2 × 2 mesh, then solves the
frozen Hamiltonian at 16 path points. `Bands::set_diamond_path(4)` counts
both endpoints of each segment. CP2K counts three intervals. The other
two cases use the SCF mesh itself. Set `Dos::use_method_k_list` to keep
explicit weights. Otherwise a successful DOS calculation replaces the
method mesh with a uniform cubic one. Exceptions restore the input mesh.

Read energies in Hartree and the DOS in states per Hartree. Spin rows
follow each k point in alpha, beta order. The Gaussian curve has width
0.025 Ha. Its integral through the valence edge can exclude occupied
tails. Compare the electron count using weighted occupations and check
the finite window separately. CP2K prints a normalized histogram.
See the [spectral checks](../roadmap/dft.md) for coverage and limits.

### Sodium with a compact local pseudopotential

For Na GTH-PBE-q9 the local radius is only 0.18 bohr. At 150 Ry the
density grid resolves the short-range potential poorly. Pass
`local_pp_on_grid=False` to `gpw.GpwDft` to integrate this term analytically.
The default is `True`. With periodic k-points the analytic option uses
the same screened Gaussian products for the SCF density and frozen bands.
Keep `ngrids=1` for band paths. DOS uses the weighted SCF mesh.

With `degauss_ry=0.02` the restricted diagonalization starts with fractional
occupations at one chemical potential across the mesh. This keeps a
degenerate shell equally occupied even in the first density. The first
energy includes the electronic entropy. Check convergence before using it.

From the source checkout with the Python extension installed, compare both
path lengths and the mesh against CP2K at 150 and 600 Ry.

```sh
python3 -m benchmarks.periodic.gpw_spectra python na-path na-long-path na-mesh na-fine-path na-fine-long-path na-fine-mesh
```

Check `matched_failures` for each case. At 150 Ry a second run sets
`local_pp_on_grid=True`. The `historical_freeze` check requires its
`grid_energy_ha` to match −92.126330608378 Ha within 0.001 Ha on paths
and 0.0001 Ha on the mesh.

### Spectra from a Python Frame

Build the method once for the species in the cell. Each `compute` call
runs its own SCF. Save `last_result` immediately afterwards to keep that
solve's fractional mesh, normalized weights and levels.

```python
import molpy
import numpy as np
from atomiverse import gpw

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
cell = [3.83959, 3.83959, 5.43]  # Å
frame.box = molpy.Box.ortho(cell)
atoms = molpy.Block()
atoms.insert("atomic_number", np.full(4, 14, dtype=np.uint32))
atoms.insert("mass", np.full(4, 28.085))
scaled = np.array([[0, 0, 0], [.5, .5, .5], [.5, 0, .25], [0, .5, .75]])
for name, column in zip("xyz", (scaled * cell).T):
    atoms.insert(name, column.copy())
frame["atoms"] = atoms

si = gpw.Kind(14, "DZVP-MOLOPT-GTH", "GTH-PBE-q4")
method = gpw.GpwDft([si], 150, "PBE", k_mesh=(2, 2, 2), eps_default=1e-7)
method.build(frame)
bands = gpw.Bands()
bands.set_diamond_path(4)
path = bands.compute(method, frame)
mesh = method.last_result
dos = gpw.Dos()
dos.use_method_k_list = True
dos.n_bins = 400
curve = dos.compute(method, frame)
assert path.scf_converged and curve.scf_converged
mesh = method.last_result
electrons = sum(2 * w * n for w, n in zip(mesh.k_weights, mesh.fixed_rks_columns, strict=True))
print(path.gap_ha, electrons, curve.n_elec_to_vbm)
```

To inspect a full Γ-centered mesh, reuse the silicon cell above.

```python
centered = gpw.GpwDft(
    [si], 100, "PBE", k_mesh=(1, 1, 2),
    k_gamma_centered=True, k_time_reversal=False,
)
centered.build(frame)
result = centered.run(frame)
assert result.converged
print(result.k_frac, result.k_weights)  # z = 0 and 0.5, weights [0.5, 0.5]
```

By default, `k_gamma_centered=False` gives the ordinary Monkhorst–Pack
mesh and `k_time_reversal=True` combines inversion pairs. On this mesh,
the ordinary points at z = ±0.25 reduce to z = −0.25 with weight 1.
Centering shifts even axes by half a mesh spacing. Both centered points
here are their own inverses modulo a reciprocal lattice vector, so folding
leaves their weights unchanged. Explicit `k_points` and `k_point_weights`
override the mesh and keep every point. Leave centering off for explicit lists.

For a custom path, set `bands.kfrac = [(0, 0, 0), (.5, 0, .5)]` before
calling `compute`. A nonfinite coordinate raises `ValueError` before SCF
and identifies the point by its zero-based index.

For an explicit mesh, pass `k_points=[(0, 0, 0), (.25, .25, .25)]`
and `k_point_weights=[1, 3]` to `GpwDft`. The path stays separate from
that quadrature. With fixed occupations the mesh's `f_k` is empty.
For a restricted fixed-fill mesh, `fixed_rks_columns` counts doubly occupied
orbitals at each point. It is empty for Γ-only, unrestricted or smeared
calculations. The Gaussian integral `n_elec_to_vbm` includes only half of
each peak centered at the VBM and can differ from the electron count.
Set `degauss_ry` to a positive width in Ry for Fermi–Dirac occupations.
For collinear spin use `n_alpha` and `n_beta` (both positive for bands).
Read alpha or restricted levels from `eps_k` and beta from `eps_k_beta`.
The corresponding path arrays are `eigenvalues_ha` and
`eigenvalues_beta_ha`. Use a periodic orthorhombic cell and a single grid.
DOS needs a multi-point mesh or an explicit point list. Tighten
`residual_tol` along with the SCF energy tolerance `tol` when comparing
frozen levels to SCF eigenvalues.

With fixed occupations, requesting only occupied bands still gives the
highest occupied energy across both spins. If no empty state is available,
bands and DOS set `e_cbm_ha` equal to `e_vbm_ha` and report zero gap.
The path marks both missing conduction indices with −1. A zero gap in
this case says nothing about metallicity.

`gpw.integrate_dos_to` accepts finite samples on any strictly increasing
energy grid. It integrates each linear segment through the cutoff.
For example, `gpw.integrate_dos_to([0, 1, 3], [0, 2, 6], 3)` returns 9.

## Questions for reflection

Why are basis size and density cutoff independent convergence variables? What can a rigid-translation test expose that a single energy comparison cannot?
