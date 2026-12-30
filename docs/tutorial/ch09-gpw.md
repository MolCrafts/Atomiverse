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

`set_grid(levels, rel_cutoff_ry, progression_factor, commensurate)` sets the
number of density grids and the relative cutoff (Ry, default 40) that selects
a grid for each Gaussian product. With a cutoff in the
constructor Atomiverse uses one grid; without one it uses 280 Ry and four
levels, the CP2K 2026.2 default grid hierarchy. Successive levels
divide the finest density cutoff by `progression_factor` at each step. For example, a 384 Ry cutoff
and three levels give 384, 128 and 42⅔ Ry with the default factor of 3.

To choose each coarser grid explicitly, pass its cutoff in Ry as the fourth
constructor argument. For example, `GpwDft{kinds, 384.0, xc, {144.0, 72.0}}`
creates the levels 384, 144 and 72 Ry. The relative cutoff selects where Gaussian
products are evaluated. The density and XC calculations use the 384 Ry grid.

Pass `commensurate = true` to halve the point count on each axis from one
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
data. Verify what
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
It owns per-element kinds, cutoff and XC as constructor identity, with
checked `set_*` calls for the SCF and grid controls;
`dft.calc_energy(frame)` writes the total energy to `frame.meta.get(kEnergy)` in eV and
`dft.calc_forces(frame)` additionally writes `kAtom_fx/fy/fz` in eV/Å.

For Born–Oppenheimer outer-loop use (Evaluate, MD, Minimize), mount `GpwDft`
directly on the parent Driver. It runs on the parent's Runtime, accumulates
energy/forces, and assembles stress when the parent plan consumes it.
`cpu::gpw::GPWEvaluator` wraps a `GpwDft` as an evaluator component; the
electronic propagators (Car–Parrinello, XL-BOMD, second-generation
Car–Parrinello) attach to it.

## Changing a contraction or a projector

In the [explicit hydrogen example](../user-guide/python.md#explicit-gpw-basis-and-potential),
the first orbital combines four primitives. Its second coefficient controls
their relative weight. Pass the raw coefficients once. For exponent
$\alpha$ in Bohr$^{-2}$ the basis expansion already multiplies each primitive
by $(2\alpha/\pi)^{3/4}(4\alpha)^{l/2}$. Rescaling a whole column by a
nonzero constant preserves its span and transforms the Hamiltonian and
overlap together. For a given shell, rows with the same exponent contribute
the sum of their coefficients. Splitting one coefficient across such rows
leaves the overlap and kinetic integrals unchanged at fixed image limits.
Changing the relative weights of distinct primitives can change the span.

For the local Gaussian polynomial use the coefficients in Ha multiplying
successive powers of $(r/r_{\rm loc})^2$, with the radius in Bohr.
For each angular momentum, the projector contribution is $B h B^T$,
where $B$ contains orbital–projector overlaps. Changing the two symmetric
off-diagonal entries by $\delta$ adds
$\delta(B_1 B_2^T+B_2 B_1^T)$ for a two-projector channel. Try changing
both entries together and comparing the signed forces at fixed geometry.
To isolate this effect, keep the same basis, grid and convergence thresholds.

## A GPW water calculation

For a complete program see `examples/cpp/10_gpw.cpp`. To run the three
blocks below, include `atomiverse/cpu/gpw/gpw.h` and place them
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
and the functional in its constructor; setters change the other
parameters:

```cpp
cpu::gpw::GpwDft dft{{O, H},
                     400.0,                   // real-space grid resolution [Ry]
                     cpu::xc::XCType::PBE};
dft.set_max_iter(200);
dft.set_convergence(1e-7);
dft.set_mixing(0.3);
dft.set_nonperiodic(true);  // isolated: Martyna-Tuckerman electrostatics

dft.build(f);                              // fail-fast validation
const cpu::gpw::GpwResult& r = dft.calc_energy(f); // kEnergy now set (eV)

const double e_ha = r.energy_ha;             // total energy (Hartree)
const bool   ok   = r.converged;
const int    n    = r.iterations;
```

Leave out `set_nonperiodic` for a periodic cell. Use `dft.calc_forces(f)` to
request forces with the SCF calculation.

### How DIIS stops

The first KS build establishes the energy reference. On later builds,
GPW keeps the current density when **both** of these strict tests pass.

- The absolute change in energy is below `tol` in Hartree. `set_convergence(tol, residual)` sets both limits.
- Every entry of $X^\dagger(HPS-SPH)X$ has magnitude below
  `residual` in Hartree, across all spins and k-points. Here $X$
  orthonormalizes the retained basis, so $X^\dagger S X=I$.

When both tests pass, the method skips mixing, diagonalization and the
density update. The driver still polls every registered criterion. A stop
request takes precedence, and all convergence requirements must agree.
If another requirement needs another iteration, it starts from the same
density. The final energy uses the physical KS matrix at that density.

For Bloch orbitals the Pulay solve divides the residual Gram matrix by
its largest diagonal entry before testing pivots. This keeps the mixing
coefficients independent of the overall residual scale as a tight
spectral calculation approaches convergence. A zero or singular history
keeps the latest Hamiltonian.

For a CPU k-point calculation, both spin channels contribute to a single
Pulay residual norm. Each channel uses the same coefficients because both
Hamiltonians depend on the total density. The solver divides the Gram
matrix by its largest diagonal entry before testing pivots. If the matrix
is zero or a scaled pivot is below $10^{-14}$, both channels keep their
latest physical Hamiltonians.

Only multigrid Γ-point RKS regularizes the DIIS residual Gram matrix
$B$. Both backends solve $(B + 2^{-26} \operatorname{diag}(B))c =
\lambda \mathbf{1}$ with $\sum_i c_i = 1$. The diagonal shift limits
roundoff amplification when residuals are nearly dependent. If the
shifted solve fails, DIIS keeps the latest physical Hamiltonian.
The stopping thresholds stay the same.

Check `r.converged` before using derivatives. The count `r.iterations` includes
the last KS build. Reaching `max_iter` alone does not establish convergence.

### Periodic GPW on CUDA

Compile this example as CUDA C++ with the GPW, HF, PW and CUDA modules
enabled. It runs periodic H₂ with one occupied orbital and prints the
number of completed KS builds and the energy in Hartree.

```cpp
#include "atomiverse/cuda/gpw/gpw.cuh"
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
    ATV::cuda::gpw::GpwDft method{
        {{h, cpu::gpw::GaussianBasis(h, "DZV-GTH-PADE"),
          cpu::gpw::GthPotential(h, "GTH-PADE-q1")}},
        80.0, cpu::xc::XCType::PADE};
    method.build(frame);
    const auto& result = method.calc_energy(frame);
    if (!result.converged)
        return 1;
    std::cout << result.iterations << " builds, " << result.energy_ha << " Ha\n";
}
```

For fixed occupations, the CUDA driver submits up to four SCF iterations
at a time and keeps at most two chunks in flight. The device freezes the
accepted orbitals, density, mixing history and metrics at the first stop.
A conditional graph skips later KS builds. At most seven extra orbital
solves can run in scratch storage, even for a large `max_iter`.
`result.iterations` counts only completed iterations through the stop.
Set `ATV_GPW_CUDA_TRACE=1` to log those records (logger `gpw`, level info) in
order as chunks finish.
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
| `RHF` / `UHF` / `RKS` / `UKS` | Gaussian | analytic ERIs | [Hartree–Fock](ch02-rhf.md) to [Hybrid Functionals](ch06-hybrid-dft.md) |
| `PW` | plane wave | reciprocal-space FFT | [Plane Waves](ch08-plane-wave.md) |
| `GpwDft` | Gaussian + grid | grid FFT (Poisson) | this chapter |

Each concrete method owns its electronic loop and writes Frame energy through
`calc_energy(frame)`. Mount it on the parent's force phase for Born–Oppenheimer MD or
geometry optimization; the parent requests forces/stress and the nested method
accumulates those quantities.
This is "swap the evaluator, keep the driver" ([Comparing Models](ch15-cross-method.md))
paying off for a *third* electronic-structure family.

## Charged periodic cells

Set the net cell charge in elementary charges with `set_charge(Q)`.
The default is zero. Positive values remove electrons. For example, three
hydrogen cores with one electron removed give two electrons in one doubly
occupied orbital.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
bohr = 1 / 1.8897261245650618  # Å
frame.box = molpy.Box.cube(12 * bohr)
atoms = molpy.Block()
atoms.insert("atomic_number", np.ones(3, dtype=np.uint32))
atoms.insert("mass", np.full(3, 1.008))
xyz = np.array([[4.2, 5.1, 5.3], [5.61, 5.22, 5.46], [7.74, 5.92, 5.05]])
for axis, values in zip("xyz", xyz.T, strict=True):
    atoms.insert(axis, values * bohr)
frame["atoms"] = atoms

h = atv.gpw.Kind(1, "DZV-GTH-PADE", "GTH-PBE-q1")
method = atv.gpw.GpwDft([h], 600, "PBE")
method.set_charge(1)
method.set_grid(1, 60)
method.set_local_pp_on_grid(False)
method.set_eps_default(1e-12)
method.set_convergence(1e-10, residual=1e-10)
method.set_max_iter(200)
method.build(frame)
forces = method.calc_forces(frame)
assert method.last_result.converged and method.n_occ == 1
print(method.charge, method.last_result.energy_ha, forces)  # e, Ha, eV/Å
```

With `set_charge(-1)` the same cell holds four electrons. Both `build` and
the next solve check the electron count. After changing charge, solve again
before using a correlation method. For an open shell, also call
[`set_spin`](methods/gpw-uks.md) with counts that sum to the new total,
including on explicit k-point meshes.

Periodic Poisson removes the mean source. This represents a uniform
compensating charge density of \(-Q/\Omega\) in a cell of volume \(\Omega\).
It contributes no direct force at fixed volume. The energy includes the
interaction with periodic images and depends on cell size. Compare energies
at the same volume and check grid convergence before comparing forces.
Nonzero charge is incompatible with isolated Martyna–Tuckerman boundaries
and D4. See the [DFT roadmap](../roadmap/dft.md) for backend coverage.

## Isolated water with Martyna–Tuckerman electrostatics

Use a positive orthorhombic box and Γ sampling for an isolated molecule.
Keep each nucleus at least 15% of the corresponding edge length from both
faces. This minimum padding is a geometry check. Increase the box until
energies and forces are insensitive to the Gaussian tails at the faces.

```python
import molpy
import numpy as np
from atomiverse.gpw import GpwDft, Kind

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(10.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.array([5.0, 5.7586, 4.2414]))
atoms.insert("y", np.full(3, 5.0))
atoms.insert("z", np.array([5.0, 5.5043, 5.5043]))
frame["atoms"] = atoms
kinds = [Kind(8, "DZVP-MOLOPT-GTH", "GTH-PBE-q6"), Kind(1, "DZVP-MOLOPT-GTH", "GTH-PBE-q1")]
dft = GpwDft(kinds, 400, "PBE")
dft.set_nonperiodic(True)
dft.set_grid(4, rel_cutoff_ry=60)
dft.set_eps_default(1e-12)
dft.set_convergence(1e-7)
dft.set_max_iter(200)
dft.set_mixing(0.3)
dft.build(frame)
forces = dft.calc_forces(frame)
assert dft.last_result.converged
print(dft.last_result.energy_ha, forces)  # Ha and eV/Å
```

The example uses a closed-shell Γ calculation. For an unrestricted
calculation pass the valence populations of the two spins to
`set_spin(n_alpha, n_beta)`. See the [DFT roadmap](../roadmap/dft.md) for the supported
combinations of spin, k-point sampling, functionals and derivatives.

For the periodic plane-wave method GPW builds on, see
[Plane Waves](ch08-plane-wave.md); for the molecular Gaussian DFT it shares a basis with,
see [Density Functional Theory](ch05-kohn-sham-dft.md).

The example gives −17.21234134 Ha against CP2K 2026.2 at −17.21233715 Ha.
By default, isolated calculations clip Gaussian products at each grid face.
For a comparison with CP2K Quickstep in a small cell, call
`set_nonperiodic(True, wrap_products=True)`. This sums tails
across faces while retaining only home-cell orbital pairs and the isolated
Poisson kernel. The default periodic solver sums tails and includes image
pairs.

`set_local_pp_on_grid` chooses whether the short-range local GTH term is
integrated on the grid (default) or analytically. Energy and forces use the
same choice, and the forces must match finite differences.

GPW needs FFTW3. Configure CMake with `-DATV_BUILD_HF=ON`,
`-DATV_BUILD_PW=ON` and `-DATV_BUILD_GPW=ON`.

## Reference comparison

The isolated water calculation uses a 1 mHa energy tolerance against
the CP2K value in [`gpw/rks/REFERENCE.md`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/rks/REFERENCE.md). For a closer look,
compare the energy terms in `GpwResult`, including `e_kinetic`,
`e_nonlocal` and `e_xc`. The SCF energy threshold controls the change
between iterations within a solve. It does not bound the difference
between two programs.

## Matched GPW validation

The isolated water example uses a CP2K reference of −17.21233714 Ha.
For periodic systems, [`benchmarks/periodic/bench_gpw.py`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/periodic/bench_gpw.py) compares total
energy, every Cartesian force and the three diagonal stresses with CP2K
Quickstep. The H₂, H₃ and Si₄ decks cover Γ and k-point sampling.
The inputs, units and tolerances are recorded in
[`gpw/pbe-family/REFERENCE.md`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/pbe-family/REFERENCE.md). Mixing algorithms can take
different numbers of iterations to reach the same physical state.

## Frozen bands and Gaussian DOS

Converge a density on a mesh, then solve the frozen Hamiltonian at the path
points. `Bands::set_diamond_path(4)` counts
both endpoints of each segment. CP2K counts three intervals. `Dos::set_k_points(std::nullopt)` keeps
the k points of the method. Otherwise a successful DOS calculation replaces the
method mesh with a uniform cubic one. Exceptions restore the input mesh.

Read energies in Hartree and the DOS in states per Hartree. Spin rows
follow each k point in alpha, beta order. The Gaussian curve has width
0.025 Ha. Its integral through the valence edge can exclude occupied
tails. Compare the electron count using weighted occupations and check
the finite window separately. CP2K prints a normalized histogram.
See the [spectral checks](../roadmap/dft.md) for coverage and limits.

### Sodium with a compact local pseudopotential

For Na GTH-PBE-q9 the local radius is only 0.18 bohr. At 150 Ry the
density grid resolves the short-range potential poorly. Call
`set_local_pp_on_grid(False)` to integrate this term analytically. With periodic k-points the analytic option uses
the same screened Gaussian products for the SCF density and frozen bands.
Keep a single density grid for band paths. DOS uses the weighted SCF mesh.

With `set_smearing("fermi_dirac", width_ry=0.02)` the restricted diagonalization starts with fractional
occupations at one chemical potential across the mesh. This keeps a
degenerate shell equally occupied even in the first density. The first
energy includes the electronic entropy. Check convergence before using it.

### Spectra from a Python Frame

Choose a dispersion correction before calling `build(frame)`. D2, D3
(zero or Becke–Johnson damping), D4, XDM, and free-atom TS and MBD
depend only on geometry. At fixed positions and cell their derivative
with respect to either spin density matrix is zero. The SCF total
`path.energy_ha` includes `method.last_result.e_disp` once. The levels,
band edges and gap stay unchanged. This also holds with the D3 or D4
three-body term and with a periodic MBD mesh.

For band paths use one grid and a periodic orthorhombic cell.
With [DFT+U](methods/gpw-dft-plus-u.md#frozen-bands-with-dftu), the
Hubbard occupations stay fixed along the path.
Leave `hirshfeld=False` for TS and MBD. Hirshfeld volumes require the
converged density, and nonlocal correlation contributes a potential.
The frozen path rejects both. To remove a correction call
`method.set_dispersion(None)` and rebuild the method.

For example, compute four bands of periodic hydrogen with D3-BJ.
The D3 tables cover H, O, Na, Cl, Ar and Zn.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(6.0)  # Å
atoms = molpy.Block()
atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
atoms.insert("mass", np.full(2, 1.008))
for axis, values in zip("xyz", ([2.8, 3.5], [2.7, 3.0], [2.3, 2.6]), strict=True):
    atoms.insert(axis, np.array(values))
frame["atoms"] = atoms

h = atv.gpw.Kind(1, "DZV-GTH-PADE", "GTH-PBE-q1")
method = atv.gpw.GpwDft([h], 320, "PBE")
method.set_grid(1)
method.set_local_pp_on_grid(False)
method.set_dispersion(atv.gpw.D3(becke_johnson=True))
method.build(frame)
bands = atv.gpw.Bands()
bands.set_path([(0, 0, 0), (0.25, 0, 0), (0.5, 0, 0)])
bands.set_n_bands(4)
path = bands.compute(method, frame)
assert path.scf_converged
print(path.energy_ha, method.last_result.e_disp, path.gap_ha)  # Hartree
```

### Bands and DOS on a silicon cell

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
scaled = np.array([[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0.25], [0, 0.5, 0.75]])
for name, column in zip("xyz", (scaled * cell).T):
    atoms.insert(name, column.copy())
frame["atoms"] = atoms

si = gpw.Kind(14, "DZVP-MOLOPT-GTH", "GTH-PBE-q4")
method = gpw.GpwDft([si], 150, "PBE")
method.set_k_points(gpw.MonkhorstPack((2, 2, 2)))
method.set_eps_default(1e-7)
method.build(frame)
bands = gpw.Bands()
bands.set_diamond_path(4)
path = bands.compute(method, frame)
mesh = method.last_result
dos = gpw.Dos()
dos.set_k_points(None)  # the mesh of the method
dos.set_energy_axis(400)
curve = dos.compute(method, frame)
assert path.scf_converged and curve.scf_converged
mesh = method.last_result
electrons = sum(2 * w * n for w, n in zip(mesh.k_weights, mesh.fixed_rks_columns, strict=True))
print(path.gap_ha, electrons, curve.n_elec_to_vbm)
```

To inspect a full Γ-centered mesh, reuse the silicon cell above.

```python
centered = gpw.GpwDft([si], 100, "PBE")
centered.set_k_points(gpw.MonkhorstPack((1, 1, 2), gamma_centered=True, time_reversal=False))
centered.build(frame)
result = centered.calc_energy(frame)
assert result.converged
print(result.k_frac, result.k_weights)  # z = 0 and 0.5, weights [0.5, 0.5]
```

By default, `gamma_centered=False` gives the ordinary Monkhorst–Pack
mesh and `time_reversal=True` combines inversion pairs. On this mesh,
the ordinary points at z = ±0.25 reduce to z = −0.25 with weight 1.
Centering shifts even axes by half a mesh spacing. Both centered points
here are their own inverses modulo a reciprocal lattice vector, so folding
leaves their weights unchanged. A `gpw.KPointList` keeps every point.

For a custom path, call `bands.set_path([(0, 0, 0), (.5, 0, .5)])` before
`compute`. A nonfinite coordinate raises `ValueError`
and identifies the point by its zero-based index.

For an explicit mesh, pass
`gpw.KPointList([(0, 0, 0), (.25, .25, .25)], weights=[1, 3])` to `set_k_points`. The path stays separate from
that quadrature. With fixed occupations the mesh's `f_k` is empty.
For a restricted fixed-fill mesh, `fixed_rks_columns` counts doubly occupied
orbitals at each point. It is empty for Γ-only, unrestricted or smeared
calculations. The Gaussian integral `n_elec_to_vbm` includes only half of
each peak centered at the VBM and can differ from the electron count.
Call `set_smearing("fermi_dirac", width_ry)` for Fermi–Dirac occupations.
For collinear spin call `set_spin` (both counts positive for bands).
Read alpha or restricted levels from `eps_k` and beta from `eps_k_beta`.
The corresponding path arrays are `eigenvalues_ha` and
`eigenvalues_beta_ha`. Use a periodic orthorhombic cell and a single grid.
DOS needs a multi-point mesh or an explicit point list. Tighten
both thresholds of `set_convergence` when comparing
frozen levels to SCF eigenvalues.

With fixed occupations, requesting only occupied bands still gives the
highest occupied energy across both spins. If no empty state is available,
bands and DOS set `e_cbm_ha` equal to `e_vbm_ha` and report zero gap.
The path marks both missing conduction indices with −1. A zero gap in
this case says nothing about metallicity.

`gpw.integrate_dos_to` accepts finite samples on any strictly increasing
energy grid. It integrates each linear segment through the cutoff.
For example, `gpw.integrate_dos_to([0, 1, 3], [0, 2, 6], 3)` returns 9.

### Which shells contribute to a band?

Use the silicon Frame and kind above. An explicit one-point list keeps
the Bloch coefficients at Γ. For a full mesh, pass a `MonkhorstPack` or
a weighted `KPointList` to the method instead.

```python
import atomiverse as atv

method = atv.gpw.GpwDft([si], 150, "PBE")
method.set_k_points(atv.gpw.KPointList([(0, 0, 0)], weights=[1]))
method.build(frame)
dos = atv.gpw.Dos()
dos.set_k_points(None)
dos.set_shell_projection(True)
dos.set_n_bands(12)
result = dos.compute(method, frame)
p = result.shell_channels.index([14, 1])
print(result.eigenvalues_ha[0][0][0], result.shell_weights[0][0][0][p])
print(result.energy_ha[0], result.shell_dos[0][p][0])
```

The first line gives the lowest energy in Ha and its silicon p weight.
The second gives the first bin energy in Ha and its silicon p density in
states per Ha per cell. Projection is off by default and requires a
converged SCF. The result owns its data after you reuse the method.

Each channel combines all atoms of one atomic number, all radial
contractions and all harmonics of one angular momentum (0 for s, 1 for
p, 2 for d). The symmetric Löwdin projection uses individually normalized
isolated atomic orbitals. With the overlap and coefficients in this
basis, the weight is the sum of \(|(S_k^{1/2}C_k)_{\mu b}|^2\) over the
channel. Weights sum to one per band. For degenerate levels compare
the channel sum over the whole block, since the orbitals can rotate
within it. Keep the entire block when setting a band cap.

Index `shell_weights` by spin, k point, band and channel. These numbers
exclude occupations, spin factors and k weights. The lengths of
`eigenvalues_ha[spin][k]` give the retained counts after the cap at each
point. `None` keeps all independent bands and `result.n_bands` gives the
largest count. The Gaussian curves in `shell_dos[spin][channel]` use
`result.k_weights` and the same grid and width as `result.dos`.
Restricted curves include both spins in row 0. With `set_spin`, rows
0 and 1 give alpha and beta separately. Summing over channels and spin
reproduces the total DOS.

## Localize the occupied bands

A maximally localized Wannier function describes one occupied orbital in
real space. For a periodic insulator, `PeriodicWannier.compute` sets the
mesh on the built method, runs one SCF calculation and minimizes the
Marzari–Vanderbilt spread on that same mesh. The method keeps the mesh.
Here a single occupied band describes the H₂ bond.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(6.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
atoms.insert("x", np.array([2.8, 3.5]))
atoms.insert("y", np.array([2.7, 3.0]))
atoms.insert("z", np.array([2.3, 2.6]))
frame["atoms"] = atoms

h = atv.gpw.Kind(1, "DZV-GTH-PADE", "GTH-PBE-q1")
method = atv.gpw.GpwDft([h], 400, "PBE")
method.set_grid(1, 40)
method.set_eps_default(1e-12)
method.set_local_pp_on_grid(False)
method.set_convergence(1e-10, 1e-10)
method.set_max_iter(200)
method.build(frame)

w = atv.gpw.PeriodicWannier()
w.set_k_points(atv.gpw.MonkhorstPack((2, 2, 2), gamma_centered=False, time_reversal=False))
w.set_projection(1.0, centers=[[3.15, 2.85, 2.45]])
w.set_convergence(1e-9)
w.set_max_iter(1000)
result = w.compute(method, frame)
assert result.scf_converged and result.converged
print(np.mod(result.centers, 6.0), result.spreads, result.total_spread)
```

Centers are Cartesian coordinates in Å modulo cell translations. The
spread in Å² includes the variation of the overlap phases across the mesh.
The restricted sum counts each spatial orbital once. With `method.set_spin`
before `build`, the two spin channels are localized independently. The result
lists alpha then beta centers, labeled 0 and 1 in `spin`. For a restricted
calculation `spin` is empty. The result owns its data, including the SCF
energy in `energy_ha` and the spread of the unrotated bands in
`total_spread_initial`.

Use a periodic orthorhombic cell without smearing and at least two points
on every axis of the full mesh. The example uses one grid. Multigrid SCF
works too. SCF must converge. Each channel needs an empty
band at every point, and the indirect gap across all channels must exceed
both SCF thresholds in Hartree. Entangled bands cannot be disentangled here.

Give one trial center per occupied band with the Gaussian exponent in Å⁻².
The same list serves both spins. For unequal counts use `w.set_projection(None)`
to start from the bands. The default trials are the eight bond midpoints of
the four-site diamond cell described by `diamond_bct_bond_midpoints`.
Try different starts to check for local minima. The localization threshold
bounds the largest gradient element in Å². Check `result.converged` after
a finite iteration budget. With `w.set_max_iter(0)`, a true flag indicates
successful evaluation of the starting gauge only.

## Frozen GAPW one-center electrostatics

Use `atv.gpw.GpwDft` with `density_treatment="GAPW"` to evaluate the local Hartree correction
when you already have projected hard and soft density matrices for a real
Γ-point state. It does not build projectors, solve for orbitals, or evaluate
forces. Keep this correction separate from a smooth GTH calculation. The
smooth-grid Hartree and compensation coupling, exchange–correlation, and
other core terms would have to use the same GAPW density decomposition.

The following example represents one electron with density
$e^{-r^2}/\pi^{3/2}$ in the hard expansion. The compensating Gaussian has
exponent 4 and the core charge is zero. Subtracting the two Gaussian self
energies gives $-1/\sqrt{2\pi}$ Ha.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(10)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1], dtype=np.uint32))
atoms.insert("tag", np.array([7], dtype=np.int32))
for axis in "xyz":
    atoms.insert(axis, np.array([5.0]))
frame["atoms"] = atoms

density = molpy.Block()
for key, value in (("tag", 7), ("i", 0), ("j", 0)):
    density.insert(key, np.array([value], dtype=np.int32))
density.insert("hard", np.array([4 / np.sqrt(np.pi)]))
density.insert("soft", np.array([0.0]))
frame["gapw"] = density

kind = atv.gpw.GapwKind(
    atomic_number=1,
    shells=[(0, 0.5)],
    core_charge=0.0,
    core_exponent=1.0,
    compensation_exponent=4.0,
    compensation_lmax=0,
)
method = atv.gpw.GpwDft([], 600, "PBE", density_treatment="GAPW")
method.set_gapw_augmentation([kind], radial_points=160)
method.build(frame)
result = method.calc_energy(frame)
assert abs(result.energy_ha + 1 / np.sqrt(2 * np.pi)) < 1e-10
print(result.gapw_centers[0].monopole, frame.meta["energy"])
```

The default `density_treatment="GPW"` expects smooth GTH kinds and refuses
a `gapw` block. For frozen GAPW the GTH list may be empty. The grid cutoff
and functional are constructor settings for the smooth calculation and
do not enter this integral. Supply the one-center basis before `build`,
and build again after changing it or the atom species. Each call reads
the current projection. The result reports only the local sum in
`energy_ha`, with `iterations == 0` and `converged == False`. There is no
SCF reference for orbital properties, forces or stress. This correction
alone cannot give an all-electron GAPW total energy.

For a standalone evaluation, `atv.gpw.GapwAugmentation([kind])` takes the
same Frame directly through `calc_energy(frame)` and returns the correction
as a scalar in Ha. Its `centers` correspond to `result.gapw_centers`.

Supply one `GapwKind` per atomic number. List primitive shells in order
as $(l,a)$ with $0\le l\le3$ and positive $a$ in bohr$^{-2}$, up to
128 functions per kind. A function is $r^l e^{-ar^2}Y_{lm}$ without a
radial normalization factor. The real harmonics have unit angular norm
and order $0,+1,-1,+2,-2,\ldots$ (cosine then sine, with positive
$x$ and $y$ for the two transverse p functions). The compensation cutoff
is the effective maximum $L$ for this kind, from zero through $2l_{\max}$.
Both profile exponents are positive in bohr$^{-2}$. Give the core charge
as a nonnegative magnitude in electrons.

For each atom, store the complete lower triangle once, including zeros.
Each row of `gapw` gives an atom tag and zero-based function indices
$i\ge j$ (int32), and two float64 coefficients `hard` and `soft`
in atomic units. Sum spins first and keep off-diagonals undoubled.
The method matches tags regardless of row order. The `gapw_centers` snapshot
follows atom order and retains the last successful result if unit conversion
fails. For reduced LJ units, supply the reference mass, length and energy
with their identity. Each entry gives the positive-electron populations
`hard` and `soft`, the analytic electronic difference `monopole`
in electrons, and the four energy terms in Ha. Python publishes the
correction in Frame units only if `energy` is absent, preserving any
earlier total. Always use the return value in Ha for repeated calls.

### Frozen one-center PBE exchange and correlation

For a restricted, spin-summed projection, select `GapwTerm.pbe_xc` on either
evaluator. Continue the example above with the same Frame and kind.

```python
xc = atv.gpw.GapwAugmentation([kind], radial_points=160, term=atv.gpw.GapwTerm.pbe_xc)
delta = xc.calc_energy(frame)
center = xc.xc_centers[0]
assert delta == center.e_h - center.e_s
assert center.e_s == 0 and center.v_s == [0.0]
print(delta, center.v_h[0])
```

To switch the same `GpwDft` instance from Hartree to PBE XC, set the term
explicitly and rebuild. The constructor's `"PBE"` alone leaves the frozen
term at its Hartree default. Read the XC correction from `energy_ha` because
the Frame still holds the earlier Hartree energy.

```python
method.set_gapw_augmentation([kind], radial_points=160, term=atv.gpw.GapwTerm.pbe_xc)
method.build(frame)
result = method.calc_energy(frame)
assert result.energy_ha == delta and not result.gapw_centers
print(result.energy_ha, result.xc_centers[0].v_h[0])
```

For each center and branch $t=h,s$, form $\rho_t=\phi^T D_t\phi$ and
$\mathbf g_t=\nabla\rho_t$. With the PBE energy per volume $f$, the
correction and its variation are

$$
\Delta E = \sum_A(E_h-E_s),\qquad E_t=\sum_q w_q f(\rho_t,\mathbf g_t),
\qquad \delta\Delta E=\sum_A(V_h:\delta D_h - V_s:\delta D_s).
$$

Both branch matrices use the same sign convention,
$V_{t,ij}=\sum_q w_q[f_\rho\phi_i\phi_j+
\mathbf f_g\cdot\nabla(\phi_i\phi_j)]$. Each `xc_centers` entry gives
`e_h`, `e_s` in Ha and `v_h`, `v_s` in atomic units. Read the symmetric
matrix at row $i$, column $j\le i$ from offset $i(i+1)/2+j$. Double
off-diagonal contributions when contracting a triangle. A density–potential
trace generally differs from the XC energy. The snapshots follow atom
order and survive a rejected projection. Hartree uses `result.gapw_centers`
on `GpwDft` and `centers` on the standalone evaluator.

Both branches use the same GC_SIMPLE radii $r=(1+u)/(1-u)$ with
$u=\cos\theta$, $\theta=j\pi/(R+1)$, $j=1,\ldots,R$. Multiply
$2\pi r^2\sin\theta/[(R+1)(1-u)^2]$ by $4\pi$ and the normalized
302-point Lebedev weights. The density cutoff is $10^{-10}$ in atomic
units. At or below it the integrand and derivatives vanish. The gradient
derivative vanishes for $|\mathbf g|\le10^{-10}$. This convention uses
the rounded PW92 coefficient $0.031091$, $\beta=0.066725$,
$\mu=\beta\pi^2/3$ and $\kappa=0.804$.

The product expansion retains every degree through $2l_{\max}$. The
angular gradient combines the radial derivative along the unit vector
with the surface gradient divided by $r$. Applying the transposed
angular and radial transforms to the weighted derivatives gives both
matrices without a grid traversal per primitive pair. With $M$ harmonics,
$K$ distinct radial products and $A$ angular nodes, each transform costs
$O(RM(K+A))$ plus the sparse Gaunt contractions. Only electronic
densities enter. No nuclear, compensation or nonlinear core density is
added. This local correction excludes smooth-grid XC and orbital
optimization.

### Local energy and compensation

Following Lippert, Hutter and Parrinello, *Theor. Chem. Acc.* **103**,
124–140 (1999), expand each product in real harmonics using Gaunt
integrals. For a radial coefficient $f(r)=r^n e^{-a r^2}$ the moment is

$$
M_L[f]=\frac{4\pi}{2L+1}
\frac{\Gamma((n+L+3)/2)}{2a^{(n+L+3)/2}}.
$$

For every compensated channel take the moment of $h-s$, subtract
$\sqrt{4\pi}Z_{\rm eff}$ in channel 00, and multiply by
$r^L e^{-\alpha_0 r^2}/M_L[r^L e^{-\alpha_0 r^2}]$ to form $c$.
With negative Gaussian core $z$, let $H=h+z$ and $S=s+c$. Then

$$
E_{\rm 1c}=\tfrac12\sum_{A,L,m}\int_0^\infty
(H V_L[H]-S V_L[S])r^2\,dr
= e_h+e_z-e_s-e_0
$$

where the last expression sums the per-center terms. Equal electronic
matrices leave a core contribution when the two widths differ.
The potential splits at $r$ into the inner and outer charge integrals
with kernel $4\pi r_<^L/[(2L+1)r_>^{L+1}]$. The inner integral uses
the Boys function and the outer integral terminates because $n-L$ is
even. For each $L$, tabulate the bilinear form on the Gauss–Chebyshev
grid $r=(1+\cos t)/(1-\cos t)$ with $t=i\pi/(R+1)$, $1\le i\le R$.
For $p$ distinct radial products this costs $O(Rp^2)$ once per species
and $O(p^2)$ per atom and magnetic component. Only the isotropic channel
contributes to the integrated populations. The angular normalization
uses the 302-point Lebedev rule. Increase `radial_points` (2 to 4096)
to check convergence for very tight or diffuse shells.

## Questions for reflection

Why are basis size and density cutoff independent convergence variables? What can a rigid-translation test expose that a single energy comparison cannot?

## Self-consistent all-electron GAPW

Use `atv.gpw.GapwRks` for a neutral, closed-shell PBE energy in a periodic
orthorhombic cell at Γ. Every atom uses the DZVP-ALL orbital basis and a
Gaussian nuclear charge with an analytic short-range correction. The
available elements are H, C and O. The method requires an even electron
count and linearly independent orbitals. It supplies energy and occupied
levels only. It has no forces, stress, spin polarization or k-point sampling.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(10.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
xyz = np.array([[5.05, 5.02, 5.11], [5.03, 5.80, 4.53], [4.94, 4.28, 4.49]])
for key, column in zip("xyz", xyz.T):
    atoms.insert(key, column.copy())
frame["atoms"] = atoms

method = atv.gpw.GapwRks(cutoff_ry=600, tol=1e-10, max_iter=100)
method.build(frame)
result = method.calc_energy(frame)
print(result.energy_ha, result.trace_ps, result.electrons_grid)
print(np.diff(result.occupied_ha))
```

Coordinates and cell lengths here are in Å. The Frame receives eV in this
unit style. The returned snapshot gives Hartree for the energy and the
doubly occupied levels. Compare level differences across calculations
because a constant potential shifts every level equally. Check the
integral of the reconstructed density alongside the overlap trace.
Increase the density cutoff to check grid convergence. Rebuild after
changing the species or their order. Each solve refreshes the geometry.
A failed SCF raises an exception before publishing an energy.

The four grids use a relative cutoff of 60 Ry. At each center the
orbital expansion uses dual Gaussian projectors for neighboring orbitals
and the original contraction coefficients on site. Local quadrature uses
160 radial points and 302 angular directions. With $P=2 C_o C_o^T$ the
projected densities are $B_x P B_x^T$ for the hard and soft maps $B_x$.
The reconstructed density is the smooth grid density plus the sum of
the hard minus soft local densities. Compensation through quadrupoles
enters only the electrostatic terms. Differentiating the moments adds
the difference of the smooth and local electrostatic potentials against
each compensation profile. The transpose projections then return the
local operators to the orbital basis. DIIS uses the commutator in the
orthogonal basis. Energy change, commutator and density change must
all fall below `tol` in atomic units.

Finite projector support introduces a small monopole error when neighboring
orbital tails overlap. The smooth density $r$ is normalized before both
Poisson and PBE to conserve the analytic charge. With $Q$ the sum of the
local electronic monopoles, the scale is
$a=(\mathrm{Tr}(PS)-Q)/\int r$. The derivative uses
$a(v-\bar v)$ on the smooth grid and adds
$\bar v[\mathrm{Tr}(S\,dP)-dQ]$, where $\bar v=\int rv/\int r$.
Thus `electrons_grid` integrates the normalized grid plus the numerical
radial populations. It checks quadrature accuracy after normalization.
