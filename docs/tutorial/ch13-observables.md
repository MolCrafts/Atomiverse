# Trajectory Analysis

Status tables: [Observables roadmap](../roadmap/observables.md).

A trajectory is a record of motion, not yet a measured property. Structural
and transport questions require different definitions, data fields, and
sampling intervals. Choosing the observable before the output cadence
avoids an otherwise well-executed simulation that cannot answer its question.

**Learning goals.** Define structural and diffusion observables, preserve
the necessary trajectory data, and estimate uncertainty from correlated samples.

**Before you begin.** [Molecular Dynamics](ch10-classical-md.md) and
[Statistical Ensembles](ch11-ensembles.md).

## Structure and displacement

For a homogeneous isotropic fluid, the radial distribution function $g(r)$
compares a neighbor-shell population with an ideal uniform reference.
A shell has volume approximately $4\pi r^2\Delta r$; this explains why
raw distance histograms need radial normalization. Species counts and
self exclusion matter. Confined or inhomogeneous systems require a
normalization consistent with their geometry.

The mean-squared displacement averages particles and time origins:

$$\mathrm{MSD}(t)=\frac1N\sum_A\left\langle
|\mathbf R_A(t_0+t)-\mathbf R_A(t_0)|^2\right\rangle_{t_0}.$$

For ordinary isotropic diffusion in $d$ dimensions,
$D=\lim_{t\to\infty}\mathrm{MSD}(t)/(2dt)$. Short-time ballistic motion
is proportional to $t^2$ and should not be fitted as diffusion. Use
unwrapped positions, consistent particle identities, and an explicit
convention for collective drift and changing cells.

The Green–Kubo route integrates the velocity autocorrelation:
$D=d^{-1}\int_0^\infty\langle\mathbf v(0)\cdot\mathbf v(t)\rangle\,dt$.
It needs velocities sampled frequently enough to resolve decorrelation.
Noisy late-time tails require an uncertainty and integration-window analysis.

## Correlation limits precision

Adjacent trajectory frames are not independent samples. A block analysis
uses blocks longer than the relevant correlation time. More frequent
output may add little independent information. Longer sampling reduces
statistical error, not finite-size effects or bias in the force model.

## Configurational temperature in equilibrium

A periodic canonical fluid offers a temperature check independent of velocity.
Write $N=\sum_i|\mathbf F_i|^2$ for the squared **net** interaction forces
and $D=\sum_i\nabla_i^2 U$ for the trace of the potential Hessian. Each
unordered radial pair contributes $2(\phi''+2\phi'/r)$ to $D$.
For continuous forces the integral of
$\nabla\cdot(e^{-U/(k_B T)}\nabla U)$ vanishes by periodicity. Hence
$\langle N\rangle=k_B T\langle D\rangle$.

The example uses a shifted Born potential
$\phi=A e^{(R-r)/\rho}-1/r^6+B/r^8-\phi_\mathrm{raw}(R)$ inside $R$,
zero outside. The choices $\rho=R/6$, $A=2/(3R^6)$ and $B=R^2/4$
make both radial derivatives vanish at $R$. Shifting the energy alone
can leave a force jump and an extra surface term in the trace.
Every interaction must supply curvature. Use a neighbor list covering $R$.

```python
import atomiverse as atv
import molpy
import numpy as np

xyz = (np.indices((6, 6, 6)).reshape(3, -1) + 0.5) / np.cbrt(0.8)
atoms = molpy.Block()
for axis, values in zip("xyz", xyz):
    atoms.insert(axis, values.copy())
atoms.insert("tag", np.arange(1, 217, dtype=np.int32))
atoms.insert("type_id", np.ones(216, dtype=np.uint32))
atoms.insert("mass", np.ones(216))
frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(6 / np.cbrt(0.8))
frame["atoms"] = atoms

r = 2.5
md = atv.md.MD(units="lj")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
md.set_neighbor(atv.neighbor.NeighborList(r, 0.3))
md.set_evaluator(
    atv.potentials.pair.Born([1], [1], [2 / (3 * r**6)], [r / 6], [r], [1.0], [r**2 / 4], r, energy_shift=True)
)
md.set_observer(atv.md.InitVelocity(1.0, 42))
md.set_thermostat(atv.md.thermostat.CSVR(1.0, 0.1, 0.002, 101))
obs = atv.md.ConfigurationalTemperature(every=10)
md.set_observer(obs)
md.run(frame, 4001)
md.run(frame, 2000)
print(obs.samples, obs.temperature, obs.mean_temperature)
```

With velocity Verlet and `every=10`, the first sample is at completed step 1.
The cadence continues across calls on an unedited frame. Each call starts
fresh sums. After 4001 equilibration steps the next call samples steps
4011 through 6001 in strides of ten. In reduced units $k_B=1$.

- `temperature` is the last $T_{C1}=N/(k_B D)$. Its average can have a
  finite-size bias because $N$ and $D$ fluctuate together.
- `mean_temperature` is $T_{\rm CONF}=\sum N/(k_B\sum D)$
  (Petravic and Delhommelle, JCP **118**, 7477, 2003, Eqs. 5 and 7).
  To combine calls, weight `mean_force_sq` and `mean_laplacian` by
  `samples` separately before dividing. A zero denominator gives no estimate.

For a zero-momentum system of $n$ unconstrained particles, compare with
$2\langle K\rangle/[(3n-3)k_B]$. Use paired samples from independent runs
and [check the uncertainty](ch11-ensembles.md#from-a-trajectory-to-an-estimate).
A single short run illustrates the measurement only.

### Cutoff Lennard-Jones fluids

For a 12-6 fluid, replace the Born evaluator above with
`md.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, r))` in reduced units.
The same interaction can supply the Laplacian for
`GearPC` with `ConfigurationalThermostat`. See the
[observable roadmap](../roadmap/observables.md) for backend coverage.
Use the ordinary potential without an added $r^{-4}$ attraction.
The observer uses each pair's own cutoff and special-bond weight.
The energy shift and the homogeneous tail have no position derivatives.

For the energy-shifted potential, the force jumps at the cutoff $R$.
The observer takes ordinary derivatives for $r<R$. The full trace also
contains a surface term whose mean per particle is
$-4\pi\rho R^2 g(R)\phi'(R)$ at number density $\rho$.
The [equilibrium check](../../regressions/test_ensemble.py) uses
$R=2.5\sigma$, $\rho=0.8/\sigma^3$ and $k_B T=\varepsilon$.
It estimates $g(R)$ in a shell of width $0.1\sigma$ and checks that
the mean plus five standard errors stays below 2. Assuming $g(R)\leq 2$
at the cutoff, the missing term divided by the mean measured trace per
particle gives a relative bias budget below 1%.

Each of 16 independent replicas contributes 80 paired samples after
equilibration. Delete one whole replica at a time to estimate the
standard error of $T_{\rm CONF}-T_{\rm kin}$, preserving correlations.
The check allows five such errors plus the cutoff budget and requires
a standard error below $0.01\varepsilon/k_B$.

## Defining an observable

Let a trajectory be the sequence of frames $\{r_i(t), v_i(t)\}$ for atoms $i$ at
sampled times $t = 0, \Delta t, 2\Delta t, \dots$. The observables in this
chapter are all averages over that sequence:

- **Energy conservation** is the simplest: in the microcanonical (NVE) ensemble
  the total energy $E = U + K$ should be constant, so its drift is a direct
  measure of integrator quality — an observable you get for free from
  typed `frame.meta` entries.
- **The radial distribution function** $g(r)$ is a *structural* average — the
  probability of finding a pair of atoms at separation $r$, normalised by the
  ideal-gas expectation. Its first peak is the nearest-neighbour shell.
- **The mean-squared displacement** $\text{MSD}(t) = \langle |r_i(t) -
  r_i(0)|^2 \rangle_i$ is a *transport* average. In the diffusive regime it is
  linear, and the **Einstein relation** reads off the self-diffusion
  coefficient $D$ from its slope,
  $$ \text{MSD}(t) \xrightarrow{t \to \infty} 2 d\, D\, t, $$
  where $d$ is the number of spatial dimensions.
- **The velocity autocorrelation function** $\text{VACF}(t) = \langle v_i(t)
  \cdot v_i(0) \rangle_i$ is the *dynamical* companion of the MSD. Its time
  integral gives the **Green-Kubo** diffusion coefficient (a second, independent
  route to the same $D$), and its Fourier transform is the vibrational density
  of states.

Two of these — g(r) computed from stored pair distances, and VACF/MSD from
stored coordinate or velocity histories — are trajectory functionals that could
be computed *during* the run or *after* it. Atomiverse computes them during the
run, incrementally, so a million-step trajectory never has to live in memory or
on disk all at once.

## Analysis across workflows

The through-line of this book is that you change *method* by swapping the
force-providing evaluator and change *hardware* by swapping the backend
namespace, while the loop, identity columns, and exact typed-meta keys stay fixed.
Observables are where that pattern pays off a second time.

An observer never asks *how* the trajectory was produced. It subscribes to the
driver's capture buffer, receives `positions` and/or `velocities`, and
computes. So the exact same `ATV::MSD` measures self-diffusion whether the
forces came from `PairLJCut` (classical MD), an `RKS` method (AIMD,
[Comparing Models](ch15-cross-method.md)), or a plane-wave evaluator. The
capture buffer is the universal seam between *producing* state and
*analysing* it, exactly as the `Force` capability is the universal seam
between the loop and the physics.

Because the analysis itself lives in molpy, adding an observable means
bridging one more `compute`/`fit` kernel and wrapping it in a small
observer, not writing new numerics in C++.

## Practice plan

For equilibrated liquid argon, measure energy, RDF, MSD, and VACF. Confirm
which fields the observer captures: positions alone do not permit VACF.
Verify that unwrapping information, cell data, times, and identities survive
the output path; a plain coordinate file may be insufficient.

Compare Einstein and Green–Kubo diffusion estimates with uncertainty,
vary fitting windows and output stride, and inspect cell-size effects.
Check normalization and drift before interpreting disagreement as new physics.

> **The engine measures; molpy analyzes.** The C++ side captures state as the
> loop runs and hands it to [molpy](https://github.com/MolCrafts/molpy) — the
> infrastructure library — which owns every piece of analysis math
> (`compute::Msd`, `compute::Vacf`, `compute::Rdf`, `compute::LinearFit`).
> No correlation function, histogram normalization, or curve fit is
> reimplemented in C++.

## Capturing analysis data

A derived quantity is a **Component** of the kind `Observer` — the Atomiverse spelling of a LAMMPS `compute`. But an observer has a problem
the integrator does not: analysis (an FFT, a histogram sweep, a curve fit) is
often more expensive than a single MD step, and running it inline would throttle
the hot loop.

The solution is the driver's **shared, lossless capture buffer**. An observer
derives from `cpu::md::AsyncObserver` and declares, through
`CaptureColumns`, exactly which fields it needs:

```cpp
class FrameCounter : public cpu::md::AsyncObserver {
  public:
    std::string name() const override { return "frame_counter"; }
    ATV::CaptureColumns capture_columns() const override {
        ATV::CaptureColumns c;
        c.positions = true;      // RDF, MSD; VACF asks for c.velocities
        return c;
    }
    void on_snapshot(const cpu::FrameSnapshot&) override { ++n_; }
    int frames() const { return n_; }

  private:
    int n_ = 0;
};
```

At its configured `frequency()` (the initial state, then every N-th completed
step), the driver copies the union of the fields its consumers need into a
slot of one buffer shared by every asynchronous consumer of the driver — once
per step, however many of them are due — and returns to integrating. Each
observer's own worker thread calls its `on_snapshot(const
cpu::FrameSnapshot&)` with that immutable copy, in step order. Nothing is
skipped: if the analysis falls behind and the buffer's byte budget
(`set_capture_buffer_bytes`, default 256 MiB) is full, the integrator waits
for it, and `capture_stats()` reports how long. When the driver ends the
trajectory it calls `finalize()`, where the observer produces its result.
Consecutive `run` calls extend one trajectory, so the result appears only after
`sim.shutdown()` or when the driver is destroyed, not when `run` returns.

The CUDA driver has the same mechanism (`cuda::CaptureBuffer`, with the
step frozen on the device into pinned memory), so recorders and observers
behave identically on both backends.

Inside `on_snapshot`/`finalize`, the observer does **no analysis math** and holds
**no record type**. It packs each snapshot's raw numbers (positions for MSD/RDF,
velocities for VACF) into a reusable scratch and *streams* the frame into a
molpy accumulator (`cpu::compute::RDF::accumulator()`, and the
`CorrelatorAccumulator` of `cpu::compute::MSD` / `cpu::compute::VACF`);
`finalize()` just reads the finished curve back. State stays
bounded — O(bins) for g(r), O(window · n_atoms) for the correlation rings —
never O(trajectory), so million-step runs stream at constant memory.

## Observers and results

Observers are *plural* — you can attach several — so they use `set_observer`,
which binds the component at the phase and order its own `default_bindings()`
declare. Two forms, and the distinction matters here more than anywhere else in
the book:

- `set_observer(Obs&&)` **takes ownership** of an rvalue. The observer lives
  inside the driver and you cannot read its curve afterwards.
- `set_observer_ref(Obs&)` **borrows** an observer you declared yourself. This
  is the form you want whenever you intend to call `rdf.gr()` / `msd.curve()`
  after `sim.shutdown()`. Declare the observer *before* the driver so the driver is
  destroyed first.

Passing an lvalue to `set_observer` is `= delete`d — there is no implicit
borrow. Build the MD system exactly as in [Statistical Ensembles](ch11-ensembles.md); the
only new lines construct an observer and call `set_observer_ref`.

### The cheapest observable: energy conservation

You do not need a component for this one. Every evaluator writes into the shared
typed Frame metadata, and the integrator writes the kinetic energy, so total energy
is already available each step:

```cpp
auto frame = make_fcc_argon(4, /*a=*/5.32);        // 256 Ar atoms, Å

cpu::md::MD sim;
sim.set_units("metal");                            // eV, Å, ps, K
sim.set_evaluator(cpu::PairLJCut{/*eps=*/0.0104, /*sigma=*/3.4, /*cutoff=*/6.8});
sim.set_neighbor(cpu::NeighborList<>{6.8, 0.3});
sim.set_integrator(cpu::md::VelocityVerlet{/*dt [ps]=*/0.004});   // NVE — no thermostat
sim.set_thermo(1000);   // print step, T, PE, KE, E_total every 1000 steps
sim.build();
sim.run(frame, 100'000);

const double E_total = frame.meta.get(kEnergy)
                     + frame.meta.get(kKinetic);                  // (eV)
```

In NVE, `E_total` should be constant to a small drift that scales with the
timestep. This is a **physical-approximation** result: you validate it as a
bounded energy drift over the run, and it is the standard first check that an
integrator and force field are wired correctly.

### Dumping the trajectory: the `cpu::XyzRecorder` component

When you want the frames themselves — for external analysis or visualisation —
register a **Recorder**. A Recorder is the Component kind whose only job is
writing outside the process. The trajectory Recorder is `cpu::XyzRecorder`, and you install it with
`set_record`:

```cpp
sim.set_record(cpu::XyzRecorder{"trajectory.xyz", /*freq=*/1000});
sim.build();
sim.run(frame, 1'000'000);   // one frame every 1000 steps
```

It binds itself to `md::Phase::end_of_step` (order +10, i.e. behind the
observers that publish per-step quantities), so you never name a phase unless
you want a different one — `on(phase).add(...)` still works if you do.

Three details decide what ends up in the file:

- **The cadence is a stride on completed steps.** A frame's step is the number of
  completed MD steps, counted across consecutive `run` calls on the same frame.
  The initial state is step 0, and a frame is written whenever the step is a
  multiple of `freq`. So a 10-step run at `freq=5` writes three frames: steps 0,
  5 and 10.
- **The first write truncates, later writes append.** One recorder therefore
  owns one trajectory file, and a freshly constructed recorder on the same path
  starts that file over instead of extending the previous run's.
- **Under MPI it is collective.** Every rank evaluates the same gate and joins
  the owner gather; only rank 0 writes, and what it writes is the complete,
  tag-ordered geometry rather than its own slice.

`set_record` takes an rvalue and *owns* the recorder. If you want to ask the
recorder afterwards how many frames it wrote, declare it first and borrow it —
the same ownership pair as the observers above:

```cpp
cpu::XyzRecorder traj{"trajectory.xyz", /*freq=*/1000};   // declared BEFORE sim
cpu::md::MD sim;
// … evaluator / neighbour list / integrator exactly as above …
sim.set_record_ref(traj);                // borrow: traj must outlive sim
sim.build();
sim.run(frame, 1'000'000);
const int n_frames = traj.n_frames_written();   // rank 0
```

The element symbol on each atom line comes from the atomic number in
`kAtom_atomic_number`: 18 is written as `Ar`. The force-field type is never used
as an element, and a frame without atomic numbers is refused.

Underneath the Recorder sits `cpu::XYZ`, a plain writer with `write(frame)` and
`append(frame)` and no Component base. Use it directly when the frames are not
coming from a driver loop at all — dumping one final geometry, say — and use
the Recorder inside a run.

Keep dumps sparse either way: the point of the observers below is that you
rarely need the full trajectory on disk — the observable is computed as the run
proceeds.

### Structure: the radial distribution function `ATV::RDF`

`ATV::RDF` streams each snapshot's positions + cell into the molpy
`RdfAccumulator` — pair binning (per-frame periodic cell list), ideal-gas
shell-volume normalisation and the bin centres all come from molpy; the
observer keeps only O(n_bins) state:

```cpp
// r_max (Å), n_bins, capture frequency [steps]
ATV::RDF rdf{/*r_max=*/6.0, /*n_bins=*/200, /*freq=*/100};
sim.set_observer_ref(rdf);   // borrow: rdf must outlive sim
sim.build();
sim.run(frame, 1'000'000);
sim.shutdown();              // ends the trajectory and finalizes the observers
// rdf.bin_centers() is r (Å), rdf.gr() is g(r); before shutdown() both raise an error
// cpu::rdf_write_curve("rdf.dat", rdf.bin_centers(), rdf.gr()) writes them
```

Choose `r_max` no larger than half the shortest box length (the minimum-image
convention), and enough bins that the first peak is well resolved. The output is
a **physical** result: for the FCC argon system the first g(r) peak sits at the
nearest-neighbour distance $a/\sqrt{2}$.

### Transport, Einstein route: `ATV::MSD` and self-diffusion

`ATV::MSD` streams positions (and the cell) into the molpy `Msd` accumulator —
every captured frame is a time origin, the windowed estimator — and, at
`finalize()`, reads the MSD(t) curve over lags `0..window`. The Einstein $D$ is
composed from it exactly as molpy documents: a molpy `LinearFit` of the curve
over the 20–80 % lag window, then $D = \text{slope}/(2d)$ with $d = 3$:

```cpp
// dt between captured frames = timestep * freq = 0.004 ps * 25 = 0.1 ps
ATV::MSD msd{/*dt=*/0.1, /*freq=*/25};
sim.set_observer_ref(msd);   // borrow: msd must outlive sim
sim.build();
sim.run(frame, 2'000'000);
sim.shutdown();

const std::vector<double>& curve = msd.curve();   // MSD(t) [Å²], lags 0..window
const double D = msd.diffusion();                 // Einstein D [Å²/ps]
```

The `dt` you pass **must** equal `timestep * freq` — it is the physical time
between captured frames, the abscissa of MSD(t). The optional third
constructor argument `window` (default 256, at least 1) is the largest lag of
the curve and of the fit; it also bounds the observer's memory to
O(`window` · n_atoms), so arbitrarily long runs stream at constant footprint.
The run must capture at least `window + 1` frames: molpy refuses a lag with no
time origin instead of clamping it, and `curve()` and `diffusion()` then raise
an error with the reason. Positions
must be continuous across the periodic boundary — the cell travels with every
frame, and a frame whose step from the previous one exceeds half the cell
height stops the run with an error.
Convert to laboratory units with $1\ \text{Å}^2/\text{ps} = 10^{-4}\ \text{cm}^2/\text{s}$.

### Transport, Green-Kubo route: `ATV::VACF`

`ATV::VACF` streams per-frame velocities into the molpy `Vacf` accumulator
(lagged-product sums over a `resolution`-deep ring buffer, each degree of
freedom mean-subtracted, unbiased $1/(T-t)$ origin average, averaged over
degrees of freedom — equal to the FFT batch autocorrelation to round-off) and
reads the curve at `finalize()`:

```cpp
// dt (ps), resolution (max lag in captured frames, >= 1), freq [steps]
ATV::VACF vacf{/*dt=*/0.1, /*resolution=*/256, /*freq=*/25};
sim.set_observer_ref(vacf);  // borrow: vacf must outlive sim
sim.build();
sim.run(frame, 2'000'000);
sim.shutdown();

const std::vector<double>& c = vacf.curve();   // VACF(t), c[0] == ⟨δv_d²⟩
```

`resolution` bounds both the max lag of the curve and the observer's memory
(O(`resolution` · n_atoms)); the run must capture at least `resolution + 1`
frames, or `curve()` raises an error.

The VACF requires a constant atom count over the captured window (single rank,
no domain migration). Its running time-integral is the Green-Kubo diffusion
coefficient — a second, independent estimate of the same $D$ obtained above from
the MSD — and its power spectrum is the vibrational density of states.

## Reference behavior

For the FCC argon system near its triple point (T ≈ 94 K, the LJ parameters
above), a well-formed run gives:

- **Energy conservation:** total energy constant to a small drift; a good NVE
  run with a 4 fs step keeps the relative drift well below a percent over
  10⁵ steps.
- **g(r):** zero below the repulsive wall, a sharp first peak at the
  nearest-neighbour distance $a/\sqrt 2$, a structured second shell, and
  $g(r) \to 1$ at large $r$.
- **MSD(t):** a short ballistic ($\propto t^2$) region at very small $t$
  crossing over to a linear diffusive region; `diffusion()` reads the slope of
  the linear part.
- **VACF(t):** starts at the per-degree-of-freedom $\langle \delta v_d^2 \rangle
  = k_B T / m$ (the curve is averaged over degrees of freedom, not summed over
  the $d$ Cartesian components), decays, and for a
  dense liquid dips negative (backscattering from the cage) before relaxing to
  zero.

Every one of these has its **validation class** (see [Systems and Units](ch01-foundations.md)): energy conservation and g(r) are
*physical* checks, the MSD analytic test is a *numerical* check, and the
Einstein-vs-Green-Kubo agreement is a *physical-consistency* check.

## Validation

molpy tests each `compute`/`fit` kernel itself. The unit tests of Atomiverse
check that the observers reproduce those results:

- **MSD** ([`test_msd.cpp`](https://github.com/MolCrafts/Atomiverse/blob/master/tests/cpu/observe/test_msd.cpp))
  — atoms that move by a fixed step per frame have a curve proportional to
  $t^2$. The curve and the Einstein slope match the closed form to 1e-9. A run
  that is too short gives an error instead of a curve.
- **VACF** ([`test_vacf.cpp`](https://github.com/MolCrafts/Atomiverse/blob/master/tests/cpu/observe/test_vacf.cpp))
  — velocities that change sign every frame give a curve computed by hand, matched
  to 1e-12.
- **RDF** ([`test_trajectory_metrics.cpp`](https://github.com/MolCrafts/Atomiverse/blob/master/tests/cpu/observe/test_trajectory_metrics.cpp))
  — one pair falls in one bin with the shell-volume normalization. The
  [CUDA observer](https://github.com/MolCrafts/Atomiverse/blob/master/tests/cuda/observe/test_rdf.cu)
  matches the CPU accumulator to 1e-6.

A physical consistency check for your own data: the Einstein $D$ from `ATV::MSD`
and the Green–Kubo $D$ from the `ATV::VACF` integral must agree within their
uncertainties on the same trajectory.

Recorded end-to-end comparisons for Lennard-Jones argon are in
[`md`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md) and
[`lj-lammps`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/compare/lj-lammps).

## Questions for reflection

Why can doubling the number of saved frames fail to halve uncertainty? Why is energy conservation not a check of the unwrapping used in MSD?
