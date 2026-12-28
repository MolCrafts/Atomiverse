# Geometry Optimization

Status tables: [Optimization roadmap](../roadmap/optimization.md).

A distorted molecule experiences forces, but finding a resting geometry is
not the same as simulating its motion. Optimization seeks a stationary point
of a chosen potential. It does not by itself establish a global minimum or
a finite-temperature average structure.

**Learning goals.** Interpret search directions and curvature, use several
stopping criteria, and distinguish a local minimum from a saddle point.

**Before you begin.** Gradients and Hessians in
[Mathematical Tools](mathematical-tools.md), and one force-capable model.

## Directions and local curvature

With $\mathbf g=\nabla U=-\mathbf F$, a direction $\mathbf p$ is locally
downhill if $\mathbf g^T\mathbf p<0$. Steepest descent uses $-\mathbf g$.
Newton's method solves $H\mathbf p=-\mathbf g$, using the Hessian $H$ to
account for curvature. An indefinite Hessian can produce an inappropriate
step; line searches and trust regions limit how much a local model is trusted.

Quasi-Newton methods infer curvature from displacement
$\mathbf s=\mathbf R_{k+1}-\mathbf R_k$ and gradient change
$\mathbf y=\mathbf g_{k+1}-\mathbf g_k$. The secant relation approximates
$B\mathbf s=\mathbf y$. BFGS positivity relies on suitable curvature
conditions, including $\mathbf s^T\mathbf y>0$; L-BFGS retains a limited
history instead of a full dense matrix. Noisy electronic forces undermine
both search directions and these curvature estimates.

## What stopping establishes

Inspect maximum and RMS forces, displacement, energy change, and stopping
reason. A tiny energy change may mean only that a line search has stalled.
A vanishing gradient establishes stationarity, not positive curvature.
Constraints restrict the space in which stationarity is required, so fixed
coordinates and constraint forces must be reported explicitly.

For an electronic evaluator, SCF accuracy must be sufficient for the outer
force criteria. An optimizer cannot compensate for inconsistent gradients
by accepting more steps.

## Tolerance convergence

The aspirin example above uses `max_dtol = 0.05 Å` — quite loose by
quantum-chemistry standards. The reason is that the L-BFGS line search
is opt-in, and a fixed-step optimizer near a minimum routinely takes
0.05 Å — 0.2 Å steps when the gradient is small but non-vanishing.
Setting `max_dtol = 0.001 Å` on a fixed-step run will keep the loop
running until `max_iter`, even when the energy and forces are clearly
at minimum.

Two clean cures, in order of effort:

1. **Match displacement tolerance to step size.** If your `alpha0` is
   $0.01\,\text{Å}^2/\text{eV}$ and the typical $|g|$ near minimum is
   $0.05\,\text{eV/Å}$, the predicted step is ~$5 \times 10^{-4}\,\text{Å}$,
   so `max_dtol = 1\text{e-}3` is appropriate. Loosen it only if you
   are far from this regime.
2. **Turn on the line search.** With Armijo backtracking the optimizer
   refuses to take steps that increase the energy, and the typical step
   length adapts to the local curvature. Tight displacement tolerances
   become physically meaningful.

The five-criterion rule means you should report all five thresholds
when you publish a geometry, not just the force tolerance.

## Failed searches

Geometry optimization with quantum forces fails for two qualitatively
different reasons. Distinguishing them quickly is what separates a
fifteen-minute fix from a two-day debug.

**The optimizer is the problem** when the energy is converging
monotonically and the forces are shrinking, but the loop hits
`max_iter`. Symptoms in `LBFGS::trace()`: `max_force` plateaus near
the threshold and oscillates; `step_norm` is large because the fixed
step keeps overshooting. Cure: turn on the line search, or tighten
`alpha0`.

**The SCF is the problem** when the energy jumps non-monotonically,
the forces blow up, or the atoms move by tens of Ångström in one step.
Symptoms: SCF's `converged()` is false; the
trajectory shows atoms passing through each other. Cure: this is not
an optimizer bug. Either the SCF tolerance is set too loose
(`config.tol > 1e-6` produces noisy gradients near minimum), the
initial guess is poor (try MINAO via `default_config`), or you are
running the wrong method for the chemistry (e.g. RHF on a singlet
biradical, or a small basis on an anion). The
[SCF tutorials](ch02-rhf.md) cover these cases.

## Find a first-order saddle

A small force alone cannot distinguish a minimum from a transition state.
`EigenvectorFollowing` climbs one curvature mode and minimizes along the
others. In this double well the saddle is at the origin, between the minima
at x = ±1 Å. At the starting point the x curvature is the largest, so select
ordinal 2 in ascending order. The search follows the mode by overlap as its
curvature changes sign.

```python
import molpy
import numpy as np
from atomiverse.path import EigenvectorFollowing

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
for key, value in zip("xyz", (0.8, 0.2, -0.1)):
    atoms.insert(key, np.array([value]))
frame["atoms"] = atoms


def double_well(image):
    a = image["atoms"]
    x, y, z = (a[key][0] for key in "xyz")
    image.meta["energy"] = float((x*x - 1)**2 + y*y + 1.5*z*z)
    a["fx"][0] = 4*x*(1 - x*x)
    a["fy"][0] = -2*y
    a["fz"][0] = -3*z


search = EigenvectorFollowing(initial_mode=2)
search.set_force_fn(double_well)
steps = search.run(frame, 80)
assert search.converged
print(steps, frame.meta["energy"], search.spectrum)  # 1 eV, curvatures -4, 2, 3
```

To use the same search through `Minimize`, replace the standalone
`steps = search.run(...)` and the lines after it with the following.

```python
from atomiverse.minimizer import Minimize
from atomiverse.path import SaddleConverged

opt = Minimize(units="metal").set_optimizer(search)
opt.add_criterion(SaddleConverged(search))
result = opt.run(frame, 80)
assert result.converged and result.stop_reason == "index_one_saddle"
print(result.iterations, frame.meta["energy"], search.spectrum)
```

Use the same search instance for both registrations. The criterion checks
its gradient and curvature tolerances even at zero moves. Match the Frame
units and run locally with the search's force callback alone. Additional
Minimize evaluators, phase registrations and criteria are unsupported.

The callback receives one private Frame reused throughout the run. Copy it
inside the callback if you need a snapshot. Leave input fields unchanged.
Write fresh energy and all three physical force columns in its units,
preserving positions and atom order. The search resets the forces to NaN
before each call. Write into the existing arrays as above to reuse their
storage. For a snapshot of a single column, use `a["fx"].copy()`.
The last accepted point retains the physical forces, including reactions.
Set `atoms.fixed` to 1 for a whole anchor. For individual axes add a
`fixed_axes` block with int32 columns `tag`, `fixed_x`, `fixed_y` and
`fixed_z`. Use unique atom tags and 0 or 1 per flag. Both masks apply.
The mode lists only free axes in atom order, then x, y, z.

Use a smooth potential, a fixed cell and one rank. With d free axes, the
dense Hessian requires 4d probe calls per geometry, quadratic storage and
cubic diagonalization time. Choose `displacement` above evaluator noise.
The search uses the stored probe distances. Increase the displacement if
rounding collapses a probe onto the center or makes the two scales coincide.
The default initial mode is the lowest. The free gradient norm must be at
most `gradient_tol` (default 1e−8 in force units). Exactly one curvature
must fall below `-curvature_tol` (default threshold magnitude 1e−8 in
force per length), and the tracked mode must lie below that threshold.

`run` returns accepted moves. Use a zero budget to check the input point.
If `converged` is false, inspect `gradient_norm`, `spectrum`, `curvature`
and `rejections`. A wrong-index stationary point, exhausted budget or
stalled trust region can all stop the search.

## Practice plan

Start with distorted water and a supported AM1 or HF force. Record the initial
geometry, attach the evaluator to the correct phase, and choose criteria with
explicit units. Tighten them after apparent convergence and re-evaluate the
same final geometry. Use [Molecular Vibrations](ch14-vibrations.md) to classify it.

Extend to aspirin only after the small example works. Several starting
conformers may lead to different local minima; one optimization is not a
conformational search. Compare structures with the same Hamiltonian before
interpreting an energy difference as a physical preference.

## Setup fragments

These original fragments and build notes are retained for reference.
They may omit initialization; use the complete model example when running code.

> **Build flag.** The ab initio half of this chapter needs `ATV_BUILD_HF=ON`,
> which is **OFF by default** — with it off, the `cpu::scf::…` headers are not
> installed at all (a method domain OFF excludes its sources, headers, tests and
> regressions). The `Minimize` preset itself is `ATV_BUILD_MINIMIZER`, ON by
> default.
>
> ``bash
> cmake -B build -DCMAKE_BUILD_TYPE=Release \
>       -DATV_BUILD_HF=ON -DBLA_VENDOR=OpenBLAS
> cmake --build build -j$(nproc)
> ``

| | Before | After L-BFGS |
|---|---:|---:|
| \(E\) (eV) | −348.295963 | **−348.562886** |
| max\|F\| (eV/Å) | 3.3135 | **0.1513** |
| Status | — | `force_converged` |

| | Step 1 | Step 25 |
|---|---:|---:|
| \(E\) (eV) | −16988.935735 | **−17320.369991** |
| max\|F\| (eV/Å) | 1723.87 | **0.434** |
| \(\Delta E\) | — | **−331.43 eV** |

```molplot preset="molplot" theme="auto" width="100%" aspect="16:10"
mark: {type: line, point: true, tooltip: true}
data:
  values:
    - {step: 1, series: energy, y: -16988.936}
    - {step: 5, series: energy, y: -17293.963}
    - {step: 10, series: energy, y: -17316.731}
    - {step: 15, series: energy, y: -17319.181}
    - {step: 20, series: energy, y: -17320.200}
    - {step: 25, series: energy, y: -17320.370}
encoding:
  x: {field: step, type: quantitative, title: L-BFGS step}
  y: {field: y, type: quantitative, title: "E (eV)", scale: {zero: false}}
```

```molplot preset="molplot" theme="auto" width="100%" aspect="16:10"
mark: {type: line, point: true, tooltip: true}
data:
  values:
    - {step: 1, maxF: 1723.87}
    - {step: 5, maxF: 47.59}
    - {step: 10, maxF: 7.95}
    - {step: 15, maxF: 3.36}
    - {step: 20, maxF: 0.772}
    - {step: 25, maxF: 0.434}
encoding:
  x: {field: step, type: quantitative, title: L-BFGS step}
  y: {field: maxF, type: quantitative, title: "max |F| (eV/Å)", scale: {type: log, base: 10}}
```

## Optimization criteria

`cpu::minimizer::Minimize`
([`cpu/minimize/minimize.h`](https://github.com/MolCrafts/Atomiverse/blob/dev/include/atomiverse/cpu/minimize/minimize.h))
is a **preset** over the CPU loop node, `cpu::Driver<minimizer::Phase>`.
"Preset" means: it is an ordinary driver whose constructor pre-attaches
the pieces a geometry optimization wants — the zeroing components, and a
termination policy. It owns the loop:

```text
loop until a criterion says stop, or max_iter reached:
    status.reset()                       // clear last iteration's verdict
    run one pass of the compiled plan    // search_direction → line_search →
                                         // force → convergence_check → end_of_step
    ask the criteria                     // Continue / Converged / Stop
```

The driver does not know about L-BFGS, conjugate-gradient, FIRE, or any
specific algorithm — and, just as importantly, it does not know what
"converged" means either. That is the job of a **criterion**
(`cpu::Criterion`), a Component the driver polls once per iteration.
`Minimize` attaches `cpu::ForceConverged` — the five-criteria test
described below — for you. You can replace it:

```cpp
opt.add_criterion(cpu::ForceConverged{/*ftol=*/0.01, /*rms_ftol=*/0.005,
                                    /*max_dtol=*/0.002, /*rms_dtol=*/0.001,
                                    /*etol=*/1e-5});
```

The optimizer component bound at `convergence_check` does not decide
anything. It **measures** — max force, RMS force, the displacement since
the last iteration, |ΔE| — and publishes those numbers into the loop's
`ConvergenceMetrics`. The criterion reads them and returns a verdict. That split
is why you ask the *driver*, never the optimizer, whether the run
succeeded: `opt.converged()` and `opt.stop_reason()`.
(`LBFGS::converged()` used to exist; it is gone.)

Build-time validation at `Minimize::build()` checks that:

1. At least one component has `role() == ComponentRole::Optimizer`.
2. At least one component has `role() == ComponentRole::Evaluator` and
   advertises `Capability::Energy` *or* `Capability::Force`.

If either is missing, `build()` throws with an explanatory message.
Unlike MD, the optimizer side has only one composition rule — pick
*one* optimizer component. The two shipped optimizers, `LBFGS` and
`CG`, are mutually exclusive in the same way Nose-Hoover and Langevin
are.

## Optimization stages

```text
search_direction → line_search → force → convergence_check → end_of_step
```

The `Minimize` preset auto-adds three infrastructure components in its
constructor, plus its default criterion:

- `cpu::ZeroForces` at `force @ -1000`
- `cpu::ZeroEnergy` at `force @ -999`
- `cpu::Publish` (the async-analysis snapshot publisher) at `end_of_step @ +10`
- `cpu::ForceConverged{}` as the loop's termination criterion

Note that `force` is the same logical phase as in MD — same evaluator
components plug into both drivers. The `Zero*` components are
phase-agnostic and are bound explicitly by each driver, which is why the
same class serves `minimizer::Phase::force` here and `md::Phase::pre_force`
there.

The optimizer component is bound at *three* phases: `search_direction`
(it computes a step), `line_search` (it evaluates trial geometries), and
`convergence_check` (it publishes the metrics the criterion will judge).
That is why a single `LBFGS{...}` registration is enough for the entire
algorithm.

## L-BFGS

`cpu::minimizer::LBFGS` is the limited-memory BFGS quasi-Newton
optimizer (Nocedal, *Math. Comp.* 35, 773 (1980)). At every iteration
it stores up to $m$ pairs of position and gradient differences,

$$s_k = x_{k+1} - x_k, \qquad y_k = g_{k+1} - g_k,$$

and uses Nocedal's two-loop recursion to compute a search direction
that approximates the Newton step

$$d_k = -H_k g_k$$

without ever materializing $H_k$. Step zero falls back to steepest
descent. From step one onward the L-BFGS direction is used.

The constructor takes:

```cpp
cpu::minimizer::LBFGS{
    /*memory=*/   5,         // history size m
    /*alpha0=*/   0.01,      // initial step length [Å²/eV], used by LineSearchMode::Fixed
    /*max_ls=*/   10         // maximum backtracking attempts per step
};
```

**Algorithm parameters only — no tolerances.** Those three arguments are
the whole constructor, and that is deliberate: an L-BFGS *algorithm* has
a curvature depth, an initial step and a line-search cap. It does not
have a convergence criterion. Stopping is the loop's business, and the
loop's stopping criteria are the criterion's — `cpu::ForceConverged`,
which `Minimize` attaches for you with the defaults `ftol` 0.05 eV/Å,
`rms_ftol` 0.03 eV/Å, `max_dtol` 0.002 Å, `rms_dtol` 0.001 Å, `etol`
1e-5 eV. To change a tolerance, change the criterion — never the
optimizer:

```cpp
opt.add_criterion(cpu::ForceConverged{0.05, 0.03, 0.1, 0.05, 1e-3});
```

Attaching any criterion suppresses the default one, so the five values
above are the ones that judge the run.

Convergence requires *all five* criteria — max force, RMS force, max
displacement, RMS displacement, and energy change — to be below their
tolerances simultaneously. That is stricter than a single-criterion
test (e.g. "max force < 0.05 eV/Å") and avoids the failure mode where a
flat saddle with a tiny gradient passes but the geometry is still
walking around. If you find yourself loosening tolerances to make a run
succeed, prefer to loosen them all uniformly rather than disable any.

**Line search is on by default.** `LBFGS::line_search` selects a
`LineSearchMode`, and the default is `StrongWolfe` — you opt *out* of the
line search, not into it. The three modes:

| `LineSearchMode` | What each step does |
|---|---|
| `StrongWolfe` (default) | Bracket + zoom enforcing Nocedal & Wright 3.7a+3.7b. `yᵀs > 0` is automatic, so every stored curvature pair is valid. |
| `Armijo` | Backtracking on sufficient decrease (3.6a) only — energy per trial, no gradient. |
| `Fixed` | Legacy step `x -= min(alpha0, cap)·(-p)`. No trial evaluation at all. |

In `StrongWolfe` and `Armijo`, trial geometries $x_k + \alpha p$ are evaluated
by replaying the force phase through `Context::reeval_forces`, and $\alpha$ is
a dimensionless multiplier on the quasi-Newton direction $p = -Hg$ (initial
trial 1.0). `alpha0` is only consulted in `Fixed` mode.

**Starting at a minimum.** When opposing forces cancel to roundoff and
the predicted energy drop is below floating-point resolution, L-BFGS can
leave the starting coordinates unchanged for up to two iterations. The
first measurement has no energy difference yet. The second lets
`ForceConverged` check the measured energy change, displacement and forces
against your tolerances. Allow at least two iterations for this check.
If the criterion asks to continue, a nonzero descent direction goes through
the usual line search. On CPU an exhausted strong Wolfe search after retry stops with
`converged=False` and `stop_reason="lbfgs_line_search_failed"`.

A bonded pair at its exact minimum is an example. It
pairs `LBFGS(memory=5, alpha0=1.0, max_ls=40)` with `NeighborList`,
`PairLJCut`, `BondHarmonic` and `ForceConverged`. It also changes the
spring constant to check that a real residual moves the atoms.

Python `Minimize(device="cuda")` enables Armijo backtracking for `LBFGS`.
The first trial uses `alpha0` with the 0.1 Å component cap. Each rejection
halves the step. Exhausting `max_ls` or reaching the step floor without
acceptance restores the origin and raises `RuntimeError`. Electronic
evaluators require `SteepestDescent`. In C++, call `line_search()` on
the CUDA optimizer before installation to opt into this policy.

The first argument is the **mode**, not a tolerance:

```cpp
cpu::minimizer::LBFGS step{/*memory=*/5, /*alpha0=*/0.01, /*max_ls=*/10};
step.line_search(cpu::minimizer::LineSearchMode::Armijo,
                 /*c1=*/1e-4,        // sufficient-decrease constant, in (0,1)
                 /*c2=*/0.9,         // Wolfe curvature constant, c1 < c2 < 1
                 /*max_step=*/0.2,   // max trial displacement [Å]; caps alpha
                 /*min_alpha=*/1e-8);
opt.set_optimizer(std::move(step));
```

Two API details that bite: `line_search()` must be called **before**
`opt.build()`, and it returns `LBFGS&` — an lvalue reference — while `LBFGS`
itself is move-only (it owns the curvature history). So `auto step = LBFGS{…}
.line_search(…)` does **not** compile; declare the optimizer, configure it as
a statement, then `set_optimizer(std::move(step))` (or `set_optimizer_ref(step)`
to keep it alive and read `step.trace()` afterwards).

Every trial that fails the sufficient-decrease condition

$$E_{k+1} - E_k \le c_1 \alpha_k g_k \cdot d_k$$

rolls back: positions return to $x_k$, $\alpha_k$ is contracted, and the trial
is re-taken from $x_k$ along the same direction. The $(s, y)$ history is
updated only on accepted trials. `min_alpha` floors the contraction so the
loop cannot run forever on a pathological evaluation, and `max_ls` caps the
attempts per step.

## Relax a bond with a fixed anchor

`InternalCoordinates` uses the bonds, angles and proper torsions in the
Frame to define its search directions. Install the energy terms separately.
The optimizer uses Cartesian descent for motion outside the span of those
coordinates. Use one optimizer instance per local, single-rank driver with a
fixed cell. The MPI launcher cannot serialize this optimizer.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
for axis, values in zip("xyz", ([0., 1.2], [0., 0.], [0., 0.])):
    atoms.insert(axis, np.array(values))
atoms.insert("mass", np.full(2, 12.0))
atoms.insert("type_id", np.zeros(2, dtype=np.uint32))
atoms.insert("fixed", np.array([1, 0], dtype=np.int32))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds

driver = atv.minimizer.Minimize(units="metal")
optimizer = atv.minimizer.InternalCoordinates(inverse_curvature=0.8, max_step=0.2)
driver.set_optimizer(optimizer)
driver.set_evaluator(atv.potentials.bond.Harmonic([0.5], [1.0]))
driver.add_criterion(atv.minimizer.ForceConverged(1e-8, 1e-8, 1e-8, 1e-8, 1e-12))
result = driver.run(frame, 100)
assert result.converged
np.testing.assert_allclose(frame["atoms"]["x"], [0., 1.], atol=1e-8)
print(result.iterations, optimizer.inner_iterations)
```

In metal units the default inverse curvature is 0.01 Å²/eV and the
default step bound is 0.2 Å. Both must be finite and positive. The read-only
`inner_iterations` counts LSQR iterations across connected fragments.
A fragment solved directly by banded Cholesky adds zero to this count,
so use `result.iterations` to check the number of outer steps.
The optional scalar int32 `fixed` column holds each marked atom in place.
Its reaction force remains available even though only mobile forces count
toward convergence. Remove this minimizer-specific column before passing
the geometry to `Evaluate`.

## Conjugate gradients

`cpu::minimizer::CG` is a Polak-Ribière+ conjugate-gradient optimizer.
It publishes the same metrics as `LBFGS`, and is judged by the same
criterion. The only thing that changes is the direction:

$$\beta_k = \max\!\left(0,\; \frac{g_k \cdot (g_k - g_{k-1})}{g_{k-1} \cdot g_{k-1}}\right), \qquad d_k = -g_k + \beta_k d_{k-1}.$$

The non-negativity projection on $\beta$ already restarts the algorithm
when curvature information becomes ill-conditioned, so there is no
periodic-restart parameter.

To swap CG in for L-BFGS, change one line:

```cpp
opt.set_optimizer(cpu::minimizer::CG{/*alpha0=*/0.01});
```

The rest of the driver setup is unchanged. The hot-swap is exercised in
[`tests/cpu/minimize/test_minimize_swap_optimizer.cpp`](https://github.com/MolCrafts/Atomiverse/blob/master/tests/cpu/test_minimize_driver_swap_optimizer.cpp),
which builds the same molecule twice and checks that both optimizers
converge under the same criterion — the same `ForceConverged` object, not
two copies of the same five numbers.

In practice, L-BFGS converges in fewer iterations than CG on
well-conditioned problems (rigid molecules near minimum), and the
two are roughly comparable when the surface is flat or the gradient is
noisy. CG's smaller per-step memory makes it the right default for
very large systems where storing $2m$ vectors of length $3N$ would be
expensive.

## An aspirin calculation

Aspirin is 21 atoms (9 C + 8 H + 4 O), 73 STO-3G basis functions, 94
electrons. It is small enough that an SCF + analytic gradient finishes
in a fraction of a second per step, but large enough that you actually
see L-BFGS doing useful work.

The setup, in full:

```cpp
auto frame = make_aspirin();              // aspirin geometry

// RHF: no XC grid, so each step is a plain SCF + analytic gradient.
// Every parameter is a constructor argument — there is no config bag, and
// the integrals are private to the method.
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/0,
                  /*tol=*/1e-6,             // [Hartree]
                  /*max_iter=*/200};

cpu::minimizer::Minimize opt;
opt.set_optimizer(cpu::minimizer::LBFGS{5, /*alpha0=*/0.01, /*max_ls=*/10});
opt.add_criterion(cpu::ForceConverged{
    /*ftol=*/     0.05,   // (eV/Å)
    /*rms_ftol=*/ 0.03,   // (eV/Å)
    /*max_dtol=*/ 0.1,    // (Å) — slightly looser; L-BFGS takes ~0.05–0.2 Å steps
    /*rms_dtol=*/ 0.05,   // (Å)
    /*etol=*/     1e-3    // (eV)
});
opt.on(minimizer::Phase::force).add(std::move(rhf));
opt.build();

int iters = opt.run(frame, /*max_iter=*/100);
if (opt.converged())
    std::cout << "converged in " << iters << " iterations\n";
else
    std::cout << "stopped: " << opt.stop_reason() << "\n";  // empty ⇒ ran out of budget
```

Because you attached a criterion explicitly, `Minimize` does *not* also
attach its default one — the preset supplies `ForceConverged{}` only
when you have supplied no criterion of your own.

The single line that does *all* the chemistry is
`opt.on(minimizer::Phase::force).add(std::move(rhf))`.
The evaluator's `launch()` rebuilds the integrals at the current
geometry, runs the SCF cycle, computes the analytic nuclear gradient
($\partial E / \partial R_A$), and writes the negative gradient into
the `kAtom_fx/fy/fz` columns. The optimizer reads those forces at its
`search_direction` pass, decides the new geometry and writes the updated
coordinates back; at `convergence_check` it publishes the force,
displacement and energy metrics that `ForceConverged` will judge.

`Minimize::run` returns the number of iterations actually executed
(≤ `max_iter`). On a converged run that number is your iteration count.
On a non-converged run that number equals `max_iter`, and you can
inspect `LBFGS::trace()` for the per-step record.

## Recording the search

Three recorder components live under
`minimize`
and are designed specifically for optimization runs.

`OptLog` writes a tab-separated row per step with `step`, `E (eV)`,
`max_force (eV/Å)`, `rms_force (eV/Å)`, and `step_norm (Å)`. It
defaults to binding at `end_of_step @ 0` and works against any force
evaluator (classical or SCF). Useful as the canonical
"is-this-converging" log:

```cpp
opt.on(minimizer::Phase::end_of_step)
   .add(cpu::minimizer::OptLog{"aspirin_opt.tsv", /*also_stdout=*/true});
```

`FinalGeometry` writes a single-frame XYZ file exactly once, at the end
of the run. After the run it holds the last-visited geometry — converged
or not. Cheap to enable and ideal for "I just want the final
coordinates":

```cpp
opt.on(minimizer::Phase::end_of_step)
   .add(cpu::minimizer::FinalGeometry{"aspirin_final.xyz"});
```

`TrajectoryWriter` appends a frame per step to an XYZ trajectory.
Useful for visualizing the optimization path or re-running an
animation. Throttle long runs with the `stride` parameter:

```cpp
opt.on(minimizer::Phase::end_of_step)
   .add(cpu::minimizer::TrajectoryWriter{"aspirin_traj.xyz", /*stride=*/1});
```

`OptLog`, `TrajectoryWriter` (and `Thermo`, `XyzRecorder`,
`MrecRecorder` and the cube writers when bound in a minimization) follow
the LAMMPS `minimize` output convention (src/min.cpp `Min::setup` /
`Min::run`): a record's `step` is the number of completed optimizer
iterations and holds the state after exactly that many. The run's setup
writes the initial geometry as step 0; iteration *i* writes step *i* when
it is on the stride; a minimization stopped by a criterion before its
iteration budget also writes its final state off stride; no step is written
twice. A run that converges after 7 iterations at `stride=3` therefore
writes steps 0, 3, 6 and 7; `OptLog` (every iteration) writes rows 0–7.

All three are MPI-aware (rank-0-only writes) and respect the same
build/launch/destroy lifecycle as every other component.

## Basin hopping

A local search stops in one well. To explore other wells, pass a configured
fixed-cell `Minimize` to `BasinHopping`. This example starts a bonded pair
near the outer minimum of a double well. The shifted Lennard-Jones attraction
creates a deeper well at 1 Å. The bonded pair has full Lennard-Jones weight.

```python
import atomiverse as atv
import molpy
import numpy as np

r = 1.98
atoms = molpy.Block()
atoms.insert("x", np.array([5.0, 5.0 + r]))
for name in ("y", "z"):
    atoms.insert(name, np.full(2, 5.0))
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.ones(2, dtype=np.uint32))
atoms.insert("atomic_number", np.full(2, 18, dtype=np.uint32))
bonds = molpy.Block()
for name, index in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
    bonds.insert(name, np.array([index], dtype=np.uint32))
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame["atoms"] = atoms
frame["bonds"] = bonds
frame.box = molpy.Box.cube(20.0)

local = atv.minimizer.Minimize(units="metal")
local.set_optimizer(atv.minimizer.LBFGS(memory=5, alpha0=1.0, max_ls=40))
local.add_criterion(atv.minimizer.ForceConverged(1e-9, 1e-9, 1e-9, 1e-9, 1e-13))
local.set_neighbor(atv.neighbor.NeighborList(1.5, 0.3))
local.set_evaluator(atv.potentials.pair.LJCut(1.0, (19 / 40) ** (1 / 6), 1.5, s12=1.0))
local.set_evaluator(atv.potentials.bond.Harmonic([57 / 200], [2.0]))
search = atv.minimizer.BasinHopping(local, temperature=9252.379273311378,
                         displacement=0.85, seed=3, max_iter=250)
accepted = search.run(frame, hops=1)
print(accepted, search.current_energy, search.best_energy)
```

Register evaluators with `local.set_evaluator` that together supply both
energy and forces. The search checks for both before the first relaxation.
Each run starts the seed again and relaxes the input even for zero hops.
Each proposal moves every mobile coordinate independently by up to 0.85 Å
in either direction. The local minimizer starts fresh and gets up to 250
iterations per relaxation. Failure to converge initially raises an error.
A later unconverged trial counts as a rejection with zero probability.
Configuration and evaluator errors propagate.

The Metropolis test uses relaxed energies and the local run's temperature
units (kelvin here). Downhill and equal moves always pass. An uphill move
passes with probability $\exp(-\Delta E/k_BT)$ and advances the chain
without replacing its lowest minimum. Read `attempts`, `accepted`,
`last_probability` and `last_accepted` on the search. The returned Frame
contents correspond to `best_energy`, even if `current_energy` is higher.

Use one rank. Configure the minimizer before running the search, since a
completed run freezes its settings. C++ callers must keep the borrowed
minimizer alive and can supply the native `atoms.fixed` column. Python
proposals move all atoms. This search uses Cartesian displacements.
Minima hopping with molecular dynamics escapes is a separate algorithm.

## Minima hopping

For an isolated cluster, leave the Frame without a box. When you attach
a neighbor list to the local minimizer, the search sizes a temporary grid
for both the quench and the escape. It adds no periodic images or walls
and leaves the returned Frame without a box.

Use `MinimaHopping` to escape a well by microcanonical dynamics. In this
example the first launch reaches a well 1 eV higher. The threshold starts
at 0.99 eV, so the search rejects that move and accepts it on the retry.

```python
import atomiverse as atv
import molpy
import numpy as np

def dimer(speed):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("x", np.array([-0.5, 0.5]))
    atoms.insert("vx", np.array([-speed, speed], dtype=float))
    for field in ("y", "z", "vy", "vz"):
        atoms.insert(field, np.zeros(2))
    atoms.insert("mass", np.ones(2))
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for field, value in (("atomi", 0), ("atomj", 1), ("type_id", 1)):
        bonds.insert(field, np.array([value], dtype=np.uint32))
    frame["bonds"] = bonds
    return frame

local = atv.minimizer.Minimize(units="metal")
local.set_optimizer(atv.minimizer.LBFGS(memory=5, alpha0=1.0, max_ls=40))
local.add_criterion(atv.minimizer.ForceConverged(1e-9, 1e-9, 1e-9, 1e-9, 1e-13))
local.set_evaluator(atv.potentials.bond.Class2([atv.potentials.bond.Class2Coeff(1, 1., 18., -32., 15.)]))
search = atv.minimizer.MinimaHopping(local, timestep=0.00002, escape_energy=1.8, threshold=0.99)
frame = dimer(0)
assert search.run(frame, 2, [dimer(1), dimer(1)]) == 1
print(search.current_energy, search.best_energy)  # about 1 and 0 eV
```

Use one rank, a fixed cell, no periodic axes or fixed atoms and classical
potentials that are invariant under trial evaluations. Supply positive
masses and keep atom tags in the same order. The method removes center
of mass motion and scales relative velocities to the total escape energy
$K$. Omit the directions for mass-weighted Gaussian draws. Each call resets
the seed, history and counters.

After a peak, a rise confirms a valley. The search quenches the saved
geometry at valley `mdmin` (default 1). The initial quench must converge.
A failed trial quench or exhaustion of `max_md_steps` spends one attempt
and leaves both controls and the current minimum unchanged. Inspect
`outcome`, `last_md_steps`, `last_trial_energy`, `attempts` and `accepted`.
The output Frame always holds the lowest accepted minimum.

The search compares energies within `energy_tol` and aligned atoms within
`distance_tol`. Alignment removes translations and proper rotations using
the first atom, a farthest atom and a third atom farthest from that axis.
Atom permutations and reflections remain distinct. Returning to the
current or an earlier minimum multiplies $K$ by `beta1` or `beta2`
(both 1.1). A new minimum multiplies it by `beta3` (1/1.1). Accept only
when $E_{trial}-E_{current}<D$. Multiply the threshold $D$ by `alpha1`
(0.98) on acceptance or `alpha2` (1/0.98) on rejection. Only accepted
minima enter history.

## Finding a saddle with a dimer

Start near a candidate transition state. The dimer samples forces on either
side of the current geometry, rotates toward a direction of low curvature
and reverses the force along that direction. This example searches the
surface \(V=(x^2-y^2)/2\) from (0.35, 0.25) Å. Build with
`ATV_BUILD_PATH=ON` and link against `atomiverse`.

```cpp
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/path/dimer.h"

using namespace ATV;

class Ridge : public cpu::Potential {
  public:
    std::string name() const override { return "ridge"; }
    void launch(const cpu::LaunchContext& ctx) override {
        auto& f = ctx.frame;
        const double x = f.span(kAtom_x)[0], y = f.span(kAtom_y)[0];
        f.meta.get(kEnergy) += .5 * (x * x - y * y);
        f.span(kAtom_fx)[0] -= x;
        f.span(kAtom_fy)[0] += y;
    }
};

int main() {
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(20);
    frame.span(kAtom_tag)[0] = 1;
    frame.span(kAtom_mass)[0] = 1;
    frame.span(kAtom_x)[0] = .35;
    frame.span(kAtom_y)[0] = .25;

    cpu::path::Dimer search(.01, .03, 12, .001, .02, 42);
    search.set_evaluator(Ridge{});
    search.run(frame, 300);
    return search.converged() ? 0 : 1;
}
```

The first two arguments set the half-separation and maximum translation in
Å. The search allows 12 rotations per midpoint. It accepts negative curvature
when the perpendicular endpoint force difference falls below 0.001 eV/Å
and the reflected force norm falls below 0.02 eV/Å. The last argument seeds
the initial mode.

`Ridge` stands for any evaluator of the library, such as `cpu::BondHarmonic`
or `cpu::semiempirical::AM1`. Mount the neighbor list of a pair evaluator with
`set_neighbor`. For a CUDA build, include `atomiverse/cuda/path/dimer.cuh` and
use `cuda::path::Dimer` with the same constructor and a CUDA evaluator, or
call `use_inverted_harmonic()` for this surface. Each force evaluation
must support graph capture, preserve row order and run at every probe.
CUDA checks convergence on the device after each rotation search. It queues
at most two groups of eight iterations. Once the search stops, a queued
group exits without evaluating forces.

CUDA uses `BigInt` for the iteration budget and return value. Extra
criteria registered with `add_criterion` must provide a device policy
without phase bindings. They see the physical midpoint before translation.
Every convergence criterion must agree with the saddle test. A stop guard
takes priority. Check `stop_reason()` for the deciding criterion's name.

The iteration count includes the accepting midpoint. Check `converged()`
even if the count equals the budget. The returned Frame holds the physical
midpoint energy and forces, including after a final translation. Calling
`run` again starts from that geometry with a fresh initial mode.

## Finding a minimum-energy crossing

Use `atomiverse.path.MECP` (also `atomiverse.path.MECP`) to minimize the mean
energy of two smooth surfaces where their energies agree. The example
uses $E_A=x^2+(x-1)/2$ and $E_B=x^2-(x-1)/2$ along the x axis, with
quadratic confinement in y and z. Coordinates are in Å and energies in eV.

```python
import molpy
import numpy as np
from atomiverse.path import MECP

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
for axis in "xyz":
    atoms.insert(axis, np.zeros(1))
frame["atoms"] = atoms


def surface(sign):
    def evaluate(point):
        a = point["atoms"]
        x, y, z = (float(a[k][0]) for k in "xyz")
        point.meta["energy"] = x*x + y*y + z*z + sign*(x-1)/2
        a["fx"] = np.array([-2*x - sign/2])
        a["fy"] = np.array([-2*y])
        a["fz"] = np.array([-2*z])

    return evaluate


search = MECP(gap_tol=1e-10, force_tol=1e-10, max_step=0.2, memory=8)
search.set_surface_a(surface(1))
search.set_surface_b(surface(-1))
updates = search.run(frame, max_iter=20)
assert search.converged
print(updates, frame["atoms"]["x"][0], search.energy_a, search.energy_b)
```

Each surface receives its own isolated Frame at the same trial geometry.
The search reuses that Frame during the run. Call `point.copy()` inside
the callback to keep a particular trial.
Write a fresh finite energy and all three physical force columns in the
Frame units on every call. Keep the geometry, cell, tags, species, types
and units unchanged. To freeze whole atoms insert an int32 `fixed` column
in the atoms block before running. A one freezes all three coordinates,
a zero leaves them mobile. For individual coordinates, add a `fixed_axes`
block with int32 columns `tag`, `fixed_x`, `fixed_y`, and `fixed_z`. Each row
matches a unique atom tag. Set a flag to one to freeze that coordinate
or zero to leave it unchanged by this mask. Leave at least one axis free.

The default gap and force tolerances are 1e-9 and 1e-7 in Frame units.
Use `max_backtracks=0` to test a direction only at its capped step. The
default allows 31 halvings per direction. If the quasi-Newton direction
fails, the search can retry without history. Read `search.rejected_trials`
for the total number of discarded trial geometries.

The return value counts accepted updates. A zero budget evaluates the
initial geometry. The `max_step` limit applies to the Euclidean norm of
the combined mobile displacement. Convergence requires both the absolute
value of `gap` (A minus B) within `gap_tol` and `projected_force_norm`
within `force_tol`. The latter measures the mobile mean force tangent to
the equality surface. At x = 1 in this example it vanishes even though the
physical mean force is −2 eV/Å along x.

Read `stop_reason` for `converged`, `max_iter`, `line_search_failed`, or
`singular`. The last means that the mobile force difference cannot define
a normal relative to the mobile mean force, so the projected norm is undefined.
A trial callback error sets `trial_error` and propagates the exception after
publishing the last accepted point. An error at the initial geometry leaves
the input untouched and no result available.
The Frame retains the last accepted geometry with mean energy
and physical mean forces, including
fixed-atom reactions. This local search checks first-order stationarity.
It excludes conical intersections requiring derivative coupling.

## Related workflows

The exact same recipe — `Minimize` driver, `RHF` at the force
phase, optimizer component at `search_direction` — also drives
classical relaxation. Replace the SCF with `cpu::PairLJCut` and
`cpu::BondHarmonic`, and you have a force-field minimization.
The optimizer does not know the difference, and the convergence
tolerances stay in the same units.

If you came here from [Comparing Models](ch15-cross-method.md), the symmetry is
worth pausing on. The same concrete method plugs into either driver:

```cpp
// Geometry optimization (Optimize loop)
cpu::minimizer::Minimize opt;
opt.set_optimizer(cpu::minimizer::LBFGS{5, 0.01, 10});
opt.on(minimizer::Phase::force).add(cpu::scf::RHF{basis});

// Ab initio molecular dynamics (Dynamics loop)
cpu::md::MD                sim;
sim.set_integrator(cpu::md::VelocityVerlet{dt});
sim.set_thermostat(cpu::md::NoseHoover{T, tau, dt});
sim.on(md::Phase::force).add(cpu::scf::RHF{basis}.predictor(3));
```

Two drivers, one evaluator, two ensembles. That is the architecture
paying off.

## Questions for reflection

Why does a small energy change not guarantee a small force? Which additional calculation distinguishes a stationary saddle from a local minimum?
