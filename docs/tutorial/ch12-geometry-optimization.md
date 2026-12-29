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

The aspirin run [below](#an-aspirin-calculation) uses `max_dtol = 0.1` Å — loose
by quantum-chemistry standards, but enough for a first relaxation. Tighter
displacement tolerances are meaningful with the default strong Wolfe line search:
the step length follows the local curvature, so the last steps shrink with the
gradient.

A fixed step (`LineSearchMode::Fixed`) needs a matched tolerance instead. If
`alpha0` is $0.01\,\text{Å}^2/\text{eV}$ and the typical $|g|$ near the minimum is
$0.05\,\text{eV/Å}$, a steepest-descent step is about $5 \times 10^{-4}\,\text{Å}$. A
smaller `max_dtol` keeps the loop running until `max_iter`, even when the
energy and forces are at the minimum.

Convergence is judged by five criteria, so report all five thresholds
when you publish a geometry, not just the force tolerance.

## Failed searches

Geometry optimization with quantum forces fails for two qualitatively
different reasons. Distinguishing them quickly is what separates a
fifteen-minute fix from a two-day debug.

**The optimizer is the problem** when the energy is converging
monotonically and the forces are shrinking, but the loop hits
`max_iter`, or stops with `lbfgs_line_search_failed`. Symptoms in
`LBFGS::trace()`: `max_force` plateaus near the threshold and oscillates;
`max_displacement` stays large because a fixed step keeps overshooting. Cure:
keep the line search on, or lower `alpha0` in fixed mode.

**The SCF is the problem** when the energy jumps non-monotonically,
the forces blow up, or the atoms move by tens of Ångström in one step.
Symptoms: SCF's `converged()` is false; the
trajectory shows atoms passing through each other. Cure: this is not
an optimizer bug. Either the SCF tolerance is set too loose
(`tol` above 1e-6 Hartree produces noisy gradients near minimum), the
initial guess is poor (choose another with `set_init_guess`), or you are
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
    image.meta["energy"] = float((x * x - 1) ** 2 + y * y + 1.5 * z * z)
    a["fx"][0] = 4 * x * (1 - x * x)
    a["fy"][0] = -2 * y
    a["fz"][0] = -3 * z


search = EigenvectorFollowing(initial_mode=2)
search.set_evaluator(double_well)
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
units and run locally with the evaluators of the search alone. Additional
Minimize evaluators, phase registrations and criteria are unsupported.

The function receives a new private copy of the Frame on every call. Write
the energy and all three physical force columns in its units. The forces are
NaN before each call, and an energy or force that stays unset raises an error,
as do moved or reordered atoms. `meta["stress"]` is optional. In place of a
function, `set_evaluator` takes a force-field term or a method such as `AM1`,
with `set_neighbor` for the pair terms.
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

## Reference runs

> **Build flag.** The ab initio half of this chapter needs `ATV_BUILD_HF=ON`,
> which is **OFF by default**. The `Minimize` preset itself is
> `ATV_BUILD_MINIMIZER`, ON by default.
>
> ``bash
> cmake -B build -DCMAKE_BUILD_TYPE=Release \
>       -DATV_BUILD_HF=ON -DBLA_VENDOR=OpenBLAS
> cmake --build build -j$(nproc)
> ``

AM1 water:

| | Before | After L-BFGS |
|---|---:|---:|
| \(E\) (eV) | −348.295963 | **−348.562886** |
| max\|F\| (eV/Å) | 3.3135 | **0.1513** |
| Status | — | `force_converged` |

Aspirin with RHF/STO-3G, a budget of 25 steps. The force is still above the
default `ftol` of 0.05 eV/Å at the end:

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

A criterion that you attach replaces the default one.

The optimizer component bound at `convergence_check` does not decide
anything. It **measures** — max force, RMS force, the displacement since
the last iteration, |ΔE| — and publishes those numbers into the loop's
`ConvergenceMetrics`. The criterion reads them and returns a verdict. That split
is why you ask the *driver*, never the optimizer, whether the run
succeeded: `opt.converged()` and `opt.stop_reason()`.

Build-time validation at `Minimize::build()` checks that:

1. At least one component is an `Optimizer`.
2. At least one component returns true from `provides_energy()` *or*
   `provides_force()`.

If either is missing, `build()` throws with an explanatory message. It also
throws when a pair style has no neighbor list.
Pick *one* optimizer component: `LBFGS`, `CG`, `FIRE`, `SteepestDescent`,
`InternalCoordinates`, `ProjectedGradient` or one of the cell relaxers. A second
`set_optimizer` call throws.

## Optimization stages

```text
search_direction → line_search → force → convergence_check → end_of_step
```

The `Minimize` preset adds three infrastructure components and its default
criterion:

- `cpu::ZeroForces` at `force @ -1000`
- `cpu::ZeroEnergy` at `force @ -999`
- `cpu::ZeroStress` at `force @ -998`
- `cpu::ForceConverged{}` as the loop's termination criterion, added by `build()`
  when you attached no convergence criterion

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
    /*max_ls=*/   10         // maximum trial evaluations of one line search
};
```

The constructor holds algorithm parameters only, no tolerances. Stopping
belongs to the criterion, `cpu::ForceConverged`, whose defaults are `ftol` 0.05,
`rms_ftol` 0.03, `max_dtol` 0.002, `rms_dtol` 0.001 and `etol` 1e-5. Tolerances,
`alpha0` and `max_step` are in the units of the run: these defaults are meant for
`metal` (eV/Å, Å, eV). To change a tolerance, change the criterion:

```cpp
opt.add_criterion(cpu::ForceConverged{0.05, 0.03, 0.1, 0.05, 1e-3});
```

Convergence requires *all five* criteria — max force, RMS force, max
displacement, RMS displacement, and energy change — to be below their
tolerances simultaneously. That is stricter than a single-criterion
test (e.g. "max force < 0.05 eV/Å") and avoids the failure mode where a
flat saddle with a tiny gradient passes but the geometry is still
walking around. If you find yourself loosening tolerances to make a run
succeed, prefer to loosen them all uniformly rather than disable any.

**Line search is on by default.** `set_line_search` selects a
`LineSearchMode`; `LBFGS` and `CG` have the same three modes on CPU and CUDA:

| `LineSearchMode` | What each step does |
|---|---|
| `StrongWolfe` (default) | Bracket + zoom for Nocedal & Wright 3.7a+3.7b, energy and forces per trial. A step that meets both has `yᵀs > 0`, so its curvature pair is valid. |
| `Armijo` | Backtracking on sufficient decrease (3.6a) only. |
| `Fixed` | The step `alpha0` times the direction, with no trial evaluation. `LBFGS` caps the largest component of that move at 0.1 Å, `CG` has no cap. |

In `StrongWolfe` and `Armijo`, trial geometries $x_k + \alpha p$ are evaluated
by replaying the force phase. For a nonzero direction, the trial limit is
$A=\max(\mathrm{max\_step}/\lVert p\rVert_\infty,\mathrm{min\_alpha})$.
Armijo starts at $\min(1,A)$ and halves rejected steps down to
`min_alpha`. Strong Wolfe starts at 1 if $A>1$, otherwise at $A/2$,
doubles toward the cap and bisects a bracket. It may accept an evaluated
endpoint with sufficient decrease when curvature cannot be achieved.
Only `Fixed` uses `alpha0` (default 0.01).

**Starting at a minimum.** When opposing forces cancel to roundoff and
the predicted energy drop is below floating-point resolution, L-BFGS can
leave the starting coordinates unchanged for up to two iterations. The
first measurement has no energy difference yet. The second lets
`ForceConverged` check the measured energy change, displacement and forces
against your tolerances. Allow at least two iterations for this check.
If the criterion asks to continue, a nonzero descent direction goes through
the usual line search.

**A failed search.** When no trial provides sufficient decrease, L-BFGS drops
its history and retries along steepest descent unless it already tried that
direction. If that fails too, the atoms stay where they were and the run stops with
`converged()` false and `stop_reason()` `lbfgs_line_search_failed`. A mixed or
single build computes forces in FP32, so its force tolerance must stay above
about \(10^{-7}\) of the force terms that cancel.

CUDA `LBFGS` and `CG` have the same modes, defaults and failure result. The
device decides how many trials it evaluates and keeps the forces of the accepted
one. In Python, use the default search with L-BFGS or Polak–Ribière⁺ CG
on CUDA. Fixed Fletcher–Reeves requires harmonic bonds there.
Electronic evaluators require `SteepestDescent` there.

For [local Python runs](../user-guide/python.md#cpu-geometry-minimization)
select `line_search=atv.minimizer.LineSearchMode.armijo` on either optimizer
to try backtracking. CG has 20 trials per search and L-BFGS uses `max_ls`
(default 10).

The first argument is the mode:

```cpp
cpu::minimizer::LBFGS step{/*memory=*/5, /*alpha0=*/0.01, /*max_ls=*/10};
step.set_line_search(cpu::minimizer::LineSearchMode::Armijo,
                 /*c1=*/1e-4,        // sufficient-decrease constant, in (0,1)
                 /*c2=*/0.9,         // Wolfe curvature constant, c1 < c2 < 1
                 /*max_step=*/0.2,   // largest component of a trial move [Å]
                 /*min_alpha=*/1e-8);
opt.set_optimizer(std::move(step));
```

`set_line_search()` acts from the next `opt.build()`. `LBFGS` is move-only (it owns
the curvature history): declare the optimizer, configure it, then
`set_optimizer(std::move(step))` (or `set_optimizer_ref(step)` to keep it alive and
read `step.trace()` afterwards).

Every trial that fails the sufficient-decrease condition

$$E_{k+1} - E_k \le c_1 \alpha_k g_k \cdot d_k$$

rolls back: positions return to $x_k$, $\alpha_k$ is contracted, and the trial
is re-taken from $x_k$ along the same direction. The $(s, y)$ history is
updated only on accepted steps. `min_alpha` is the smallest Armijo multiplier
tried, and `max_ls` caps the trials of one search.

## Hold selected Cartesian components fixed

Use `fixed_axes` when an atom should slide along a line or across a plane.
For example, let the second bead relax along x while holding its y and z
coordinates fixed. The first bead is a whole-atom anchor.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(32)
atoms = molpy.Block()
for key, values in {"x": [1.0, 3.0], "y": [2.0, 6.0], "z": [3.0, 3.0], "mass": [1.0, 1.0]}.items():
    atoms.insert(key, np.array(values))
atoms.insert("tag", np.array([41, 7], dtype=np.int32))
atoms.insert("fixed", np.array([1, 0], dtype=np.int32))
frame["atoms"] = atoms
bonds = molpy.Block()
for key, value in {"atomi": 0, "atomj": 1, "type_id": 0}.items():
    bonds.insert(key, np.array([value], dtype=np.uint32))
frame["bonds"] = bonds
axes = molpy.Block()
for key, value in {"tag": 7, "fixed_x": 0, "fixed_y": 1, "fixed_z": 1}.items():
    axes.insert(key, np.array([value], dtype=np.int32))
frame["fixed_axes"] = axes

opt = atv.minimizer.Minimize(device="cpu", units="lj")
opt.set_optimizer(atv.minimizer.SteepestDescent(0.25, device="cpu"))
opt.set_evaluator(atv.potentials.bond.Harmonic([0.5], [0.0]))
opt.add_criterion(atv.minimizer.ForceConverged(1e-10, 1e-10, 1e-10, 1e-10, 1e-12))
assert opt.run(frame, 1000).converged
assert abs(frame["atoms"]["x"][1] - 1) < 1e-8
assert abs(frame["atoms"]["fy"][1] + 4) < 1e-8
```

The spring pulls the second bead down with force −4. An external support
must exert +4 to keep it there. The Frame reports the spring force.
Only the free components enter the search and convergence test.

With locked coordinates, the spring energy can stay large even when the
remaining motion changes it by less than one floating-point increment.
The default CG search uses the slopes at the start and at a trial point
to estimate where the slope vanishes. For a quadratic energy this gives
the line minimum. CG checks the proposed step against the displacement
cap and the usual Wolfe conditions. A measured energy rise still fails
the decrease test.

Supply all four scalar int32 columns. A 1 locks a component. A 0 leaves it
free unless `atoms.fixed` locks the whole atom. Use unique `atoms.tag`
values and list each selected tag once, in any order. Unlisted atoms
keep just their whole-atom settings. Bond endpoints still use row indices.

Use a single rank, matching Frame and run units, and fixed-cell CG,
L-BFGS, FIRE or steepest descent. Steepest descent needs positive finite
masses on partially mobile atoms. For partial locks use an orthorhombic
box whenever steepest descent or a neighbor list wraps positions.

With a neighbor list, wrapping must leave every locked coordinate
unchanged bit for bit, including all three coordinates of an atom held
by `atoms.fixed`. The driver checks this even for zero iterations.
Use `+0.0` on a periodic lower face at zero because wrapping can turn
`-0.0` into `+0.0`.

Omit `fixed_axes` for cell relaxation, internal coordinates, distance
projection, hopping and MPI launcher runs.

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
for axis, values in zip("xyz", ([0.0, 1.2], [0.0, 0.0], [0.0, 0.0])):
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
np.testing.assert_allclose(frame["atoms"]["x"], [0.0, 1.0], atol=1e-8)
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

`cpu::minimizer::CG` defaults to Polak–Ribière⁺ conjugate gradients.
It publishes the same metrics as `LBFGS`, and is judged by the same
criterion. The only thing that changes is the direction:

$$\beta_k = \max\!\left(0,\; \frac{g_k \cdot (g_k - g_{k-1})}{g_{k-1} \cdot g_{k-1}}\right), \qquad d_k = -g_k + \beta_k d_{k-1}.$$

For Fletcher–Reeves, use $\beta_k=\lVert g_k\rVert^2/\lVert g_{k-1}\rVert^2$.
Select it with `formula=atv.minimizer.CGFormula.fletcher_reeves` in Python.
Both formulas restart along the force if the direction fails to descend.
The default strong Wolfe curvature constant is 0.1 for CG and 0.9 for
L-BFGS. If steepest descent also fails, CG stops with `cg_line_search_failed`.

To swap CG in for L-BFGS, change one line:

```cpp
opt.set_optimizer(cpu::minimizer::CG{/*alpha0=*/0.01});
```

The rest of the driver setup is unchanged.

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
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/0,
                  /*tol=*/1e-6,             // [Hartree]
                  /*max_iter=*/200};

cpu::minimizer::Minimize opt;
opt.set_units("metal");   // eV, Å
opt.set_optimizer(cpu::minimizer::LBFGS{5, /*alpha0=*/0.01, /*max_ls=*/10});
opt.add_criterion(cpu::ForceConverged{
    /*ftol=*/     0.05,   // (eV/Å)
    /*rms_ftol=*/ 0.03,   // (eV/Å)
    /*max_dtol=*/ 0.1,    // (Å)
    /*rms_dtol=*/ 0.05,   // (Å)
    /*etol=*/     1e-3    // (eV)
});
opt.on(minimizer::Phase::force).add(std::move(rhf));
opt.build();

BigInt iters = opt.run(frame, /*max_iter=*/100);
if (opt.converged())
    std::cout << "converged in " << iters << " iterations\n";
else
    std::cout << "stopped: " << opt.stop_reason() << "\n";  // empty ⇒ ran out of budget
```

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
(≤ `max_iter`). Ask `converged()` for success, not the count: a failed line
search also ends the run early. `LBFGS::trace()` holds the per-step record; keep
the optimizer alive with `set_optimizer_ref` to read it.

## Recording the search

Three recorder components are designed for optimization runs.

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
one convention: a record's `step` is the number of completed optimizer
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
search = atv.minimizer.BasinHopping(local, temperature=9252.379273311378, displacement=0.85, seed=3, max_iter=250)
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

For an isolated cluster, leave the Frame without a box. A neighbor list on
the local minimizer then sizes its grid from the atoms, for both the quench
and the escape, and adds no periodic images or walls.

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
local.set_evaluator(atv.potentials.bond.Class2([atv.potentials.bond.Class2Coeff(1, 1.0, 18.0, -32.0, 15.0)]))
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
and reverses the force along that direction. The search is local. Different starting
geometries and initial modes can lead to different saddles. Check the
vibrational modes independently if you need to establish the saddle order.

Here the surface \(V=(x^2-y^2)/2\) has an unstable direction along \(y\).
Start at (0.35, 0.25, 0) Å. In Python the evaluator receives a private copy
of the Frame at each midpoint and endpoint. Fill its energy and all three
physical force columns, including the zero force along \(z\).

```python
import atomiverse as atv
import molpy
import numpy as np


def ridge(point):
    atoms = point["atoms"]
    x, y = atoms["x"], atoms["y"]
    point.meta["energy"] = float(0.5 * (x[0] ** 2 - y[0] ** 2))
    atoms["fx"] = -x
    atoms["fy"] = y.copy()
    atoms["fz"] = np.zeros_like(x)


frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
for axis, value in zip("xyz", [0.35, 0.25, 0.0]):
    atoms.insert(axis, np.array([value]))
frame["atoms"] = atoms
search = atv.path.Dimer(delta=0.01, dR=0.03, max_rotations=12, f_tol=0.02, seed=42)
search.set_evaluator(ridge)
iterations = search.run(frame, max_iter=300)
assert search.converged and search.stop_reason == "dimer_saddle"
print(iterations, frame.meta["energy"], search.max_force)
```

Read the final midpoint from `frame` even if the iteration limit was reached.
The [Dimer API](../api/dynamics.md#dimer-saddle-search) describes the two
force tests and how to restart. For the same calculation in C++, build with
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
    search.set_units("metal");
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

### Fixing Cartesian coordinates in a dimer search

On the surface \(V=-x^2+y^2-3z^2+3z\), the most negative curvature
is along \(z\). Fixing \(z=0\) leaves just one unstable direction,
\(x\). The search rotates and translates in the free plane. The evaluator
still sees every coordinate and returns all three forces.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("tag", np.array([7], dtype=np.int32))
for key, value in zip("xyz", (0.15, 0.20, 0.0), strict=True):
    atoms.insert(key, np.array([value]))
frame["atoms"] = atoms

mask = molpy.Block()
for key, value in zip(("tag", "fixed_x", "fixed_y", "fixed_z"), (7, 0, 0, 1), strict=True):
    mask.insert(key, np.array([value], dtype=np.int32))
frame["fixed_axes"] = mask


def ridge(image):
    sites = image["atoms"]
    x, y, z = (sites[k] for k in "xyz")
    assert z[0] == 0
    image.meta["energy"] = float((-x * x + y * y - 3 * z * z + 3 * z)[0])
    sites["fx"] = 2 * x
    sites["fy"] = -2 * y
    sites["fz"] = 6 * z - 3


search = atv.path.Dimer(seed=42, rot_tol=1e-10, f_tol=1e-10)
search.set_evaluator(ridge)
iterations = search.run(frame, max_iter=20)
assert search.converged and search.max_force < 1e-10
assert frame["atoms"]["fz"][0] == -3.0
```

The midpoint reaches the origin. The force of −3 eV/Å along the locked
axis remains on the Frame. A support would have to supply +3 eV/Å.
To hold an entire atom, set its entry in the int32 `atoms.fixed` column
to 1. The [Dimer API](../api/dynamics.md#dimer-saddle-search) describes
how the masks combine and which norms control convergence.

## Finding a minimum-energy crossing

Use `atomiverse.path.MECP` to minimize the mean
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
        point.meta["energy"] = x * x + y * y + z * z + sign * (x - 1) / 2
        a["fx"] = np.array([-2 * x - sign / 2])
        a["fy"] = np.array([-2 * y])
        a["fz"] = np.array([-2 * z])

    return evaluate


search = MECP(gap_tol=1e-10, force_tol=1e-10, max_step=0.2, memory=8)
search.surface_a.set_evaluator(surface(1))
search.surface_b.set_evaluator(surface(-1))
updates = search.run(frame, max_iter=20)
assert search.converged
print(updates, frame["atoms"]["x"][0], search.energy_a, search.energy_b)
```

A surface takes a function, a force-field term, or a method such as `AM1`.
Give a pair term its neighbor list with `search.surface_a.set_neighbor(...)`.
Every call of a function receives a new copy of the input Frame at the trial
geometry. Write a finite energy and all three physical force columns in the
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
An evaluator error at a trial point sets `trial_error` and propagates the exception after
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
`cpu::BondHarmonic`, add a neighbor list with `set_neighbor`, and you have a
force-field minimization. The optimizer does not know the difference, and the
convergence tolerances stay in the same units.

If you came here from [Comparing Models](ch15-cross-method.md), the symmetry is
worth pausing on. The same concrete method plugs into either driver:

```cpp
// Geometry optimization (Optimize loop)
cpu::minimizer::Minimize opt;
opt.set_units("metal");
opt.set_optimizer(cpu::minimizer::LBFGS{5, 0.01, 10});
opt.on(minimizer::Phase::force).add(cpu::scf::RHF{basis});

// Ab initio molecular dynamics (Dynamics loop)
cpu::md::MD                sim;
sim.set_units("metal");                                       // eV, Å, ps, K
sim.set_integrator(cpu::md::VelocityVerlet{0.0005});
sim.set_thermostat(cpu::md::NoseHoover{300.0, 0.1, 0.0005});
cpu::scf::RHF              rhf{basis};
rhf.set_predictor(3);
sim.on(md::Phase::force).add(std::move(rhf));
```

Two drivers, one evaluator.

## Questions for reflection

Why does a small energy change not guarantee a small force? Which additional calculation distinguishes a stationary saddle from a local minimum?
