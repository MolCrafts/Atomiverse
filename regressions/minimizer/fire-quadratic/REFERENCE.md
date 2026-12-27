# FIRE 1.0 on axial harmonic bonds

Analytic reference for the public Minimize driver with BondHarmonic in
metal units. The algorithm citation is Bitzek et al., *Phys. Rev. Lett.*
**97**, 170201 (2006), DOI 10.1103/PhysRevLett.97.170201. The checkpoints
below follow from the unit-mass kick and drift, with mixing before the kick.

The atoms sit at x = 16 ± (2 + q) Å in a 64 Å cube. The bonds lie at
y = 16 and 32 Å, z = 16 Å. With equilibrium length 4 Å, the stretch is
2q. The energy is 4Kq² eV and differentiating with respect to the right
atom's x gives force −4Kq eV/Å. The left force is opposite and all
transverse components vanish. K is in eV/Å².

For a single bond, aligned mixing leaves the right pseudo-velocity u
unchanged. In pseudo-time units the kick adds −4Khq to u and the drift
adds h times the new u to q. Thus the transfer matrix on (q,u) is

    M(h) = [ 1−4Kh²   h ]
           [ −4Kh     1 ]

For K = 1 the first three states are successive left products of
M(1/4), M(1/4), M(3/8) on (1,0). The first kick starts cold, the second
has one positive power and the third exceeds n_min = 1. The third move
crosses equilibrium, so the fourth state is M(3/16) on (−133/256,0).
A cap of 1/8 instead truncates the first drift of −1/4 to −1/8.

For K = (1,4) and cap 15/16, the first kick gives u = (−1,−4).
Only the second drift clips, giving q = (3/4,1/16) and F = (−3,−1).
The mirrored atoms double both squared norms, so V/G = R = √(17/10).
With mixing 1/2 the next drift is (u/2 + RF/2 + F/4)/4.
Both magnitudes are below the cap. The resulting offsets are
(7/16 − 3R/8, −1/2 − R/8). Clipping the stored velocity would change R.

Run `python3 -B pin.py input.json` in this directory. The fixed products
use rational arithmetic up to the radical. The offline output was

```text
Python 3.12.16 {'units': 'metal', 'r0': 4, 'q0': 1, 'K': [1, 4], 'dt0': '1/4', 'dt_max': '3/8', 'n_min': 1, 'f_inc': '3/2', 'f_dec': '1/2', 'alpha0': '1/2', 'f_alpha': '1/2', 'cg_alpha': '1/128', 'cg_stops': [31, 32, 33, 35, 63, 64, 65], 'caps': ['0', '1/8', '15/16']}
free 0 q 1 E 4 Fx_right -4
free 1 q 3/4 E 9/4 Fx_right -3
free 2 q 5/16 E 25/64 Fx_right -5/4
free 3 q -133/256 E 17689/16384 Fx_right 133/64
free 4 q -7315/16384 E 53509225/67108864 Fx_right 7315/4096
small 0 q 1 E 4 Fx_right -4
small 1 q 7/8 E 49/16 Fx_right -7/2
mixed 0 q 1 1 E 20 Fx_right -4 -16
mixed 1 q 3/4 1/16 E 37/16 Fx_right -3 -1
mixed 2 q -0.05144018039019871 -0.6629800601300662 E 7.043265330715363 Fx_right 0.20576072156079483 10.607680962081059
```

Compile `replay.cpp` as a standalone C++20 client linked to `atomiverse`
with MINIMIZER enabled. Run without arguments. Each prefix starts on a
fresh Frame. FP64 relative tolerance is 1e-9 for coordinates, forces,
energy and trace metrics, with exact zeros and unchanged velocities.
Max force uses the largest atom norm and max displacement the largest
absolute component. Both RMS values divide the squared sum by 3N.
Energy change starts at 1e30 then uses consecutive absolute differences.
Default criteria exhaust the budgets. A separate four-move run with
thresholds (2,1,1,1,2) must stop at move two with force_converged.

For CUDA, compile the same client as CUDA C++20 with `FIRE_CUDA` defined.
On both backends a neutral criterion checks consecutive zero-based indices
and samples the last published metrics. Require exactly one poll per completed
move, including the terminal move, and no poll for the initial evaluation.
The CPU trace independently checks every checkpoint.
Independent prefix runs cover each checkpoint without requiring a device
optimizer to keep a trajectory. Both clients also check the extensive
virial in eV. Each bond contributes (4 + 2q) times the right force to
xx and zero to the five other components.

The CUDA move uses three kernels and O(N) work and storage. Each block
sums (F·v, v·v, F·F) and adds its totals to the same three scalars. This
gives one power decision and one norm ratio for all atoms. A single
thread computes coefficients (1−α, α|v|/|F|) before updating α and h.
On reversal the coefficients are (0,0) and h shrinks. A cold start keeps
h. Each atom applies the coefficients to (v,F), adds hF, saves that
velocity and clips only the drift h v. Periodic wrapping updates image
counts. The CUDA replay also runs the early stop with a host-only sampler.

### Device decisions and bounded trace transfers

The policy sampler counts completed moves on device, verifies consecutive
indices and retains the last metrics. Its host-only counterpart takes the
synchronous path. Both must return the same two-move state. Each active
move reduces the four force and displacement statistics, normalizes by
the mobile degrees of freedom and differences consecutive energies before
the registered policies vote. Success requires at least one requirement,
every requirement satisfied and no stop. The first stop overrides a success.
A terminal vote disables all subsequent moves, including force initialization,
neighbor updates and trial evaluation. Invalid capture tickets retire without
recording. With device policies and predicate-aware components, the driver
admits at most two chunks of 32 moves each. A host-only criterion or
component without predicate support selects synchronous polling.

CG, steepest descent and L-BFGS append one record per active move to a
32-record device block. Each chunk, including a partial tail, copies the
enable word and any trace block asynchronously to pinned memory. The
stream resets the device count and calls one host function to append the
written prefix and retire the chunk. FIRE needs only the word. Stream
order protects slot reuse. The producer waits on a host condition variable
only at a full window. A terminal word or delivery error closes admission.
Final retrieval reports the device verdict or raises the error. Control
storage costs O(number of criteria + 1), retained records O(completed moves).

For stop s and budget B, let C = `32 * ceil(s / 32)`. The replay requires
exactly `min(B, C)` or `min(B, C + 32)` submissions. The host finishes
the admitted chunk and may admit one more before the terminal callback.
Only the budget can shorten a chunk. For s = 35, a budget of 35 requires
35 submissions, while budgets of 100 and 2^40 allow only 64 or 96.

### Fixed-step CG convergence

Use the same single bond with K = 1 and PR+ at α = 1/128 Å²/eV.
The gradient shrinks along its original axis, so the PR numerator is
negative and β clips to zero. Thus q_j = (31/32)^j. Set the maximum-force
threshold halfway between 4q_(j−1) and 4q_j, with the other thresholds 10.
The force and displacement maxima are 4q_j and q_(j−1) − q_j.
Divide each by √3 for RMS. The energy, virial, first energy sentinel and
successive energy differences follow the FIRE formulas above. The same
FP64 limits apply to every trace row and final state, including exact zeros.

Run `python -B pin.py input.json` in this directory. The additional rows are

```text
Python 3.12.16 CG 31 ftol 1.519049871260633 q 0.3737344921355526 E 0.5587098824472776 Fx_right -1.4949379685422104
Python 3.12.16 CG 32 ftol 1.4715795627837382 q 0.3620552892563166 E 0.5243361299139002 Fx_right -1.4482211570252663
Python 3.12.16 CG 33 ftol 1.4255927014467464 q 0.3507410614670567 E 0.4920771687961505 Fx_right -1.4029642458682268
Python 3.12.16 CG 35 ftol 1.3378853379788314 q 0.32916226569320456 E 0.43339118862513515 Fx_right -1.3166490627728182
Python 3.12.16 CG 63 ftol 0.5499800405340389 q 0.13531254965520007 E 0.07323794437676392 Fx_right -0.5412501986208003
Python 3.12.16 CG 64 ftol 0.5327931642673502 q 0.13108403247847505 E 0.06873209428327161 Fx_right -0.5243361299139002
Python 3.12.16 CG 65 ftol 0.5161433778839956 q 0.1269876564635227 E 0.06450345957639064 Fx_right -0.5079506258540908
```

Run the same `replay.cpp` clients with budgets j, 100 and 2^40 twice
on fresh frames with the same driver. The CUDA replay also runs fixed-step
CPU CG from each initial frame and compares termination, coordinates, forces,
energy, all six virial components and every trace field directly at the same
FP64 tolerance. Compile `control.cu` as a standalone
CUDA C++20 client linked to `atomiverse` and run without arguments.
It checks explicit Stop independently of convergence, including partial
tails, precedence, host overrides, capture cadence and forced final output.
For each finite test budget of 35, 67, 96, 99 and 100 moves, a separate
run places the stop one move beyond the budget. It requires consecutive
submissions for the entire budget, a complete trace and no stop reason.
A separate continuing run injects a submission error after 96 moves to
check trace delivery through shutdown.

L-BFGS uses the same gate around trials. From the saved origin x and slope
g·d, test E(x + αd) − E(x) ≤ c₁α g·d. A rejection contracts α and recomputes
the wrapped position from x. On failure the optimizer restores the saved
images, coordinates, force words and scalar bundle. The snapshot costs O(N)
work and storage. The pair ring and cluster tile traversal are unchanged.

The FIRE sampler counts every submitted index on the host separately
from enabled device polls. For a stop at move two, budget four submits
four moves and budget 2^40 submits 32 or 64. Both require two polls.
As a negative control, add 64 to the observed submission count in
`replay.cpp`. The submission check must fail even with the correct energy.

### OpenMM force and energy pins

From the repository root, regenerate the prescribed geometries' results with

```sh
python3 -B tools/openmm_oracle/pin_cell_relax.py tools/openmm_oracle/inputs/fire_quadratic.json > regressions/minimizer/fire-quadratic/openmm.jsonl
```

OpenMM Reference evaluates each bond separately at the archived offsets
without stepping the integrator. Its harmonic coefficient is
200 K × 96.48533212331002 kJ/mol/nm² for the half-spring convention.
The replay sums bond energies and concatenates forces in atom order.
It checks these pins against the analytic states before running either
driver. OpenMM checks the force law. The transfer matrices determine the
trajectory.

### Public Python replay

With molpy and a Python build including MINIMIZER, run these commands in
this directory.

```sh
python3 -B pin.py input.json
python3 -B replay.py
```

Add `--cuda` to `replay.py` on a double-precision CUDA build to check
the same prefixes against CPU and both references. Each JSON record names
the device. In a scratch build set `fire.max_step = 0` in `bind_cuda.cu`
to check that small move one fails after the free path passes.

Checkpoint order, counts and termination checks also run under `python -O`.
Compare the ten free, small and mixed lines with the first output block
above. The replay reads their archived offsets and calls
`Minimize(device="cpu", units="metal").run(frame, budget)` on fresh frames.
It emits one JSON record per prefix with the termination result, actual
values, targets and absolute errors. The initial evaluation costs zero
moves. Free move four tests the first reset. Mixed move two tests global
mixing after clipping only the stiff bond's drift.

The atom columns give xyz in Å and forces in eV/Å. Frame metadata
`energy` and `stress` give the total energy and six extensive virial
components in eV, with xx first. The relative limit is 1e-9 per component
with zero absolute tolerance. All values must be finite. Physical velocities
(0.125, −0.25, 0.5) Å/ps must stay unchanged. Budget exhaustion gives
`converged=False` and an empty reason. With `ForceConverged(2, 1, 1, 1, 2)`,
budgets 4 and 2^40 must both return the complete free move-two state with
`converged=True` and reason `force_converged`. Use the C++ client for
criterion poll counts and trace fields.

For a negative control, rebuild the extension in a scratch copy after
changing the mixing scale in `FIRE::launch` in `src/cpu/minimize/fire.cpp`
to use each atom's own velocity and force norms. Run the same replay.
The free and small prefixes and mixed moves zero and one must pass before
the coordinates fail at mixed move two.
