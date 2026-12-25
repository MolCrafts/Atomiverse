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
Python 3.12.16 {'units': 'metal', 'r0': 4, 'q0': 1, 'K': [1, 4], 'dt0': '1/4', 'dt_max': '3/8', 'n_min': 1, 'f_inc': '3/2', 'f_dec': '1/2', 'alpha0': '1/2', 'f_alpha': '1/2', 'caps': ['0', '1/8', '15/16']}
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
submits every budgeted move and reads the verdict only at final retrieval.
A host-only criterion or a component without predicate support selects
synchronous polling. Trace length never selects that path.

CG, steepest descent and L-BFGS append one record per active move to a
32-record device block. Every 32 submissions and at a partial tail, the
stream copies the block asynchronously to pinned memory, runs a callback
that appends the written prefix to the host trace, then resets the device
count. Stream ordering protects reuse of both blocks. The callback receives
no votes. FIRE needs neither block. Control and staging storage is
O(number of criteria + 1), and retained host records cost O(completed moves).
Launch work remains proportional to the requested budget even on early stop.

Compile `control.cu` as a standalone CUDA C++20 client linked to `atomiverse`.
Run it without arguments to check stops at 31, 32, 33 and 35 across repeated
96- and 99-move submissions, stop precedence, host overrides and retirement
of inactive capture tickets. It also requests 2^40 moves and injects a
submission error after 96 to check that the device policy stays active and
the completed trace survives teardown. The optional `--wide` replay also submits 2^40
moves per run and is impractical for routine verification. The isolated
`Batch` unit exercises indices across 2^40 directly.

L-BFGS uses the same gate around trials. From the saved origin x and slope
g·d, test E(x + αd) − E(x) ≤ c₁α g·d. A rejection contracts α and recomputes
the wrapped position from x. On failure the optimizer restores the saved
images, coordinates, force words and scalar bundle. The snapshot costs O(N)
work and storage. The pair ring and cluster tile traversal are unchanged.
