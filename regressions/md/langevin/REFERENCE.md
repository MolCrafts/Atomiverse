# md/langevin

Archived cases are replayed separately. The Brownian source remains historical evidence.


## Reference — free Brownian Einstein diffusion

\[
\langle r^2\rangle = 6Dt \quad (3D).
\]

- Einstein (1905); Allen & Tildesley, *Computer Simulation of Liquids*

Gate: measured MSD / (6Dt) ∈ [0.7, 1.3] for 50 free particles, D=0.02 Å²/fs,
dt=0.5 fs, 2000 steps.

## Ordinary Verlet with translational Langevin drag

LAMMPS stable_22Jul2025, one rank, LJ units. See `src/verlet.cpp`
(`Verlet::run`), `src/fix_nve.cpp` (initial and final integration) and
`src/fix_langevin.cpp` (`init`, `setup`, `post_force_templated`).
At setup use the input velocity. Later use the drift velocity
$v^*=v-\Delta t F/(2m)$ recovered from the final half-kick.
The thermostat adds $-mv^*/\tau$ to the force and leaves PE unchanged.
Compare setup drag by subtraction and both trajectories at steps 0, 1, 3,
7 and 12, including PE, KE and all tag-ordered x, v, f components.
Use relative error at most 1e-8 (1e-12 absolute only for exact zeros).
For constant positive temperature compare 0+3+4+5 steps on one Frame at
every boundary with fresh prefixes at 1e-9 relative, same zero rule.
Reject a 10% damping change and a corrupted intermediate force.

For 4096 free unit masses, T = 1, damping time 1 and dt = 0.004, pool
LAMMPS seeds 12345–12352 and Atomiverse seeds 23456–23463 separately.
LAMMPS uses centered uniform draws with variance 1/12 scaled by
$\sqrt(24T/\Delta t)$ and Atomiverse uses tagged standard normals scaled
by $\sqrt(2T/\Delta t)$. At steps 0, 1, 2 and 12 use
$z=(F+v^*)/\sqrt{2T/\Delta t}$. Require distinct draws and, for
M = 98304 components per checkpoint, absolute mean and adjacent Pearson
correlations (0–1, 1–2) at most $5/\sqrt M$, second moment within
$5\sqrt{2/M}$ of one. Independent-engine differences have the same
bounds multiplied by $\sqrt 2$. Temperature ramps are outside this check.

For a separate real-unit Langevin check use the Brownian case's particle
count, D, dt, duration and pooled interval above, with unit mass, zero
initial velocities and damping time 10 fs. Integrating the exponential
velocity autocorrelation gives $D=k_B T\tau/(m\,\mathrm{mvv2e})$.
Solve for T and measure displacement at 100 damping times.
