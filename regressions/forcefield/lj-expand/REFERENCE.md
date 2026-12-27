# Expanded Lennard-Jones dimers

Run `python tools/lammps_oracle/pin_lj_expand.py` with single-rank LAMMPS
20250722 to regenerate `lammps.jsonl`. The script fills
`tools/lammps_oracle/inputs/radial/in.dimer` in LJ units with atom 1 at
(origin, 4, 4) and atom 2 at end. Parameters are epsilon, sigma, delta,
nominal cutoff and shift flag. Tail corrections are off.

Compare each total energy, force (tag then xyz) and extensive virial
(xx, yy, zz, xy, xz, yz) independently at 1e-8 relative. Require exact
zeros for zero references, including all components at and outside the cutoff.

Run `python regressions/forcefield/lj-expand/replay.py` with the installed
package. The script sorts forces by tag after `MD.run(frame, 0)` and checks
that toggling the shift preserves forces and virials. Add `--zero-delta`
to deliberately remove the displacement. The first oblique pair must fail.

The reference is LAMMPS stable_22Jul2025_update4,
`src/pair_lj_expand.cpp`, functions `coeff`, `init_one`, `compute` and
`single`. For one type with unit pair weights, let $R=c+\delta$,
$s=r-\delta$ and $q=(\sigma/s)^6$. Below the physical cutoff $R$,
the pair energy is $4\epsilon q(q-1)-E_0$. For shift yes, $E_0$
is ordinary LJ at $R$, even though the pair uses $s$. For shift no
it is zero. The offset leaves the derivative unchanged.

The CPU walk masks on $r^2<R^2$. The ordinary LJ kernel at $s^2$
returns a force coefficient divided by $s^2$. Multiplying by $s/r$
gives $24\epsilon q(2q-1)/(sr)$, including the sign when $s<0$.
Multiply by the physical separation vector for force and use the same
vector for the virial. Work is linear in the half-list entries with a
covering list and quadratic in atom count for the minimum-image fallback.

For the liquid comparison run
`OMP_NUM_THREADS=1 python -m benchmarks.compare.lj-expand.bulk` with both
packages installed. It equilibrates an FCC start at density 0.8 and compares
five alternating NVE runs from the same positions and velocities. Each
timed call includes initialization and 100 Verlet steps. The neighbor skin is 0.3
and both programs check displacement every step.
