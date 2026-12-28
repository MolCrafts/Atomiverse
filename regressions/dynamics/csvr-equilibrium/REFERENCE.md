# Equilibrium kinetic energy under CSVR

Run from the repository root with one OpenMP thread and one rank.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B tools/lammps_oracle/pin_csvr.py > equilibrium.jsonl
python -B -m benchmarks.compare.csvr.compare equilibrium.jsonl
```

The first command needs LAMMPS 20250722 with EXTRA-FIX. The second uses
Atomiverse and molpy. The oracle deck is
`tools/lammps_oracle/inputs/csvr/in.equilibrium`. The pin script supplies
the same explicit particle arrays to LAMMPS that the comparison passes to
a fresh molpy Frame. Both use periodic reduced LJ units, Velocity Verlet,
zero forces, T = 1, dt = 0.002 and damping time 0.010.

## Protocol fixed before sampling

The first eight atoms have mass 1 and type 1, the rest mass 2 and type 2.
Opposite velocities cancel pairwise. A thermostats all 16 atoms. B adds
drift (0.5, −0.25, 0.125) to type 2 and thermostats only those eight atoms
relative to their center of mass. Measure K = Σ m |v − u|² / 2 after
rescaling, with u zero in A and the mass-weighted group velocity in B.
LAMMPS evaluates variable `K` after each sampled run as half the trace
of a separate kinetic tensor (`compute sample all temp` in A and
`compute sample hot temp/com` in B). This avoids the thermostat's cached
pre-rescaling temperature. Atomiverse uses the returned Frame velocities.

| Case | f = 3Nᵍ − 3 | Exact mean | Exact variance | LAMMPS first seed | CPU first seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 45 | 22.5 | 22.5 | 10001 | 30001 |
| B | 21 | 10.5 | 10.5 | 20001 | 40001 |

Bussi, Donadio and Parrinello, JCP **126**, 014101 (2007), Eq. A7,
gives the squared norm of a Gaussian vector with persistence √c,
c = exp(−dt/τ). Hence K has stationary law Gamma(f/2, 1) and its lag-j
correlation is c^j. LAMMPS implements the draw in
`EXTRA-FIX/fix_temp_csvr.cpp` (end_of_step, resamplekin, sumnoises, gamdev)
and the temperature in `compute_temp.cpp` and `compute_temp_com.cpp`.
RanMars and Atomiverse's counter generator give different paths.

For each engine and case add b = 0…63 to the first seed. Each block starts
fresh, discards 200 steps (40τ), then continues uninterrupted between
128 measurements at steps 300, 400, …, 13000 (correlation exp(−20)).
Keep every block. For each block estimate the mean and sample variance
(ddof 1). For each statistic report the mean across blocks and SE equal
to their sample standard deviation divided by 8. Require each engine
within five of its own SE of the exact value and their difference within
five times the quadrature sum of their SEs. Reject incomplete samples,
nonfinite values and zero uncertainty.

## Archived LAMMPS 20250722 output

[The JSON Lines pin](equilibrium.jsonl) contains all 128 blocks in seed
order. Each line pairs the measured K array with its step array. To use
it without installing LAMMPS, run the following from the root.

```sh
OMP_NUM_THREADS=1 python -B -m benchmarks.compare.csvr.compare regressions/dynamics/csvr-equilibrium/equilibrium.jsonl
```

| Case | LAMMPS mean ± SE | LAMMPS variance ± SE |
| --- | ---: | ---: |
| A | 22.50604042 ± 0.04786384 | 22.15867971 ± 0.29994686 |
| B | 10.47636281 ± 0.03557252 | 10.64300146 ± 0.19289286 |

The comparison uses `MD(device="cpu", units="lj")` and
`CSVR(1.0, 0.010, 0.002, seed)`, adding `types=[2], bias="com"` for B.
It checks the accumulated step count from `MD.profile()` while continuing
the same unedited Frame. This force-free check complements the separate
[constrained mixture](../shake-csvr/REFERENCE.md).

For timing, install both packages in one environment and run
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m benchmarks.compare.csvr.compare --timing`.
This uses the Berendsen benchmark's equilibrated 50,000-atom liquid
at density 0.8442. Alternating tags have types 1 and 2, all with unit
mass and identical shifted LJ interactions (ε = σ = 1, cutoff 2.5,
skin 0.3). Each trial starts fresh, warms up for 20 steps and times
100 more with seed 7311 and the same thermostat settings as above.
Each pair in the trials array lists CPU seconds then LAMMPS seconds.

## Ramps and continuation

The C++ client uses the same A and B inputs. For each case heat from 0.5 to
2 and cool from 2 to 0.5 with `set_T_stop` and `set_run_span(0, 16)`.
The first update has index 0 and the seventeenth has index 16. Measure
after 8 and 17 updates in chunks of 7, 1 and 9. Compare the last K with
one uninterrupted run. For each direction use seeds 50001 through 50512
in 64 consecutive independent blocks of eight trajectories. Require the
block mean and unbiased variance averaged over blocks to lie within five
block standard errors of the following predictions at both observations.

For independent standard normal R and chi-square S with f−1 degrees of
freedom, let q = (1−c)T/2 at each update. Equation A7 gives
K′ = (√(cK) + √q R)² + qS. Conditional mean and variance are cK + fq
and 4cKq + 2fq². Starting at the measured initial K with zero variance,
propagate V′ = c²V + 4cqM + 2fq² and M′ = cM + fq. This costs constant
work per update and requires no equilibrium assumption during a ramp.
All paired K checks use 1e-9 relative error in FP64, exact at zero.

The CPU strong-coupling case uses the drifting type-2 pair among four
atoms, f = 3, seed 99, dt = 1, τ = 0.1 and T = 0.8. Over 40000 consecutive
updates require mean 1.2 within 3% and population variance 0.96 within 8%.

Configure the MD build with
`-DCMAKE_PROJECT_Atomiverse_INCLUDE="$PWD/regressions/dynamics/csvr-equilibrium/replay.cmake"`.
Build target `csvr_replay` and, for CUDA, `csvr_replay_cuda`. With the
executables on PATH run from the repository root.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
csvr_replay strong
csvr_replay cpu > cpu.txt
csvr_replay_cuda cuda > cuda.txt
python regressions/dynamics/csvr-equilibrium/check.py cpu.txt cuda.txt
pin=regressions/dynamics/csvr-equilibrium/equilibrium.jsonl
python -m benchmarks.compare.csvr.compare "$pin" --cpu-samples cpu.npz
python -m benchmarks.compare.csvr.compare "$pin" --device cuda --cpu-samples cpu.npz
```

For a CPU-only run omit the CUDA commands and the second file argument
to `check.py`. CUDA samples run serially in one process with graphs enabled.
Each sample must match the same seed and completed step on CPU. The
separate split-run Python test enables component profiling to check step
counts directly on both devices.
