# Weighted CHARMM chains against LAMMPS

Build `atv_perf` with `ATV_BUILD_BENCHMARKS=ON`, MD and OpenMP. Use Python
3.11 or later with the LAMMPS 22 July 2025 Python module and the OPENMP,
MOLECULE and EXTRA-MOLECULE packages. From the repository root run

```sh
OMP_NUM_THREADS=8 python benchmarks/compare/charmm-weighted-14-lammps/compare.py "$BUILD/bin/atv_perf"
```

The script alternates five fresh `md.charmm-cpu` and LAMMPS runs. Each uses
one process and eight threads. Each JSON timing record gives seconds for
20 velocity Verlet steps after 20 warmup steps. Compare the minimum
`t_s` with the minimum `t_oracle_s` from the same invocation. The setup,
snapshot and switching check are outside both timers.

The liquid contains 11,664 four-site chains (46,656 atoms) at reduced
density 0.8. Both runs start at rest with unit masses, alternating charges
of magnitude 0.25, a timestep of 0.00001, cutoff 3 and skin 0.3. They
compute energy and the six stress components each step. The ordinary LJ
energy is unshifted. All three bonded shells are excluded from ordinary
interactions. A full-weight CHARMM record supplies the endpoint with
LJ epsilon 0.5 and sigma 1. LAMMPS uses zero angular stiffness on this
record and a separate Fourier term to express the 0.2 radian phase.

The script checks the initial potential energy and every force component
by atom tag, then the final potential energy of each run. The tolerance
is 1e-8 relative with 1e-12 absolute for exact zero forces. A separate
40-step replay checks the largest ordinary pair distance inside the
cutoff at each step. Entering the LAMMPS switch at 2.999999 invalidates
the comparison with the sharp cutoff. See the [weighted replay](../../../regressions/forcefield/charmm-weighted-14/REFERENCE.md)
for component energies, extensive virials and negative controls.
