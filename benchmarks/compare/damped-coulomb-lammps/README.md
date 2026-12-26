# Damped Coulomb NVE comparison

Use one Python environment with Atomiverse, molpy, NumPy and the LAMMPS
22 July 2025 Python module. Run from the repository root.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ATV_LOG_LEVEL=warn python benchmarks/compare/damped-coulomb-lammps/compare.py | grep '^{'
```

Each trial starts from the same 48,668 displaced FCC sites at density 0.8
in a periodic cube, with shuffled ±1 charges, unit masses and no bonds.
Both drivers use LJ units, velocity Verlet, timestep 0.002, damping 0.85,
cutoff 3.5 and skin 0.3. Check displacement each step and tally energy
and virial every step. Time the public run call for 20 steps, including
initial force and neighbor setup. The Python Frame exchange is included.
Each style has one warm-up per engine followed by five alternating pairs.
The JSON records give the CPU and LAMMPS seconds in that order for each
trial, their minima and the host load. Final potential energies must agree
within 1e−8 relative. See the archived damped-coulomb replay for individual
force and virial checks.
