# Uniform vector gravity

## External reference

LAMMPS stable_22Jul2025 (Python library version 20250722), `src/fix_gravity.cpp`
functions `set_acceleration`, `setup`, `post_force` and `compute_scalar`.
The input template is `tools/lammps_oracle/inputs/gravity/in.gravity`.
From the repository root with the corresponding Python packages, run

```sh
python tools/lammps_oracle/pin_gravity.py > regressions/md/gravity/lammps-20250722.jsonl
python regressions/md/gravity/proof.py
```

The JSON lines store tag-ordered snapshots, with `gravity` from `f_grav` and
`pe` from total potential energy with `fix_modify grav energy yes` and
`thermo_modify norm no`. Both are extensive. The additive row includes a
second field in PE only. The axial LJ row gives 7.75 for both energies and
forces (0, 0, −0.25) and (0, 0, −1). The metal single point gives
1.3030000000000008 eV with forces (0.15, −0.2, 0) and (0.6, −0.8, 0) in eV/Å.

For signed strength \(g\) in force per mass and direction \(d\), set
\(b=g d/\|d\|\) once. Scale by the largest absolute component before
normalization to avoid overflow. A single linear pass over owned atoms adds
\(m_i b\) to each requested force and reduces \(-\sum_i m_i b\cdot x_i\)
in FP64. No virial is added. Stored coordinates ignore image counters.
Velocity Verlet applies the unit conversion to force divided by mass.
In LJ units both masses gain (0.0075, −0.01, 0) in velocity per 0.05 step.

Compare all force, velocity, position and energy entries at relative
tolerance 1e-8, absolute tolerance zero, including exact inactive axes.
Tags and images must match. The LJ trajectory crosses x = 10 on step one.
The small skin forces a rebuild each drift to match LAMMPS remapping.
The step-one energy is 2.783859375 and both the continuous and split
four-step records give 2.7217499999999997. Negating the field in the replay
must fail on the axial row.

## Timing protocol

In a scratch directory run `benchmarks/compare/gravity/bulk.py prepare`
with the LAMMPS interpreter, then alternate `cpu` and `lammps` modes
five times with one thread each. Use the same script with `--isolated`
on each timed mode to omit pair interactions and periodic remapping.
The shared initial snapshot contains 48,668 atoms of masses 1 and 2 at
LJ density 0.8 after 300 Langevin steps. Both runs warm up with zero
steps, then time one public call for 40 NVE steps of 0.002 with gravity
0.01 along (3, −4, 0). The liquid uses unshifted LJ with unit parameters,
cutoff 2.5, skin 0.3 and displacement checks each step.
