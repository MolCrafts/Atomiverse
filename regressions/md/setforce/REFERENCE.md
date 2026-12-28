# Constant component replacement in Verlet

LAMMPS 22 Jul 2025 (20250722), one rank, LJ units. From the repository root
run the first command with the LAMMPS Python module and the second with
Atomiverse and molpy.

```sh
python tools/lammps_oracle/pin_setforce.py > regressions/md/setforce/lammps.jsonl
python benchmarks/compare/setforce/replay.py
```

The [deck](../../../tools/lammps_oracle/inputs/setforce/in.setforce) uses
four moving atoms, three occupied types and one empty type. The pin inserts
each constant or NULL combination and a no-fix control. Each JSON line
records an initial or completed step, with x, v and f in tag order, extensive
PE and pair pressure times volume (xx, yy, zz, xy, xz, yz). The three
original_force entries come from f_hold[1] through f_hold[3].

[FixSetForce::setup, post_force and compute_vector](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/fix_setforce.cpp)
define the observable. On one rank the incoming sum is simply the sum over
selected owned rows. A single linear pass reduces all three components
before writing the enabled axes, with one force triple per thread.
The public replay checks startup, two single steps and a separate two-step
run at relative tolerance 1e-8 with zero absolute tolerance. It checks
unmodified initial components exactly against the control, and zero-force
drift against x(0) + v(0)t.

For throughput use the equilibrated 48,668-atom liquid from
`benchmarks.compare.gravity.bulk prepare` and the paired functions in
`benchmarks.compare.viscous.bulk`. Pass `FixSetForce(0, None, -0.1, type_id=1)`
as evaluator and `group selected type 1` followed by
`fix replace selected setforce 0 NULL -0.1` as the LAMMPS commands.
Use identical starting arrays, one thread, 40 steps of 0.002, density 0.8,
cutoff 2.5 and skin 0.3.
