# Implicit TIP4P with cutoff electrostatics

The external reference is single-rank LAMMPS 22 Jul 2025 (20250722),
`units lj`, `pair_style lj/cut/tip4p/cut`. Reproduce from the repository root
with the LAMMPS Python module and MOLECULE package.

```sh
python -B tools/lammps_oracle/pin_tip4p_cut.py > regressions/forcefield/tip4p-cut/lammps.jsonl
```

Each line in `lammps.jsonl` records the version, case, `evdwl`, `ecoul` and
25 values from `run 0`. They are total potential energy (`pe`), Cartesian
forces in increasing tag order, then `c_pv[1..6] * vol / nktv2p` in
xx, yy, zz, xy, xz, yz order. For example, the first line gives
`pe = 0.014338345912640868`. Normalization and kinetic pressure are off.

Compile `tip4p.cpp` as C++20 linked to `atomiverse` and run with
`tools/lammps_oracle/inputs/tip4p_cut/cases` on standard input.
Compare each value by case with relative tolerance 1e-8 against LAMMPS.
Require exact zeros for the hydrogen forces when only LJ contributes.
The FP64 backend comparison uses 1e-9 relative to CPU.

## Inputs and cutoff checks

The same directory contains `in.water` and `data.water`. Each row in
`cases` supplies the name, second water's x translation, charge displacement,
LJ and Coulomb cutoffs, O–O well depth, O and H charges, and 1–2 and 1–3
weights. The two waters have no 1–4 pairs. Bond and angle stiffnesses
vanish. The equilibrium geometry fixes the M-site coefficient even when
the instantaneous bonds are distorted.

The shuffled atoms occupy a periodic cell with edge lengths 16 along the
diagonal and yz tilt 1.25. Both O–H bonds of the first water cross the
x face. The shortest face spacing exceeds twice the maximum neighbor
reach including skin. The cases isolate shifted O–O LJ and electrostatics,
set the displacement to zero and compare excluded with fractional shells.
In `inside`, O–O exceeds 3 even with the 0.1 skin added to that cutoff,
but M–M lies inside 3. In `outside`, translating the second water puts
O–O inside 3.3 while M–M exceeds 3.3.

## Force and virial

See LAMMPS stable_22Jul2025, `src/MOLECULE/pair_lj_cut_tip4p_cut.cpp`,
`init_style`, `init_one`, `compute_newsite` and `compute`. With equilibrium
bond length b and angle θ, α = d / (b cos(θ/2)). The nearest hydrogen
images give M = (1−α) O + α (H1 + H2)/2. The same weights distribute
the charge force. Their weighted position sum is M, so summing the
redistributed atomic virials gives the charge-site separation times
the site force. Add the physical O–O separation times the LJ force
once per pair. Updating sites and traversing a half list costs linear
work in the number of atoms plus listed pairs.

## Single-GPU replay

Compile the same client as CUDA C++20 with `TIP4P_CUDA` defined.
The packed neighbor tiles are shared by two passes. The LJ pass writes
directly to the Frame. The electrostatic pass first checks the physical
distance against the Coulomb cutoff plus 2d, then uses the minimum-image
physical displacement plus (M−O) of j minus (M−O) of i for the strict
site cutoff, force and virial. Non-oxygen offsets are zero. A thread per
Frame row adds its share of the fixed-point charge forces using the
oxygen row resolved from tags at setup. The two passes cost linear work
in the packed tile count for bounded bond shells, plus linear work and
scratch space in atom count for site placement and redistribution.

## Python replay

From the repository root with Atomiverse and molpy installed, run
`python -B regressions/forcefield/tip4p-cut/replay.py` for CPU. With a
double-precision CUDA build, append `--device cuda` to evaluate each
case on both devices and check all 25 components against LAMMPS and
against CPU, with zero absolute tolerance. The client reads
the shuffled atoms from the LAMMPS deck, converts topology tags to row
indices and sorts the returned forces by tag. It checks all seven pins
with the component bounds above. As a negative control it sets d to
zero in the periodic case, requires a mismatch with that pin and checks
the same output against the onsite pin.

## Bulk comparison

With both Python modules available, run from the repository root.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B benchmarks/compare/tip4p-cut/compare.py
```

Append `--device cuda` to alternate CPU and FP64 CUDA on one machine.
This mode needs no LAMMPS installation. It compares the warm-up energy,
tag-ordered forces and six virials to CPU at relative tolerance 1e-9
and zero absolute tolerance. Both modes report five samples and their
minima in seconds. `t_s` is the CPU minimum and the second minimum is
`t_oracle_s` or `t_cuda_s`.

The 32 × 32 × 16 periodic box contains 16,384 randomly oriented waters
on a perturbed lattice at about 1 g/cm³. Both programs use LJ units
with length 1 Å and energy 1 kcal/mol. Scaling charges by √332.06371
gives the same electrostatic prefactor. The shifted LJ and unshifted
Coulomb cutoffs are 9 Å and the neighbor skin is 1 Å. Bond and angle
forces vanish and intramolecular pairs are excluded.

In the LAMMPS comparison the warm-up checks total energy, tag-ordered forces and six virials at
the dimer tolerance. Five alternating single points time public
`Evaluate.run(frame)` and LAMMPS `run 0 post no` including neighbor
rebuilds. Input construction and comparison are outside the timers.
