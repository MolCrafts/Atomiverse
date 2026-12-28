# Implicit TIP4P with periodic ik PPPM

The [raw snapshots](tip4p-long.jsonl) come from LAMMPS 20250722, one
rank, double precision. The [deck](../../../tools/lammps_oracle/inputs/tip4p_long/in.water)
reads the [shuffled dimer](../../../tools/lammps_oracle/inputs/tip4p_cut/data.water)
in a tilted cell. Reproduce from the root with the corresponding Python
packages on the import path.

```bash
python tools/lammps_oracle/pin_tip4p_long.py
python regressions/longrange/tip4p-long/replay.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/compare/tip4p-cut/compare.py --long-range
```

The paired rows switch reciprocal computation on and off at fixed splitting
0.4 and order 5 on 15³, 16³ and 32³ meshes. LJ units make the Coulomb
constant one. The real term includes shifted oxygen LJ at cutoff 5 and
screened charge interactions at cutoff 6. The first case excludes both
shells, the second turns off LJ and retains 40% of the 1–3 Coulomb energy.
For example the first full row prints evdwl −0.019534088034972828,
ecoul 0.7289392638074527 and elong −0.7231949135598468.

The replay checks the two real energies, total and reciprocal energy,
tag-ordered forces and virials at 1e-8 relative per component. Subtract the
real forces from full forces for the mesh reference. The pressure computes
pp, pk and pv give pair, kspace and total virials after multiplication by
volume, ordered xx yy zz xy xz yz. The bulk comparison uses 16,384 waters,
a 96 × 96 × 48 mesh, cutoff 9, skin 1 and identical single-point requests.

## Conventions

LAMMPS KSPACE pair_lj_cut_tip4p_long.cpp (init_style, compute_newsite,
compute) places M at O plus b/2 times the sum of closest-image OH vectors,
where b = d / (rOH cos(θ/2)). The instantaneous bisector is left unnormalized.
For u = g r and shell weight s the table-free screen is A = erfc_approx(u)
− (1 − s). The energy is C A/r and the vector force is
C [A + 1.12837917 u exp(−u²)] Δr/r³. An excluded pair still cancels
the reciprocal interaction. LJ acts at O.

KSPACE pppm_tip4p.cpp (particle_map, make_rho, fieldforce_ik) uses the
same sites for spreading and gathering. The TIP4P mode sums use the
12.5663706 numerator of pppm.cpp compute_gf_ik. Self and background
terms use the original charges. Each site force contributes fractions
1 − b, b/2 and b/2 to O and its two H atoms. The transpose of this
affine map preserves the site virial, so the mode virial is counted once.
Accumulating site forces before distributing them costs one linear pass
after the neighbor walk and one after the FFT solve.
