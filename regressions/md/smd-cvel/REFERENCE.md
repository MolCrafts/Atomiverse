# Constant-velocity COM tether

The external reference is LAMMPS 22 Jul 2025 (Python distribution
2025.7.22.4.0, EXTRA-FIX), one rank, LJ units. From the repository root
use the LAMMPS Python environment for the first command and Atomiverse
with molpy for the second.

```sh
python tools/lammps_oracle/pin_smd_cvel.py > regressions/md/smd-cvel/lammps.jsonl
python benchmarks/compare/smd-cvel/replay.py
```

The additional mask replay gives all atoms the same type. Mask bit 2 selects tags 1 and 3
from values [2, 1, 3], matching the LAMMPS type group independently of type.

The input template is `tools/lammps_oracle/inputs/smd-cvel/in.smd-cvel`.
Lines 1–3 of [lammps.jsonl](lammps.jsonl) use all atoms with masses 1, 3, 1
and speed 0.4. Lines 4–6 use type 1, a spectator, no y restraint and speed
−0.6. Each records steps 0, 2 and 6 with `pre no` on continuation. The first
atom crosses the tilted x face during the first drift. The pin checks final
positions against an uninterrupted run. The replay also checks uninterrupted
work and requires that resetting at step 2 gives the wrong next target.

The seven `f_pull` entries are total force, projection on the initial
direction, advanced target, full distance and signed work. For example,
line 1 has projected force −1.8749999999999996, advanced target
7.751290881333938 and work 0.007499999999999999. LAMMPS supplies no
spring energy scalar. Its equal variables print the geometric energy
(0.7031249999999983) and an independent force check (0.7031249999999998)
on line 1. The check $|F|^2/(2K)$ applies above the force guard only.
Use $10^{-8}$ relative tolerance for each vector entry, COM coordinate,
target, energy, position, velocity, atom force and virial component. Require
exact zeros and exact integer tags and images.

## Algorithm and convention

See LAMMPS `src/EXTRA-FIX/fix_smd.cpp`, `FixSMD::init`, `setup`,
`smd_tether` and `compute_vector`, and `src/group.cpp`, `Group::xcm`.
For fixed masses, sum $C=\sum_i m_i(x_i+Hn_i)/M$ over owned members.
Write $d=P(C-a)$ for the selected Cartesian axes, $r=|d|$ and
$e=r-r_0-R$. Initialize $R=r$ and $u=-d/r$ once. Apply
$F=-Ked/r$ with fractions $m_i/M$ from differentiating $Ke^2/2$.
For $r\le0.001$ suppress force and use $(1,1,1)$ if initializing $u$.
Accumulate $-F\cdot u\,V\Delta t$ and advance $R$ by $V\Delta t$ once
per physical evaluation including setup. A refresh uses the same $R$.

The external virial is $\sum_i F_{ia}x^u_{ib}=F_a C_b$ in
xx, yy, zz, xy, xz, yz order. Compare with the six components of
`compute pressure NULL fix` times volume $16^3$. This removes a second
image transform. The COM reduction and force distribution each take
linear time. Type-selected rows are resolved by tag after row revisions.

## Bulk comparison

Use `benchmarks/compare/spring-self/bulk.py prepare liquid.npy` under
LAMMPS to equilibrate the common 37³ liquid. Alternate
`python benchmarks/compare/smd-cvel/bulk.py lammps liquid.npy` and
`python benchmarks/compare/smd-cvel/bulk.py cpu liquid.npy` in their
respective environments with one thread. Both time setup and 100 steps
at density 0.8, cutoff 2.5, skin 0.3 and timestep 0.002. The reported
potential excludes the spring on both sides. Work is reported separately.
