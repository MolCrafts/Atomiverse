# Small force components after cancellation

## External reference

LAMMPS stable_22Jul2025 (20250722), one rank, zero steps. From the repository
root run `python tools/lammps_oracle/pin_small_force_resolution.py`. Its seven
output lines are archived verbatim in [lammps-20250722.jsonl](lammps-20250722.jsonl).
Each includes potential, proper and improper energies, xyz forces in increasing
atom ID order, and extensive virials in xx, yy, zz, xy, xz, yz order. The
virial is LAMMPS `compute pressure NULL virial` times volume divided by
`nktv2p`. The historical GAFF dump has separate provenance.

| Line | Input | Atom | Printed x force |
| --- | --- | ---: | ---: |
| 1 | cosine-obtuse | 2 | -1.326203116111882e-05 |
| 2 | Fourier 56 | 13 | -0.04185794752139672 |
| 3 | Fourier 57 | 13 | 0.041530522113641805 |
| 4 | CVFF 8 | 13 | 0.00021663280812589392 |
| 5 | all proper torsions | 13 | -0.0003274254077549124 |
| 6 | all impropers | 13 | 0.00021663280812589392 |
| 7 | GAFF combined | 13 | -0.0001107925996290185 |

Line 1 uses `tools/lammps_oracle/inputs/small_force_resolution/in.cosine`
in metal units (eV, Å). Lines 2–7 use
`tools/lammps_oracle/inputs/gaff_fourier_cvff/in.torsion` and
`tests/data/gaff_fourier_cvff/{system.data,torsion.ff}` in real units
(kcal/mol, Å). The pin selects topology rows before reading the data,
retaining all 37 atoms and both Fourier terms of type 9. All other forces
are disabled.

Compile [replay.cpp](replay.cpp) as C++20 against `atomiverse` with IO,
EVALUATE and POTENTIALS enabled. For the device run compile the same source
as CUDA with `SMALL_FORCE_CUDA` defined. Run from the repository root.
Both public Evaluate clients convert the zero-based Frame tags to output
order by placing tag i at position i (LAMMPS ID i + 1). Compare every
nonzero scalar using absolute difference divided by the absolute reference,
at most 1e-8 relative to LAMMPS and 1e-9 for FP64 CUDA relative to CPU.
Require exact zeros for absent interactions. For cancellation to an exact
zero, the absolute tolerance is 1e-12 in the observable's units.

## Force calculation and representation

The LAMMPS sources at [stable_22Jul2025](https://github.com/lammps/lammps/tree/stable_22Jul2025/src)
are `MOLECULE/angle_cosine.cpp` (`AngleCosine::compute`),
`EXTRA-MOLECULE/dihedral_fourier.cpp` (`DihedralFourier::compute`) and
`MOLECULE/improper_cvff.cpp` (`ImproperCvff::compute`). The angle energy
is K(1 + cos θ) and its central force is the negative sum of the two end
forces. Fourier sums K[1 + cos(nφ − δ)] over terms before distributing the
gradient. CVFF uses K[1 + d cos(nφ)]. LAMMPS accumulates in double.
The two proper torsions and one improper in lines 2–4 are the only terms
acting on atom 13 in line 7.

For a deposit f in the run's force units, let S = 2³² × 964.8533212331002
and B = 2³⁸. A half tick is about 4.39 × 10⁻²⁵, below the 1e-9 relative
budget for a single 10⁻¹⁵ force. The signed residual holds up to 2²⁵
coarse ticks in magnitude. The FP64 codec takes h = trunc(f S) and
r = round-to-nearest-even(B fma(f, S, −h)). Separate signed 64-bit sums
H and R preserve cancellation in any deposit order that avoids overflow.
Decode as [(H + trunc(R/B)) + (R mod B)/B] / S with the signed remainder
and the first addition in integers. Thus each deposit contributes at most
1/(2 B S) quantization error apart from floating-point rounding. The
original |f S| < 2⁶³ limit applies to conversion and the normalized sum.
Both limb additions check for wrap. The cost is two integer atomic adds
per shared component, with a residual read near the range limit, and 48
bytes of force storage per atom. No extra interaction traversal is needed.

### Publication and level addition

Each shared FP64 deposit adds its residual, issues a device memory fence
and then atomically adds its coarse word. Near either limit, a second
fence orders the residual read after the coarse add. The coarse additions
are read-modify-write operations on the same address. The last one
therefore acquires the earlier publications before checking the normalized
sum, even when all the coarse increments are zero. Farther than 2²⁵
coarse ticks from either limit, even the largest signed residual cannot
carry the sum out of range. A thread with exclusive ownership checks both
words directly. The one-word representation also rejects exactly −2⁶³.

### Two-level rRESPA

Run `python -B tools/lammps_oracle/pin_respa_force_sum.py` with one rank
of LAMMPS 20250722. The six output lines from
`tools/lammps_oracle/inputs/small_force_resolution/in.respa` are in
[respa-force-sum-20250722.jsonl](respa-force-sum-20250722.jsonl).
Compile [respa_replay.cpp](respa_replay.cpp) like the Evaluate client
with MD enabled. From this directory feed the public MD client as follows.

```sh
python -c '
import json, sys
for line in sys.stdin:
    row = json.loads(line)
    print(*(row[k] for k in "id k x r0 vx steps".split()))
' < respa-force-sum-20250722.jsonl | ./respa_replay
```

In LAMMPS `respa.cpp`, `Respa::setup` and `Respa::run` use
`sum_flevel_f` to add the stored Cartesian forces from each level.
During stepping, `recurse` restores, clears, recomputes and saves each
level. The device sum assigns one thread per Cartesian component, reading
each level once and checking each integer addition before storing the
total. This takes O(atoms × levels) work and constant local storage.
On overflow the failing component retains the last level’s encoded force.
Other components can finish their sums independently.

The inner harmonic bond (`MOLECULE/bond_harmonic.cpp`,
`BondHarmonic::compute`) contributes 2K(r − r₀) along the positive x
axis at the center. The outer cosine angle contributes K in that direction
for the unit perpendicular arm. Reflecting the bond reverses both x forces.
With r = 1 Å and r₀ = 0.5 Å, the two terms have equal numerical values in
metal units. The deck uses K in eV/Å² for the bond and eV for the angle.
The mass of 10³⁰ amu keeps acceleration-induced displacements below
coordinate precision. In the moving cases 50 Å/ps advances the endpoint
by 0.05 Å per outer step of 0.001 ps.

| Line | Case | Center Fx (eV/Å, rounded) | Expected fixed-point result |
| --- | --- | ---: | --- |
| 1 | control | 2000000 | finite |
| 2 | positive | 3000000 | setup overflow |
| 3 | negative | −3000000 | setup overflow |
| 4 | cancel (r₀ = 1.5 Å) | 0 | exact cancellation |
| 5 | before (2 steps) | 2200000 | finite |
| 6 | cross (3 steps) | 2300000 | step overflow |

Use the tolerances above on every finite result. LAMMPS and the CPU
client return finite totals for all six cases. Each individual level
fits. For lines 2, 3 and 6 require a force **sum** error on Frame tag 1
(LAMMPS ID 2). A conversion error or a wrapped value fails the check.
