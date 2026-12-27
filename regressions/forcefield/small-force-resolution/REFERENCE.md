# Small force components after cancellation

## External reference

LAMMPS stable_22Jul2025 (20250722), one rank, zero steps. From the repository
root run `python tools/lammps_oracle/pin_small_force_resolution.py`. Its first seven
output lines are archived verbatim in [lammps-20250722.jsonl](lammps-20250722.jsonl).
Lines 8–9 are archived in [cvff-controls-20250722.jsonl](cvff-controls-20250722.jsonl).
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
Require exact agreement at zero, including cancellation. Reject nonfinite
values, missing components and missing or unexpected atom or case IDs.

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
and B = 2⁴². A half tick is about 2.74 × 10⁻²⁶. Two opposing deposits
can therefore resolve a net 10⁻¹⁶ force to 1e-9 relative. The signed residual holds up to 2²¹
coarse ticks in magnitude. The FP64 codec takes h = trunc(f S) and
r = round-to-nearest-even(B fma(f, S, −h)). Before adding, split each
deposit into (h + trunc(r/B), r mod B), checking the signed carry.
The product f S can round by hundreds of coarse ticks near the limit.
Carrying after rounding bounds the residual magnitude below B, including
when rounding produces a whole tick. Separate signed 64-bit sums H and R
preserve cancellation in any deposit order that avoids overflow.
Decode as [(H + trunc(R/B)) + (R mod B)/B] / S with the signed remainder
and the first addition in integers. Thus each deposit contributes at most
1/(2 B S) quantization error apart from floating-point rounding. The
original |f S| < 2⁶³ limit applies to conversion and the normalized sum.
Both limb additions check for wrap. The cost is two integer atomic adds
per shared component, with a residual read near the range limit, and 48
bytes of force storage per atom. No extra interaction traversal is needed.

For example, +1200001 and −1200000 leave fractions 431/2048 and 15/16
of a coarse tick. Without the split each pair also deposits 677 whole
ticks into R, overflowing it before 50000 repetitions. The exact total is
50000 in either pair order, or −50000 with both signs reversed. The
`ForceCodec` and `Precision` tests exercise these cases on the host and
through owned and atomic device updates.

### Publication and level addition

Each shared FP64 deposit adds its residual, issues a device memory fence
and then atomically adds its coarse word. Near either limit, a second
fence orders the residual read after the coarse add. The coarse additions
are read-modify-write operations on the same address. The last one
therefore acquires the earlier publications before checking the normalized
sum, even when all the coarse increments are zero. Farther than 2²¹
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
(LAMMPS ID 2). Require step 0 at setup and zero-based step 2 for the
third outer step of `cross`. A conversion error or a wrapped value fails
the check.

## Nearly planar CVFF 8

Line 4 isolates improper 8 (IDs 13, 15, 14, 18) with K = 10.5 kcal/mol,
d = −1 and n = 2. At cos φ ≈ −0.999999977833513, small changes in the
rounding of the projected forces survive cancellation in the yy, xy and
xz virials. The public CPU and CUDA clients therefore use the bond-dot
projection of LAMMPS `ImproperCvff::compute` (c7ae612a9497).

For minimum-image legs u = r₁ − r₂, v = r₃ − r₂, w = r₄ − r₃, let
p = û·v̂, q = −v̂·ŵ and c₀ = û·ŵ. Divide c₀ + pq by the product of the
two angle sines (each floored at 0.001) and clamp to [−1,1] to obtain c.
The existing geometry check skips collapsed planes before this calculation.
Evaluate K[1 + d Tₙ(c)] and its derivative directly as polynomials. For
line 4 these are 2K(1 − c²) and −4Kc. The negative gradients in u, v and w
give F₁, G and F₄. The chain rule gives F₂ = −G − F₁ and F₃ = G − F₄.

The upper triangle of u ⊗ F₁ + v ⊗ G + w ⊗ F₄ equals the tally in
`src/improper.cpp` (`Improper::ev_tally`) since G = F₃ + F₄. The pin
undoes the scaling in `src/compute_pressure.cpp`
(`ComputePressure::compute_vector`). Each tuple takes constant work,
with separate multiply and add rounding on both backends. CUDA assigns
one thread per tuple and reduces energy and the six virials together.

## Near-planar unit geometries

Both clients read the same `.data` and `.ff` files as the LAMMPS decks
under `tools/lammps_oracle/inputs/small_force_resolution/`. Only CVFF is
active, in real units with d = −1 and n = 2.

- `in.cvff-plane` uses four atoms in a periodic 30 Å cube and K = 10.5
  kcal/mol. The fourth atom is displaced by z = 1/4096 Å from the plane.
  The energy is 2Kz²/(1 + z²) for unit in-plane legs in Å.
- `in.cvff-chains` uses three five-atom chains in a periodic 14 Å cube.
  Each chain has two consecutive impropers with K = 0.5 and 0.25 kcal/mol.
  The last chain crosses the x boundary. The CUDA unit rounds x and y
  to multiples of 1/1024 Å and sets z = 5 + y/8 + (i mod 3)/4096 Å
  for zero-based atom i. These binary fractions survive FP32 storage.

To reproduce the archives from the repository root, run

```sh
python tools/lammps_oracle/pin_small_force_resolution.py > pins.jsonl
head -n 7 pins.jsonl > lammps-20250722.jsonl
tail -n 2 pins.jsonl > cvff-controls-20250722.jsonl
```
