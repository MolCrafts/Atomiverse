# Canonical translation and rollback

Compile `nvt.cpp` as a standalone C++20 client linked to `atomiverse` with MC
and Evaluate enabled. It runs through `cpu::mc::MC::run`. Inspect the total
and pair energy at the end of each step. MC requests energy only, so use
`cpu::Evaluate::run` on a copy for the mechanical checks at run boundaries.

## Mechanical reference

Run `python tools/lammps_oracle/pin_mc_nvt.py` with LAMMPS 20250722.
It fills `tools/lammps_oracle/inputs/radial/in.dimer` via `pin_radial.run`.
Use reduced LJ units, a periodic cube of side 12, `pair_style lj/cut 3`,
`pair_coeff * * 1 1` and `pair_modify shift yes`. Atom 1 is at (1.25, 4, 4).
Atom 2 is at (x, 4.5, 4.25) with x = 0.25 (A), 11.75 (B) or 5 (outside).
The printed arrays give unnormalized PE, both force triples in tag order
and the virial from pressure times volume in xx yy zz xy xz yz order.

```jsonl
{"LAMMPS": 20250722, "state": "A", "values": [-0.9811964043045759, -0.933541898537903, 0.4667709492689515, 0.23338547463447576, 0.933541898537903, -0.4667709492689515, -0.23338547463447576, -0.933541898537903, -0.23338547463447568, -0.058346368658618974, 0.4667709492689515, 0.23338547463447576, -0.11669273731723784]}
{"LAMMPS": 20250722, "state": "B", "values": [-0.21811413559932, -0.7356844290438856, 0.24522814301462856, 0.12261407150731428, 0.7356844290438856, -0.24522814301462856, -0.12261407150731428, -1.1035266435658286, -0.12261407150731417, -0.030653517876828514, 0.3678422145219429, 0.18392110726097144, -0.061307035753657084]}
{"LAMMPS": 20250722, "state": "outside", "values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
```

For the minimum image **d** = **r**₁ − **r**₂ and r = |**d**| < 3,
set s = r⁻⁶ and c = 3⁻⁶. Shifting the 12–6 energy to zero at cutoff gives
U = 4(s² − s − c² + c). Its negative gradient gives **F**₁ =
24(2s² − s)**d**/r², **F**₂ = −**F**₁ and W = **d** ⊗ **F**₁.
All vanish at and beyond cutoff. Compare each FP64 component to the pin
within 1e-8 relative, or 1e-12 absolute for zero. For backend comparisons
use 1e-9 relative against CPU with the same zero bound.

## Decision reference

Metropolis et al., J. Chem. Phys. 21, 1087–1092 (1953),
[doi:10.1063/1.1699114](https://doi.org/10.1063/1.1699114).
The symmetric toggle translates atom 2 by −0.5 across the x boundary
from A to B and +0.5 on return. With kBT = 0.5 the canonical weight
ratio gives p(A→B) = exp((U_A − U_B)/0.5) = 0.21736777650904707
and p(B→A) = 1. Only uphill moves draw a uniform, accepting for u < p.
An empty fourth proposal counts as a rejection without a draw.

Start with a zero-budget score. Replay the acceptance stream
(`std::mt19937_64` seed 99, `std::uniform_real_distribution<double>`)
against the pinned probability. Require exact decisions, images, counters
and generator state. Check the first 32 trials individually, then complete
200000 total trials. For the first M = 100000 uphill attempts require
|hits/M − p| ≤ sqrt(log(4/1e-6)/(2M)) = 0.008718315467762153.
Hoeffding's two-sided bound and a union bound allow two backend checks
at family-wise error ≤ 1e-6.

Repeat the 32 trials starting at B with image (−1, 0, 0) in a side-24
cube (x = 23.75). Add 16 isolated A dimers at successive sites of a
4 × 4 × 4 grid of spacing 6, x fastest. Energies and virials add,
and each force stays equal to its dimer pin. The first move exceeds half
the 0.3 skin. Its downhill commit followed by rejection must restore A.
Switching to the outside frame must bootstrap zero energy.

For stateless shifted LJ, rescoring restored coordinates and restoring
a saved accepted total, pair energy, forces and virial are equivalent
because each output is a function of geometry and fixed parameters.
This argument excludes stateful evaluators and changes of topology.
The CPU driver restores the row and metadata and rescores on rejection.

Separately, compare 64 ordinary `TranslateMove` trials with 23 + 41
using seed 17 and half-width 0.35. Require identical recorded proposals,
accepted counts, final positions, images and energy.

## Device replay

Build the same client with `NVT_CUDA` defined and CUDA enabled in double
precision. The CPU observer records the signed displacement and the uniform
from the independent replay of the CPU policy stream. An empty trial has
row −1. Downhill and empty trials consume no random numbers. The device
mover uploads this sequence at setup. At each run boundary compare counts,
coordinates and images exactly, and energies, all forces and the six virial
entries to the CPU results at the backend tolerance above.

The device policy uses the CPU Metropolis rule for symmetric displacements.
A single thread selects a row by discarding the incomplete residue cycle of
a Philox word and reducing modulo N. Two words supply 53 bits for each
uniform in [0,1). Native streams differ across backends. The split-run
check compares each backend with itself.

Each trial scores the full cluster list. The skin gate uses the actual last
rebuild even when that rebuild scored a rejected move. A device bit selects
the copy direction between the live and accepted force words and scalar
results. This takes O(N) work and storage beyond the neighbor and pair
kernels. Only the displaced row needs a geometry patch. Rejection restores
both coordinate words and the image without touching the force fault.
Synchronous end-of-step readers trigger another skin check before dispatch.

## Checking every decision

Compile `replay_trace.cu` alongside the double-precision client. Before
sampling, evaluate separate copies of A and B with all spectator dimers
present. Subtract the totals in both directions and compare with the
pinned increments +0.7630822687052559 and −0.7630822687052559. At each
step the resolved increment must equal the signed increment on commit
and zero on rejection, including the empty proposal.

The end-of-step reader reserves one device record per attempt before the
loop and retrieves the batch once at teardown. A and B have distinct x
coordinates and image counters, so a change of state uniquely identifies
a commit. Compare each record with the independently replayed decision
and the CPU total and pair energies. This detects compensating errors
that would leave the final counts unchanged. At run boundaries check
owned tags in order and match mechanical results by tag because Evaluate
can reorder its private copy. As a negative control, forcing all device
decisions to reject must fail the first required commit.

## Rejection after a neighbor rebuild

Run the CUDA client with `--rebuild` in each precision mode. Start the dimer
at B, submit an empty proposal, commit the +0.5 crossing to A and reject
the reverse crossing with u = 0.9. The end-of-step reader must see the
same force words, energies and virial after commit and rejection, with
atom 2 at x = 0.25 in the refreshed cluster. Compare the returned frame
with CPU Evaluate at A using exact tags, positions and images, 1e-9 relative
for FP64 forces and scalar results (2e-5 for FP32 force arithmetic), and
1e-12 absolute for zero. A reader with period 10 that requests the last
step must see steps 0 and 2, then step 5 on continuation.
