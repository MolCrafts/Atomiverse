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

For single-type LJ without special bonds or end-of-step readers, intermediate
translations use ΔU = Σⱼ≠ᵢ [U(r′ᵢⱼ) − U(rᵢⱼ)]. All other pairs and the
fixed-volume tail cancel. One thread per live cluster slot tests both minimum
images against the cutoff, even if a rebuild dropped the old neighbors.
Block reductions and a device sum give O(N) work per trial. Rejection restores
the displaced row. Full tile scores before and after the last proposal supply
the accepted snapshot and candidate without accumulating energy differences.
The Python replay checks the three proposals both separately and in one call.

With readers, typed coefficients or exclusions every trial scores the full
cluster list. The skin gate uses the actual last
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

## Python translation replay

Run `python regressions/mc/metropolis/nvt_transaction/nvt_python.py` with
the FP64 extension. To also compare CUDA rollback, counters and energies
with the CPU chain, run
`python regressions/mc/metropolis/nvt_transaction/nvt_python.py --cuda`.

Start from A with tags 7 and 31, zero images, skin
0.3 and translation half-width 2. A standalone libstdc++ search over
positive seeds used only the formula above and the following draw order.
Distribution mappings can differ across standard libraries.

```cpp
std::mt19937_64 rng(290417);
std::uniform_int_distribution<int> row(0, 1);
std::uniform_real_distribution<double> shift(-2, 2), uniform(0, 1);
for (int i = 0; i < 3; ++i) {
    int atom = row(rng);
    double dx = shift(rng), dy = shift(rng), dz = shift(rng);
    double u = uniform(rng); // All three fixed trials are uphill.
    std::printf("%d %.17g %.17g %.17g %.17g\n", atom, dx, dy, dz, u);
}
```

The raw rows, displacements and uniforms are in trial order.

```text
1 -0.2887124838388877 -0.82567380667071144 0.75572460829362331 0.10500632922196933
1 1.5734644948168079 -1.5128781214704703 1.8184051137911399 0.94556359603924955
1 0.86100818963466441 -0.35706026801155932 1.3559743407626348 0.6523364689754414
```

| Trial | Wrapped candidate for tag 31 | Proposed ix | Acceptance probability | Resolved ix |
|---|---|---:|---:|---:|
| cross | (11.961287516161113, 3.6743261933292883, 5.0057246082936233) | −1 | 0.1983508222 | −1 |
| reject | (1.53475201097792, 2.161448071858818, 6.824129722084763) | 0 | 0.7084506889 | −1 |
| continue | (0.8222957057957778, 3.317265925317729, 6.361698949056258) | 0 | 0.7242393114 | 0 |

Both of the first two displacements exceed half the skin. The second
takes the squared pair distance from 2.77832528 to 11.43706559, beyond
the list radius squared (10.89). Rejection must restore the first
crossing exactly. The third proposal starts there. The client checks
both counters, both energy outputs and fresh Evaluate results on copies
at each boundary. It also checks split runs and distinguishes a new
output Frame from a new chain. The toggle frequency bound applies only
to the two-state mover in the C++ client.

Repeat the draw loop with seed 1792066 for two uphill trials from A.
Both select tag 31. The first proposal (depart) puts the pair beyond
the 3.3 list radius and is rejected. The second (reuse) moves just
0.119 from A, below half the skin (0.15). It must commit with nonzero
pair energy. Run both trials in one call so that a stale empty list
can be detected without an intervening run boundary.

```text
1 -1.68267675392567 -0.44908871927331084 1.974481554836625 0.61359200499733291
1 -0.092585791654192784 -0.075138170434235541 0.0067121046967320019 0.011088721581948482
```

Run `python tools/lammps_oracle/pin_mc_nvt_translation.py` for the trial
pins in the same order and units as the mechanical reference above.

```jsonl
{"LAMMPS": 20250722, "state": "cross", "values": [-0.17233741079220533, -0.4706729058301101, -0.11894494610763845, 0.3673180246072548, 0.4706729058301101, 0.11894494610763845, -0.3673180246072548, -0.6065620495479882, -0.03873725338311729, -0.36942077641731874, -0.15328583693845732, 0.47336732385040925, 0.1196258593326107]}
{"LAMMPS": 20250722, "state": "reject", "values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
{"LAMMPS": 20250722, "state": "continue", "values": [-0.011020710514602551, -0.0067719878980410896, -0.01080996135409617, 0.03739358458297063, 0.0067719878980410896, 0.01080996135409617, -0.03739358458297063, -0.0028964083042911995, -0.007380328962439959, -0.088312389411048, -0.004623466891328619, 0.01599339670182533, 0.025529874369307686]}
{"LAMMPS": 20250722, "state": "depart", "values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
{"LAMMPS": 20250722, "state": "reuse", "values": [-0.8853453960828774, -2.0141643919846093, 0.783225971966183, 0.4732446497302, 2.0141643919846093, -0.783225971966183, -0.4732446497302, -2.2006473967381903, -0.3327628194129768, -0.12148763006870711, 0.8557415686247966, 0.5170603802715816, -0.20106358771658203]}
```

## Bulk translation replay

From the repository root with the MC Python bindings installed, run

```sh
OMP_NUM_THREADS=32 python regressions/mc/metropolis/nvt_transaction/replay.py --atoms 32768 --trials 200000 --repeat 5
```

Each repeat runs concurrently in a separate process with its own OpenMP
team. Set the thread count per process to fit the available cores.
Each starts from the same simple cubic lattice (the atom count must be a
perfect cube) at reduced density 0.8. The chain uses seed 290417, reduced
temperature 0.5, translation amplitude 0.08, shifted LJ cutoff 3 and skin
0.3. After a zero-trial setup call, each JSON record reports wall seconds
(`t_s`) for one complete `MC.run`, attempts, accepts and their ratio.
The bulk ratio describes this workload only. The mechanical and two-state
checks above have their own reference values.

### Candidate energy at the Python boundary

From the repository root, regenerate the independent mechanical scores and run
the installed package against both sets of pins.

```sh
case_dir=regressions/mc/metropolis/nvt_transaction
python tools/openmm_oracle/pin_mc_nvt.py tools/openmm_oracle/inputs/mc_nvt.json --platform Reference > "$case_dir/openmm.jsonl"
python "$case_dir/nvt_python.py"
```

OpenMM 8.6.1.dev-b399af4 uses Context.setPositions and Context.getState
with ReferenceCalcCustomNonbondedForceKernel::execute. Each unordered
minimum-image pair inside 3 nm contributes
$4(r^{-12}-r^{-6}-3^{-12}+3^{-6})$ kJ/mol with distances in nm.
Switching and tail corrections are off. Compare energy and force components
to the LAMMPS deck at relative tolerance 1e-8, absolute 1e-12 for zeros only.
The candidate score is sampled before resolution and published after the
trial completes. This adds constant storage and no extra evaluation.
The depart probe runs separately so the two-trial neighbor reuse check
still runs uninterrupted. For a negative control, preserve the proposed
x image across rejection. Trial 2 must fail the exact ix comparison.

For the bulk comparison set PYTHONPATH to the repository root and the case
directory, set OMP_NUM_THREADS and OPENMM_CPU_THREADS identically and run
`python benchmarks/compare/mc-nvt-openmm/compare.py`. Five alternating
pairs start from the same 37 cubed lattice at density 0.8. The eight
distinct proposals use the draw loop above with 50653 rows and half-width
0.08. Each is uphill, so each consumes one uniform. Comparing every final
coordinate checks every decision. Both timers exclude initialization.
