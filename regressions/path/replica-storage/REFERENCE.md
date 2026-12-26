# Analytic harmonic replica band

The input is `harmonic.json`. In metal units put atom 0 at the origin of a
32 Å cube and atom 1 at d = q u Å, u = (1,2,2). For positive q the length
is 3q. With K = 1/2 eV/Å² and rest length 3 Å the harmonic law
E = K(r − 3)² gives 9(q − 1)²/2 eV. Differentiation with respect to d
gives F₁ = −(q − 1)u eV/Å and F₀ = −F₁. The extensive virial is d ⊗ F₁
in eV, ordered xx yy zz xy xz yz. These match the conventions of
`BondHarmonic::compute` and `kStress` in `core/frame_schema.h`.

Linear image i has t = i/4 and q = 1/2 + t. Its initial energies are
1.125, 0.28125, 0, 0.28125, 1.125 eV. The first maximum selects 0.
In interior and identity, only image 2 changes to q = 2 for evaluation
s = 1 (4.5 eV). Linear collapse selects 2. Identity starts every image
at q = 5/4 and selects 0 (0.28125 eV) even after the change.

For relax, budget and backslide the case optimizer freezes endpoints.
At zero-based evaluation s a mobile image has q = 1 + (q_initial − 1)/2^s
until max |F| ≤ 1/8 eV/Å. It stays there thereafter. Images 1 and 3
first meet this bound at s = 2. Budget ends at s = 1. In backslide,
image 2 starts satisfied but is displaced to q = 2 at s = 1, so that
q = 1 + 2^(1−s) there until s = 5. The collective stop must wait for
that sixth evaluation. Each sample precedes movement. The last evaluation
never moves the band. In the three static or isolated mutation cases
flags stay false and the budget controls termination.

Regenerate `analytic.jsonl` with `python3 pin_harmonic.py harmonic.json`.
The versioned pin evaluates exact fractions and prints dyadic observables
as JSON numbers. Build `band.cpp` as a standalone C++20 client linked to
`atomiverse` with PATH enabled. With logging off compare its JSON lines in
order to the pin, ignoring provenance. Position and force arrays are
atom-major xyz. On collapse the image comes from serializable step metadata.
The caller retains forces of 7, velocities of 9, its bond and box.

For FP64 require relative error ≤ 1e−9 for every nonzero coordinate, force,
energy and virial entry against the pin and between backends. Zeros, flags,
parameters, counts, indices and sentinels must match exactly. Unperturbed
images must repeat their coordinates and forces exactly across the mutation.

Build `band.cu` as a separate CUDA C++20 client linked to the same library.
Both clients use the cases in `band.h`. Compare the CUDA records to both the
pin and the CPU records with the FP64 rules above. The case optimizer records
raw forces in the evaluator’s force precision before moving any image.
The trace stays on the device until retrieval. In mixed and single modes
the fixed-point encoder uses a float scale. Decoding with the same precision
keeps the dyadic force at the stopping threshold equal to 1/8.

The CUDA driver uses the Cartesian rule from
`src/cpu/replica/replica_expansion.cpp` (`LinearInterpolation::expand`).
A grid indexed by image and atom tile writes (1 − t) x₀ + t x₁ directly
to independent slabs, copying endpoints and identity replicas. The graph
visits each image's harmonic force stage and then the band stages once.
A sum of the current flags equals the number of images exactly when
`cpu::AllReplicasConverged` would accept. The graph repeats while this
condition is false and the budget remains. First-maximum energy selection
matches the strict comparison in `LinearInterpolation::collapse`. Identity
always selects image zero. For M images of N atoms and B bonds, storage
takes O(MN + B) and a force evaluation plus this case's band step takes
O(M(N + B)) work. Only the case recorder retains a trace across evaluations.

The two aligned rows carry global tags 41 and 7. Each sample reads these
from its image, including the device tag column on CUDA. Require the ordered
pair exactly on every sample and collapse, and partner tag 7 on the caller's
bond. Image identity comes from the serializable step written by the band
operation. Swapping tags, sharing force storage or stopping on the first
satisfied image must each break the comparison.

For a residency audit, collect a CUDA graph node trace of the client. In the
last (backslide) launch count six groups of five clears and harmonic force
passes, each followed by one band update and one collective decision. Check
that the replay contains no host decisions, allocations, blocking transfers,
device-to-host copies or waits. Exclude setup and final retrieval.

For timing, alternate `atv_perf run --case path.replica-cpu` and
`atv_perf run --case path.replica-cuda` with the same settings. The default
29³ periodic cells each hold one dimer in 4³ Å³, giving 48,778 atoms and
24,389 bonds per image. Five images span lengths 1.5 to 1 Å with rest length
1 Å. For 32 evaluations the interior atoms advance along x by
0.25 Å²/eV times their x force, except after the last evaluation. This
halves the extension. The initial endpoint remains the maximum, restoring
the input for the next sample. Time the whole public call, including
expansion and collapse. The flat bond list needs no radial cutoff.
