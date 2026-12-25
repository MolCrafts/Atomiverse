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
