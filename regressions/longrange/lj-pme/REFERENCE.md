# LJ-PME with ik differentiation

## External reference

LAMMPS 22 Jul 2025 (Python distribution 2025.7.22.4.0, version 20250722),
one rank, double precision KISS FFT, LJ units. Run from the repository root
with that distribution on the Python path.

```sh
python tools/lammps_oracle/pin_lj_pme.py > regressions/longrange/lj-pme/lammps-20250722.jsonl
```

The template is `tools/lammps_oracle/inputs/lj_pme/in.lj_pme`.
Each JSON line records the solver's reported settings and unnormalized
`pe`, `evdwl`, `elong` from run 0. Atom tags follow input order.
The contiguous force triples come from `gather_atoms` for the full
calculation and two more run-0 calls with kspace or pair computation off.
The six virials are pressure vectors multiplied by volume divided by
`nktv2p`, ordered xx yy zz xy xz yz, excluding kinetic and bonded terms.
Only the 1–2–3–4 chain has bonds. Zero bond energy, zero charges,
no electrostatics, tables, shift or tail isolate the dispersion split.

For example, LAMMPS 20250722 reports for `geometric-0`

```text
pe                   evdwl                elong
-0.7758508754131749  -0.5604061198159024  -0.21544475559727247
```

For order 7 at α = 0.72, LAMMPS 20250722 gives total energies
−0.7759282596949213 and −0.7759282569968056 with cutoff 5 and 6.9
on the same 40³ grid. At cutoff 6.9 the 64³ and 96³ energies are
−0.7759283399970871 and −0.7759283412385056. With α = 0.84 the
96³ result is −0.7759283405352979. Refinement checks the total only.
Each comparison uses the exact settings in its own record.

## Public replay

Link `lj-pme-proof.cpp` to `atomiverse` with KSPACE, MD and EVALUATE.
The client reads whitespace-separated rows. From each JSON object emit
`name mix mode cutoff alpha order mesh[3] box[3] natoms` followed by
`type x y z` per atom (one-based types). Use modes `total`, `real` and
`reciprocal` for independent Evaluate calls on fresh Frames. Output is
`name mode step energy`, then forces in tag order, six virials, three
box lengths and the atom records in input format. For `geometric-1`
also send `live`. This continues one MD run with x engineering strain
rate 1 and timestep 0.001. Compare step 0 with `geometric-1` and steps
1 and 2 with `live-1` and `live-2`. Only the deformed coordinates and
cell lengths came from MD. LAMMPS evaluated those inputs independently.

Require relative error ≤ 1e-8 for each energy, force and virial component
against the corresponding LAMMPS record, absolute error ≤ 1e-12 for an
exact zero. Also check that real plus reciprocal reproduces the full
result within 1e-12 absolute. Removing the self term must lower each
reciprocal and total energy by α⁶S/12 while leaving real energy, forces
and virials unchanged.

### Python replay

With the KSPACE, EVALUATE, NEIGHBOR and MD modules installed, run from
the repository root.

```sh
python regressions/longrange/lj-pme/lj-pme-proof.py
python regressions/longrange/lj-pme/lj-pme-proof.py cuda
```

The script converts the 15 records to zero-based types and bond endpoints.
It checks all three contributions independently, their sum and the three
MD snapshots against the limits above. Each output row reports the largest
component error as a fraction of its limit. As a negative control, changing
the explicit cross epsilon from 1.6 to 1.5 fails on `explicit-0`.

The second command repeats the replay on FP64 CUDA and compares each
tag-ordered result with CPU using the CUDA limits below. Both runs check
box lengths and tag-ordered positions within 1e-12 absolute on the initial
frame and after each deformation. For a second negative control, omit
`mixing.self` from the CPU reciprocal energy in a scratch build. The full
and reciprocal energies must each shift by −α⁶ΣᵢBᵢᵢ/12, with unchanged
real energy, forces and virials.

## Algorithm

The reference is LAMMPS commit `c7ae612a9497437412cb787b78769570f48653dd`,
`src/KSPACE/pair_lj_long_coul_long.cpp` (init_one, compute) and
`src/KSPACE/pppm_disp.cpp` (init_coeffs, calc_csum, setup, compute_gf_6,
make_rho, poisson_ik, fieldforce and compute).

With x = α²r², D₂ = exp(−x)(1+x+x²/2), the real energy for weight s is
sA/r¹² − B(D₂−1+s)/r⁶. Its derivative uses D₃ = D₂ + exp(−x)x³/6.
A = 4εσ¹² and B = 4εσ⁶. Even an excluded pair needs the bare correction
inside the cutoff because the mesh includes every site.

The mesh uses unnormalized batched real FFTs of centered order-p splines.
For each mode the quadratic form ρ†Cρ contracts the density channels.
Expanding both densities gives one term per ordered atom pair with
coefficient wᵢᵀCwⱼ = Bᵢⱼ. Geometric mixing uses one weight √Bᵢᵢ.
Arithmetic mixing can use seven weights √(εᵢ binom(6,a)) σᵢᵃ/4 paired
with channel 6−a by the binomial theorem. For fewer than seven arithmetic
types and for explicit rows, one indicator per occupied type and C = B
give the same contraction directly, retaining negative eigenmodes.

For b = |k|/(2α), H = (1−2b²) exp(−b²) + 2√π b³ erfc(b).
G = −π^(3/2) α³ H W²/(3D) uses the PPPM assignment window W and
squared assignment denominator D. Sum Gρ†Cρ/(2V) over nonzero modes,
counting interior half-spectrum points twice. The inverse transforms of
−ikGCρ/V give the force fields. Conjugate averaging cancels Nyquist
derivatives. Virials weight each mode by
δᵢⱼ + 3(H−exp(−b²))kᵢkⱼ/(k²H), folded over the same conjugate pair.
With S = ΣᵢBᵢᵢ and T = ΣᵢⱼBᵢⱼ the zero mode contributes
−π^(3/2)α³T/(6V) to energy and each diagonal virial. Self energy is
+α⁶S/12. Cell changes refresh the spectral weights and volume factors.

For M grid points, q channels and N atoms, FFTs cost O(q M log M).
Spread and gather cost at most O(q N p³). The mode contraction costs
O(q M) for complementary channels and O(q² M) for dense B. Real work
follows the neighbor list. FFT storage scales as O(q M).

## CUDA replay

Compile the same client as CUDA C++20 and link to the CUDA-enabled
library. Compare the same input and output records, including all three
snapshots of the continuing MD run. Require FP64 relative error at most
1e-9 against CPU for energy, each force and each virial component, with
1e-12 absolute tolerance for exact zeros. Apply the LAMMPS limits above
independently to both clients.

The real pass gathers type indices at neighbor rebuild and reads A and B
from the resolved pair table. Each masked pair gets one thread, including
s = 0, and its partial contributes to the same reduction as ordinary tiles.
For the mesh, a warp spreads one site and later gathers its three fields
with the stored stencil. Consecutive lanes visit adjacent z indices.
Batched cuFFT transforms keep channels contiguous. One thread per stored
frequency computes Cρ, forms all three gradient spectra and contributes to
the block sums for energy and virial. The final reduction adds the zero
and self terms once. A device revision check refreshes G, ik and virial
weights on cell changes. This preserves the costs and normalization above.
