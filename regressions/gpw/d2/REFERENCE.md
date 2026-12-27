# Periodic GPW D2

## External reference

CP2K 2026.2 Quickstep ran the twelve `ENERGY_FORCE` decks in
`tools/cp2k_oracle/inputs/gpw-d2/`. Each record of [pins.jsonl](pins.jsonl)
includes the version, the printed `ENERGY|` total, ordered `FORCES|` rows,
`STRESS|` tensor in bar and the `Dispersion energy:` value in Ha when enabled.
The periodic benchmark adapter checks completion and SCF convergence and
converts diagonal stresses to Ha/Bohr³. The differences are subtractions of
these results. No parameters were fitted to the outputs.

From the repository root, with CP2K's data directory in `CP2K_DATA_DIR`:

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 tools/cp2k_oracle/pin_gpw_d2.py \
    --cp2k "$(command -v cp2k.psmp)" --inputs tools/cp2k_oracle/inputs/gpw-d2 \
    --output regressions/gpw/d2/pins.jsonl
```

Compile [cpu.cpp](cpu.cpp) as a C++20 client linked to `atomiverse` with
HF, PW and GPW enabled. Run `python3 regressions/gpw/d2/check.py /path/to/client`.
The client calls the public method's build, run, forces and stress entries,
checking convergence, energy and virial publication, zero shear and an
x-only axis mask. Forces are read from the Frame.
Run with one OpenMP and BLAS thread. The client sets the FFTW planning
time limit to zero on both backends so independent processes use estimated
plans. Timed planning can select different transforms across on/off decks,
introducing roundoff even in the zero-force self-shell difference. CUDA
stress also uses host transforms for its fixed-density strain probes.

## Matched inputs and absolute limits

The cell is 12 × 11 × 10 Bohr, Γ restricted PBEsol, 80 Ry, one grid,
EPS_DEFAULT and EPS_SCF (Atomiverse tol) 1e-10. H₂ uses DZV-GTH-PADE
and GTH-PBE-q1 as in the PBE-family pin. The displaced water dimer uses
DZVP-MOLOPT-SR-GTH and GTH-PBE-q1/q6 from the periodic D3 forces case.
The decks give all coordinates in Bohr. Both programs use explicit H and O
(C6, R0) of (2.5, 1.9) and (12, 2.5) in Ha Bohr⁶ and Bohr. Double C6
for the Ry convention in `pw::D2`. The model's default table uses QE rounding.

| Comparison | Energy (Ha) | Each force (Ha/Bohr) | Each diagonal stress (Ha/Bohr³) |
|---|---:|---:|---:|
| Grid totals | 5e-6 | 5e-5 | 5e-5 |
| Dispersion and isolated shell differences | 1e-9 | 5e-6 | 2e-9 |

Limits were fixed before measuring, following `benchmarks/periodic/cases.py`
and the [GPW D3 increments](../d3/REFERENCE.md). CP2K 2026.2 aborts on
analytical stress with CORE_PPL GRID at `qs_integrate_potential_single.F:268`.
The ten grid decks therefore use numerical stress like the matched baseline.
The two `analytic_*` decks use CP2K's default local potential treatment.
Only their on-minus-off difference is compared, since the electronic terms
cancel and D2 is independent of density.

The on, wrapped and mixed cases include multiple images out to 16 Bohr.
The half-scale case changes s6 from 0.75 to 0.375. The short case stops
at 6 Bohr. The before/after radii of 9.9 and 10.1 Bohr isolate the first
self shell. CP2K prints dispersion energies of −0.00000302272124 and
−0.00000677272124 Ha respectively. Using R_CUTOFF directly instead of
doubling it fails the after comparison.

## Algorithm

See CP2K [v2026.2 src](https://github.com/cp2k/cp2k/tree/v2026.2/src),
`qs_dispersion_pairpot.F::qs_dispersion_pairpot_init` and
`qs_dispersion_d2.F::calculate_dispersion_d2_pairpot`. The client supplies
explicit ATOMPARM equivalents and uses D2_EXP_PRE = 20. For displacement
d of length r, set f = 1/(1 + exp(−20(r/R − 1))), R = R0ᵢ + R0ⱼ and
A = s6 √(C6ᵢ C6ⱼ) f/r⁶. The energy is −A. With
g = A [6 − 20 r (1 − f)/R]/r² the forces are ±g d and the virial is
−g d ⊗ d. Requested diagonal stresses are Wₐₐ/Ω.

The CPU implementation wraps the sites, emits only positive lattice
translations within reach of the cell and uses CellList over explicit rows.
The central cell uses i < j. Each other pair and its reversed negative
translation form one orbit. Self images have zero force and the same
energy and virial for all sites of a species, so one representative carries
the species multiplicity. This reproduces CP2K's half-weight sum over both
signs. The final test is 0.001 < r ≤ 2 R_CUTOFF in Bohr. For N sites,
S bounding translations and M candidate edges, work is O(NS + M) at
fixed species count, linear at fixed density, aspect ratio and cutoff.
The fused correction runs once per solve outside SCF and fixed-density
strain probes. GPWEvaluator rejects D2 at build.

## CUDA replay

Compile the same [client](cpu.cpp) as CUDA C++20 with the CUDA language
enabled and link to `atomiverse`. The CUDA translation selects
`ATV::cuda::gpw::GpwDft`. Run `check.py CPU_CLIENT CUDA_CLIENT` to check both
against the same pins and limits. The paired replay also requires CUDA to match CPU within
1e-9 relative for each dispersion energy and every energy, force and diagonal
stress component in both totals and differences, including after minus before.
All values must be finite. A zero CPU component requires exact agreement.
The absolute CP2K limits above still apply independently.

For a negative replay, add 1e-7 Ha to the total energy printed by the second
client for every H₂ deck, leaving the dispersion field untouched. This common
offset cancels in the differences and fits the absolute CP2K limit. The paired
check must reject it at the total energy component (index 0). The internal FP64 comparison uses a wrapped, asymmetric
H/O/H cell with a 38 Bohr cutoff and a relative limit of 1e-9 for energy,
each Cartesian force and each of the six virial entries.

The paired replay prints grid totals and their relative errors as JSON,
ordered by energy, xyz forces in atom order and xx, yy, zz stress. A null
error means a nonzero CUDA result for a zero CPU reference. Compare the
off, wrapped_off and water_off rows with a D2-disabled solver before
attributing a discrepancy to dispersion.

Water also tests the electronic force with nonlocal GTH projectors. For
each projector center the Γ operator is O†hO, where O sums the overlaps
over periodic images. Both backends differentiate those same sums.
CUDA setup stores the coefficients of P in −2 Re[(∂O)†hO] for the AO
center and their negatives for the projector center. The resident force
kernel contracts these sparse terms with the final density. Selecting one
nearest projector image instead breaks even the water-off comparison.

CUDA uses the same wrapped positions, positive translations and species
parameters. On the solver stream a histogram, CUB exclusive scan and
scatter group the primary sites into bins at least one cutoff wide.
For each center i and positive translation T (including zero), tiles query
the 27 bins around rᵢ − T. This visits exactly the candidate sites j for
rⱼ + T without storing translated copies. For T = 0 only j > i contributes.
Each accepted pair is evaluated once. Its opposite force is added atomically
and the center force, energy and six virial entries use a CUB block sum
followed by a CUB device reduction for tile energies, virials and a sticky
nonfinite pair flag. Forces accumulate atomically. Self images contribute no force. This fuses
both directed contributions without an edge list or a second cutoff test.

For N atoms, S translations and M candidates, work at fixed density and
cutoff is O(NS + M) and storage including the tile partials is O(NS) at fixed species count.
The bin count and the number of center, translation and tile combinations
must each fit a signed 32-bit index. Retrieval checks finiteness after
the solve, before Frame unit conversion. D2 requires standalone execution
with a fixed orthorhombic geometry for each solve.

### Reproducible electronic contributions

Subtracting two independently converged totals exposes roundoff in the
electronic terms even when the D2 force difference is exactly zero, as
for the first self shell. The restricted single-grid path reduces scalar
energies and Pulay residual dot products in parallel passes of up to 256
partials per block. Each history column uses a separate row of partials
reused between spin or k-point contributions. This prevents rounding in
near-dependent Pulay histories from masking small D2 force increments.
For periodic density, compact potential projection and
resident forces it splits each scatter contribution x into a coarse part
c = round(2¹² x) / 2¹² and a signed residual round(2⁷⁶ (x − c)).
A signed residual overflow transfers ±2⁻¹² to the coarse sum. This keeps
the FP64 coarse additions exact for intermediate magnitudes below 2⁴¹
in atomic units, with rounding of at most 2⁻⁷⁷ per deposit. The residuals
are combined with the coarse values once after the scatter. Work is
linear in the number of deposits plus output lanes. The extra word per
lane reuses the Poisson input buffer before charge assembly for density
and shares a buffer of max(N², 3A) words between compact projection
and forces for N basis functions and A atoms. This preserves the small
D2 increments when subtracting independently converged stresses.

### Compact grid contractions

For each primitive the orthorhombic basis builder tabulates
`t_d(x) = (x − R_d)^l_d exp(−α (x − R_d)²)` on each unwrapped axis.
It sums `c t_x t_y t_z` over primitives before applying the point cutoff.
A window of dimensions X, Y, Z needs X + Y + Z exponentials per primitive
and XYZ products. Periodic images still accumulate at the wrapped point.

A CUDA warp shares each active point. Lanes contract distinct rows of
the symmetric density matrix and reduce the resulting quadratic form
with CUB. For projection the lanes scatter distinct columns of each
upper triangular row using the residual accumulator above. Both take
quadratic work in the number of screened functions at that point.
