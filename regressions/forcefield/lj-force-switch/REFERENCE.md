# Force-switched 12–6 LJ in PairLJCutCoulLong

## Analytic dimers

[analytic.py](analytic.py) is the input deck. [analytic.txt](analytic.txt)
is its stdout from CPython 3.12.16. The deck uses standard-library
`Fraction` throughout and rounds only the printed values to 25 significant
digits with `Decimal`. Regenerate with `python3 -B analytic.py`.

In reduced LJ units take ε = σ = 1, inner radius s = 2 and cutoff R.
The [GROMACS 2025.2 boundary conditions](https://manual.gromacs.org/2025.2/reference-manual/functions/nonbonded-interactions.html#equation-eqnswitchfinalforce)
require continuous force and slope at s and zero force and slope at R.
For U(r) = 4(r⁻¹² − r⁻⁶), F = −U′, w = R − s, and t = max(0, (r − s)/w),
the unique cubic Hermite correction is

    H(t) = −F(R)(3t² − 2t³) − w F′(R)(t³ − t²).

Its endpoint values are 0 and −F(R), with derivatives in t of 0 and
−w F′(R). For r < R the radial force is F(r) + H(t). If H(t) = Σ cₙ tⁿ,
the energy is

    U(r) − U(R) + w Σ cₙ (1 − tⁿ⁺¹)/(n + 1).

This integrates the correction from max(r,s) to R, retaining the constant
below s. At and beyond R both observables are exactly zero. The evaluator
precomputes the two coefficients in powers of r − s and the energy constant
once per resolved type pair. Each neighbor then needs constant work.

Each line starts with R, r and a cross-term flag. The remaining columns are
energy, forces by tag (xyz each), and extensive virial (xx yy zz xy xz yz).
For direction n = (1,2,−2)/3 from tag 0 to tag 1, the force on tag 1 is
the signed radial force times n. Tag 0 takes its negative. The virial is
the outer product of r n and the force on tag 1.

Build [client.cpp](client.cpp) as C++20 linked to Atomiverse with KSPACE.
Run `cut -d' ' -f1-3 analytic.txt | ./client` with logging disabled.
The public Evaluate client places neutral atoms in a periodic cube of side
16. The diagonal case uses R = 3 with energy shifting enabled. The explicit
cross override uses R = 4.5 with shifting disabled. Both use Coulomb cutoff
3 and Ewald α = 0.32, accuracy 10⁻⁶. Compare every output component to the
last 13 columns at 10⁻⁸ relative error, requiring exact zeros. Passing
argument 0 disables the switch and must fail the energy comparison.

## Listed pairs

Use the [four-atom screened walk](../pcff-nemd/REFERENCE.md#four-atom-screened-walk)
and its LAMMPS 22 Jul 2025 [printed values](../pcff-nemd/screened_walk.json).
Pass argument 1 to [screened_walk.cpp](../pcff-nemd/screened_walk.cpp)
to switch the 12–6 style below the shortest separation. Every pair is
listed, including tiers with both weights equal to one. Compare the same
unshifted lj/cut/coul/long energies, forces and virials for both weight
sets at 10⁻⁸ relative error. LAMMPS stable_22Jul2025
`src/KSPACE/pair_lj_cut_coul_long.cpp` (`init_one`, `compute`) supplies
the listed-pair reference. The multiplicative switch in
`src/KSPACE/pair_lj_charmmfsw_coul_long.cpp` (`compute`) has different
interior forces and cannot supply the ordinary-pair reference.

## CUDA replay

Compile the same clients as CUDA C++20 with `SCREENED_CUDA`. The ordinary
tile reads the unshifted LJ and r⁻⁴ row and a second row of three switch
coefficients at the same type index. It adds H/r to the force multiplier
and the integrated correction above to the energy. These operations share
the screened Coulomb traversal and virial reduction. All listed pairs,
including those with unit weights, use the sparse unswitched pass. Setup
stores three extra scalars per type pair. Each tile pair and each listed
pair takes constant additional work.

For the first 14 rows run the dimer client with arguments
`2 256` on both backends. The second argument sets the interacting ε.
Multiply the last 13 pin columns by 256 because both U and H are linear
in ε. This keeps even the smallest nonzero force component above 0.0006,
so a fixed-point quantum (2.42 × 10⁻¹³) is below 10⁻⁹ of its magnitude.
Use 10⁻⁹ relative for CUDA against CPU, exact zeros, and the same 10⁻⁸
analytic and LAMMPS bounds as above.

## Boundary stencils

The first 14 rows retain the original spacing h = 1/16 and ε = 256.
Run rows 15–30 with arguments `2 4096` for h = 1/32 and 1/64. Scale
the corresponding unit pins by 4096. The smallest projected nonzero force
then exceeds 0.00066. Apply the same component bounds before differencing.

For each cutoff, recover F as three times tag 1's x force and divide
both E and F by the run's ε. At a = s and R, compare the two quotients
(g(a ± h) − g(a))/(±h) for g = F and E against the same quotients of
the rational values from `analytic.switched`. As h halves, the errors
relative to the limiting slopes must decrease on each side (the exterior
at R stays exactly zero). At s the limits are F′(s) = −624/s¹⁴ + 168/s⁸
and E′(s) = −F(s). At R both are zero. This checks the integral and
separates stencil truncation from component error.

GROMACS v2025.2 computes the two inverse-power corrections in
`src/gromacs/mdtypes/interaction_const.cpp` (`force_switch_constants`)
and applies them in `src/gromacs/nbnxm/simd_lennardjones_functions.h`
(`addLJForceSwitch`, `ljForceSwitchPotential`).

## Typed chain

[analytic_tiers.txt](analytic_tiers.txt) is CPython 3.12.16 stdout from
`python3 -B analytic_tiers.py`. Pipe its first three columns into
`./client tiers` on each backend. They give the LJ weights for graph
distances 1, 2 and 3. Compare the remaining 22 columns (energy, five xyz
forces in tag order and six virials) with the same relative bounds and
exact zeros. As a negative control, replace the middle row's third weight
with zero and compare against the unchanged pin.

The [deck](analytic_tiers.py) places five neutral sites of types 0,1,0,1,1
at intervals of 9/8 along x. Consecutive tags are bonded. With σ = 1,
the diagonal ε values are 64 and 128 at R = 3. Both orders of the
explicit unlike row use ε = 256 and R = 5. Of the two pairs three bonds
apart, only tags 0 and 3 are inside their cutoff. For listed pairs inside
R, multiply unshifted U and F by ε and the tier weight. Only tags 0 and 4
use the Hermite integral at s = 2. Sum pair energies, add the signed
force to the higher tag and its negative to the lower tag, and sum rF
for xx. Zero listed weights isolate the ordinary term.
