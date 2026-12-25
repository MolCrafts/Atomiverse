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

For the FP64 relative comparison run the dimer client with arguments
`2 256` on both backends. The second argument sets the interacting ε.
Multiply the last 13 pin columns by 256 because both U and H are linear
in ε. This keeps even the smallest nonzero force component above 0.0006,
so a fixed-point quantum (2.42 × 10⁻¹³) is below 10⁻⁹ of its magnitude.
Use 10⁻⁹ relative for CUDA against CPU, exact zeros, and the same 10⁻⁸
analytic and LAMMPS bounds as above.
